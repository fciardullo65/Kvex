# Report simulatore offline - politiche MoE cache (STAT-MODEL v1, sezione 9)

Stato: numeri completi (run finale, 10 politiche, OOS; P10 = head 184
dell'autore); in attesa della discussione prima di portar qualcosa in
produzione.
Codice: research/sim/simulator.py (solo ricerca, niente codice di produzione).

## 1. Setup

- Tracce: aswinkumar99/qwen3.8-flash-next-expert-traces, compact/batch-002b
  (download selettivo ~165 MB): 83784 righe = token di decode, 48 layer,
  top-10 esperti per layer, 110 request in 7 sessioni (6 task + 1 blocco
  sconosciuto), lunghezza request 48-8851 righe (mediana 399).
- Struttura cache: identica alla produzione R64_G (5 gruppi device+layout,
  slot condivisi nel gruppo, conteggi esatti dal log del server:
  4535/167/167/2868/536; byte/esperto per gruppo 2329600/3481600/3148800
  confermati per layer su expert_sizes.json: {2}=3481600, {4,30,46,47}
  =3148800, gli altri 43 =2329600).
- Fedelta' a src/llama-moe-cache.cpp (moe_cache_slru, verificato riga per
  riga): SLRU a 2 segmenti (probation/protected), touch promuove a
  protected e demote il protected piu' vecchio se n_protected > n_slots/2,
  vittima = primo slot libero/altro layer/non-pick corrente partendo dalla
  probation. L'ordine di plan() e' replicato: prima i touch di tutti gli
  hit, poi i fill dei miss ordinati per expert id. M3/Belady mantengono
  l'ordine "slot libero prima" della produzione; a cache piena evettono
  nella finestra dei 32 slot piu' vecchi (min score p_hat+recenza, M3;
  massimo next-use, Belady).
- Baseline di eviction: P2_lru = LRU semplice, l'upstream reale (verificato
  nella git history: #29887 moe_cache_lru, rimpiazzato con SLRU in #30637).
  P2b_classlru = il "ClassLRU" nominato nel DESIGN (5.4.5, punto 2),
  implementato come clock a 2 bit: stati F=0, R=1, L=2, A=3; su hit
  F->R, R->L, L->A, A->A (saturando); scansione a mano oraria: A->L, L->R,
  R->F, evitto F o slot vuoto; se la scansione 2n non trova un F, evitto lo
  slot alla posizione della mano (safety, non dovrebbe scattare).
- Protocollo OOS: priori (globale, per dominio) e condizionale M_a costruiti
  sulla meta' train (41892 righe); scoring sulla meta' test; le politiche
  dinamiche fanno warmup sulla train (non scoreggiato). I domini sono le 7
  sessioni; la prior per dominio usa solo le righe train di quella sessione.
- P3/P6/P7: re-seed della cache a ogni request con il top-K statico
  (globale / per dominio / per request = oracolo) + SLRU dinamica.
  P1/P2/P4/P5/P8/P10: stato continuo (il server gira sempre).
- P8 (oracolo-futuro): prefetch perfetto a 1 riga di anticipo (i picks esatti
  della riga successiva, senza limite di banda) + eviction Belady (finestra
  LRU, prossimo uso). E' l'upper bound del valore M4.
- P10 (head forte, M4): SLRU di produzione + prefetch a 1 riga di anticipo
  con la head 184 addestrata dell'autore (33.5M parametri, input = 5 taps +
  5x48 stats + token id della riga precedente; dettagli in 3.1). Stesso
  budget doppio di P5; candidati per rank (senza soglia di score), lead solo
  intra-request.

## 2. Modello a 3 tier e calibrazione

- t_s = max(t_compute + phi*M/c_ram, (1-phi)*(M+H)/c_ssd)
  - M = byte miss reattivi/token; H = byte prefetchati in tempo/token.
  - Il SSD deve servire il traffico freddo TOTALE (M+H); il RAM e' sul
    percorso critico solo per i miss non prefetchati.
  - c_ram = 12 GB/s (calibrazione PCIe); c_ssd e t_compute calibrati su R64_G:
    WARM req2 = 15.07 t/s, COLD req1 = 0.25 t/s (page cache vuota).
    t_compute = T_warm - phi*M_P1/c_ram; c_ssd = M_P1/(T_cold - t_compute).
- Assunzione chiave: phi (quota di miss serviti da RAM, page cache) e'
  costante per tutte le politiche; la macchina ha 64 GB RAM, i pesi host sono
  55.4 GB (file-backed): dopo il request freddo la page cache trattiene la
  maggior parte del working set. phi e' mostrato a griglia (0.90/0.95/0.9833);
  default 0.95. Il valore assoluto di t/s dipende da phi; i DELTA tra
  politiche no (stesso phi per tutte).
- Budget prefetch (P5, P10): 1 riga di anticipo, B_ram = c_ram*t_row,
  B_ssd = c_ssd*t_row, allocazione globale per riga in ordine di score
  (P10: ordine per rank, senza soglia).

## 3. Risultati

Calibrazione su P1 (steady): M_P1 = 136 MiB/tok, t_compute = 55.9 ms,
c_ssd = 35 MiB/s (effettivo, molto sotto i 470 MB/s sequenziali del canary:
limitazione del modello, vedi Limiti). A phi=0.9833 il modello riproduce
esattamente l'ancora WARM di produzione (P1 = 15.07 t/s).

Tabella principale (steady state = ultime 75% righe test, phi=0.95):

| politica            | hit%   | M MiB/tok | H MiB/tok | t_s (ms) | t/s  |
|---------------------|--------|-----------|-----------|----------|------|
| P1_slru             |  88.00 |     135.7 |       0.0 |    195.4 |  5.12 |
| P2_lru              |  87.57 |     140.8 |       0.0 |    202.8 |  4.93 |
| P2b_classlru        |  88.26 |     132.6 |       0.0 |    191.0 |  5.24 |
| P3_static_global    |  88.25 |     132.5 |       0.0 |    190.9 |  5.24 |
| P4_context          |  87.56 |     140.9 |       0.0 |    203.0 |  4.93 |
| P5_context_prefetch |  87.56 |     140.9 |       0.2 |    203.2 |  4.92 |
| P6_static_session   |  88.04 |     135.1 |       0.0 |    194.6 |  5.14 |
| P7_static_request   |  88.61 |     127.8 |       0.0 |    184.2 |  5.43 |
| P8_oracle_future    |  99.92 |       0.9 |     122.3* |    177.6 |  5.63 |
| P10_184_head        |  90.42 |     108.3 |      44.7 |    220.4 |  4.54 |

\* P8: prefetch illimitato (steady 122.3 MiB/tok; 268 sulla media tutto-run
con i cold start) caricato sul termine SSD. Anche cosi' P8 e' la migliore
in t/s (il traffico reattivo collassa a 0.9); l'operating point assoluto
(122 MiB/tok x 15 t/s ~ 1.8 GB/s di prefetch) supera la banda SSD
effettiva, quindi non e' costruibile cosi' com' e' (vedi Lettura, punto 5).

phi=0.90: P1 390.8 ms (2.56 t/s); P2 405.6 (2.47); P2b 381.9 (2.62);
P3 381.7 (2.62); P4 405.9 (2.46); P5 406.4 (2.46); P6 389.1 (2.57);
P7 368.3 (2.72); P8 355.1 (2.82); P10 440.7 (2.27).

phi=0.9833 (punto calibrato): P1 66.4 (15.07); P2 67.7 (14.76);
P2b 66.1 (15.13); P3 66.1 (15.13); P4 67.8 (14.75); P5 67.9 (14.73);
P6 66.3 (15.08); P7 65.7 (15.21); P8 59.3 (16.86); P10 73.6 (13.59).

Delta tra politiche adiacenti (il valore di ogni meccanismo, hit%):
- P3-P1 = +0.25: posizionamento statico globale (pavimento).
- P6-P3 = -0.21: etichetta di sessione sul posizionamento (nessun valore).
- P7-P1 = +0.61 (P7-P6 = +0.57): oracolo di posizionamento per request:
  il ceiling del valore del posizionamento.
- P4-P3 = -0.69 (P4-P1 = -0.44): contesto online M2+M3 sull'eviction.
- P5-P4 = 0.00: prefetch predittivo M_a a 1 riga di anticipo.
- P8-P5 = +12.36: gap fino all'oracolo: il valore massimo che un M4
  piu' forte puo' aggiungere.
- P10-P1 = +2.42 (hit): M4 con head forte a 1 riga di anticipo: chiude ~20%
  del gap P8-P1, ma in t/s P10 e' peggiore di P1 a ogni phi (13.59 vs
  15.07 al punto calibrato): vedi 3.1.
- P2b-P1 = +0.26, P2-P1 = -0.43: varianti reattive (riferimento).

Per dominio (hit% test):

| politica          | dom1(11) | dom2(7) | dom3(19) | dom4(6) | dom5(3) | dom6(9) |
|-------------------|----------|---------|----------|---------|---------|---------|
| P1_slru           |     89.2 |    87.0 |     87.8 |    86.6 |    84.2 |    90.1 |
| P2_lru            |     88.8 |    86.5 |     87.5 |    86.2 |    83.5 |    89.6 |
| P2b_classlru      |     89.5 |    87.2 |     88.1 |    86.8 |    84.6 |    90.3 |
| P3_static_global  |     89.6 |    87.1 |     88.3 |    86.9 |    84.3 |    90.2 |
| P4_context        |     88.8 |    86.5 |     87.5 |    86.2 |    83.5 |    89.6 |
| P5_context_prefetch|    88.8 |    86.5 |     87.5 |    86.2 |    83.5 |    89.6 |
| P6_static_session |     89.1 |    86.8 |     87.9 |    86.8 |    84.2 |    90.1 |
| P7_static_request |     90.5 |    87.2 |     88.8 |    86.9 |    84.7 |    90.5 |
| P8_oracle_future  |     99.9 |    99.9 |    100.0 |   100.0 |   100.0 |   100.0 |
| P10_184_head      |     91.5 |    89.4 |     90.4 |    89.1 |    86.9 |    92.3 |

Nota: P4 per dominio e' identica a P2_lru (m3 degenera in LRU, punto 2).

Warmup Q2 (P4, hit% per indice di request entro il dominio):

  dom1: req1=85.7 req2=90.5 req3=81.6 req4+=87.8
  dom2: req1=87.0 req2=85.8 req3=81.7 req4+=86.8
  dom3: req1=89.7 req2=87.3 req3=87.8 req4+=86.9
  dom4: req1=82.9 req2=90.1 req3=84.4 req4+=88.0
  dom5: req1=83.4 req2=84.5 req3=85.8
  dom6: req1=90.9 req2=91.5 req3=87.6 req4+=89.3

Nessuna curva di warmup: la cache e' continua dalla fase train, quindi la
prima request del test parte gia' calda (~83-91% ovunque); la variazione
req1 vs req4+ e' variabilità del working set, non apprendimento.

Prefetch inutile: P5 useless=2996 su ~3197 esperti piazzati e ancora
presenti alla scadenza (16 righe) (~94%); hit proattive da prefetch ~200
(0.01%). Volume piazzato: 0.4 MiB/tok (tutto il run), 0.2 steady.
P8: useless=0 (costruttivamente ogni esperto piazzato e' usato alla riga
successiva), proattive 10.95%. P10: useless=517472, proattive 3.06%,
piazzati 103.7 MiB/tok (tutto il run; 44.7 utili in steady),
avoid_ev=719062 (peggio di tutte le politiche: i prefills evictano
residenti che tornano, vedi 3.1).

### M4 forte: P10 con la head 184 dell'autore

- Head 184 (184_5tap_head_2M.pt, 33.5M parametri, transformer d=512 x 3
  layer): input = 5 taps (layer 0/12/24/36/47) + 5x48 stats (entropia,
  massa top-10, 3 norme L2) + token id della riga precedente; output
  posizione j = routing della riga r+j. La predizione a 1 riga di anticipo
  e' la posizione 0 della riga di decisione r (predict_184.py: 72 s CPU,
  pred184.npz con top-24 per layer, int16 + score f16).
- Copertura per layer sul test: cov@10 = 0.635, cov@24 = 0.848; by_rank
  0.72/0.83/0.90/0.93/0.93/0.91/0.89/0.85/0.81/0.76. E' IN-SAMPLE
  (batch-002b e' una delle sorgenti di training della head, 2.03M righe);
  i valori out-of-sample dell'autore: holdout 59.2, sep5 DEV 62.9.
- P10 = SLRU di produzione + prefetch a 1 riga con la head 184: stesso
  budget doppio di P5 (B_ram = C_RAM*t_row, B_ssd = c_ssd*t_row, charge al
  PHI_DEF=0.95), candidati per rank (W_CAND=24, senza soglia di score),
  lead solo intra-request (come M_a).
- Risultato (steady): hit 90.42 (+2.42 vs P1, +2.86 vs P5), M = 108.3
  (-27.4 vs P1), H = 44.7, M+H = 153.0 (> M_P1 = 135.7). t/s: 2.27 / 4.54 /
  13.59 a phi 0.90/0.95/0.9833: peggiore di P1 a ogni phi (15.07 al punto
  calibrato).
- Perche' il t/s peggiora nonostante +2.42 pt di hit:
  (a) il termine SSD (1-phi)*(M+H)/c_ssd domina a ogni phi (220.4 ms a
      phi=0.95 contro ~64 ms del termine compute+RAM) e e' proporzionale al
      TOTALE (M+H), non solo a M: i byte prefetchati si pagano sul percorso
      lento con charge (1-phi);
  (b) M+H = 153.0 > M_P1 = 135.7: i prefills evictano residenti che tornano
      (avoid_ev 719k, peggio di tutte le politiche contro 604k di P1) e i
      piazzamenti utili sono vincolati al budget SSD (~2.30 MiB/riga al 5%
      di charge, ~19 esperti/riga), da cui H si satura a ~44.7;
  (c) sensibilita' a c_ssd: il segno del valore P10 si ribalta a
      c_ssd > ~38-39 MiB/s (crossover); al raw SSD (470 MB/s) P10 vale
      +0.5 t/s rispetto a P1. Il 35 calibrato (ancora COLD, pessimistico)
      lo mette appena sotto il crossover.
- Coerenza col verdetto 199 dell'autore: sul suo board (9.43 ms/token) il
  prefetch per-layer e' negativo (link satura, 0 fill fattibili); qui il
  token fa 66.4 ms (duty del link ~17%: il lead a 1 riga e'
  strutturalmente fattibile) ma il valore e' comunque vincolato in banda,
  come previsto dal verdetto 185: il prefetch e' un selettore modesto.

## 4. Lettura

1. L'eviction reattiva di produzione (SLRU) e' gia' vicina al tetto su
   questo corpus. Le varianti reattive muovono la hit rate di <=0.5 pt:
   LRU (l'upstream reale, #29887) -0.43, ClassLRU (2-bit clock) +0.26,
   M3 -0.44.
2. M3 degenera in LRU perché le probabilità del corpus sono quasi piatte
   (deficit di entropia 0.05-0.145, flatness.json): il termine p_hat e'
   ~costante sui 512 esperti e lo score e' dominato dal termine di
   recenza. Il valore statico del contesto misurato in
   context_value_oos.json (+13.5 pt, copertura top-K 83.1%) non si
   trasferisce all'eviction: (a) con probabilità piatte il ranking da
   probabilità non discrimina, (b) le dinamiche SLRU si adattano gia'
   dentro la request (l'analisi statica assumeva una cache non
   adattiva). Corroborazione: evizioni evitabili (evitto, riusato entro
   16 righe): P4 653k (le piu') vs P2b 577k / P8 586k (le meno):
   l'eviction per score butta via esperti che tornano subito.
3. Il valore del posizionamento e' piccolo e concentrato all'inizio della
   request: P3 +0.25 (top-K globale), P7 +0.61 (oracolo per request). La
   cache residente sovrappone gia' il working set della request successiva
   e le dinamiche colmano il resto in ~20-40 righe (lunghezza mediana 399).
   L'etichetta di dominio non aiuta (P6 < P3): con target quasi piatto,
   la stima per dominio (meno campioni) e' piu' rumorosa di quella globale.
4. M4 con M_a (Markov primo ordine): valore ~0. La soglia (score >= 2x la
   base, 10/512) lascia ~0.2 MiB/tok da prefetchare e ~94% di quello
   piazzato e' inutile: sulla distribuzione condizionale quasi piatta il
   Markov primo ordine non concentra massa. Coerente col verdetto
   dell'autore (185_mtp_verdict.md): il prefetch e' un selettore modesto e
   vincolato dal lead time; le head MTP addestrate sono molto piu' forti.
5. Il valore della predizione e' reale ma M_a non lo cattura: P8
   (predicatore perfetto a 1 riga + Belady) = 99.92% hit, M=0.9 MiB/tok
   (vs 135.7 di P1): +12.4 pt di hit / -135 MiB/tok di traffico reattivo.
   E' il ceiling di quanto un M4 piu' forte puo' aggiungere. Anche con il
   prefetch illimitato (steady 122.3 MiB/tok) caricato sul termine SSD,
   P8 e' il migliore in t/s a ogni phi (al punto calibrato 16.86 vs 15.07,
   +11.9%): il guadagno del hit rate supera il costo della banda. Il
   punto di funzionamento pero' non e' costruibile (~1.8 GB/s di prefetch
   a 15 t/s, oltre la banda SSD effettiva): un M4 reale e' vincolato in
   banda (come il budget B_ssd di P5) e il suo valore e' limitato da
   qualita' della predizione x lead time.
6. In t/s il motore cache non e' il collo di bottiglia su questo corpus:
   al punto calibrato (phi=0.9833, P1 = 15.07 t/s = ancora WARM di
   produzione) le politiche reattive e di posizionamento stanno in +/-1%
   (P7 15.21, P4/P5 14.73-14.75): la page cache (phi~0.983) assorbe il
   traffico miss e il delta tra politiche e' <=1.4 ms su 66 ms/token.
   P10 (head forte) esce dalla fascia negativamente (-8.5%, 13.59): e'
   l'unica politica pratica che paga il termine SSD in modo visibile (3.1).
   Solo P8 (oracolo) esce positivamente (+11.9%). Il valore della cache in
   produzione e' nella robustezza (cold start, multi-client, pressione
   SSD/page cache), non nel t/s steady state.
7. P10 (head 184, 3.1): la predizione forte e' reale (+2.42 pt di hit,
   ~20% del gap P8-P1) ma non si converte in t/s al punto calibrato: il
   totale di traffico (M+H = 153.0) supera quello di P1 (135.7) per il
   churn dei prefills e il termine SSD domina il modello. Il segno si
   ribalta a c_ssd > ~39 MiB/s (raw SSD: +0.5 t/s). Il prefetch resta un
   selettore modesto e vincolato in banda; per renderlo utile in t/s
   servirebbe tagliare il churn (ammissione a soglia, vittima Belady sui
   prefills), non predire meglio.

Conclusione proposta (da discutere):
- M0/M1 (posizionamento statico): re-seed con top-K globale a inizio
  request (P3, +0.25 pt, costo trascurabile); etichetta di dominio
  scartata (P6 < P3).
- M2/M3 (contesto online sull'eviction): non vale la pena cosi' come
  e' (P4 < P1); l'ostacolo e' la piattezza delle probabilità.
- M4: M_a non basta (P5 = P4). Misura con la head forte dell'autore (P10,
  3.1): +2.42 pt di hit ma t/s peggiore di P1 a ogni phi (13.59 vs 15.07
  al punto calibrato; il segno si ribalta a c_ssd > ~39 MiB/s). Non
  implementare cosi' com' e'; eventuali varianti (ammissione a soglia,
  vittima Belady sui prefills, lead multi-riga) da discutere prima di
  procedere.
- Lo SLRU di produzione resta la baseline reattiva migliore; la campagna
  S2 (op esplicito MOE_FILL) prosegue indipendentemente.

## 5. Limiti

- Corpus diverso dal benchmark (task di codice vs NL): i valori assoluti di
  hit rate e miss/token non sono i valori di produzione; i delta tra
  politiche sono confrontabili.
- phi costante e indipendente dalla politica (nessun feedback page cache).
- P5 usa M_a (Markov primo ordine): il predicatore dell'autore (head
  addestrate, vedi 185_mtp_verdict.md) e' piu' forte; P8 da il bound.
  P10 misura la head forte: cov@10 = 0.635 in-sample (batch-002b e' una
  sorgente di training della head), candidati per rank senza soglia di
  score (M_a ha il gate), lead solo intra-request; il lead multi-riga
  (j=1..3) non e' misurato (predict_184.py da ri-eseguire, 72 s).
- Eviction M3: finestra LRU (32 slot) invece del minimo globale di s;
  Belady P8: finestra invece del minimo globale.
- c_ssd = 35 MiB/s e' il valore EFFETTIVO calibrato sull'ancora COLD
  (lettura del canary page-cache, non traffico esperti puro); il SSD raw
  e' ~470 MB/s sequenziali. Le righe a phi basso sono pessimiste in
  assoluto; i delta tra politiche non sono affetti.
- 1 sola riga di anticipo per il prefetch (il SSD potrebbe essere riempito
  piu' avanti, ma il modello a 3 tier lo cattura gia' nel vincolo sul totale).
- P3/P6/P7: il re-seed a inizio request (caricamento completo del top-K,
  ~19 GiB) e' gratuito nel modello. In produzione paga il costo SSD una
  volta al primo request dopo l'avvio (assorbito dal TTFT), poi e' page
  cache (stessa ipotesi della calibrazione phi=0.9833).

## 6. Prossimi passi

- Validazione S2 (campagna expert-stream/s2/validate_s2.ps1, ~2-2.5 h,
  riavviabile): in attesa che l'utente fermi il server 27B (PID 10552,
  porta 8082), lo esegua e lo riavvii.
- P10 (da discutere): il valore in t/s dipende da c_ssd (crossover
  ~38-39 MiB/s). Se si procede: (a) ammissione a soglia / vittima Belady
  sui prefills per tagliare avoid_ev (719k, peggio di tutte); (b) lead
  multi-riga (j=1..3, ri-esecuzione di predict_184.py, 72 s); (c)
  copertura out-of-sample su un batch non di training.
- Nessuna politica portata in produzione prima della discussione.
