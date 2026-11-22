# Modello statistico della cache MoE - v1 (riscritto attorno a O4)

Stato: DISCUSSION. Nessun codice di politica statistica o predittiva finche'
questo modello e i risultati della simulazione (9) non sono approvati.
Riferimento: DESIGN-step1.md, sezione 5.4.

## 0. Perche' v1 (il pivot su O4)

Il modello v0 metteva al centro il placement statico ottimizzato (water-filling
sui marginali). L'analisi di ground truth (v0, 2.4) ha mostrato il Finding O4:
i marginali sono PIATTI (deficit di entropia 0.05-0.145) e OMOGENEI tra layer
(water-filling vs uniforme = 0.5% a 19130 MiB). Un modello il cui meccanismo
principale vale 0.5% non e' efficace: non spendiamo complessita' su una cosa
piatta.

Le misure aggiuntive di questa versione (script in research/) mostrano dove sta
il valore, e sono decisive:

- L'adattamento AL CONTESTO (dominio) vale +13.5 pt di hit rate, misurato
  OUT-OF-SAMPLE (meta' dataset per costruire, meta' per testare: niente
  leakage). E' il singolo leva statistica piu' grande misurata.
- Il gap residuo tra "dominio" e "oracolo del prompt" e' +7.3 pt: e' la
  struttura temporale/di sessione, recuperabile solo con tracce ordinate (M4).

Quindi v1 riscrive il modello cosi': il marginale globale e' un PAVIMENTO
(quasi piatto); il valore della cache e' nell'andare oltre il pavimento, e lo
si fa con (a) tracciamento del contesto (M2), (b) protezione eviction
condizionale al contesto (M3), (c) prefetch predittivo (M4). Il placement
statico (M1) e' fissato all'uniforme e non si ottimizza piu'.

## 1. Notazione

- L = 48 layer, E = 512 esperti, K = 10 (top-k del router).
- p(l, e) = P(esperto e selezionato nel layer l) = H(l,e) / (K * T), H = hits.
- w(l, e) = importance normalizzata (REAP weighted_ean_sum).
- b_l = byte di un esperto nel layer l (dal GGUF, 2.1).
- B = budget VRAM della MoE cache (MiB), spalmato sulle 2 GPU (B0 + B1).
- K_l = numero di esperti residenti nel layer l = floor(B_l / b_l).
- S_t^l = set dei K esperti selezionati nel layer l al token t.
- d = dominio; C_t = contesto (regime) osservato al token t.

## 2. Ground truth misurato

Script (solo analisi dati, niente codice di produzione):
- research/expert_sizes.py -> expert_sizes.json (dimensioni dal GGUF)
- research/marginals.py -> marginals.json (marginali globali)
- research/domain_shift.py -> domain_shift.json (shift aggregato per dominio)
- research/allocation.py -> importance_vectors.json (allocazione statica)
- research/flatness.py -> flatness.json (piattezza + working set per prompt)
- research/context_value.py -> context_value.json (valore contesto, in-sample)
- research/context_value_oos.py -> context_value_oos.json (valore contesto, OOS)

### 2.1 Dimensioni (expert_sizes.json)

Tre archetipi di quantizzazione (tensori blk.N.ffn_{gate,up,down}_exps):

| archetipo (gate/up/down) | layer | per esperto | per layer |
|---|---|---|---|
| IQ3_S / IQ3_S / IQ4_NL | 43 | 2329600 B (2.222 MiB) | 1137.5 MiB |
| IQ3_S / IQ3_S / Q8_0 | 4, 30, 46, 47 | 3148800 B (3.003 MiB) | 1537.5 MiB |
| IQ4_XS / IQ4_XS / Q8_0 | 2 | 3481600 B (3.320 MiB) | 1700.0 MiB |

Totale 56762.5 MiB (conferma baseline: 33950 su CUDA0 + 22812.5 su CUDA1).
Expert medio 2.31 MiB. A budget B, K_l = floor((B/48) / b_l): a 19130 MiB
K_l = 120..179 (medio 174) esperti/layer.

### 2.2 Piattezza dei marginali (flatness.json) - Finding O4

Su 2751 prompt, 28 domini, ~3.9M token:
- Deficit di entropia (1 - H/H_uniform) sui hits: 0.050-0.145, media 0.084.
  Sull'importance: 0.063-0.216, media 0.099. I marginali sono quasi uniformi.
- effN = 1/sum(p^2) tra 38 (L47) e 242 (L2); tutti e 512 gli esperti attivi.
- Share media dei top-10 = 18% dell'importance; il 90% serve con 204-331 esperti.
- Working set per prompt (esperti con hits>0, per layer): 237-393 esperti.
  Un prompt tocca la meta' o piu' degli esperti di ogni layer: il working set
  e' GRANDE, la cache (174) ne copre solo una frazione -> eviction e prefetch
  contano piu' del placement.

### 2.3 Valore del contesto (context_value.json, context_value_oos.json)

A budget 19130 MiB (K_l come in 2.1), hit rate per-prompt sotto diversi
placements (media pesata sui picks di ogni prompt):

| placement (statico) | hit rate | miss/token | BW miss a 15.1 t/s |
|---|---|---|---|
| casuale (nessuna info) | 33.5% | ~638 MiB | ~9.7 GB/s |
| top-K GLOBALE (= M1, marginali piatte) | 69.7% | 336 MiB | 5.1 GB/s |
| top-K CONDOMINIO (M2, in-sample) | 83.1% | 187 MiB | 2.8 GB/s |
| top-K CONDOMINIO (M2, out-of-sample) | 83.2% | - | - |
| top-K del prompt stesso (oracolo statico) | 90.4% | 107 MiB | 1.6 GB/s |

Delta contesto (OOS, robusto, senza leakage): +13.5 pt rispetto al globale.
Delta oracolo-prompt oltre il dominio: +7.3 pt (struttura temporale, M4).

### 2.4 Shift tra domini (domain_shift.json, flatness.json)

- Aggregato: Jaccard top-32 a importance tra domini = 14.4% vs 6.2% casuale
  (2.3x); top-128 = 28.9% vs 25.0% (1.2x).
- Per prompt: Jaccard dei top-10 a importance = 29.4% nello stesso dominio vs
  8.4% tra domini diversi (baseline casuale 2.0%). Il "core" (top piccoli) e'
  fortemente condizionato al dominio; il supporto largo e' quasi stabile.
- Working set per prompt: Jaccard 71.6% (stesso dominio) vs 59.0% (diversi).

### 2.5 Baseline di riferimento

R64_G (ctx 65536, cache 19130 MiB): decode ~15.1 t/s (req2), ~14.3 t/s (req3)
a 64K. Con hit globale ~70%, i miss (~336 MiB/token) richiedono ~5.1 GB/s dal
tier di miss (RAM): sostenibile se la quota da SSD resta piccola. Il modello
t/s (8) si calibra su questi numeri.

## 3. M0 - Decomposizione di base: pavimento + picco

Ogni distribuzione si scrive come miscela di una parte piatta (pavimento) e di
una parte piccata:

  p(l, e | X) = (1 - a_X) * (1/E) + a_X * q_X(l, e)

dove X e' l'informazione disponibile (niente / dominio / sessione) e a_X e' la
"picatezza". Dal ground truth:
- a_global ~ 0.08-0.10 (pavimento quasi totale: O4).
- a_dominio piu' alto: i top-set sono 2.3x il casuale (2.4) e valgono +13.5 pt.
- a_sessione -> oracolo: +7.3 pt oltre il dominio.

La cache serve il pavimento comunque (e' la maggioranza dei picks) ma il SUO
valore aggiunto e' catturare q_X, il picco, spostando i residenti dal
pavimento al picco del contesto attivo. Tutto il modello e' costruito su
questa decomposizione.

## 4. M1 - Placement statico: uniforme, NON ottimizzato

- K_l = floor((B/48) / b_l): ripartizione uniforme in MiB, proporzionale alle
  dimensioni. Finito. Il water-filling vale 0.5% (O4): non lo implementiamo.
- Le dimensioni per esperto (2.1) servono solo per l'accounting del budget.
- SEEME all'avvio: caricare il top-K globale per layer (vale 69.7%, e' il
  pavimento piu' la parte piccata globale). Poi la dinamica (M2-M4) prende il
  sopravvento.
- Conseguenza: M1 non e' piu' un "meccanismo" a tutti gli effetti, e' un
  punto di partenza. Questo e' il punto in cui v1 si distingue da v0.

## 5. M2 - Tracciamento del contesto (meccanismo principale)

Obiettivo: stimare online q_C(l, e), il picco del contesto attivo C_t, e
usarlo per placement dinamico, eviction e prefetch. E' il meccanismo che
recupera i +13.5 pt misurati.

- Stima a conteggi, senza decadimento del prior piatto:
  p_hat(l, e | C_t) = (1 - a) * (1/E) + a * (n_0(l,e) + n_obs(l,e))
                              / (N_0 + T_obs)
  dove n_0 e' il conteggio del prior (globale, oppure per dominio se noto),
  n_obs i conteggi della finestra di sessione, T_obs i token osservati.
- Contesto noto (dataset) o ignoto (produzione):
  - Se ignoto, si stima il dominio attivo confrontando i conteggi osservati
    della sessione con i profili per-dominio (firma top-k per layer: economico,
    28 domini x 48 layer x k). Valore in gioco: fino a +13.5 pt (2.3).
  - In alternativa, miscela p_hat(l,e|C_t) = sum_d pi(d|C_t) p(l,e|d) con
    pi stimato in sessione.
- Velocita' di convergenza: il contesto cambia nel tempo (drift di sessione).
  I conteggi n_obs decadono con un tempo caratteristico tau (iperparametro da
  calibrare in simulazione); il PAVIMENTO (1/E) non decade mai ("non
  dimenticare il prior" e' automatico perche' il prior e' piatto).
- Chi usa p_hat: eviction (M3), priorita' del prefetch (M4), re-placement
  dinamico a runtime (es. dopo un cambio di regime lungo).
- In produzione senza etichette, la quota dei +13.5 pt che si cattura dipende
  da quanto bene e' veloce il tracciatore: il simulatore misura questa curva
  (valore catturato vs accuratezza/convergenza del tracciatore).

## 6. M3 - Protezione eviction condizionale al contesto

- Con il prior GLOBALE piatto (a ~ 0.09), la protezione basata solo su p
  globale e' debole: degenera verso LRU puro. La protezione DEVE venire da
  p_hat(l, e | C_t), che e' piccato (M2). Questo e' il punto in cui v0 era
  sbagliato: in v0 la protezione usava il marginale globale (piatto); in v1
  usa il contesto.
- Regola: s(l, e) = p_hat(l, e | C_t) + lambda * r(delta_t), r decrescente col
  tempo da ultimo uso; si espelle il minimo di s.
- Regimi EMERGENTI (niente soglie arbitrarie a priori):
  - core: p_hat alto nel contesto attivo -> resiste a finestre senza attivazioni;
  - context: esperti promossi dalla sessione (n_obs in crescita) -> protetti
    finche' il contesto dura;
  - transient: pavimento piatto (p_hat ~ 1/E) -> evitti per primo per recency.
- Reversibilita': un core non usato a lungo esce da solo: r(delta_t) scende,
  s scende. La finestra di protezione e' conseguenza di (p_hat, lambda), non
  una soglia separata.
- Spazio di calibrazione: (lambda, forma di r, quantile di "core") in griglia
  nel simulatore, a parita' di budget e tracce.

## 7. M4 - Prefetch predittivo (il gap residuo +7.3 pt)

- Obiettivo: chiudere il gap dominio -> oracolo-prompt (+7.3 pt, 2.3) e
  nascondere la latenza dei trasferimenti. Richiede tracce ORDINATE
  (aswinkumar99, download selettivo; i marginali per-prompt attuali NON
  bastano, non hanno ordine dei token).
- Modelli condizionali sulle tracce ordinate:
  - M_a: P(e in S_t^l | S_{t-1}^l) - stesso layer, token consecutivi.
  - M_b: P(S_t^l | S_t^{l'}) - stesso token, layer diversi (traiettoria).
  - M_c: P(S_t^l | S_{t-j}^{l'}) - multi-token/layer; j per informazione mutua.
- Punto di partenza: il dataset aswinkumar99 gia' contiene head di predizione
  addestrate e set compact .npy (vedi docs/expert-stream/expert-activation-
  research.md 3.2/5). Si parte da li', non da zero.
- Lead time (vincolo fisico): per prefetchare e al token t, il trasferimento
  deve finire PRIMA del layer l del token t. T_lead(l) ~ t*(l/L);
  T_xfer = b_l/c_p (da RAM) o b_l/c_d + b_l/c_p (da disco). Con t = 66 ms
  (15 t/s), c_d = 470 MB/s, c_p ~ 12 GB/s: T_xfer(RAM) ~ 0.2 ms,
  T_xfer(disco) ~ 4.9 ms, T_lead(l) = 1.38 ms*l -> la catena
  disco->RAM->VRAM e' sovrapponibile per l >= ~4. La predizione deve
  distinguere la fonte (SSD vs RAM) per calcolare l'utile anticipo.
- Politica: a ogni step, per il token in arrivo, si ordinano gli esperti NON
  residenti per P_hat(uso|C_t, history) * b_l e si lanciano fino a W
  trasferimenti concorrenti (W vincolato dalla banda). Si prefetcha solo se
  P_hat supera il pavimento di un margine m (anti-saturazione: col prior
  piatto ogni esperto ha prob ~1/E, senza margine si prefetcha a caso).
- Vincolo assoluto: la predizione non altera la selezione del router; E1 resta
  l'autorita' per gli esperti realmente usati.
- Prefetch inutile: byte prefetchati non usati entro orizzonte H (H calibrato).

## 8. Funzione obiettivo e modello a 3 tier

- Tier: VRAM (MoE cache, B), RAM (page cache, grande, ~LRU sulle letture),
  SSD (~470 MB/s). Il vincolo stringente a 15.1 t/s e' che i miss vengano dal
  tier RAM: la quota da SSD deve restare piccola o il budget temporale
  (66 ms/token) non e' rispettato.
- t_s = 1 / (t_compute + sum dei trasferimenti NON sovrapposti sul percorso
  critico). t_compute calibrato nella fase B (Q5).
- Beneficio concreto del contesto (2.3): dai ~336 MiB/token di miss (globale)
  a ~187 MiB/token (contesto), -45% di banda sul tier di miss (5.1 -> 2.8
  GB/s a 15.1 t/s). Questo e' il beneficio t/s che il modello deve dimostrare.
- Metriche: hit rate, byte trasferiti (per tier), eviction evitabili, prefetch
  inutili, latenza sul percorso critico, t/s stimato.

## 9. Simulatore offline (7+2 politiche, riviste)

Stesse tracce, stesso budget, stesso hardware. Politiche:
  1. SLRU (implementazione attuale) - riferimento.
  2. ClassLRU (upstream).
  3. Top-K globale statico + eviction SLRU (pavimento, M1).
  4. Eviction condizionale al contesto (M1 + M2 + M3) - politica chiave.
  5. Contesto + prefetch predittivo (M4).
  6. Oracle-con testo: conosce il dominio vero (upper bound del contesto,
     dovrebbe ricadere sui +13.5 pt misurati).
  7. Oracle-prompt statico: conosce i picks del prompt (upper bound +20.7).
  8. Oracle-futuro: conosce i picks futuri esatti (upper bound assoluto,
     include il valore di M4).
Il valore di ogni componente e' la differenza tra politiche adiacenti (2->3
pavimento, 3->4 contesto, 4->5 predizione, 5->8 gap residuo). Ordine del
lavoro: prima M0-M3 sul dataset esistente (M2 con tracce selettive), poi M4
quando le tracce ordinate sono disponibili.

## 10. Domande aperte (ridotte rispetto a v0)

- Q1: prior di M2: globale piatto, oppure per-dominio (richiede la firma
  top-k per dominio, piccolo)? Default proposto: per-dominio se noto,
  globale altrimenti.
- Q2 (nuova, da O4): in produzione senza etichette di dominio, quanto dei
  +13.5 pt cattura un tracciatore online? Il simulatore misura la curva;
  serve una decisione su quanto e' accettabile perderne.
- Q3: rilevamento del dominio: escluso da v0 (si usa il tracciatore a
  conteggi)? Confermare.
- Q4 (risolta): tracce ordinate scaricate in modo selettivo
  (aswinkumar99 compact/batch-002b: 83784 righe di decode, 110 request in 7
  sessioni, experts+gates+struttura request/sessione, ~165 MB; niente
  taps/hidden states). M4 usa il predicatore M_a (co-occorrenza token
  consecutivi) stimato sulla meta' train: non serve l'head addestrata per la
  prima misurazione del valore della predizione.
- Q5: t_compute: misurabile con una row dedicata (cache molto grande /
  tutto-residente sintetico)?
- Q6: W (concorrenza prefetch) e H (orizzonte "prefetch inutile"): range di
  calibrazione nel simulatore?
- Q7: granularita' dell'eviction: oggi e' un'unica arena SLRU condivisa per
  gruppo di layer (src/llama-moe-cache.cpp:49, slot condivisi tra i layer del
  gruppo). M2-M4 presuppongono granularita' per-layer. Confermare l'unita' di
  eviction per l'implementazione futura.
- Q8: importance (REAP) o hits come peso? In v1 conta solo per la stima del
  PICO q_X (la parte piatta e' identica nei due casi). Default: entrambi a
  confronto nel simulatore.

## 11. Prossimi passi

1. (fatto) Discussione e approvazione del modello v1.
2. (in corso) Simulatore offline: research/sim/simulator.py, tracce
   aswinkumar99 batch-002b, struttura slot identica alla produzione (5 gruppi,
   slot dal log R64_G), protocollo OOS (priori e M_a sulla meta' train,
   scoring sulla meta' test, warmup sulla train). REPORT con i risultati.
3. Approvati i risultati: implementazione delle politiche scelte (M2/M3/M4),
   come passi S successivi al DESIGN (flag-gate, default off, come S2).
