# E3 - Piano: scala di informazione (R1-R5) + baselines P1/P10/P11 nel DES

Solo ricerca. Nessuna modifica al codice di produzione. Da approvare prima
delle run pesanti.

## 1. Obiettivo

Misurare T(N) (wall-clock totale per request, N ~ 400 token) sotto cinque
regimi di informazione, con lo STESSO ottimizzatore e la STESSA fisica, e
misurare la distanza dei baselines P1/P10/P11 (definizioni originali)
dall'ottimo. Questo sostituisce il confronto "policy vs policy" con
"fonte di informazione vs fonte di informazione" (sezione 7.4).

## 2. Dato: traccia out-of-sample (requisito 4)

- Traccia: sep5_s01 (dataset aswinkumar99/qwen3.8-flash-next-expert-traces,
  batch dell'autore per holdout/dev). 90.749 righe, 73 request, lunghezza
  mediana 294. NON fa parte delle 10 fonti di addestramento della head 184
  (verificato: heads/184_5tap_head_2M.json "sources" elenca batch-001,
  batch-002a/b/b-p2/b-p3, batch-003-p1..p5; sep5_s01 non c'e').
- Integrita' verificata: sha256 di tutti i file scaricati == manifest
  (experts, gates, taps, stats, token_id, req_index).
- Request scelta: req 84880, righe 84880-85271, 392 righe (la piu' vicina
  a ~400), completamente dentro il test split dell'autore [72599, 90749).
- Head 184 su sep5_s01: predizioni top-24/layer precalcolate in corso
  (predict_184_sep5.py); cov@10 sul test split da confrontare col valore
  dell'autore sep5_dev = 0.6286 (e holdout = 0.5918). Due varianti:
  (a) tutte le righe del test (contesto anche oltre il bordo di request),
  (b) solo righe interne alla request (causalita' stretta: alla prima riga
  della request il contesto e' freddo e la predizione e' chiusa, costo zero).
  La ladder usa (b).

## 3. Regimi di informazione (stesso ottimizzatore, stessa fisica)

- R1: solo marginale 10/512 per (layer, token). Nessuna predizione.
- R2: statistica renewal calibrata su TRAIN (20.08M gap events):
  F(gap' | gap); P(ritorno entro d | ultimo gap) = 1.00 per d < 256,
  0.0073 per 256-512, 0.0 per >= 512.
- R3: solo head 184 (OOS su sep5_s01): 24 candidati rank/layer, 5 taps;
  P(active | rank k) calibrata per-rank (p10_gate.json, verficata di
  identita') + residuo per catena; i candidati restano rank, non probabilita'
  calibrate.
- R4: combinata (neurali + renewal per gli orizzonti oltre i taps).
- R5: futuro perfetto (oracolo). Definizione operativa: P8-style Belady
  1-riga (conoscenza completa del futuro, budget per riga), usato come
  riferimento di informazione perfetta. Nota: NON e' l'ottimo offline
  certificato (M1/M4 su 392 righe non e' fattibile nel budget); e' il
  riferimento "informazione perfetta" della ladder. Il T(R5) e' un
  riferimento, non un ottimo certificato.

Causalita' stretta R1-R4: la decisione al tempo theta usa solo osservazioni
fino a theta e predizioni emesse a o prima di theta. Alla prima riga della
request: contesto freddo, predizione chiusa (costo zero, nessuna
forward della head).

## 4. Ottimizzatore (identico in tutti i regimi)

Policy a indice per esperto (S1, derivata dalla formulazione, non
inventata): ammetti (tieni in VRAM / prefetch) se V(l, e, t) > lambda;
evicta il residente con V minimo. V(l, e, t) = valore atteso del
critical-path sotto il modello di domanda del regime; lambda = prezzo
d'ombra della capacita' (univoco per riga e gruppo, aggiornato per
subgradiente offline sulla request). I coefficienti vengono dalla
formulazione (costi di fill/fault calibrati E0, non coefficienti
tunati).

(Open: confermare che l'ottimizzatore di riferimento di E3 sia la policy
a indice S1; alternativa piu' semplice: policy greedy a margine atteso,
stesso indice, senza prezzo d'ombra.)

## 5. Fisica: DES (ground truth di valutazione)

- DES di livello 2 (math/des/des_core.py): T_t = C + sum_l
  miss_bytes_l / c_pcie[dev(l)] (+ fault bytes / c_ssd per host freddo).
  C e c_pcie calibrati sugli anchor R64_G (E0, validati); c_ssd = anchor
  provvisorio E0 (78.85 MB/s) - da confermare.
- Estensione DES per policy arbitrarie (codice ricerca): la policy decide
  per riga/layer quali esperti piazzare/evictare (sotto i slot di gruppo
  R64_G); il DES calcola miss bytes dal piazzamento + domanda. Stesse
  slot, stesse dimensioni reali degli esperti, stesso conteggio byte.
- Stati iniziali identici per tutti i regimi e baselines: cache vuote
  (request fredda) e, dove rilevante, page cache vuota.

## 6. Quattro modi di esecuzione (requisito 5, da distinguere esplicitamente)

1. Seriale (produzione): fill sul critical path per layer (DES attuale).
2. Compute + transfer overlap: il transfer di un layer sovrapposto ai
   layer precedenti entro i budget per canale (astrazione a livello 1 con
   deadline per layer). Non si assume che i risultati seriali si
   estendano all'overlap: si riportano separati.
3. RAM esplicita (variante B): tier RAM gestita esplicitamente (staging),
   fill VRAM <- RAM invece di VRAM <- SSD.
4. Residenza page cache gestita da OS (variante A): page cache LRU di
   capacita' k_pc + canale SSD (DES gia' supportato con host_warm=False).

## 7. Overhead incluso nel throughput netto (requisito 5)

- Latenza predizione: head 184 = 8.14 ms media / 9.29 p95 (6 thread CPU,
  misurato) - sovrapposta al compute quando possibile, altrimenti sul
  critical path; predizione chiusa = costo zero (nessuna forward).
- Estrazione feature: lettura taps/stats/token_id (misurare).
- Overhead ottimizzazione: aggiornamento indice/prezzi per riga (F/B pass:
  misurato 0.02-0.06 s offline per finestra; online: da misurare).
- Overhead scheduling dei transfer: da misurare/parametrizzare.
Tutto entra in T(N) netto.

## 8. Baselines (definizioni originali, ri-run nel DES)

- P1: SLRU di produzione (2 segmenti probation/protected), nessun
  prefetch = DES di base.
- P8: oracolo Belady 1-riga (riferimento informazione perfetta, = R5).
- P10: SLRU + prefetch 1 riga di anticipo con head 184 (24 candidati/layer,
  ordine di rank, senza soglia), budget B_ram = c_ram * t_row,
  B_ssd = c_ssd * t_row.
- P11: P10 + gate di utilita' marginale U(x, y): ammetti il candidato di
  rank w (px = probabilita' d'uso per-rank calibrata su train) se
  (py - px) * A + (1 - px + py) * B < 0, con py = probabilita' di riuso del
  victim (finestra H_PY = 256 righe), A = phi * b / c_ram,
  B = (1 - phi) * b / c_ssd. (Definizione originale da
  research/sim/simulator.py, "P11_184_util".)

## 9. Output

- T(N) per regime (R1-R5) e per baseline (P1/P10/P11/P8), nei 4 modi di
  esecuzione dove definito; per ogni numero: bound certificato dove
  disponibile (duale), altrimenti best valid lower/upper bound; mai
  "globalmente ottimo" per soluzioni approssimate.
- Gap di ogni regime implementabile a R5.
- Traffico per tier (byte VRAM fill, byte RAM, byte SSD) per regime.
- Distanza P1/P10/P11 dall'ottimo (R5 e, dove disponibile, duale).
- E[T(N)] su piu' request se il costo computazionale lo permette (varianza).

## 10. Domande per l'approvazione

1. Request: 84880 (392 righe, test split dell'autore) - ok, oppure
   preferisci la mediana (294) o un'altra?
2. Ottimizzatore di riferimento: policy a indice S1 con prezzo d'ombra
   (derivato) - confermi?
3. c_ssd per E3: anchor provvisorio E0 (78.85 MB/s) o valore diverso?
4. R5 come P8-style Belady 1-riga (riferimento, non ottimo certificato) -
   accettabile, o vuoi che tenti M2 rolling (ore di CPU) per un riferimento
   piu' forte?
5. I 4 modi di esecuzione tutti in E3, o solo seriale + overlap per prima?
