# Step 1 - Design: Expert Streaming Engine ("Kvex")

Stato: DESIGN ONLY. Nessuna implementazione dell'engine prima che questo
documento sia discusso e approvato. Numeri di partenza: baseline Step 0
(`expert-stream/matrix/REPORT.md`, commit 90efe9052). Riferimenti al codice:
fork `feature/expert-stream`, verificati su HEAD (appendice A).

Scope del documento:
- A: differenza di prefill code vs NL (+32-55% a parita' di token)
- B: budget RAM (osFree min 0.26 GB: i 14 GB pinned non sono disponibili)
- C: varianti H/HO bloccate dall'assert della MoE cache (analisi + fix)
- D: tassonomia prefetch/scheduler e punti di sincronizzazione

## 1. Punto di partenza: numeri della baseline

Modulo: Qwen3.8-Flash-Next UD-IQ4_XS, 93.67 GB, arch qwen4exp: 48 blocchi
ibridi = 36 lineari/SSM + 12 full attention (i%4==3, QSA sparse) + PLE
(n-gram hash, lazy mmap). 48 blocchi MoE su host (-ncmoe 48): 56.7 GB di
esperti mmap (33950 MiB su CUDA0 + 22813 MiB su CUDA1), 512 esperti, top-10.

| grandezza | valore baseline | fonte |
|---|---|---|
| letture disco fredde sostenute | ~470 MB/s (canary 895-911, gate < 1000) | REPORT 5 |
| set esperti host | 56.7 GB | REPORT 2 |
| MoE cache VRAM | 14.5-20.5 GB a seconda del ctx (< set: miss strutturali) | REPORT 2 |
| COLD prefill 256K | NL 3192 s (82 t/s), CODE 4274 s (61 t/s) | REPORT 4 |
| prefill code vs NL, stesso ctx | +55% @32K, +32% @128K, +34% @256K | REPORT 4, F2 |
| COLD decode (8K-256K) | 5.0-10.9 t/s, cresce durante il decode (cache che si popola) | REPORT 4, F6 |
| WARM decode | 7.4-22.0 t/s | REPORT 4, F3 |
| osFree min / ws peak | 0.26-0.41 GB / 57-58 GB (RAM 63.8 GiB: al limite) | REPORT 4.2, F7 |
| KV a 256K | ~4 GB (coppie 3264+816 MiB) | REPORT 2 |

Fatti strutturali della pipeline attuale (verificati sul codice):
- Prefill (ubatch 512 > max_batch 32): BYPASS della MoE cache - il kernel
  legge gli esperti host direttamente (llama-moe-cache.cpp:479-490). Il costo
  COLD del prefill e' lettura host degli esperti + page fault, senza cache.
- Decode: fill della MoE cache al confine di split (callback scheduler),
  upload host->VRAM, lookup via slot map.
- PLE: righe risolte per n-gram hash, prefetch best-effort esistente
  (llama_prefetch_rows -> PrefetchVirtualMemory), gate su `model.can_prefetch`.

## 2. Deep dive C: perche' H/HO abortano e soluzione architetturale

### 2.1 Evidenza (results/R64_H/server.err.log)

- KV su pinned host: `CUDA_Host KV buffer size = 816.00 MiB`,
  `Kvex host-KV cache registered (id 0, 12 layers, block 1024, K q8_0 / V
  q8_0, store host 65536 tokens)`.
- Prefill completato: 49.12 t/s.
- La riga `[KVEX] host-resident KV streaming attention is active`
  (llama-graph.cpp:3037) NON appare mai: il percorso streaming progettato
  non e' mai stato eseguito.
- `[FA-DBG]` a prefill e decode: flash attention STANDARD su KV q8_0 host
  (K ne1=65536 a prefill, ne1=65280 al primo decode).
- Primo decode: ABORT `the experts of layer 3 are selected in the same split
  as their MoE cache lookup` (llama-moe-cache.cpp:560). Layer 3 = primo
  layer full attention ((3+1)%4==0).
- `req1.sse` contiene solo ping: il server e' morto prima del primo token.

### 2.2 Causa 1 (provata): il gate KVEX non puo' mai passare su questo modello

Catena, verificata riga per riga:
1. Tutti i 12 layer full-attention sono QSA (docs/expert-stream/README.md:75:
   "12 full attention (i%4==3, QSA sparse"; compress_ratios > 0 dal GGUF).
2. Path QSA: `build_attn_qsa` chiama
   `build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, n_sel, ...)`
   (qwen4exp.cpp:1015) con `n_kv_max = n_sel > 0`.
3. Gate KVEX: `kvex_plain_fa = kq_b == nullptr && sinks == nullptr &&
   v_mla == nullptr && n_kv_max == 0 && f_max_alibi_bias <= 0 &&
   !attn_soft_cap && causal_attn` (llama-graph.cpp:3025-3027). Il modello
   non imposta alibi/softcap (verificato: zero occorrenze in qwen4exp.cpp),
   quindi l'unico termine che fallisce e' `n_kv_max == 0`.
4. `kvex_plain_fa = false` per TUTTI i 12 layer -> il blocco KVEX
   (llama-graph.cpp:3033) non si entra mai -> fallthrough SILENTE alla
   flash attention standard (llama-graph.cpp:3190) che legge la KV da
   pinned host.
5. Il fallthrough non logga nulla: con `--kv-host-attn` attivo ma percorso
   non preso, il server non dice niente. Questo ha nascosto il problema
   per settimane (R64_H sembrava un "problema MoE", in realta' il path KV
   streaming non era mai partito).

Nota: la stessa catena vale per HO (stesso gate; il mat path di HO si
raggiunge solo dentro `if (handle >= 0 && kvex_plain_fa)` a llama-graph.cpp:3033).

### 2.3 Causa 2 (meccanismo verificato sul codice): la MoE cache dipende da
un invariante di split dello scheduler

- Il fill degli esperti e' il COPY CALLBACK dello scheduler:
  `ggml_backend_sched_set_copy_callback(sched, sched_copy_experts, this)`
  (llama-context.cpp:766) -> `sched_copy_experts` (llama-context.cpp:2823)
  -> `moe_cache->copy(...)` (llama-context.cpp:2827).
- Il scheduler lo chiama quando uno split ha un input che e' peso host
  (ggml-backend.cpp:2107-2108: `callback_copy != NULL && is_host_weight`).
- `copy()` (llama-moe-cache.cpp:532-600): localizza il nodo GET_ROWS del
  lookup nello split in esecuzione, legge `sel` (esperti selezionati) dal
  GPU con `tensor_get_async` + `ggml_backend_synchronize` (:566-567),
  piano SLRU (`slru.plan` :570), upload host->VRAM
  (`tensor_set_async` :585), set della slot map (:597).
- INVARIANTE (assert :554-562): `sel` NON deve essere nello split in
  esecuzione; deve essere calcolato in uno split precedente (altrimenti il
  get_async leggerebbe dati non finali).
- Perche' l'invariante tiene normalmente (commento :554-555): lo scheduler
  apre un nuovo split al lookup (che legge un peso host) MA SOLO se lo split
  corrente ha gia' input (ggml-backend.cpp:1734:
  `node_backend_id == cur_backend_id && split->n_inputs > 0`).
- Sotto G: il decode funziona su tutte le righe -> l'invariante tiene.
- Sotto H: la KV e' su pinned host (tensors K/V cache = input host-backed
  del nodo FA) e l'op e' la FA standard (non il hook op KVEX): la struttura
  backend/input del graph cambia -> la collocazione degli split cambia ->
  `sel` finisce nello stesso split del lookup -> ABORT.
- La condizione esatta dello scheduler (valore di `n_inputs` al lookup sotto
  H) non e' attestabile dai log: serve un trace di split (sezione 4.4).

### 2.4 Soluzione architetturale (nessun codice in questo step)

Due livelli, entrambi necessari.

S1 (breve termine, sblocca H/HO): rendere raggiungibile il path KVEX sul QSA.
Opzioni:
  a. Estendere il kernel streaming custom (kvex_fa_kernel.cu) al caso con
     maschera di selezione / n_kv_max > 0. Riutilizzo completo di Module B;
     lavoro sul kernel; la correttezza va validata con anchor R08 +
     byte-identity (metodo gia' usato per Module B, docs/MODULO_B_FINDINGS.md).
  b. Inviare l'attenzione QSA al mat path (HO: op FILL che materializza la KV
     in VRAM + FA nativa): la FA nativa gestisce gia' le maschere; il kernel
     custom resta solo per il path raw di H. Meno lavoro, piu' VRAM.
  c. SEMPRE, indipendentemente da a/b: rendere il fallthrough LOUD - se
     `cparams.kv_host_attn` e' true ma il gate non passa, log di warning
     esplicito (una riga, non un abort): evita che un fallthrough silente
     si ripresenti in silenzio.

Nota: con S1 non e' ancora provato che l'invariante 2.3 tenga sotto il path
progettato (il hook op cambia la struttura del graph). S2 rimuove la
dipendenza dall'invariante.

S2 (robusta, rimuove l'invariante fragile): convertire il fill degli esperti
da callback di confine-di-split in op esplicito del graph, seguendo il
pattern dell'op FILL di KVEX (Module B).
- Nuovo op (es. GGML_OP_MOE_FILL, come il hook op GGML_OP_KV_HOST_ATTN gia'
  presente in ggml per Module B): src = sel + slot map; per costruzione
  topologica esegue DOPO sel e PRIMA del lookup, qualunque sia la
  collocazione degli split.
- Implementazione: riutilizza slru.plan + tensor_set_async + banks di
  llama-moe-cache.cpp (stesso codice di copy(), spostato nel compute
  dell'op); il get_async(sel)+sync resta una volta per ubatch.
- Effetto: l'invariante "sel in uno split precedente" scompare; la MoE cache
  diventa indipendente dalla collocazione della KV (G/H/HO) e dall'op di
  attenzione usata.
- Il path callback resta come fallback per la variante G (flag-gated,
  default off per l'op).
- S2 e' anche il fondamento che l'engine di streaming richiede comunque:
  il prefetch predittivo degli esperti (P2, sezione 6) necessita di op di
  fill espliciti e ordinati. La risposta a "riutilizzare il lavoro KV denso
  senza sacrificare il caching esperti" e' proprio questa: il pattern op
  FILL e' il lavoro KV denso (Module B), la macchina SLRU/upload e' il
  lavoro esperti; si uniscono in un solo op.

Ordine di lavoro consigliato: S1c (loud fallthrough) + S2 -> ri-test R64_H
-> S1a o S1b secondo i numeri. Con S2, anche se S1 fallisse, l'assert non
si ripresenterebbe (il fill non dipende piu' dagli split).

## 3. Architettura proposta: Expert Streaming Engine

L'engine gestisce il flusso degli esperti MoE sui 3 tier (SSD -> RAM -> VRAM)
e la KV host-resident (Module B gia' presente). 5 componenti E1-E5; i dati
realmente usati sono SEMPRE caricati dal path di domanda, i prefetch sono
ottimizzazioni che non toccano la correttezza.

### E1. Path di domanda (decode): fill MoE cache
- Il fill resta la macchina SLRU di llama-moe-cache.cpp (plan + upload
  host->VRAM + slot map). Con S2 (sezione 2.4) diventa op esplicito del
  graph, non callback di split: l'ordine "dopo il router, prima del kernel
  MoE" e' garantito dalla topologia, non dagli split.
- Nessun buffer nuovo: riutilizza i bank VRAM esistenti (14.5-20.5 GB).
- Il prefill (ubatch > max_batch) resta oggi sul bypass (kernel che legge
  gli esperti host, llama-moe-cache.cpp:479-490): E1 non cambia questo
  path, che e' servito da E5 (read-ahead) e, in fase 3, da E3.

### E2. PLE prefetch deterministico (SSD -> RAM)
- Le righe PLE sono note in anticipo: i token ID dell'ubatch sono noti PRIMA
  del compute, l'indice e' il n-gram hash (qwen4exp.cpp:1368-1409).
- Estende il meccanismo esistente (llama_prefetch_rows,
  llama-impl.cpp:22-40; llama_prefetch -> PrefetchVirtualMemory,
  llama-mmap.cpp:837+) aggiungendo la PIANIFICAZIONE: le righe dell'ubatch
  corrente si prefetcheano durante il compute dell'ubatch precedente, cosi'
  i page fault durante l'accesso sono gia' soddisfatti.
- Deterministico: gli indici sono esatti, non c'e' errore di predizione.
  L'unico rischio e' il tempo di I/O, governato dal budget (sezione 5).

### E3. Expert prefetch predittivo (SSD -> RAM, RAM -> VRAM)
- Il router della layer L non e' noto fino al compute di L: gli esperti di
  L non sono noti in anticipo. La predizione si basa sulla localita'
  temporale (routing del token/ubatch precedente) e/o su un router
  approssimativo; il dettaglio e' da validare con 4.5, non da decidere qui.
- La predizione PUO' sbagliare: un prefetch errato spreca banda disco, non
  correttezza (E1 resta l'autorita' per gli esperti realmente usati).
- Priorita': E3 OFFLINE-REPLAY PRIMA di online (4.5): si misura l'hit rate
  della predizione su traccia reale prima di cablare il prefetch.
  Decisione aperta (sezione 9, punto 5).

### E4. Trasferimenti RAM <-> VRAM
- Decode: upload host->VRAM della SLRU (E1).
- KV host-resident (H/HO): il FILL di Module B (S1, sezione 2.4) - la KV e'
  su pinned host, il FILL la materializza in VRAM (mat path) o il gather-FA
  la legge direttamente (raw path).
- La MoE cache e la KV contendono la VRAM: la quota tra le due e' gestita
  dal budget (sezione 5.3).

### E5. Trasferimenti SSD <-> RAM (page cache + read-ahead)
- Il costo COLD dominante (sezione 1) e' la lettura host degli esperti con
  page fault su disco (~470 MB/s). E5 governa una finestra di read-ahead:
  legge dal disco in anticipo i chunk di esperti degli ubatch futuri
  (basandosi su E2 per le PLE, su E3 per gli esperti), tenendoli nel page
  cache del SO (NON in RAM pinned, cosi' il SO li recupera sotto pressione).
- La finestra e' dimensionata dal budget adattivo (sezione 5.2), non da una
  quota fissa.

### Flussi in sintesi
| flusso | tier | componente | deterministico |
|---|---|---|---|
| fill decode (domanda) | RAM->VRAM | E1 | si (sel noti) |
| righe PLE | SSD->RAM | E2 | si (token ID noti) |
| esperti predittivi | SSD->RAM (+RAM->VRAM) | E3 | no (puo' sbagliare) |
| KV host (H/HO) | RAM->VRAM | E4 / FILL Module B | si |
| read-ahead esperti | SSD->RAM | E5 | parziale (finestra) |

## 4. Riutilizzo del codice + instrumentation e microbenchmark

### 4.0 Riutilizzo (nessun nuovo subsystem)
- E1: SLRU + slru.plan + tensor_set_async + banks di llama-moe-cache.cpp;
  S2 sposta la logica di copy() (:532-600) nel compute di un op (pattern
  GGML_OP_KV_HOST_ATTN di Module B, gia' in ggml).
- E2: llama_prefetch_rows / llama_prefetch / PrefetchVirtualMemory
  (gia' esistenti); si aggiunge solo la pianificazione temporale.
- E3: stessa finestra di E5; il predittore e' nuovo ma piccolo (routing
  degli ultimi N token/ubatch).
- E4: FILL di Module B (src/kvex/).
- E5: page cache del SO + PrefetchVirtualMemory; nessun nuovo subsystem.

### 4.1 MoE stats periodici (G0)
- I contatori esistono (stats_small/stats_large/stats_copy) ma si loggano
  solo nel destructore (log_stats, llama-moe-cache.cpp:591-616): mai visti
  perche' il driver uccide il server.
- Fix minimo: log periodico (ogni N ubatch) + per gruppo di layer, con
  hit/miss, bytes, tempo upload. E' il primo dato che serve (G0).

### 4.2 Deep dive A: hit/miss per layer+corpus, bytes reali, I/O vs H2D
- Per (layer, corpus NL/code): hit/miss della MoE cache, bytes letti da
  disco (counters di sistema: Windows performance counters; page fault via
  GetProcessMemoryInfo), tempo I/O vs tempo H2D.
- Accessi PLE distinti da accessi esperti: gia' separati per costruzione
  (PLE = righe n-gram, esperti = bank MoE); i contatori restano separati.
- Scheduler wait time: tempo di sync/attesa dello scheduler vs tempo di
  compute, per split.
- Nessuna attribuzione a una causa singola senza evidenza: ogni numero e'
  per (ctx, corpus, COLD/WARM).

### 4.3 Microbenchmark
- Banda disco sostenuta in funzione della finestra di read-ahead
  (64 MB / 256 MB / 1 GB / 4 GB): trovare dove si satura (~470 MB/s) e dove
  inizia il paging.
- Upload host->VRAM per chunk esperto: banda effettiva (pinned vs non).
- PrefetchVirtualMemory: latenza per riga PLE e per chunk esperto (freddo
  vs caldo).
- Ogni microbenchmark con canary (gate < 1000 MB/s) e anchor (R08).

### 4.4 Trace di split (G1)
- Per G e H: sequenza di split per graph, backend di ciascuno, e se lo split
  contiene sel e/o lookup MoE. Serve a validare l'invariante 2.3 e a capire
  perche' sotto H il sel finisce nello stesso split. Flag, default off.

### 4.5 Traccia ID esperti + offline replay (E3)
- Traccia l'ID degli esperti usati per (layer, token/ubatch). Dimensione:
  256K prefill, 48 layer, top-10: 262144 x 48 x 10 x 4 byte = ~500 MB
  (decode: molto meno). Aperto (9, punto 3): tracciare solo decode o anche
  prefill.
- Offline replay: legge la traccia, simula la predizione (es. "il token t
  usa gli esperti del token t-1"), misura l'hit rate. Non tocca l'engine
  online.

## 5. Caching strategy e budget management (RAM adattivo)

### 5.1 Perche' il budget non e' fisso a 14 GB
- osFree min 0.26 GB (REPORT 4.2): su 63.8 GiB il working set picco a
  57-58 GB. Un budget pinned "sempre disponibile" di 14 GB non esiste.
- Un'allocazione fissa di 14 GB di pinned causerebbe paging massivo
  (deep dive B).

### 5.2 Budget adattivo
- Segnali: RAM recuperabile (page cache, recuperabile dal SO), working set
  corrente, pressione (osFree sotto soglia).
- Regola: finestra_read_ahead = f(RAM_recuperabile, working_set,
  pressione). Sotto pressione alta la finestra si ritira (i dati restano
  nel page cache se il SO li tiene, altrimenti si rileggono).
- Vincolo: NESSUNA allocazione che causi paging massivo; se la finestra
  richiesta supera la RAM recuperabile, si taglia la finestra (non si
  alloca di piu').
- Sotto pressione il primo a essere ridotto e' E3 (predittivo, rapporto
  utilita/rischio peggiore), poi E5, mai E2/E1 (deterministici/domanda).

### 5.3 Tier e budget
| tier | contenuto | budget | chi decide |
|---|---|---|---|
| VRAM | bank MoE cache + KV (H/HO) | 14.5-20.5 GB MoE + KV | esistente, adattivo tra le due |
| RAM (page cache) | read-ahead esperti + righe PLE | adattivo (5.2) | E5 |
| RAM (pinned) | KV host (H) | 816 MiB a 65K, scala con ctx | Module B |
| SSD | esperti (56.7 GB) | - | - |

### 5.4 Modello statistico della cache (dataset activation-map)

Posto nella roadmap DOPO S2 e PRIMA delle politiche dinamiche (E3 prefetch
predittivo, E5 read-ahead). Usa il dataset gia' scaricato: non produce nuove
statistiche in questa fase.

Stato: DESIGN/DISCUSSION. Il modello matematico e i risultati del simulatore
(5.4.5) devono essere discussi prima di qualsiasi implementazione: nessuna
politica statistica o predittiva in codice finche' non sono approvati.
Formalizzazione v1 (riscritta attorno al Finding O4, ground truth misurato):
STAT-MODEL.md (per discussione). Nota: O4 smentisce l'ipotesi di 5.4.1 di un
budget non uniforme per layer (water-filling vs uniforme = 0.5%); il valore
statistico misurato e' nell'adattamento al contesto (+13.5 pt, out-of-sample).

- Dataset margine: expert-stream/research/data/expert_map_sequences.jsonl.gz
  (200 MiB, gitignored). Fonte: tcclaviger/Qwen3.8-Flash-Next-expert-
  activation-map (verificato, match architetturale campo per campo;
  docs/expert-stream/expert-activation-research.md). Per (layer, expert):
  `hits` (routing count) e `importance` (REAP weighted_ean_sum) su 2751
  prompt, 28 domini, ~3.9M token; righe taggate per dominio.
- Dataset condizionale: tracce temporali
  aswinkumar99/qwen3.8-flash-next-expert-traces (1.12 TB, download
  selettivo): le attivazioni ordinate servono alle probabilità
  condizionate (5.4.4) e al prefetch predittivo E3.

Non basta una politica reattiva (SLRU, ClassLRU): la conoscenza statistica
guida quattro meccanismi complementari, tutti validati in simulazione.

#### 5.4.1 Probabilità marginali e posizionamento VRAM/RAM

- p(l, e) = probabilità marginale che l'esperto e sia attivo nel layer l,
  da `hits` e `importance` (globale e per dominio); distribuzione
  cumulativa per layer, per hits e per importance.
- Posizionamento come problema di ottimizzazione, non euristica: massimizzare
  l'importance coperta nei budget VRAM (per GPU) e RAM, con la dimensione
  effettiva di ogni esperto (dal GGUF) e i costi di trasferimento
  (SSD->RAM ~470 MB/s, RAM->VRAM PCIe), non solo il hit rate.
- Il budget NON e' uniforme per layer: un layer con distribuzione
  concentrata (pochi esperti dominanti) guadagna piu' per byte di budget di
  uno con distribuzione piatta. La quota per layer e' parte della
  soluzione ottimizzata.
- Vincoli hardware: CUDA0 16 GB + CUDA1 12 GB; gli esperti di un layer
  stanno sulla GPU del layer; i set per GPU derivano dall'ottimizzazione.

#### 5.4.2 Eviction con protezione statistica

- La probabilità globale non serve solo a inizializzare: continua a
  influenzare l'eviction. Un esperto con p(l, e) alta (es. 22% dei token)
  non viene espulso per una finestra senza attivazioni.
- Tre regimi, definiti dalla simulazione e NON da soglie arbitrarie:
  - core: p(l, e) alta -> fortemente protetto;
  - context: probabilità alta nel contesto corrente (sessione/dominio);
  - transient: uso occasionale -> evitto per primo.
- Vincolo: nessuna partizione rigida o soglia fissa prima di aver simulato
  l'efficacia (5.4.5); la regola di protezione e' una funzione di
  (p(l, e), tempo da ultimo uso, contesto) da determinare e confrontare.

#### 5.4.3 Adattamento contestuale (prior + osservazioni)

- Le distribuzioni cambiano con il contesto: probabilità globali vs
  condizionate al dominio vs frequenze osservate nella sessione corrente;
  variazioni della distribuzione durante l'inferenza.
- La politica combina conoscenza a priori (5.4.1-5.4.2) e osservazioni
  reali senza dimenticare automaticamente la prima (aggiornamento con peso
  sul prior, da definire e simulare).
- Non serve identificare la funzione semantica degli esperti: interessa
  solo come la distribuzione delle attivazioni si sposta statisticamente.

#### 5.4.4 Streaming predittivo (probabilità condizionate)

- Correlazioni da studiare sulle tracce temporali:
  - stesso layer, token consecutivi: P(e_t | e_{t-1..t-k});
  - layer diversi, stesso token: P(e_l | e_{l'}) per il token in volo;
  - multi-token/multi-layer: traiettorie di attivazione attraverso la rete;
  - informazione mutua tra attivazioni passate e future.
- Obiettivo: prevedere gli esperti NON residenti con anticipo sufficiente
  da sovrapporre i trasferimenti SSD->RAM->VRAM al calcolo dei layer
  precedenti (E3, sezione 3).
- Vincolo: la predizione non altera MAI la selezione del router;
  pre-posiziona solo dati. E1 resta l'autorita' per gli esperti realmente
  usati.

#### 5.4.5 Simulatore offline (metodologia sperimentale)

Prima dell'implementazione, un simulatore offline (niente codice di
produzione) confronta, sulle stesse tracce e a parita' di budget:
1. SLRU (politica attuale).
2. ClassLRU (upstream).
3. Cache statica statisticamente ottimizzata (5.4.1).
4. Statistica + adattamento dinamico (5.4.3).
5. Statistica + protezione dall'eviction (5.4.2).
6. Adattiva + prefetch predittivo (5.4.4).
7. Oracle offline (conoscenza degli accessi futuri): upper bound.

Metriche: hit rate, byte trasferiti, eviction evitabili, prefetch inutili,
latenza sul percorso critico, t/s stimato. Funzione obiettivo: massimizzare
i token/s sotto i vincoli hardware (470 MB/s, 2 GPU, PCIe), non solo il
hit rate.

Dati: marginali dall'activation-map; tracce ordinate per le condizionate.
Validita': rappresentativita' sul checkpoint UD-IQ4_XS - le statistiche
sono su bf16/NVFP4, il gate resta ad alta precisione anche nel nostro
quant (da verificare nel GGUF); check di invarianza del routing (capture
piccola locale, pochi token, confronto expert-id con le tracce).

Nota: la cache VRAM serve solo il DECODE (il prefill BYPASSA la cache,
sezione 1): il beneficio e' su G4 (decode), non su G3 (prefill).

## 6. Tassonomia prefetch e punti di sincronizzazione (deep dive D)

### 6.1 Tassonomia P1-P5
- P1: PLE prefetch deterministico (token ID noti, indici esatti).
  SSD->RAM. Non puo' sbagliare.
- P2: Expert prefetch predittivo. SSD->RAM (+RAM->VRAM). PUO' sbagliare;
  la correttezza non ne dipende (E1 e' l'autorita').
- P3: Expert upload RAM->VRAM (SLRU, dato sel noto). Deterministico.
- P4: KV streaming H2D (FILL di Module B). Deterministico.
- P5: I/O-compute overlap e punti di sync (6.2).

### 6.2 Punti di sincronizzazione (irriducibili)
- Decode: dopo lo sampling del token t, i PLE di t+1 sono noti (P1). Il
  routing di t+1 NON e' noto fino al compute di t+1: P2 per t+1 e'
  predittivo per costruzione.
- Prefill (ubatch): i token ID dell'ubatch sono noti in anticipo (P1
  esatto per tutto l'ubatch). Il routing della layer L non e' noto fino al
  compute di L: P2 per (L, ubatch) e' predittivo.
- Il sync irriducibile: il router di L dipende dall'hidden state di L-1.
  Rendere ESATTO il prefetch di L richiederebbe il compute di 0..L-1, che
  e' esattamente il lavoro che si vuole sovrapporre. Quindi P2 e'
  predittivo per costruzione: l'obiettivo e' massimizzarne l'hit rate (4.5),
  non renderlo esatto.
- Correttezza sempre garantita: gli esperti REALMENTE usati sono sempre
  caricati da E1 (domanda), qualunque cosa predica P2.

## 7. Rischi e rollback

| rischio | mitigazione | rollback |
|---|---|---|
| S2 (nuovo op) rompe la MoE | anchor R08 + byte-identity (metodo Module B) | flag, default off; il callback resta fallback per G |
| S1a (kernel QSA) correttezza FA | anchor R08 + byte-identity | non attivare H/HO; il loud fallthrough (S1c) resta |
| P2 spreca banda e rallenta | hit rate misurato offline (4.5) PRIMA di online | disattivare E3 (flag); E1/E2 restano |
| Read-ahead causa paging massivo | budget adattivo (5.2), page cache non pinned | ridurre/azzerare la finestra (flag) |
| VRAM: MoE vs KV contendono | quota adattiva (5.3) | quota fissa (stato attuale) |
| Traccia esperti (~500 MB) inquina la misura | solo decode o sample; file in D:\Temp\opencode, mai nel repo | disattivare il trace (flag) |

Rollback globale: ogni componente (S1, S2, E2, E3, E5, budget) e'
flag-gated e default off; la variante G (baseline) e' sempre raggiungibile
senza flag.

## 8. Obiettivi misurabili (vs baseline)

| ID | obiettivo | baseline | target |
|---|---|---|---|
| G0 | MoE stats per layer/corpus visibili | assenti (solo destructore) | log periodico attivo |
| G1 | Trace di split per G e H | assente | trace completo, invariante 2.3 validata |
| G2 | R64_H completa senza assert | abort al primo decode | completata, anchor R08 ok |
| G3 | COLD prefill 256K | NL 3192 s / CODE 4274 s | NL <= 2200 s / CODE <= 2900 s |
| G4 | COLD decode 256K | 3.7-10.9 t/s | >= 7 t/s NL / >= 6.5 t/s code |
| G5 | Prefill 256K (fase 3) | 3192 s NL | <= 1600 s NL |
| G6 | osFree min | 0.26 GB | >= 2 GB |
| G7 | Nessun regression WARM | 7.4-22.0 t/s | regression <= 3% |
| G8 | Canary/anchor gate | esistenti | rispettati |
| G9 | Modello statistico della cache validato | SLRU solo (ordine d'uso) | modello 5.4.1-5.4.4 discusso e approvato; simulatore 5.4.5 eseguito (7 politiche, incluso l'oracle) a parita' di budget, funzione obiettivo t/s quantificata, validazione rappresentativita' su IQ4_XS |

G3 e' il primo step (E2 + E5 read-ahead); G5 include E3 online (fase 3).
Target G3/G5 da validare con 4.3 (9, punto 4).

## 9. Domande aperte (da discutere PRIMA di implementare)

1. S1a (kernel QSA) vs S1b (mat path) per primo? S1a riutilizza di piu'
   (kernel custom, meno VRAM); S1b e' meno lavoro ma usa piu' VRAM.
2. Un nuovo op ggml (GGML_OP_MOE_FILL, S2): e' accettabile per
   l'architettura, o si preferisce un approccio che non tocca ggml?
3. Traccia esperti: ~500 MB per 256K prefill. Solo decode (molto meno) o
   anche prefill?
4. Il target G3 (<= 2200 s) e' ragionevole? Dipende dall'hit rate del
   read-ahead, misurabile in 4.3.
5. E3: offline-replay PRIMA di online (consigliato) o direttamente online?

## Appendice A: Riferimenti file:riga (verificati su HEAD)

- Gate KVEX: llama-graph.cpp:3013-3188 (3025-3027 kvex_plain_fa, 3033
  entry, 3190 fallthrough silente)
- QSA: qwen4exp.cpp:1015 (build_attn_mha, n_kv_max = n_sel), 1038 (branch
  qsa), 1092-1098 (full attn)
- MoE cache: llama-moe-cache.cpp:532-600 (copy), 554-562 (invariante,
  assert :560), 479-490 (bypass large batch), 591-616 (log_stats)
- MoE callback: llama-context.cpp:766 (set_copy_callback), 2823-2827
  (sched_copy_experts)
- Scheduler: ggml/src/ggml-backend.cpp:1732-1750 (need_new_split),
  2107-2108 (trigger del callback)
- PLE: llama-impl.cpp:22-40 (llama_prefetch_rows), llama-mmap.cpp:837+
  (llama_prefetch, PrefetchVirtualMemory), qwen4exp.cpp:1368-1409
- KV: llama-kv-cache.cpp:330-350 (buft G/H/HO), 415-439 (registrazione
  Kvex), 177-279 (gate)
- Layout layer: qwen4exp.cpp:160-164, docs/expert-stream/README.md:75
- Evidenza H: results/R64_H/server.err.log (16-20 FA-DBG del fit, 359-390
  registrazione, 1103-1110 primo decode + assert)
