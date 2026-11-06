# MODULO B - FINDINGS (PoC KV Host Streaming)

Stato: PoC validato numericamente e prestazionalmente. Decisione progettuale presa
(approccio "layer esterno", non core GGML). Compagna di `MODULO_B_SPEC.md`.

Scopo del documento: tracciare (1) il finding sugli eventi CUDA riusabili, (2) il motivo
per cui il design non mapp su un op GGML, (3) la decisione architetturale di Kvex,
(4) i numeri che giustifichano l'approccio. Utile come memoria storica, guida per
contributor futuri (perche non abbiamo seguito la via "facile"/upstream) e prova di
rigore ingegneristico.

---

## 1. Finding: eventi CUDA riusabili inaffidabili (timing hole)

### Sintomo
Nei benchmark di streaming attention, il tempo totale misurato lato consumer risultava
molto inferiore al tempo di trasferimento, e la correctness passava solo per caso
(i dati di warmup erano identici a quelli delle pass successive, quindi leggere dati
stale non dava errore numerico).

Misurazioni prima del fix (`--diag`, `total` = span lato consumer, `xfer` = span lato
transfer):

| N (blocchi) | total (us) | xfer (us) |
|---|---|---|
| 2 | 77.8 | 530.4 |
| 5 | 1077 | 1787 |
| 128 | 56548 | 57342 |

Il consumer finiva molto prima che i copy fossero completati: stava leggendo slot stale.

### Root cause
Con questo driver, `cudaStreamWaitEvent` su un **evento riusato** puo essere soddisfatto
da uno stato "gia completato" residuo di una pass precedente, invece di attendere il
record corrente. Quindi il kernel consumer partiva sui contenuti della pass precedente
(non quelli correnti) dello slot.

Nota: non e' causato da `cudaEventDisableTiming`. Il buco persiste con eventi creati via
`cudaEventCreate` (timing abilitato). E' un quirk/bug del driver nelle condizioni
osservate (ogni pass termina con un full host sync). I dettagli esatti del driver non sono
stati isolati; il fix di seguito lo rende irrelevante per la correctness.

### Soluzione: flag-spin (sincronizzazione autoritativa)
Non ci si fida piu' degli eventi per la correctness. Si usa un flag per-slot con
contatore monotono:

- `h2d_pipeline` possiede un buffer `flags` (2x uint32, init `0xFFFFFFFF`), un `counter`
  monotono globale (mai resettato) e un `base` per-pass.
- `begin_pass()` restituisce `base` = valore del `counter` a inizio pass.
- Il flag atteso dal block `b` della pass corrente e' `base + b`. Poiche' `counter` e'
  strettamente crescente tra tutte le pass, `base + b` e' un valore mai usato prima:
  uno spin non puo' terminare su un flag stale di una pass precedente.
- `prefetch(b)` timbra il flag **dopo** i copy, via kernel 1-thread `fa_flag_set`
  enqueued su S_TRANS (stesso stream dei copy, quindi il flag gira solo dopo che
  l'intero block e' in VRAM).
- Il kernel FA spina (solo thread 0) su `slot_flags[slot] == flag_expected` con
  `__nanosleep(200)` prima di leggere K/V; `slot = -1` salta lo spin (block candidati,
  gia' in VRAM, non streamati).
- I wait evento (`wait_arrived`/`mark_consumed`) restano come safety net best-effort.
- Il sync host per-pass resta.

Misurazioni dopo il fix (`--diag`): `total` ~= `xfer` in tutti i casi, quindi il
consumer aspetta davvero il copy corrente.

| N (blocchi) | total (us) | xfer (us) |
|---|---|---|
| 2 | 540.67 | 564.22 |
| 5 | 1969.15 | 1993.73 |
| 128 | 66271.23 | 66327.55 |

### Costo del flag
Il kernel `fa_flag_set` (1-thread su S_TRANS) si serializza con i copy del copy engine
(CE) -> ~18% di overhead sul trasferimento pipelined (10.3 vs 12.6 GB/s). E' stato
provato a spostarlo su un terzo stream dedicato: non aiutava (la CE rallentava comunque,
probabilmente per contesa front-end/SM) e complicava il codice, quindi e' stato
mantenuto su S_TRANS (design piu' semplice, 2 stream).

---

## 2. Limitazioni architetturali GGML

Il design del PoC (stream di blocchi host -> VRAM **durante** l'attention, stato
Acc/M/L persistente tra blocchi, flag-spin) **non e' espressibile come op GGML**.

Fatti dal codice:

- Gli op GGML lavorano su **tensori** allocati in anticipo, backed da buffer di un
  backend. `ggml_flash_attn_ext` (`ggml/src/ggml.c`) costruisce il result con
  `src[0]=q, src[1]=k, src[2]=v, src[3]=mask`.
- Il backend CUDA legge `K->data`/`V->data` come **puntatori device**
  (`ggml/src/ggml-cuda/fattn.cu`), con selezione del kernel (TILE/MMA/VEC) e un
  `alloc_size` calcolato dai tensori prima dell'execution.
- Non esiste nel modello GGML il concetto di "streamare l'input da host durante il
  compute". Un tensor e' o in VRAM (backend CUDA) o in RAM (backend CPU); non e'
  "streamato".
- Un K/V "residente in host" sarebbe un tensor del backend CPU: il kernel CUDA non
  puo' leggerlo direttamente (`K->data` sarebbe un puntatore host, illeggibile dal
  kernel).

Conseguenza: il loop di streaming (prefetch blocchi + attention incrementale + sync)
e' **imperativo CUDA**, non dichiarativo GGML. Forzarlo in un singolo op violerebbe le
assunzioni dello scheduler grafico (tutti gli input allocati prima, nessun I/O durante
il compute, nessun stato che persiste tra blocchi dentro l'op).

---

## 3. Decisione progettuale: "Kvex Layer" (approccio layer esterno)

Decisione: **NON** integrare il kernel streaming nel core GGML come op standard.

Motivazioni:

1. **Modello GGML incompatibile** (sez. 2): lo streaming fine-grained non mapp su un
   op; un op con "puntatori host" non e' esprimibile nel modello dei tensori backend.
2. **Linee guida del progetto** (AGENTS.md):
   - "llama.cpp is written in C++ and deliberately kept as simple as possible:
     complexity is a direct multiplier on security risk and long-term maintenance
     cost, so a simpler change that does 90% of the job is often preferable to a
     complex one that does 100%."
   - "Prefer reusing existing infrastructure over introducing new components. Avoid
     invasive changes that add whole new subsystems or risk breaking existing
     behavior."
   - Un sottosistema "hierarchical KV streaming" nel core richiederebbe mesi di
     review e ha alta probabilita' di rifiuto o richiesta di ridimensionamento.

Approccio scelto: **Kvex come layer esterno/superiore** rispetto a llama.cpp (simile a
come Ollama o LM Studio fanno wrapping, ma piu' profondo).

- llama.cpp resta il motore base (caricamento modello, tokenizzazione, pesi densi).
- La logica di Host KV Streaming vive nel fork/modulo server (`tools/server/`),
  bypassando lo scheduler GGML per la parte di attention quando `kv_host_mode` e'
  attivo.
- In pratica: intercettiamo il flusso di attenzione; se `kv_host_mode` e' attivo, i
  read K/V passano attraverso la nostra pipeline CUDA custom (kernel validato nel PoC)
  invece di `ggml_flash_attn_ext`.
- I buffer pinned vivono lato applicazione (manager dedicato, es. `kv_stream_manager`),
  non lato libreria grafica. La struct proposta originariamente (host_k_buffers per
  layer/head + StreamingMeta) e' stata scartata: non mapp sul modello reale dei
  buffer della cache.

Questo da liberta' di ottimizzare (flag-spin, prefetch aggressivo, integrazione SD)
senza combattere l'astrazione GGML o le politiche upstream. Il valore di Kvex sta
nell'essere un progetto indipendente che **usa** llama.cpp, non nel diventare parte
del suo core.

---

## 4. Benchmark PoC (prova numerica e prestazionale)

Setup: GPU 0 RTX 4060 Ti, PCIe Gen4 x8 (~15.75 GB/s teorici). KV layout
`[head_dim, n_kv, n_head_kv]` F16, n_head=16, n_head_kv=8, head_dim=128,
block_size=1024, dtype f16.

### 4.1 Bandwidth (H2D)

| ctx | flat | pipelined | verify |
|---|---|---|---|
| 4097 | 12.59 GB/s | 10.32 GB/s | PASS |
| 131072 | 12.61 GB/s | 10.21 GB/s | PASS |

Pipelined = ~82% di flat (include l'overhead del flag, sez. 1).

### 4.2 FA decode (n_q=1), correctness vs reference CPU (tol 1e-2)

| ctx | time (us) | tok/s | PCIe eff (GB/s) | max abs err |
|---|---|---|---|---|
| 1023 | 477.18 | 2095.6 | 8.78 | 2.424e-04 PASS |
| 1025 | 492.54 | 2030.3 | 8.52 | 2.440e-04 PASS |
| 4097 | 1951.74 | 512.4 | 8.60 | 2.462e-04 PASS |
| 32768 | 15631.65 | 64.0 | 8.59 | 2.608e-04 PASS |
| 65536 | 31578.11 | 31.7 | 8.50 | 3.073e-04 PASS |
| 131072 | 62944.51 | 15.9 | 8.53 | 2.159e-04 PASS |

Tutti i punti PASS. I numeri sono onesti: il consumer aspetta il copy corrente
(sez. 1).

### 4.3 Section 9 - SD batch vs serial decode

Il batch SD streama la storia **una sola volta** per tutti i candidati; il serial
decode la ri-streama per ogni token. Correctness SD: PASS a 32768x5 (2.604e-04);
altrove skipped (n_q x n_kv > 262144, reference CPU troppo grande).

| ctx | n_cand | SD batch (us) | SD tok/s | Serial tok/s | speedup | verdict |
|---|---|---|---|---|---|---|
| 32768 | 5 | 19699 | 253.8 | 62.1 | 4.09x | SUCCESS |
| 32768 | 10 | 23450 | 426.5 | 64.5 | 6.61x | SUCCESS |
| 32768 | 20 | 33322 | 600.2 | 62.3 | 9.64x | SUCCESS |
| 65536 | 5 | 38780 | 128.9 | 30.1 | 4.28x | SUCCESS |
| 65536 | 10 | 47486 | 210.6 | 30.3 | 6.95x | SUCCESS |
| 65536 | 20 | 67998 | 294.1 | 29.6 | 9.95x | SUCCESS |
| 131072 | 5 | 77933 | 64.2 | 15.0 | 4.29x | SUCCESS |
| 131072 | 10 | 94932 | 105.3 | 15.0 | 7.01x | SUCCESS |
| 131072 | 20 | 134587 | 148.6 | 14.8 | 10.01x | SUCCESS |

**Verdict: SUCCESS in tutti e 9 i punti.** Il guadagno scala con n_cand
(~4x a 5, ~7x a 10, ~10x a 20). Non serve auto-disable SD, non serve "Shared Prefix
Loading".

---

## 5. Note operative

- **GPU condivisa:** durante i test, crash intermittenti correlati all'attivita' VRAM
  del server di inference (PID 1072) sulla stessa GPU. Non e' un bug logico del PoC;
  con VRAM libera: 0 crash. **Mai fermare il PID 1072.**
- **Build PoC:**
  `cmake -S tests/poc-stream-attn -B build-poc -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES="86;89"`
  (l'env di sistema `CMAKE_CUDA_ARCHITECTURES=75` va sempre sovrascritta con `-D`
  esplicito), poi `cmake --build build-poc --config Release`.
- **Posizione del PoC:** `tests/poc-stream-attn/` (ignorato da `tests/.gitignore`),
  standalone, nessun tocco a llama.cpp/GGML. Diventera' la libreria di riferimento per
  il modulo server Kvex.
- **Riproducibilita' numeri:** i valori sono il minimo di N iterazioni (default
  `--iterations 5`); su GPU condivisa aspettarsi una piccola variabilità.
