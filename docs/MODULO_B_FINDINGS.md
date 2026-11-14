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

---

## 6. Integrazione in llama.cpp (Phase 4-5) e bug trovati in E2E

### 6.1 Bug: n_kv padded vs n_kv reale

`llama_kv_cache::get_n_kv(sinfo)` padde **intenzionalmente** il valore a multiplo di
256 (minimo 256) "so that the graph remains constant across batches": e' una
dimensione del grafo, non il conteggio di righe KV valide. La prima versione
dell'integrazione lo usava in `update_state`: con 2 token il kernel vedeva n_kv=256
(l'intero contesto) invece di 2.

Fix: `llama_kv_cache_context::get_kvex_n_kv(ubatch)` restituisce
`kv->get_cells(seq).used_max_p1()` (conteggio reale, non padded) dell'ultima sequenza
dell'ubatch. Il kernel Kvex non ha mask e ha bisogno del conteggio reale; il percorso
FA puo' invece usare la dimensione padded perche' la mask marca le posizioni non
valide.

Nel rework (sez. 7) l'accessor e' stato esteso a `get_kvex_ubatch_state()`:
restituisce s0, ns e il conteggio reale per ogni stream dell'ubatch, sempre non
padded.

### 6.2 Bug: device binding (illegal memory access)

Sintomo: con ON, illegal memory access in `kvex_fa_block_kernel`; compute-sanitizer
mostrava read di K sullo staging fuori dai limiti della nearest allocation.

Root cause: il `cudaMalloc` dello staging in `register_cache` e' girato con
**device 1** come corrente (i backend CUDA lo impostano durante le operazioni, es.
riserva del compute buffer), mentre il kernel gira su device 0 (dove vivono q/out:
il backend imposta il device per ogni graph compute). `init` del manager fa
`cudaSetDevice(0)`, ma `init` e' idempotente: nel secondo contesto (quello che in
realta' alloca lo staging; il primo e' no_alloc) ritorna subito senza resettare il
device corrente.

Fix (v1): `cudaSetDevice(params.device)` esplicito in `register_cache` (alloc),
`attn` (launch) e `shutdown` (free). Regola generale: non fidarsi mai del device
corrente in una libreria che convive con backend multi-GPU.

Nota: il rework (sez. 7) ha scartato questo approccio. Il device non e' piu' un
parametro del manager: l'op wrapper fa `ggml_cuda_set_device(ctx.device)` (stesso
pattern di FA) e lo staging e' allocato in lazy per (cache, device) usando
`cudaGetDevice()` al momento dell'uso, sul device che lo scheduler ha assegnato
all'op.

Note di diagnosi (riutilizzabili):
- con `CUDA_LAUNCH_BLOCKING=1` l'errore sta' fermo al primo check dopo il kernel
  colpevole; senza, l'errore sticky cascata su `cudaFuncGetAttributes` (check PDL,
  "invalid argument") e porta in errore.
- `D:\CUDA\compute-sanitizer\compute-sanitizer.exe --tool memcheck --error-exitcode 99`
  da' il punto esatto: kernel, thread, indirizzo, distanza dalla nearest allocation.
- pattern utile: faultano solo i thread che effettivamente leggono il buffer
  colpevole (qui thread 0-1, gli altri non entrano nel loop per B_actual=2): aiuta a
  distinguere "puntatore sbagliato" da "indice fuori range".

### 6.3 Verifica E2E

Comando (llama-cli su slice 2 layer, head_dim 128, ctx 256, -n 64, -t 0, --seed 0):

- ON (`--kv-host-attn`): 64 token identici a OFF (build corrente) e OFF (baseline
  commit e54a32946 in worktree separata) - SHA256 identici.
- OFF corrente vs OFF baseline: SHA256 identici (nessun regression a feature spenta).
- xverse-dense (architettura diversa), greedy (`--temp 0`): ON == OFF identici.
- Test funzionale 6/6 PASS, smoke OK (max_err ~2e-6).

Nota 1: con il sampler stocastico di default (temp>0) un run xverse ON/OFF diverge
dal token 17 e poi riconverge: comportamento atteso (differenze di logit ~1e-5
capovolgono il token campionato), non un difetto di correctness. Per i confronti
byte-identici usare `--temp 0`.

Nota 2: in questa versione llama-cli e' un client chat sopra un server in-process:
il prompt passa dal chat template (es. "The capital of France is" = 15 token) e al
via c'e' un warmup server di 2 token (BOS/EOS) seguito da cache clear, indipendente
da `--no-warmup` di common_init. Warmup, prefill e decode attraversano tutti il
kernel Kvex con n_kv corretto.

### 6.4 Limitazioni v1 (documentate)

- device 0 hardcoded nel manager. [RIMOSSA nel rework, sez. 7]
- n_stream == 1 e una sola sequenza per ubatch: il kernel non ha mask e il limite
  causal e' globale (n_kv - n_q). Ubatch multi-sequenza (es. server con slot
  paralleli) non supportati in v1. [RIMOSSE nel rework, sez. 7: lo stato
  per-ubatch porta s0/ns/n_kv[] e il kernel fa il loop per stream con il limite
  causal per-stream]
- softcap/alibi/swa/sinks/kq_b esclusi dal gate (fallback a FA), check nel
  costruttore della cache.
- draft model con head config diversa non supportato (init del manager mantiene i
  parametri del primo modello). [MIGLIORATA nel rework: ogni cache registra la
  propria head config; il kernel richiede comunque head_dim 128]
- pinned buft: fallback a pageable se l'alloc pinned fallisce.

---

## 7. Rework: manager device-agnostic (post v1)

Motivazione: il design v1 era device-hardcoded (`params.device` + `cudaSetDevice`
nel manager) e aveva un gate `n_stream == 1` che escludeva ubatch multi-slot.
Direttiva del rework: il kernel deve funzionare su qualunque device
`ggml_backend_sched` assegna all'op; il manager e' passivo; i limiti multi-slot e
SD vanno rimossi fixando i punti di attacco, non aggiungendo gate. Nessun tocco
upstream oltre i punti di attacco gia' definiti; feature off by default.

### 7.1 Design

- **Op hook** (`ggml/src/ggml-cuda/flash-attn-host-thin.cu`): prima riga
  `ggml_cuda_set_device(ctx.device)`, identico alla dispatch di FA
  (`ggml/src/ggml-cuda/fattn.cu:781-782`). L'op wrapper possiede il device; il
  manager non fa mai `cudaSetDevice`. Se nessun handler e' registrato, l'op
  ABORT (la feature richiede la lib `llama-kvex` caricata).
- **`kv_host_params`** = `{block_size, verbose}`; `init` valida solo block_size,
  nessun device.
- **`register_cache(n_stream, k_stride, v_stride, n_head, n_head_kv, head_dim)`**:
  registro dei puntatori base K/V per layer + config head per cache (supporto
  SD: ogni modello registra la propria cache); nessuna allocazione.
- **`update_state(cache_id, s0, n_kv_per_stream, n_stream)`**: stato per ubatch,
  chiamato da `llm_graph_input_attn_kv::set_input` prima di ogni compute.
  `n_kv` e' indicizzato per stream assoluto (`s0 + s`).
- **`attn()`**: staging in lazy per (cache, device fisico), scoperto con
  `cudaGetDevice()` al primo uso; log una tantum per (cache, device):
  `[KVEX] cache %d: staging allocated on device %d (%zu bytes per slot)`.
  Slice K/V: `l.k + (s0+st)*stride`. Copy H2D e kernel girano sullo stream
  dell'op (`ctx.stream()`), quindi sul device giusto. Richiede
  `n_stream == c.ns` (stato mancante o stale -> errore esplicito, non
  comportamento silenzioso).
- **`shutdown`**: free dello staging per device. Nessun lock: gli ubatch sono
  serializzati per contesto (documentato nell'header del manager).
- **Stato ubatch nel core**: `get_kvex_n_kv` rimpiazzato da
  `llama_kv_cache_context::get_kvex_ubatch_state()` -> `{s0, ns, n_kv[]}`,
  costruito da `sinfos[i_cur]` + accessor pubblico `llama_kv_cache::get_n_kv_stream`
  (conteggio reale non padded, bug sez. 6.1).
- **Gate op-swap in `build_attn_mha`**: rimosso `n_stream == 1`; restano i gate
  di capacita (kq_b, sinks, v_mla, alibi, softcap, top-k, causal). Nel
  costruttore della cache restano i gate MLA, head config uniforme (head_dim
  128, n_head/n_head_kv uniformi su tutti i layer), softcap, alibi. F16 K/V
  forzato post-gate.

Invariante verificata nel codice (niente supposizioni): `strm[j] == s0 + j` per
ogni slot_info. `split_equal(..., sequential=true)` (src/llama-batch.cpp)
raggruppa solo seq id consecutivi (c'e' il check esplicito sul contiguo),
`seq_to_stream` e' l'identita' e non viene mai mutata dopo il costruttore;
unified cache ns=1/s0=0; `split_seq` -> ns=1. Quindi lo stato per-ubatch
`{s0, ns}` basta a recuperare l'indice assoluto di ogni stream.

### 7.2 Verifica (Step C-D, build b12030)

- Build verde (VS2022 Release, CUDA 86;89, lib condivise).
- Test funzionale 9/9 PASS (tol 1e-2, reference CPU F32): decode 4097/32768/
  131072, prefill 512 (n_q=64), sd 4100 (n_q=4), multistream (2 stream),
  multislot (cache a 4 stream, ubatch s0=2 ns=2: il manager deve leggere gli
  stream 2-3, non 0-1), dual-device (un caso per device CUDA, Q sul device:
  lo staging va allocato sul device dell'op, log lo conferma).
- Smoke OK via backend CUDA reale (l'op passa per l'hook con
  `ggml_cuda_set_device`).
- E2E single-GPU (llama-dense slice 2 layer, `-ngl 99 -c 256 -n 64 -t 0
  --seed 0`): ON == OFF byte-identici sia greedy (`--temp 0`) sia sampler di
  default (`--seed 0`); output identico ai log E2E pre-rework
  (`final_on.log`/`final_off.log`).
- E2E dual-GPU reale: `-ngl 99 --tensor-split 0.3,1` forza block 0 -> CUDA0,
  block 1 -> CUDA1 (split layer; il log `load_tensors` conferma l'assegnazione
  e i buffer pesi ~2.1/2.3 MiB per device). Lo staging log mostra
  l'allocazione una tantum sia su device 0 sia su device 1: streaming attivo
  su entrambi i GPU. ON == OFF byte-identici (greedy e default sampler),
  nessun crash, GPU del server di inference (PID 1072) mai toccata.
- Note:
  - `--split-mode row` non e' supportato dal backend CUDA in questa versione
    (manca `ggml_backend_split_buffer_type`; errore `device CUDA0 does not
    support split buffers`): limite upstream, non Kvex. Lo scenario dual-GPU
    reale si ottiene con `--tensor-split` su split layer.
  - Lo split layer di default (pesato per VRAM libera) sul modello di test
    metteva entrambi i blocchi su GPU0 (solo l'output su GPU1): per un
    scenario dual-GPU reale serve `--tensor-split` esplicito.
  - `--temp 0` per i confronti byte-identici (sez. 6.3 Nota 1).

---

## 8. Abilitazione su modello reale 27B (hybrid, head_dim 256)

Obiettivo: far funzionare Kvex sul 27B dell'utente (qwen35, hybrid
attn+recurrent, 16 layer KV, head_dim k/v 256, n_head 24, n_head_kv 4).
Kvex era silenziosamente INATTIVO su quel modello: due blocker indipendenti
(A e B) piu' tre bug emersi durante la validazione (C, D, E).

### 8.1 Blocker A: plumbing mancante nel percorso hybrid

Il costruttore `llama_memory_hybrid` non passava `kv_host_attn`/
`kv_host_block_size` alla cache interna `llama_kv_cache`: la feature veniva
dichiarata nei `cparams` ma la cache hybrid la ignorava (solo il percorso
`llama_kv_cache` diretto, `llama-model.cpp`, li leggeva). Fix: i due
parametri passano ora dal costruttore hybrid alla cache interna
(`llama-memory-hybrid.h/.cpp`, call site `llama-model.cpp`). La variante
`_iswa` e' intenzionalmente invariata (stesso gap latente, follow-up).

### 8.2 Blocker B: kernel solo head_dim 128

Il kernel FA streaming era 128-thread/1-thread-per-elemento con riduzione
hardcoded su 4 warp. Generalizzato a head_dim 128 o 256:
`kvex_fa_threads(head_dim)` (128/256 thread), loop su `blockDim.x`,
riduzione block su fino a 8 warp (slot per-warp `red[0..n_warps-1]` +
broadcast `red[n_warps]`, shuffle finale off=4,2,1; con 4 warp le lane
extra portano identita' quindi il percorso 128 e' bit-identico), smem 9 slot
float. Gate e manager accettano {128, 256}.

### 8.3 Bug C: hook op su layer CPU -> abort

Con layer di attenzione su CPU (es. `-ngl 0` o offload parziale) l'op hook
cade nel compute CPU legacy (`ggml-cpu.c`, `ggml_get_n_tasks`): default case
`GGML_ABORT` ("op not implemented: KV_HOST_ATTN") durante il warmup. Fix:
il gate nel costruttore della cache richiede che tutti i layer di attenzione
siano su device GPU (check del buffer type di `model.dev_layer(il)`);
altrimenti disattiva la feature con warning esplicito. Con questa regola
`-ngl 0` e offload parziale tornano al comportamento standard, senza crash.

### 8.4 Bug D: hybrid bypassa `update_state`

Sintomo: 27B `-ngl 99`, warning `[KVEX] n_stream 1 != ubatch n_stream 0`
per ogni layer KV nel warmup, staging mai allocato, `attn()` in `false`.

Root cause: `update_state` era chiamato in
`llm_graph_input_attn_kv::set_input`, ma i grafi hybrid usano
`llm_graph_input_mem_hybrid::set_input`, che chiama i singoli
`set_input_k_idxs/v_idxs/kq_mask` su `mctx->get_attn()` e **non** passa mai
per il `set_input` della input piana. Senza stato, il manager (c.ns=0)
rifiutava ogni `attn()`. Fix: chiamata `update_state` duplicata nel
`set_input` hybrid (stesso blocco della versione piana, guardato da
`get_kvex_cache_id() >= 0`). Il contesto MTP (cache piana) non era
colpito: il suo grafo usa il percorso piana.

### 8.5 Bug E: CUDA graphs catturano una finestra KV stale

La cattura CUDA graph registra la sequenza di streaming **con il conteggio
di blocchi KV del passo di cattura** (n H2D copy + n kernel con parametri
bake-in). `graph_key = nodes[0]` e `uid` stabile -> replay in ogni decode
step successivo, senza ricattura: l'attention replayata coprirebbe solo la
finestra KV della cattura, ignorando i token nuovi. Silenzioso (nessun
errore). Il modello di test sintetico non lo rivelava (output costante
indipendente dalla qualita' dell'attention); i test a livello manager
non usano CUDA graph.

Fix: in `ggml_cuda_graph_check_compability` (ggml-cuda.cu), un op
`KV_HOST_ATTN` nel grafo disabilita i CUDA graph per quel grafo, seguendo
il pattern esistente del gate `GGML_OP_MUL_MAT_ID`. Con la feature spenta
nessun op hook esiste: zero impatto.

### 8.6 Verifica (27B, build con A+B+C+D+E)

- Unit test: 9/9 PASS head_dim 128 (regressione) e 9/9 PASS head_dim 256
  (`-hd 256`), reference CPU F32, tol 1e-2.
- E2E modello di test (llama-dense, `-ngl 99 -c 256 -n 128`): ON == OFF
  byte-identici (SHA256 `9027E4AF...` su stdout completo, greedy `--temp 0`),
  ora con CUDA graph disabilitati nel percorso ON.
- 27B `-ngl 0` + `--kv-host-attn`: warning "requires all attention layers to
  be on a GPU device - disabling", nessun crash, warmup e listen OK (gate C).
- 27B `-ngl 4` (offload parziale): stesso gate, nessun crash.
- 27B `-ngl 99` + MTP (`--spec-type draft-mtp`): cache 0 registrata
  (16 layer), cache 1 registrata (1 layer nextn), staging allocato su
  device 0 **e** device 1 (layer spalmati sui due GPU dall'auto-fit,
  streaming per-device confermato in ambiente reale), nessun warning,
  warmup e listen OK.
- 27B richieste chat reali, Kvex attivo:
  - "capital of France?" -> "Paris" (corretto), prompt 64 tok 55.6 t/s,
    decode 31 tok 24.1 t/s, MTP attivo (draft acceptance 0.667, len media
    3.0).
  - Generazione lunga (1900 token, n_kv ~1963 > block 1024): streaming
    multi-block (2 blocchi/stream, double-buffer) senza errori, 18.2 t/s,
    MTP acceptance 0.48 (1118/2340, len media 2.43).
  - KV in RAM host: `CUDA_Host KV buffer size = 128.00 MiB` (ctx 2048, 16
    layer) + 8 MiB (MTP) - obiettivo "no VRAM prealloc" confermato.
- Nota: il test E2E sul modello sintetico non copre la correctness
  dell'attention sotto CUDA graph replay (output costante); la correctness
  reale e' data dai test a livello manager (sez. 4/7) + dalla validazione
  27B di questa sezione, ora con graph disabilitati (bug E).

---

## 9. Abilitazione KV q8_0 (Step 3)

Obiettivo: supportare la cache KV in q8_0 con host-KV streaming, raddoppiando
la capacita' di contesto a parita' di RAM host (q8_0 = 34 byte per 32 elem,
~0.53x di F16).

### 9.1 Design: tipi K/V indipendenti

- Gate nel costruttore della cache: accetta F16 e Q8_0 per K e V
  indipendentemente (es. K q8_0 + V f16); ogni altro tipo -> fallback a F16
  con warning esplicito.
- Il buffer host KV e' alloccato nel tipo della cache; la scrittura e' il
  `ggml_set_rows` standard F32 -> tipo cache (già in llama.cpp, costo zero).
- Percorso di lettura: i byte q8_0 salgono in VRAM via H2D, poi un kernel
  dedicato `kvex_fa_dequant_q8` (q8_0 -> F16) li dequantizza nello staging
  F16; il kernel FA F16 esistente e' **invariato** (garantisce bit-identity
  del percorso F16 e segue il pattern `need_f16_K/V -> to_fp16` di FA
  standard, `fattn-common.cuh`).
- Il percorso F16 del manager resta byte-identico: il lambda `load_block` in
  `attn()` fa esattamente le chiamate H2D originali (stesso ordine/size) quando
  il tipo e' F16; la dequant viene inserita solo per q8_0.
- Layout q8_0: `block_q8_0 = {half d; int8_t qs[32];}` = 34 byte / 32 elem;
  quantizzazione lungo l'asse d (head_dim), che per 128/256 e' multiplo di 32
  quindi i blocchi sono allineati; byte per token =
  `n_head_kv * (head_dim/32) * 34`.
- `kvex_q8_0_block` (34 byte, static_assert) e' locale al file del kernel,
  nessuna dipendenza da ggml.

### 9.2 Bug F: backend CPU dichiara supporto per l'op hook

Sintomo: q8_0 + `--kv-host-attn` crasha con `ggml_get_n_tasks: op not
implemented: KV_HOST_ATTN` (abort nel compute CPU), mentre F16 funzionava.

Root cause: `ggml_backend_cpu_device_supports_op` (ggml-cpu.cpp) ritorna
`true` per ogni op non esplicitato (caso `default`). Questo include l'op
hook `KV_HOST_ATTN`, che solo il backend che registra l'handler (CUDA) sa
calcolare. Lo scheduler poteva quindi instradare l'op sul backend CPU
(espansione adiacenti / "most supported inputs"), che poi abortiva perche'
non ne ha l'implementazione.

Fix: il backend CPU rifiuta esplicitamente `KV_HOST_ATTN` (caso dedicato che
ritorna `false`), cosi' lo scheduler la instrada solo sul backend con
handler. Il fix e' generale: copre anche i casi in cui l'op poteva finire su
un backend senza implementazione.

### 9.3 Verifica

- Build verde incrementale (VS2022 Release, CUDA 86;89).
- Test unitari 9/9 PASS per F16 hd128, F16 hd256, q8_0 hd128, q8_0 hd256
  (reference CPU F32, tol 1e-2; q8_0 max_err <= 1e-5).
- Smoke OK (max_err ~2e-6).
- E2E modello di test (llama-dense, `-ngl 99 -c 256 -fa on -n 32 --temp 0
  --seed 42`): q8_0 ON (`--kv-host-attn`) == q8_0 OFF byte-identici (il
  riferimento q8_0 e' il FA standard q8_0 con Kvex spento); F16 ON == F16 OFF
  byte-identici (nessun regression dal fix CPU). Staging log conferma "with
  q8_0 slots".
- Nota: il confronto ON vs OFF a parita' di quantizzazione e' il check di
  correctness; q8_0 e' lossy rispetto a F16, quindi il riferimento e' il FA
  standard q8_0, non il riferimento F16.

## 10. Compressione LZ4 della KV (feature in corso)

### 10.1 Design (confermato dall'utente)

- Forma di stoccaggio canonica: KV quantizzata (q8_0) e compressa (LZ4).
  La stessa forma compressa vive sia in RAM sia in VRAM.
- Scrittura (lato CPU): f16 -> q8_0 -> LZ4 CPU -> RAM (compressa) + copia in
  VRAM della porzione che ci sta (compressa).
- Attention (lato GPU): KV compressa (da VRAM se residente, da RAM se
  overflow) -> [se da RAM: H2D dei byte compressi] -> decompressione LZ4 GPU
  (nvCOMP, dipendenza esterna accettata dall'utente) -> dequant q8_0 -> f16 ->
  attention. La GPU decomprime comunque, da RAM o da VRAM.
- Vantaggi: risparmio RAM e VRAM; il trasferimento RAM->VRAM (solo overflow)
  e' sui byte compressi; la base e' il percorso standard KV-in-VRAM gia'
  esistente con Kvex spento.
- Piano: Punto 1 = compressione/decompressione per layer standalone + misure
  (rapporto su dati reali, costo decompressione GPU vs attention); Punto 2 =
  integrazione nella gestione cache (blocchi compressi a dimensione variabile);
  Punto 3 = gestione dinamica VRAM + overflow RAM.

### 10.2 Dump hook (dev-only)

- `KVEX_DUMP_KV=<dir>`: al primo passo di decode (n_q == 1 e n_kv > 1, cioe'
  prefill completato) il manager scrive i byte q8_0/f16 del host store di
  ogni layer in `<dir>/layer_NNN_{k,v}.q8|f16`. Zero impatto se non set.
- Il dump cattura lo stream 0 (s0), token 0..n_kv-1, layout identico a
  quello letto da load_block (n_head_kv*head_dim elementi per token,
  34 byte per 32 elementi in q8_0).

### 10.3 Modello di test: slice qwen2-dense

- `build-kvhost/test-models/qwen2-dense.gguf`: arch qwen2, n_embd 256,
  n_head 2, n_head_kv 2 (head_dim 128, compatibile con il kernel), 2 layer,
  n_ctx_train 256 (limite duro: -c oltre 256 viene rifiutato), tokenizer di
  TEST (vocab 128, tok_0..tok_127): i prompt in inglese vengono tokenizzati
  in sequenze arbitrarie, ~3.5 caratteri/token.
- Nota: qwen3-dense e' head_dim 64 (fuori gate); qwen35-dense e' head_dim 128.

### 10.4 Prime misure del rapporto di compressione (Punto 1)

- Dati: 193 token (192 prompt + 1 decode) di KV q8_0 reali (pesi reali del
  slice, prompt ~130 parole), 2 layer x (K+V) = 4 file da 52496 byte.
- LZ4 v1.10.0 (default e HC9), misurato con tool dev-only fuori dal repo
  (D:\AI\kvex-dev):

  | file           | raw     | LZ4     | rapporto |
  |----------------|---------|---------|----------|
  | layer_000 k    | 52496 B | 52703 B | 1.00x    |
  | layer_000 v    | 52496 B | 27987 B | 1.88x    |
  | layer_001 k    | 52496 B | 52479 B | 1.00x    |
  | layer_001 v    | 52496 B | 28379 B | 1.85x    |

- Totale: 209984 -> 161548 B = 1.30x (23% di risparmio).
- K e' incompressibile: RoPE e' applicato a K prima della cache (nodo ROPE
  nel grafo), il che "scrambla" i valori tra token. V (senza RoPE) comprime
  ~2x. Conseguenza di design: comprimere solo V (K grezzo) ha lo stesso
  ingombro totale e risparmia il lavoro CPU su K.
- Limiti della misura: tokenizer di TEST (input non naturale), modello di
  2 layer, 193 token. Servono misure sul 27B (prompt reali, 1024+ token,
  block 1024 token = 16 MB/layer in q8_0) prima di considerare il punto
  chiuso.

### 10.5 Note operative

- Quirk `--main-gpu 1` (llama-cli, build b12032): con -ngl 99 i layer
  0..n-1 restano su CUDA0 e solo il layer output va su CUDA1; l'op
  KV_HOST_ATTN gira su CUDA0 (dove e' il modello), senza crash. Il device
  selection dell'op hook sotto multi-GPU va verificato nel Punto 3.
- Con `-n 1` non esiste un passo di decode: il token generato viene dai
  logit dell'ultima posizione del prefill (eval time 0 ms), quindi il dump
  (che scatta al primo decode) non si attiva: usare -n >= 2.

### 10.6 nvCOMP (setup decompressione GPU)

- Il repo GitHub NVIDIA/nvcomp e' archiviato: il percorso ufficiale sono i
  pacchetti binari. Installato come wheel dev-only (fuori dal repo):
  `pip install nvidia-libnvcomp-cu13` (v6.0.0.12, variante CUDA 13,
  compatibile con CUDA 13.4; headers + nvcomp.lib + nvcomp64_6.dll in
  C:\Python39\Lib\site-packages\nvidia\libnvcomp).
- Tool dev-only `D:\AI\kvex-dev\nvcompbench.exe`: compressione CPU
  `LZ4_compress_default` (raw block format) -> GPU
  `nvcompBatchedLZ4DecompressAsync`, verifica byte-per-byte del round-trip,
  timing cudaEvent (min di 50 reps).

### 10.7 Misure decompressione GPU (Punto 1, chiuso)

- Round-trip OK: il decompressore LZ4 di nvCOMP accetta il raw block format
  prodotto da `LZ4_compress_default` (niente LZ4 frame). E' esattamente il
  pipeline previsto per la cache KV.
- La dimensione del chunk e' decisiva (backend SM; DE hardware solo su
  Blackwell, non su Ada/Ampere):

  | forma (chunk x dim)  | dati | rapporto | tempo   | throughput |
  |----------------------|------|----------|---------|------------|
  | 1 x 16 MB            | K    | x1.0     | 66449 us| 0.25 GB/s  |
  | 32 x 1 MB            | K    | x18.5    | 10417 us| 3.22 GB/s  |
  | 512 x 64 KB          | K    | x1.24    | 682 us  | 49.2 GB/s  |
  | 2048 x 64 KB         | K    | x1.24    | 2222 us | 60.4 GB/s  |
  | 512 x 64 KB          | V    | x2.34    | 454 us  | 74.0 GB/s  |

  (RTX 3060, GPU 1; RTX 4060 Ti, GPU 0: 512 x 64 KB K = 47.8 GB/s,
  V = 111 GB/s. K = caso peggiore, incompressibile; V = caso migliore.)

- Implicazioni di design:
  - Blocchi da circa 64 KB obbligatori (raccomandazione stessa di nvcomp);
    un chunk unico di 16 MB e' 15x piu' lento. Per il 27B (1088 B/token
    q8_0) 64 KB corrispondono a ~59 token per blocco.
  - Confronto con l'H2D misurato (sez. 4.1: 12.6 GB/s flat, ~8.5 effettivo):
    la decompressione GPU della KV compressa in VRAM e' ~5-8x piu' veloce
    dell'H2D della KV grezza da RAM, in ogni regime di contesto.
  - Budget stimato per step di decode (27B, 16 layer KV, 2176 B/token K+V,
    4060 Ti, K @47.8 + V @111 GB/s):
    - 10k tok:  ~5 ms  (vs 28-41 ms H2D grezza)
    - 50k tok: ~26 ms  (vs 138-205 ms H2D grezza)
    - 174k tok: ~91 ms (vs 481-713 ms H2D grezza)
- Limiti della misura: dati sintetici (ripetizione del dump reale da 52 KB,
  rapporti x1.24/x2.34), non dati 27B; la misura definitiva del rapporto di
  compressione richiede un dump 27B via KVEX_DUMP_KV (creare la cartella in
  anticipo; usare un prompt moderato, 2-5k token; con MTP il dump scatta al
  primo passo di decode senza draft, altrimenti rilanciare senza MTP).

### 10.8 Punto 2: KV compressa in VRAM (implementato)

Design (confermato dall'utente): la KV e' LZ4-compressa in VRAM, compressa
dal CPU alla scrittura, decompressa dal GPU (nvCOMP) durante l'attention.
La cache grezza resta la store in RAM (il percorso non compresso non tocca
niente).

- Chunking: cblk = divisore piu' grande di block_size con cblk*bpt <= 64 KB.
  I confini dei chunk coincidono con i confini dei blocchi FA, quindi ogni
  blocco FA e' (chunk interi decompressati dall'arena) + (coda parziale
  H2D grezza, come il percorso attuale). Nessun leading pad.
  27B q8_0: cblk=32 (34 KB); qwen2 q8_0 e F16: cblk=128.
- Arena: append-only per (stream, tensor), lazily per (cache, device).
  Budget: `--kvex-comp-vram N` = N MiB per cache (K+V totali); 0 = caso
  peggiore (dati incompressibili) dell'intero contesto. Overflow = errore
  pulito (diventa l'overflow RAM nel Punto 3).
- Reset: se n_kv diminuisce, i chunk dello stream vengono scartati e la
  compressione riparte da token 0 (l'arena si riutilizza, tutto e'
  stream-ordered quindi nessun race).
- Sincronizzazione: `cudaStreamSynchronize` nella compressione solo quando
  ci sono chunk nuovi (il set_rows GPU deve essere atterrato nella store).
  Costo prefill stimato ~3-6%; ottimizzazione in Punto 3.
- API: `kvex_kv_host_attn_init(block_size, comp, comp_vram_mib)`; flag CLI
  `--kvex-comp-kv` e `--kvex-comp-vram N` (richiedono `--kv-host-attn`,
  altrimenti warning + disattiva).
- Build: LZ4 v1.10.0 vendored in vendor/lz4 (compilato dentro llama-kvex);
  nvCOMP dal layout NVIDIA (env KVEX_NVCOMP_DIR, fallback wheel pip
  nvidia-libnvcomp-cu13); i DLL nvcomp*.dll sono copiati in bin/Release.

Verifica:

- Unit test `kvex-host-attn-test` (riferimento CPU, tol 1e-2): 10/10 in
  tutte le 4 combinazioni (F16/q8_0 x comp on/off), incluso il caso
  rewind (reset con dati nuovi e n_kv piu' corto).
- E2E byte-identity (llama-dense e qwen2-dense, -c 256 -n 32, prompt200):
  comp ON e' byte-identico a comp OFF in F16 e in q8_0 (solo la riga di
  timing differisce). Il round-trip LZ4 e' lossless per costruzione; la
  identidade E2E conferma che il decompresso alimenta l'FA esattamente
  come il grezzo.

### 10.9 Punto 3: VRAM dinamica con overflow RAM (implementato)

Design (confermato dall'utente): dual-tier per (stream, tensor). L'arena VRAM
tiene la quota di budget; una regione RAM pinned preallocata tiene il resto
del caso peggiore. I chunk overflowano in RAM quando l'arena VRAM e' piena:
nessun evict, vram + ram copre il caso peggiore esatto quindi nessun token
va perso. La decompressione resta uniforme per blocco FA: i chunk RAM del
blocco sono contigui nella regione RAM, li si H2D compressi in un'unica copia
in uno scratch device, e poi TUTTI i chunk del blocco (VRAM + RAM) si
decomprimono in una sola chiamata nvcompBatchedLZ4DecompressAsync. Metadata
del chunk: offset + flag tier. Rewind come prima (resetta entrambe le tier).

- Sizing: worst per (stream, tensor) = n_max * ((bound + cblk + 15) / cblk)
  (stessa formula dell'arena del Punto 2). VRAM = min(share, worst) con
  share = budget MiB / (2 * n_stream); RAM = worst - VRAM + chunk_bound + 16.
  Il margine +chunk_bound+16 e' necessario: se un chunk non entra in VRAM
  (S_vram + 16 + nb > vram) e il totale resta nel caso peggiore
  (S_vram + S_ram + 16 + nb <= worst, nb <= bound), allora
  S_ram + 16 + nb <= worst - vram + bound + 16. Senza margine, un residuo
  dell'arena VRAM piu' piccolo di un chunk frammenta lo split (preso dal
  unit test: budget 1 MiB, "tiers full" a n_kv=4097).
- Budget 0 (o >= worst): VRAM = worst, RAM = 0: comportamento identico al
  Punto 2 (niente allocazioni pinned, niente scratch).
- La RAM pinned si alloca una volta per cache (host memory, indipendente
  dal device), lazily alla prima compressione; lo scratch e' per
  (cache, device): max_chunks * (max bound + 16).
- Il flag `--kvex-comp-vram` accetta ora MiB frazionari (double); la C API
  init prende un double. Necessario per testare l'overflow sul modello di
  test (worst ~128 KB per (stream, tensor)).
- Costo RAM pinned: ~worst per (stream, tensor), dell'ordine della host
  store gia' allocata (~190 MB per (stream, tensor) per il 27B q8_0 a
  174k ctx).

Verifica:

- Unit test `kvex-host-attn-test` (riferimento CPU, tol 1e-2): 10/10 in
  tutte le combinazioni: F16 comp off, F16 comp budget 0, F16 comp budget
  1 MiB, q8_0 comp budget 0, q8_0 comp budget 1 MiB, head_dim 256 comp
  budget 1 MiB (F16 e q8_0). Con budget 1 MiB l'overflow scatta in tutti i
  casi con n_kv > ~250 token (VRAM tiene ~8 chunk = 256 token, il resto in
  RAM: blocchi misti, coda parziale, multistream, rewind).
- E2E byte-identity (llama-dense e qwen2-dense, -c 256 -n 32, prompt200):
  comp+overflow (0.05 MiB: chunk K in RAM, chunk V in RAM in F16 / in VRAM
  in q8_0) e' byte-identico a comp ON (VRAM piena) e a comp OFF, in F16 e
  in q8_0.

### 10.10 Budget VRAM automatico (implementato)

Motivazione: con 2 GPU la VRAM libera dopo il load del modello e' divisa
in modo diseguale tra i device. Il budget esplicito di `--kvex-comp-vram`
e' per device (totale = valore * n_devices), quindi per far stare il device
piu' piccolo bisogna sprecare VRAM sul piu' grande. La modalita' auto usa
tutta la libera.

- Sintassi: `--kvex-comp-vram auto` (C API: `comp_vram_mib < 0`, sentinella
  -1.0). Valori numerici e 0 invariati (retrocompatibile).
- Risoluzione: alla prima compressione (dopo che pesi + CUDA graph sono gia'
  allocati, quindi la misura e' significativa) il manager misura la VRAM
  libera di OGNI device e dimensiona l'arena di ciascuno sulla sua libera:
  arena per (stream, tensor) = min(worst, (libera - 512 MiB) / (2 * n_stream)).
  La VRAM libera si puo' interrogare solo per il device corrente
  (CUDA 13 ha rimosso la variante driver per-device di cuMemGetInfo), quindi
  il device corrente viene commutato per device e ripristinato dopo; e' una
  misura one-shot di sola osservazione, non una selezione: l'op resta sul
  device scelto da ggml.
- Regione RAM pinned: dimensionata per l'overflow massimo, cioe' il device
  con l'arena piu' piccola: worst - min(arena) + chunk_bound + 16. Nessun
  evict.
- Riserva: 512 MiB per device (costante KVEX_VRAM_RESERVE), margine per le
  allocazioni transitorie post-load (attivazioni, draft eval); la memoria
  dei CUDA graph e' gia' riservata al momento della misura.
- Degradazione: device con libera < riserva -> arena 0, tutti i suoi chunk
  in RAM; il sizing della RAM lo copre (min_arena = 0 -> RAM = worst).
- Dev hook: l'env var KVEX_AUTO_FREE_MIB finge la VRAM libera misurata (MiB,
  per tutti i device), per forzare l'overflow in auto nei test.
- Nota: il valore del flag esplicito resta per device; "auto" e' l'unico modo
  per sfruttare split diseguali senza OOM.

Verifica:

- Unit test 10/10: auto con VRAM reale (arena = worst, RAM = 0, tutti i
  casi) e auto con KVEX_AUTO_FREE_MIB=520 (arena 4 MiB per (stream, tensor),
  overflow forzato in tutti i casi: blocchi misti, coda parziale,
  multistream, rewind). Matrice fissa invariata: 10/10 in tutte le 8
  combinazioni (F16/q8_0 x comp off/budget 0/budget 1 MiB, hd 128/256).
- E2E byte-identity: casi G/H `--kvex-comp-vram auto` byte-identici a comp
  ON e comp OFF su llama-dense e qwen2-dense (F16 e q8_0).

### 10.11 Bug: stato comp condiviso tra i layer (trovato e risolto)

Sintomo: output incoerente sul 27B (16 layer di full-attention) con
`--kv-host-attn --kvex-comp-kv`; senza comp l'output era coerente.

Causa: lo stato comp (`cs_k`/`cs_v`, arena VRAM per device, regione RAM
pinned) era per (cache, stream, tensor) e CONDIVISO da tutti i layer del
cache (`cs_k.resize(n_stream)` in `register_cache`). Il primo layer che
eseguiva `attn()` comprimeva i propri chunk; i layer successivi vedevano
`n_compressed == n_kv` (stesso vettore) e non comprimono;
`load_block_comp` leggeva i chunk del PRIMO layer dall'arena condivisa: 15
layer su 16 facevano attention sul KV del layer 3. I test unit precedenti
registravano sempre 1 layer per cache: il multilayer non era testato.
Il draft cache MTP (1 layer) non era affetto.

Riproduzione: caso unit `multilayer 3` (3 layer, K/V distinti per layer,
n_kv=1024, chunk 32) con `--comp`: layer 0 err 0.000002, layer 1 err
0.064137, layer 2 err 0.071622 -> FAIL 10/11. Senza comp: 11/11.

Fix (3 step, tutti opt-in e senza toccare il percorso non-comp):

1. Stato comp per (layer, stream, tensor): `layer_entry.lidx` (indice del
   layer nel cache); `cs_k/cs_v/ram_k/ram_v` di dimensione
   `n_layer * n_stream`, indice `lidx * n_stream + s_abs`; arena per
   (device, layer, stream); `register_cache` guadagna il parametro
   `n_layer` (llama-kv-cache.cpp passa `layers.size()`). Il budget
   `--kvex-comp-vram` e' ora diviso su tutti gli entry
   `(2 * n_layer * n_stream)`; in auto: arena per entry =
   min(worst, (libera - 512 MiB) / (2 * n_layer * n_stream)).
2. `comp_rewind` a prefisso: una truncation di n_kv (rollback MTP) non
   modifica i token [0, n_kv_new), quindi i chunk interi sotto il nuovo
   n_kv restano validi (offset/n_comp/tier del prefisso invariati,
   used_vram/used_ram ricalcolati sul prefisso, resto scartato). Senza
   questo, ogni rollback a 32K ricomprimeva tutto (~1-2 s, ~1/3 degli
   step con acceptance 0.5 e n_max 3).
3. Gate ctx_shift: `llama_kv_cache::get_can_shift()` restituisce false se
   il cache e' registrato col manager (kvex_cache_id >= 0): uno shift
   riscrive il prefisso sotto i chunk e il rewind a prefisso non potrebbe
   rilevarlo. Il server disinserisce da solo ctx_shift e cache_reuse
   quando can_shift e' false (warning nel log).

Invalidezze esplicite (necessarie per la correttezza del rewind a
prefisso): `kvex_kv_host_attn_reset(cache_id)` svuota tutto lo stato comp
del cache; viene chiamato da `llama_kv_cache::clear()` (reset di contesto)
e da `llama_kv_cache::seq_rm()` quando la rimozione parte dalla posizione 0
(seq intero rimosso: i token [0, ...) verranno riscritti). Le truncation di
coda (rollback MTP, restore di checkpoint) non notificano: il prefisso e'
intatto e il rewind lo sfrutta.

Impatto memoria 27B (ctx 32K, q8_0, 16 layer, worst 34.2 MiB per entry):
arena VRAM da ~68 MiB a ~1.1 GB per device nel worst case (16 layer x 2
tensors x 34.2 MiB); con auto e' min(worst, (libera-512)/32) per entry,
RAM = worst - arena + margine per entry.

Verifica:

- Unit test 11/11 (nuovo caso `multilayer 3` con 2 fasi di n_kv crescenti
  sullo stesso store: stato incrementale per layer; caso `rewind + reset`
  con truncation senza refill + reset con refill e n_kv invariato) in
  tutte le 12 combinazioni (F16/q8_0 x hd 128/256 x comp off/budget 0/
  budget 1 MiB/auto). RAM tier effettivamente esercitata con budget
  0.05/1 MiB (log: "RAM 269287713 B per entry" sul caso n_kv=131072).
- Smoke OK. E2E byte-identity: V (vanilla) == A (kv-host-attn) == B
  (comp) su llama-dense e qwen35-dense; suite e2e_comp 8/8 byte-identici.
- Gate: server con `--kv-host-attn --context-shift` logga "KV cache
  shifting is not supported for this context, disabling KV cache shifting".

## 11. Redesign memoria (Step 1) e pin piazzamento (Step 3)

### 11.1 Root cause: velocita' (CPU-bound) e OOM a 174K

Due problemi separati, entrambi emersi con il server reale 27B (ctx 174K,
q8_0, `--kv-host-attn --kvex-comp-kv --kvex-comp-vram auto`):

1. Velocita': 7 t/s con CPU al 90-99% (baseline vanilla: 15-20 t/s, CPU
   20-30%). Root cause: il nodo hook `GGML_OP_KV_HOST_ATTN` e' marcato
   `use_cuda_graph = false` nel backend CUDA (ggml-cuda.cu), quindi ogni
   ubatch lo esegue fuori dai CUDA graph: la decompressione e' un lancio
   manuale di ~1000 kernel nvCOMP + ~1000 H2D di chunk per step a ctx
   pieno, piu' i kernel FA. La CPU diventa il collo di bottiglia.
   Da risolvere nello Step 2 (kernel persistente + riattivazione CUDA
   graph).
2. OOM al load: `comp_dev_ensure` PRE-ALLOCAVA il worst case per
   (device, layer, stream, tensor): arene VRAM = (libera - 512 MiB)/32
   per entry + regione RAM pinned ~4.5 GB. Con il ctx a 174K il worst
   case per entry e' ~360 MiB: la pre-allocazione assorbiva tutta la
   VRAM residua e l'allocazione del buffer di compute (931127936 B)
   andava in OOM.

### 11.2 Step 1: pool espandibili, nessuna allocazione preventiva

Design (confermato dall'utente): niente allocazione preventiva; la RAM si
usa SOLO quando lo spazio VRAM e' finito; crescita "layer per layer".

- Pool espandibili per (device, entry) in VRAM e per (entry) in RAM
  pinned: `vram_pool`/`ram_pool` con slab da 256 MiB (VRAM) / 512 MiB
  (RAM), offset globali nel pool, risoluzione `slabs[off/slab_size] +
  off%slab_size`, allineamento 16 B per chunk (richiesto da nvCOMP).
- Capacita' per entry (cap): modalita' esplicita/0 invariata (budget
  diviso su tutti gli entry); in auto: cap per device =
  min(worst, (libera - riserva) / (2 * n_entry)). Riserva: 1 GiB per
  device (default, overridabile con l'env var KVEX_RESERVE_MIB al posto
  della costante 512 MiB). Il cap e' solo un limite: niente memoria fin
  al primo chunk.
- Routing per chunk: VRAM pool del device corrente primo; RAM pool
  (condiviso da tutti i device) quando il cap VRAM e' raggiunto o una
  slab VRAM non si alloca (flag `full` sticky). I due pool insieme
  coprono il worst case (+ margine per lo scarto ai confini slab):
  nessun evict, nessun token dropping.
- Scrittura RAM tier: `memcpy` host->host (niente DMA alla scrittura);
  l'H2D dei chunk RAM avviene solo alla lettura, come una run
  contigua su `ram_scratch` spezzata ai confini slab.
- Il chunk non puo' mai attraversare un confine slab: se non sta nel
  resto della slab corrente viene spostato a inizio della slab
  successiva (scarto < 1 chunk per attraversamento). Scoperto dai test:
  l'H2D di un chunk a cavallo della slab finiva in memoria non
  allocata (cudaErrorInvalidValue) e l'errore CUDA sticky propagava
  `nvcompErrorCudaError (1000)` ai decompress successivi.
- `comp_rewind`: il prefisso trattenuto resta nei pool; `used` di ogni
  pool viene ricalcolato alla fine dell'ultimo chunk trattenuto (lo
  spazio della coda scartata viene riusato). Assunzione documentata:
  piazzamento per layer stabile (curata dallo Step 3).
- `reset`: i pool si riusano da offset 0 (le slab restano allocate,
  `full` azzzerato).
- `shutdown`: libera slab VRAM per device + slab RAM pinned; fix leak
  pregresso di `ram_scratch` (mai liberata).

### 11.3 Step 3: pin del piazzamento dell'op hook

Problema: l'op hook non ha src di tipo weight, quindi il piazzamento del
scheduler non era vincolato al device dei pesi del layer: in pratica
cadrava sul primo backend (dev 0), mentre i layer del 27B sono distribuiti
sui 2 device. Conseguenze: staging/pool allocati solo su dev 0 (il log
dimostrava staging solo su device 0) e H2D da RAM pinned su PCIe x8
invece di x16.

Fix (src/llama-graph.cpp, nel blocco hook di `build_attn_mha`):
`kvex_pin_attn_backend` risale la catena dei producer di `q`
(prof. < 16, salta gli op view VIEW/RESHAPE/PERMUTE/TRANSPOSE, cerca il
primo src con buffer a uso WEIGHTS) e pinna il nodo hook al backend
quello che ha lo stesso device dei pesi (verificando
`ggml_backend_supports_op`), via
`ggml_backend_sched_set_tensor_backend`. Se sched e' nullptr (test
standalone) o il weight non si trova, il piazzamento resta quello del
scheduler.

Nota: il primo weight trovato nella catena e' il norm del layer (piu'
vicino a q), che il scheduler usa proprio per piazzare l'op: e' il
device su cui vive Q, dove l'hook deve stare.

Debug: riga `[KVEX] cache %d layer %d: first attn on device %d` per
(layer, device) nel manager (mask `seen_dev_mask`), per verificare il
piazzamento reale sul 27B.

Correzione (10-11): il trace seguiva solo i `src[]` dei nodi. In questo
modello il `q` al hook e' `permute(view_4d(rope(norm)))`, e view/permute/
reshape memorizzano la base in `view_src` con `src[]` vuoto (ggml.c,
`ggml_view_tensor`): il trace si fermava al primo view e non trovava mai il
weight (nessun pin, tutti gli hook su dev 0). Il trace ora segue `view_src`
quando non c'e' alcun src non-view. Verificato per lettura di ggml.c.

### 11.4 Verifica (locale, pre-server)

- Unit test: 10 run x 11/11 casi (matrice fissa + 2 run auto con i cap
  on-demand; il caso f16 n_kv=131072 con budget 0 forza 2 slab VRAM per
  entry e ha catturato il bug del confine slab).
- E2E byte-identity 8/8 su llama-dense (A-H, incluso overflow 0.05 MiB
  e auto F16/q8_0). Smoke OK.
- Da verificare sul server 27B: ctx 174K senza OOM, piazzamento per
  layer coerente (righe [KVEX] layer), coerenza output.
- Step 2 (a seguire, confermato): kernel persistente per (layer,
  stream), decompressione LZ4 in-kernel via nvCOMP, meta zero-copy
  pinned, split-KV/flash-decoding, riattivazione CUDA graph (~16 lanci
  per step invece di ~1000).

### 11.5 Pivot di design (confermato dall'utente, 10-11) e Fase 1: malloc a runtime, nessun cap

Obiettivo riformulato e confermato: long context (256K) su hardware
consumer (28 GB VRAM) senza offload su CPU. I layer restano sempre su
GPU; la KV e' compressa e dinamica; solo la parte che non sta in VRAM va
in RAM. Contesto = massimo del modello, non un valore pre-allocato.

Decisioni (confermate dall'utente):
- scartare lo store host da 6 GB (KV sempre in RAM): nuovo design = KV
  compressa in VRAM, overflow in RAM; la KV grezza non e' persistita in
  RAM (resto solo il ring transiente + il pool compresso).
- scelta VRAM/RAM per chunk: puro `cudaMalloc` a runtime, al fallimento
  il chunk va nella RAM pinned; nessun calcolo dello spazio disponibile,
  nessuna riserva.
- compressione abbinata al device dello storage: chunk in VRAM ->
  compressione GPU (nvCOMP); chunk in RAM -> compressione CPU (LZ4).
  Restano entrambe le dipendenze.
- scrittura KV a chunk append-only (32 token): un chunk compresso non si
  muove e non si ricomprime mai (niente free+remalloc del blocco intero
  a ogni token).
- la compressione risparmia VRAM, non compute: il costo per token e'
  ~vanilla + decompressione; la velocita' (15-20 t/s) viene dallo Step 2
  (CUDA graph), ortogonale allo storage.

Fasi (ordine confermato: 1 -> 2 -> 3 -> 4):
1. pool a runtime malloc, nessun cap pre-calcolato. [codice fatto, test GPU pendenti]
2. compressione abbinata al device (nvCOMP GPU per i chunk VRAM, LZ4 CPU
   per i chunk RAM). [codice fatto, test GPU pendenti]
3. via lo store host: il cache tensor k/v da [n_ctx] a ring
   [n_ubatch+32] (opt-in solo se kv_host_attn), il pool diventa lo
   storage persistente, shift/rewind su pool + ring. [codice fatto,
   test GPU pendenti]
4. Step 2: kernel persistente + CUDA graph.

Fase 1 (questo commit):
- rimosso `comp_caps_resolve` (misura della VRAM libera al primo
  compress), la riserva per device (1 GiB, KVEX_RESERVE_MIB) e il dev
  hook KVEX_AUTO_FREE_MIB.
- `--kvex-comp-vram`: > 0 continua a capare i pool per entry (budget
  diviso sugli entry); 0 (default) e `auto` = no cap: i pool crescono a
  runtime con cudaMalloc e al fallimento di una slab il chunk va nella
  RAM pinned (flag `full` sticky: append-only, una volta piena la VRAM
  resta piena).
- pool RAM senza cap (SIZE_MAX): assorbe l'overflow, slabs da 512 MiB.
- `worst_k/v` restano solo per la modalita' a cap esplicito.
- build green; test unit/e2e e server 27B da fare quando le GPU sono
  libere (il pin view_src va verificato sul piazzamento reale: atteso
  mix device 0/1 sulle righe "first attn").

Fase 2 (questo commit): compressione abbinata al device.

Il tier (VRAM/RAM) si decide PRIMA di comprimere, perché determina il
device che comprime. Il pool VRAM viene "probatto" con la dimensione
peggior-case del chunk (`nvcompBatchedLZ4CompressGetMaxOutputChunkSize`),
con un cursore virtuale che non commette nulla: lo split e' un prefixo
VRAM (i chunk che stanno nel pool) e un suffisso RAM. Il pool e'
append-only e il flag `full` e' sticky, quindi lo split e' stabile:
una volta passato a RAM, i chunk successivi restano in RAM.

- Prefixo VRAM: H2D dei raw chunk (contigui nello store), compressione
  batch nvCOMP sulla GPU (un lancio per sub-batch di max_chunks) in uno
  scratch device, D2H delle sole size+status (1 sync per sub-batch), poi
  `pool_append` alla dimensione REALE (senza gap: prenotare lo slot al
  bound sprecherebbe ~(rapporto di compressione) x raw, cancellando il
  risparmio) + D2D scratch->pool.
- Suffisso RAM: LZ4 CPU dallo store, `pool_append_ram` + memcpy host
  (path precedente, invariato).
- Se un `cudaMalloc` fallisce al momento dell'append reale (WDDM), il
  chunk gia' compresso sulla GPU degrada in RAM (D2H del compresso +
  append RAM): la correttezza non dipende dal successo del malloc.
- Scratch per device: d_comp_in (max_chunks x chunk_raw) + d_comp_out
  (max_chunks x max_out, slot allineati a 16 B) + temp compressione
  (query GetTempSize, 0 per LZ4). ~4 MiB per device per il 27B.
- I formati restano compatibili: nvCOMP-compress e CPU-LZ4-compress
  producono entrambi LZ4 block, e il path di decompressione (nvCOMP) li
  legge indistintamente.
- Build green; test unit/e2e e server 27B da fare quando le GPU sono
  libere (atteso: output byte-identico, mix VRAM/RAM visibile dai pool).

### 11.6 Fase 3: via lo store host, ring k/v sul device del layer

Con la comp attiva (kv_host_attn && kvex_comp_kv) il contesto completo
non vive piu' nello store k/v del cache: sta nei pool compressi (VRAM +
RAM). Lo store diventa un ring circolare in memoria device, sul buft del
device dello STESSO layer: tiene solo il working set (i token dell'ubatch
che set_rows sta scrivendo + la coda non ancora compressa, < 1 chunk).
Senza comp il ring non tiene il contesto intero, quindi il cache si
tiene lo store host completo (comportamento invariato).

- Scelte (confermate dall'utente): 1A ring sul buft del DEVICE del layer;
  2A ring_size = n_ubatch + max(cblk_k, cblk_v). 27B: n_ubatch 2048,
  cblk 32 (q8_0, block 1024) -> ring 2080 token, ~70 MB in VRAM per i
  16 layer attn.
- Tensori: k/v da [n_embd, kv_size, n_stream] a [n_embd, ring_size,
  n_stream] sul device del layer. set_input_k/v_idxs scrivono a
  idx = pos % ring_size (mappatura fisica); get_k/get_v/cpy_k/cpy_v
  usano la dimensione fisica (k->ne[1]); state_write/state_read_sinfo
  throw in ring mode (il ring non contiene il contesto completo).
- pick_cblk specchiato tra il gate del cache (llama side) e il manager:
  bpt = q8_0 ? elems/32*34 : elems*2, limit = 65536/bpt, cblk =
  divisore max di block <= limit. ring_size/ctx_size passano via
  register_cache; la sizing peggior-case del manager in ring mode viene
  da ctx_size (lo stride del ring e' troppo piccolo).
- Il manager legge dal ring: i raw chunk per la compressione sono D2D
  dal ring (il wrap si spezza in al piu' 2 segmenti fisici), la coda
  parziale (token piu' recenti, sempre nel ring perche' block <
  ring_size) e' D2D in load_block_comp, il tier RAM fa prima D2H del
  raw chunk su uno scratch host (h_raw) e poi LZ4 CPU. Il dump dev-only
  (KVEX_DUMP_KV) e' saltato in ring mode (non c'e' il contesto intero).
- Overwrite-safe: live nel ring = coda (< cblk) + write ubatch
  (<= n_ubatch) < ring_size; il chunk in compressione e la coda sono
  fisicamente disgiunti dalla regione di write, nessun hazard nemmeno
  con le copie async.
- Guard grafico: un cache ring registrato con una configurazione che
  non e' plain causal FA abortisce (il fallback FA non puo' leggere il
  contesto completo dal ring); lo store host mantiene il fallback FA.
- Shift disabilitato (get_can_shift false); rewind/reset toccano solo lo
  stato compresso (chunk + pool), mai lo store: verificato corretto in
  ring mode, nessun codice nuovo.
- q8_0 ring: set_rows ri-quantizza F32->q8_0 in GPU (la fusione rope e'
  esclusa per dst quantizzati); i byte del ring possono differire
  leggermente dalla quant CPU. La byte-identity e' richiesta solo con la
  feature off.
- In due commit: il lato llama + API (con ring off, ring_supported
  false) e il manager che legge dal ring (flip di ring_supported a
  true). Build green; test unit/e2e e server 27B (174K/256K) da fare
  quando le GPU sono libere.

### 11.7 OOM nvCOMP (hang MTP) e tier VRAM su CUDA memory pool

**Hang al 23% con MTP (risolto).** MTP crea una seconda cache KV
(draft/nextn): due pool per device. Con poca VRAM libera nvCOMP
fallisce (status 1000, errore CUDA sticky) e il manager tornava
`false` PRIMA di pool_append: il pool non diventava mai full e il loop
di compressione ritentava lo stesso chunk all'infinito (il hook e'
void, ignora il ritorno). Fix: al fallimento si disabilita la
compressione GPU del device (flag per-device, condiviso tra le cache
del processo), si pulisce l'errore sticky e si fa stream sync, e la
batch corrente + il resto si comprimono con LZ4 CPU (tier RAM). La
decompressione pulisce lo sticky e ritenta una volta. Dopo la prima
riga di fallback il loop `nvCOMP error 1000` sparisce.

**Tier VRAM su CUDA memory pool (decisa dall'utente).** Le slab
`cudaMalloc` da 256 MiB fallivano subito sul device 1 (VRAM libera <
256 MiB dopo il load dei weights) -> device 1 tutto in RAM-tier, H2D
lineare per step. Nuovo design (2 pool, uno per device):

- `cudaMemPoolCreate` per device (`allocType=Pinned`,
  `location={Device, dev}`); un chunk = un
  `cudaMallocFromPoolAsync` a dimensione esatta (niente granularita' di
  slab), `cudaFreeAsync` al free (non `cudaFree`: bug di tracking
  noto sul pool).
- Release threshold = UINT64_MAX (il default 0 rilascia la memoria
  all'OS alla sync): i chunk liberati al rewind restano nel pool e
  sono riusati dal prossimo chunk.
- Cap per entry sull'host (contatore `used`, inc al alloc, dec al
  free); auto (cap = SIZE_MAX) cresce fino a OOM del device, poi flag
  `pool_exhausted` -> i chunk vanno in RAM-tier, nessun retry
  fallente fino a un free o un reset.
- Chunk demossa VRAM->RAM: e' gia' compressa in GPU, si fa solo il D2H
  dei byte compressi.
- `comp_rewind` (backtracking MTP) e `reset` liberano i chunk STALE
  (mai i live) con `cudaFreeAsync` stream-ordered (il free atterra
  dopo l'ultimo kernel che li ha letti); `off` del chunk tiene il
  puntatore device (tier 0) o l'offset RAM (tier 1).
- Il probe della VRAM prefix e' la somma peggior-case dei chunk (il
  pool alloca l'esatto, niente allineamento a slab); il cap e
  l'exhaustion si applicano esattamente all'alloc.

**Tier RAM: slab adattive.** `cudaHostAlloc(S)` fallita -> riprova S/2
fino al pavimento max(nb, 1 MiB); le slab non sono uniformi
(ognuna tiene base/size/off0), il resolve e' a ricerca binaria,
l'H2D del range RAM in load_block_comp si spezza ai confini reali
delle slab.

**Scartate** (discusse con l'utente): alloc per-elemento esatta (no
realloc in-place su GPU -> copie O(n^2); cudaMalloc per chunk lenti e
frammentanti su WDDM), kernel atomic-append (il produttore e' l'host
seriale con le dimensioni note: l'atomico richiederebbe readback D2H +
sync), demotion di chunk live (nell'attention full ogni chunk e' letta
ad ogni step: il costo H2D dipende da quanti chunk sono in RAM, non
da quali).

In due commit: il fix OOM nvCOMP (gia' testato, hang risolto) e il
pool CUDA. Build green. Test da fare: unit/e2e comp, server 27B 256K
con e senza MTP. Attesa: i due device usano la VRAM residua invece di
andare tutti in RAM-tier.

---

## 12. Step 2: KV materializzata + flash attention nativa (mat path)

### 12.1 Design

Obiettivo: prefill al costo della KV in VRAM (flash attention nativa
del backend) invece del custom op di streaming (decompressione +
dequantizzazione + attention blocco per blocco, che collassa da 282 a
67 t/s su 20k).

**Stage 1: op GGML_OP_KV_HOST_ATTN_FILL.**
- src[0] = q (layout FA [head_dim, n_q, n_head, n_stream]),
  src[1] = k_mat, src[2] = v_mat, op_params[0] = handle del layer
- i buffer k/v mat sono tensori di grafo sul device, layout k della FA:
  [head_dim, n_head_kv, kv_size, n_stream]
- handler: per ogni stream dell'ubatch compressione dei token nuovi nel
  pool + decompressione dell'intero contesto nel buffer (1 chiamata
  nvCOMP per i chunk completi + copia grezza della coda parziale); la
  flash attention nativa che segue nel grafo legge il buffer
- l'op non ha pesi propri, il scheduler non sa piazzarlo: pinned sul
  device dei pesi Q (camminata lungo la catena dei producer)

**Stage 2: buffer condivisi per (cache, device).**
- una coppia K/V per (cache, device), condivisa da tutti i layer attn
  del device: il fill del layer L scrive nello slice dei suoi stream
  (offset st*stream_bytes), la FA di L lo legge, il fill di L+1
  sovrascrive dopo la FA di L (l'ordine del grafo e' l'ordine di
  esecuzione: fill_{L+1} dipende da q_{L+1}, che dipende dalla FA di L)
- allocati nel costruttore della cache: context ggml con no_alloc,
  buffer device allocato a parte; i tensori hanno gia' data/buffer, il
  graph allocator li salta
- gating in build_attn_mha: kvex_comp_kv && kvex_mat_streams > 0 &&
  kq_mask != null && n_stream <= kvex_mat_streams && tensori
  materializzati disponibili; altrimenti fallback graceful al custom op
- n_kv del view FA = kq_mask->ne[0] (il padded della mask), NON il
  view ring-clamped di k/v (che tiene solo i 544 token del ring)
- CLI --kvex-mat-streams N (default 0 = spento); la cache draft (MTP)
  ha i suoi buffer propri

### 12.2 Bug: ggml_init_params con mem_size=0 (12-11)

Il blocco del buffer mat in llama-kv-cache.cpp inizializzava il
context ggml con i parametri sbagliati: la struct e'
{mem_size, mem_buffer, no_alloc}; con mem_size=0 il pool interno
era di 16 byte e i metadati del primo tensore (368 B = 352 tensor +
16 object) non ci stavano -> GGML_ASSERT "needed 368, available 16".
Build verde (l'errore e' a runtime, nel path mai coperto dai test).
Fix: mem_size = 2 * ggml_tensor_overhead() (pattern gia' usato nel
file).

### 12.3 Linee di evidenza nel log

Il log del server e' filtrato (restano solo le righe [KVEX] raw e
slot/srv), quindi le evidenze del mat path sono stampate con
fprintf(stderr, "[KVEX] ..."):
- al boot, per (cache, device):
  [KVEX] CUDA0: materialized KV buffer 180.63 MiB + 180.63 MiB
  (1 streams x 174080 ctx, q8_0 K / q8_0 V, 10 layers)
- al primo build del grafo:
  [KVEX] host-resident KV streaming attention is active
  poi [KVEX] mat path active: native flash attention over the
  materialized KV buffer (1 streams, 174080 ctx) oppure
  [KVEX] custom streaming attention path (no materialized KV buffer)
  (fallback)
- al primo forward, per layer (16 righe, una per layer attn, mostrano
  il device di esecuzione):
  [KVEX] cache 0 layer L: first mat fill on device N
- ogni 32 forward:
  [KVEX] anchor (last 32 fwd, dev N): ctx=... host=...ms gpu=...ms per
  layer (x16 layers) vram_chunks=... ram_chunks=...
  l'anchor e' stato portato anche nel fill; nel mat path misura solo
  compressione + decompressione (non la FA nativa), quindi il numero
  non e' confrontabile con quello del custom op (che include la FA)

### 12.4 Numeri A/B prefill (12-11, Q4_K_XL, -c 174000, MTP off)

Path mat (--kvex-mat-streams 1):
  2048: 580.75 / 8192: 644.92 / 15478: 627.20 / 43230: 529.48 t/s
  pendenza 8k->43k: -18%

Path custom (sessione precedente, senza --kvex-mat-streams):
  2048: 282.66 / 4096: 197.66 / 6144: 144.65 / 8192: 114.97 /
  15478: 67.97 t/s
  pendenza: -76% (282 -> 67)

Obiettivo del step 2 raggiunto: pendenza appiattita. Residuo della
pendenza: il fill ri-decompresse l'intero contesto per layer per
ubatch (O(ctx)); il fill incrementale (O(ubatch)) e' la fase 4.

Run 12-11 (IQ4_XS, MTP on, stesso -c 174000, prompt 87k token):
  picco 658.57 a 8.8k, 416.97 a 86934 token (crash sull'ultimo ubatch,
  vedi 12.6). pendenza 8k->43k: -19% (coerente con Q4_K_XL). mat path
  confermato attivo da tutte le linee di evidenza (12.3), incluso il
  draft MTP (buffer mat f16, 340 MiB x2 su dev1).

### 12.5 Note e aperti

- dev1 a 0 MiB liberi al boot (con MTP) e' by design: pesi blk 38-64 +
  ring + 2x buffer mat (main+draft) + graph buffer = ~11.5/12 GB;
  senza MTP restano ~1.9 GB. Su dev1 i chunk compressi vanno subito in
  RAM (VRAM finita = condizione di spec); su dev0 (4.8 GB liberi)
  restano in VRAM
- buffer mat a 174080 ctx, 1 stream, q8_0: 174080 x 1088 B = ~180 MiB
  per tensore, ~361 MiB per (cache, device) K+V
- il fill op disabilita la CUDA graph capture dell'intero grafo (hook
  di esclusione in ggml-cuda.cu)
- Aperti: parallel>1 (5 t/s a 40 slot) in attesa del log con
  diagnostiche (pool exhaustion, VRAM free, anchor); fase 4 (fill
  incrementale, skip H2D steady-state, CUDA graph)

### 12.6 Crash sul confine VRAM->RAM (12-11, IQ4_XS + MTP) e fix

Diagnosi. Nel run di 12.4 (IQ4_XS, MTP on) il pool di dev1 si e'
esaurito a ~80.8k ctx (cache main q8_0 e draft f16); il tier RAM e'
partito come da spec. Sul ultimo ubatch (86934 token) il fill del
draft e' fallito: "RAM-tier scratch alloc failed (13095618 bytes)".
13095618 / 65790 = 199 = numero di chunk RAM (f16, bound 65790 B) del
tensore: lo scratch device mat_ram_scratch era reallocated grow-only
(cudaFree + cudaMalloc alla misura dell'intero range RAM), e a 0 MiB
liberi l'alloc falliva. L'op falliva lasciando un errore CUDA sticky:
il backend (ggml_cuda_compute_forward) lo leggeva dopo l'op con
cudaGetLastError() e CUDA_CHECK abortiva il processo.

Fix. mat_ram_scratch e' ora a dimensione fissa: MAT_RAM_BATCH (128
chunk) x chunk_bound, allocata una sola volta in fill_scratch_ensure
(primo fill, quando il device ha ancora VRAM libera). Nessuna alloc
device in corso d'opera. mat_fill_tensor fa lo staging del range RAM a
batches: per batch H2D del sotto-range RAM (spezzato ai confini slab)
+ H2D delle array nvCOMP all'indice chunk globale + decompress del
batch (status allo stesso offset in d_fill_status); lo status check
resta un unico D2H + sync a fine fill. Le array mantengono l'indice
globale, quindi la semantica del fill steady-state (no rebuild) e'
inalterata. Rimosso il meccanismo di gen (mat_ram_scratch_gen /
fill_ram_gen), valido solo con il realloc grow-only. Dimensioni dello
scratch: ~4.3 MiB (q8_0) / ~8.0 MiB (f16) per (cache, device).

Verifica. Nuovo caso fill n_kv=8192 in kvex-host-attn-test (256
chunk = 2 batch H2D): --comp --q8 (tutto in VRAM) 16/16 PASS;
--comp --q8 --comp-vram 1 (cap 512 KiB/entry, maggioranza dei chunk in
RAM) 16/16 PASS, byte-identico.

Nota. L'anchor ram_chunks conta solo i layer della cache 0 (main); i
chunk RAM del draft (cache 1) non ci compaiono.

### 12.7 Step A: il draft KV eredita il tipo del target

Problema. Il contesto draft (MTP) allocava la sua KV col tipo default
f16 anche quando il target girava q8_0: i buffer mat del draft su
dev1 erano 340 MiB x2 contro i 180.62 MiB del q8_0 (12.4).

Fix. common/speculative.cpp,
common_base_params_to_speculative: il tipo KV del draft segue quello
del target a meno che l'utente lo abbia imposto esplicitamente
(-ctkd/-ctvd, flag cache_type_k_set/cache_type_v_set gia' presenti);
la struct draft viene messa in sync per i log di trace.

MTP lossless: inalterato. Il draft propone, il target decide
(common/speculative.cpp, draft()); il tipo KV del draft cambia solo
la memoria, non la correttezza.

Esito nel run utente (12-11, IQ4_XS, MTP on): buffer mat draft
q8_0, 180.62 MiB/tensore come la main.

### 12.8 Step B: blk MTP + output sul device con piu' VRAM libera

Problema. Il blocco MTP (blk 64) e il layer di output venivano
piazzati dallo split layer standard: su dev1, gia' pieno di pesi +
ring + buffer mat, il contesto MTP e i suoi buffer non trovavano
spazio.

Fix. src/llama-model.cpp, load_tensors: nei modelli MTP
(n_layer_nextn > 0, senza router layer, blk nel range GPU) i layer
del blocco MTP e il layer di output vanno sul device con piu' VRAM
libera al momento del load; la KV cache e i buffer Kvex seguono il
device dei layer (pin per dev_layer).

Evidenza nel log: "MTP block and output layer assigned to device
X (N MiB free)".

Numeri run A+B (IQ4_XS, MTP on, -c 174000): attn main 9 layer su
dev0 / 7 su dev1; buffer mat 180.62 MiB/tensore q8_0 (ctx 174000);
decode ~28-29 t/s; run green 100k+ token.

### 12.9 Coerenza: test frogger (esito accettato)

Test: gioco frogger in HTML, prompt lungo, la rana muore sul
secondo tronco.

Diagnosi: meccanica del gioco, non bug del pipeline. Riga 9 del log:
velocita' 38.4 px/s, dir -1, grid snap; l'annegamento non scrive
niente nel log (by design). Il comportamento generato e' coerente
con le regole del gioco; la morte e' un bug di generazione del
modello 27B, non dell'inferenza Kvex.

Esito: diagnosi accettata dall'utente. I test di coerenza
aggiuntivi (modello diverso, temperatura, reasoning, quant, XL)
restano in backlog, da fare in seguito.

### 12.10 Step C: buffer mat dinamico (--kvex-mat-init)

Obiettivo: non riservare il buffer mat a full ctx al boot (180.62
MiB/tensore q8_0, ~361 MiB per (cache, device) K+V); partire
piccolo e far crescere il buffer col contesto.

CLI: --kvex-mat-init N (default 0 = full ctx, comportamento
attuale; il default resta byte-identico, nessun grow possibile perche'
n_needed <= full ctx sempre).

C1 (init). Il buffer mat viene allocato con
min(N, kv_size) token. Con N=1024 e q8_0: ~1.06 MiB/tensore al boot
contro 180.62.

C2 (grow). In build_attn_mha (blocco KVEX), prima della creazione
dei view: se il target di grow (vedi sotto) supera k_b->ne[2]
allora llama_kv_cache::kvex_mat_grow:
- sync del sched: il compute in flight dell'ubatch precedente puo'
  ancora leggere il buffer vecchio (graph_compute e' async; il
  handler del fill legge src->data a compute time, puntatori
  congelati al submit)
- alloc del nuovo buffer: min(max(2x cur, n_needed), full ctx)
- re-point in place del tensore (ne[2], nb[3], data, buffer), free
  dell'vecchio. Il buffer e' SCRATCH: il fill op lo riscrive a ogni
  ubatch, nessun data migration
- il manager (kv_stream_manager) tiene i puntatori ai tensori:
  vede il re-point automaticamente, nessun re-set
- grow fallito (OOM): flag kvex_mat_grow_failed sulla cache, mat
  path disabilitato per il resto della run, fallback al custom
  streaming path (1 error log, nessun retry)

n_needed = kq_mask->ne[0] = contesto pieno padded a 256. Anche in
modalita' ring il conteggio e' il contesto pieno: v_cells e'
dimensionato a full ctx, il ring (544) clampa solo i tensori k/v
fisici; il fill scrive l'intero contesto dal pool
(c.n_kv per stream = used_max_p1).

Revert del "grow cap" (13-11): la prima versione capiva il target
di grow a used + n_ubatch (contesto realmente in cache) per
evitare un grow immediato al boot. Crash: il sizing build (mask a
full ctx, usato al boot per dimensionare i buffer di compute)
costruisce i view FA con n_kv = full ctx, e ggml_view_impl
asserisce che il view stia nel tensore base (GGML_ASSERT
ggml.c:1820). Il grow-to-full-ctx al boot e' LOAD-BEARING.

Conseguenza: con --kvex-mat-init 1024 il primo sizing build
(al boot) fa un grow 1024 -> full ctx in un solo passo (max(2x
cur, n_needed) capped a kv_size): nessun risparmio VRAM al boot
(l'avvantaggio era illusorio), solo il costo dell'alloc doppia
transitoria. Decisione pendente: rollback di C1+C2 come
cleanup, mantenendo il fix 12.11.

Evidenza nel log:
- al boot: "materialized KV buffer  1.06 MiB +  1.06 MiB
  (1 streams x 1024 ctx (grows on demand), q8_0 K / q8_0 V, N
  layers)"
- al primo sizing build: "materialized KV buffer grew 1024 ->
  174080 tokens (180.62 MiB + 180.62 MiB, 1 streams)"
- grow fallito: error log + "staying on the streaming path"

### 12.11 Bug Step C: cast di mctx invalido sui modelli hybrid (fix)

Sintomo (run 13-11, IQ4_XS, senza -c): la cache main (hybrid, 16 attn
+ 48 SSM) restava sul custom streaming path (tg collasso 18.6 -> 14
t/s, gpu per layer in crescita O(ctx): 2 -> 8 ms), mentre il draft
MTP (kv cache piana) usava il mat path. Nel log: tutti i layer della
main a "first attn on device", nessun "first mat fill" su cache 0.

Causa: il check di grow aggiunto in Step C in build_attn_mha faceva
`static_cast<const llama_kv_cache_context *>(mctx)`. Su un modello
hybrid, pero', mctx (llm_graph_context::mctx = params.mctx) e' la
`llama_memory_hybrid_context`, una classe a se' (tiene ctx_attn come
membro, non e' derivata da llama_kv_cache_context). Il cast e'
invalido: `kvex_mat_path_disabled()` leggeva kvex_mat_grow_failed
all'offset sbagliato, cioe' heap garbage oltre l'oggetto; in quella
run il valore letto era non-zero, mat path disabilitato in
permanente sulla main. Sul draft (kv cache piana, mctx giusto) il
cast era valido e il mat path funzionava.

Fix: la cache si registra da se' al manager. Nel costruttore di
llama_kv_cache (dopo register_layer) ora chiama
`kvex_kv_host_attn_set_cache_obj(kvex_cache_id, this)`; il manager
tiene il puntatore opaco per cache (cache_entry.cache_obj) e lo
espone con `kvex_kv_host_attn_cache_obj(handle)`. Il grafo lo
riscolve dal handle e fa `static_cast<llama_kv_cache *>`: il
puntatore e' quello che la cache stessa ha registrato, cast sicuro
per qualsiasi tipo di memoria (hybrid, piana, ...). Nel grafo:
`!kv` (puntatore nullo) disabilita il mat path come fail-safe.

File: src/kvex/kvex-api.h (2 funzioni), src/kvex/kvex-api.cpp,
src/kvex/kv_stream_manager.h/.cu (campo + 2 metodi),
src/llama-kv-cache.cpp (set_cache_obj nel costruttore),
src/llama-graph.cpp (risoluzione via handle al posto del cast di
mctx).

Verifica: build verde, kvex-host-attn-test 11/11 PASS, smoke OK.
In attesa della conferma nel log del server: "mat path active"
anche su cache 0 (main), tg di decode ~28-29 t/s.

### 12.12 Raw pool: isolamento del costo della compressione

Obiettivo: separare il costo della compressione/decompressione
dal costo del meccanismo (pool + ring + mat path + FA). Con
--kvex-mat-streams N e senza --kvex-comp-kv il sistema va in
modalita' "raw pool": meccanismo identico, dati in copia raw
(invece di compressi). A/B: stesso comando e stesso contesto;
differenza raw vs comp = costo della sola compressione (il raw
muove piu' byte del comp: e' parte della misura). Attenzione:
il pool raw occupa ~2x la VRAM del pool comp (1088 B/tok q8_0
vs LZ4 ~metà) -> OOM piu' probabile in raw, by design.

Motivazione: la run comp a 68K (13-11) dava tg 6.57 t/s con
pool tutto VRAM (vram_chunks=68576, ram_chunks=0): il tiering
non spiega il collasso. Senza i 2 flag il sistema va sul custom
streaming path (molto lento: prompt 305 -> 140 t/s), quindi
serviva un A/B con stesso meccanismo e dati non compressi.

Meccanismo (i rami raw specchiano 1:1 i rami comp, nessuna
ottimizzazione):
- write (comp_stream_compress): stesso staging su d_comp_in,
  stesso probe (max_out = chunk_raw), stesso tiering (vram_alloc
  fallito -> D2H + RAM). Prefix VRAM: staging D2D + append del
  chunk staged (nessun nvCOMP compress). Suffix RAM: copia raw
  in RAM (nessun LZ4); ring -> D2H su h_raw poi copia
- fill (mat_fill_tensor): stesso staging RAM su mat_ram_scratch,
  stesso array puntatori, stesso batching; al posto del nvCOMP
  decompress il kernel gather kvex_raw_gather_kernel (one
  launch per batch, scattered -> contiguous, mirror fedele del
  batched nvCOMP); tail identico (D2D dal ring)
- custom streaming path (fallback) ROTTO in raw: lo store e' il
  ring e load_block_comp richiede nvCOMP; il grafo abortisce
  loud (GGML_ABORT in build_attn_mha: ring + !comp + mat non OK)
  invece di corrompere in silenzio

Gating (feature off di default, flusso comp intatto):
- pool_mode() = comp || mat_streams > 0: register_cache
- ring: kvex_comp_kv || kvex_mat_streams > 0
- buffer mat: kvex_mat_streams > 0 (prima serviva comp)
- fill_mat / fill_mat_ptrs / mat_layout / mat_ptr: mat_streams
  > 0 (prima serviva comp)
- anchor di fill_mat_ptrs: incondizionale (cache 0, lidx 0);
  anchor di attn(): invariato (params.comp, solo custom path)
- h_comp/h_raw sempre allocati; array host nvCOMP + workspaces
  solo comp; d_comp_in + mat_ram_scratch sempre (raw li usa
  come staging)
- test: flag --raw su kvex-host-attn-test (esclusivo con
  --comp); fill cases gated su (comp || raw)

Test (13-11, standalone GPU):
- --comp --q8: 18/18 PASS (path compresso intatto)
- --comp: 18/18 PASS
- --raw --q8: 18/18 PASS (fill 64k + fill ring byte-exact)
- --raw: 18/18 PASS
- smoke: OK

Numeri server A/B: da raccogliere (stesso prompt 68K, comp vs
raw senza i 2 flag).
