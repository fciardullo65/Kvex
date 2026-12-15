# KVEX T1 - CHECKPOINT STRUMENTAZIONE BYTE

> Memoria di stato del lavoro T1 (byte/alloc instrumentation + misure fisiche).
> Specifica di riferimento congelata: `docs/KVEX_SPEC_CONGELATA.md` (task T1, gate A1-A5).
> Ultimo aggiornamento: 2026-12-09 (Run 4: BASELINE T1 COMPLETA, token_count =
> 435, modello O(ctx) confermato al 96.6%. Prossimo: T4 pool-direct).

## Scopo T1

Contatori byte per classe/direzione/token + peak di allocazione (VRAM per device, RAM)
+ baseline byte del path streaming corrente da confrontare col design pool-direct (T4).
Deliverable: `bytes.json` (run decode) + `alloc.json` + `hw.json` (misure fisiche, in
parte parked: script `tools/measure_pcie.py`, va sistemato solo se l'utente lo chiede).

## Fatto (build verde, non committato)

1. **Contatore** `src/kvex/kvex_byte_counter.h`: tipo header-only.
   - classi: hidden, partial, q_replica, kv_pool, metadata, weight, migration, other
   - direzioni: h2d, d2h, p2p, d2d (d2d same-device escluso da `pcie_bytes()`)
   - alloc current/peak per tier {vram0, vram1, ram}; `to_json()`; NO structured
     bindings (nvcc compila i .cu senza C++17 esplicito: error C3493 altrimenti).
2. **Hook manager** `src/kvex/kv_stream_manager.cu`: helper `kvex_counted_copy()`;
   30 siti `cudaMemcpyAsync` taggati (16 KV_POOL, 14 METADATA); 3 hook `track_alloc`
   in vram_alloc/vram_free/pool_append_ram.
3. **Hook backend** `ggml/src/ggml-cuda/ggml-cuda.cu`: 13 chokepoint PCIe (buffer
   set/get/copy, incl. `cudaMemcpy2DAsync` e `cudaMemcpyPeerAsync`) classe HIDDEN;
   include dir del contatore in `ggml/src/ggml-cuda/CMakeLists.txt:136`.
4. **API + dump** `src/kvex/kvex-api.h/.cpp`: `kvex_byte_counter_reset()` /
   `kvex_byte_counter_dump(path)`; env `KVEX_COUNT_FILE`: reset a init della KV cache
   (dopo il load pesi, quindi i 16.3 GB di weight H2D sono esclusi) + dump JSON in
   `atexit` (static function + static path: i lambda non sono convertibili in
   function pointer per atexit).
5. **Crash llama-cli risolto**: building target `llama` ricompila solo le librerie;
   `llama-cli-impl.dll` stale (ABI vecchio) -> 0xC0000005 in ucrtbase prima di ogni
   log. Fix: buildere anche il target `llama-cli`. `--version` ora esce 0.

## Difetto: istanza per-DLL (FIXATO e verificato il 2026-12-09)

`get_byte_counter()` era una function-local static nell'header: UNA ISTANZA PER DLL.
`ggml-cuda.dll` (byte HIDDEN) e `llama-kvex.dll` (KV_POOL/METADATA/alloc) avevano
contatori separati; il dump atexit (lato llama-kvex) vedeva meta' dei byte.

**Fix (scelto): istanza unica possessrice = ggml-base.** Analisi dipendenze:
- `ggml-cuda.dll` linka `ggml-base` PRIVATE (`ggml/src/CMakeLists.txt:399`)
- `llama-kvex.dll` linka `ggml` (`src/kvex/CMakeLists.txt:58`) -> `ggml-base` PUBLIC
- ggml-cuda NON puo' linkare llama-kvex (inversione di layering/circolare)
- ggml-base e' l'unica lib shared che entrambi gia' linkano

Implementazione:
- `src/kvex/kvex_count.cpp` (nuovo, compilato dentro ggml-base): definisce
  `kvex::kvex_byte_counter()` con `GGML_API` (dllexport lato ggml-base via
  GGML_BUILD, dllimport lato consumer via GGML_SHARED - stessa macro di ggml.h).
- `kvex_byte_counter.h`: `get_byte_counter()` delega all'export; il tipo resta
  header-only (stessa definizione ODR nei due DLL).
- `ggml/src/CMakeLists.txt`: `target_sources` + `target_include_directories` per
  ggml-base puntano a `src/kvex/` (pattern identico a ggml-cuda CMakeLists:136).

Verifica (dumpbin, 2026-12-09):
- `ggml-base.dll` ESPORTA `?kvex_byte_counter@kvex@@YAAEAVByteCounter@1@XZ`
- `ggml-cuda.dll` e `llama-kvex.dll` lo IMPORTANO (stesso simbolo, ordinal 2)
- istanza unica condivisa: i byte HIDDEN (ggml-cuda) e KV_POOL/METADATA/alloc
  (llama-kvex) finiscono nello stesso contatore, visto dal dump atexit.

**TRAPPOLA BUILD (importante)**: i file `.deps` generati da nvcc per
`ggml-cuda.cu` e `kv_stream_manager.cu` NON tracciano `kvex_byte_counter.h`
(l'include arriva da una include-dir aggiunta dal fork; lo scan nvcc non l'ha
registrato). Conseguenza: modificare l'header NON triggera la ricompilazione di
quei due file (il primo build dopo la modifica li ha saltati: ggml-cuda.dll e
llama-kvex.dll linkavano obj del 2/12 con l'istanza vecchia). Workaround: dopo
ogni modifica a `kvex_byte_counter.h`, toccare i sorgenti (o cancellare gli obj)
e ricompilare:
```powershell
$now = Get-Date
(Get-Item ggml\src\ggml-cuda\ggml-cuda.cu).LastWriteTime = $now
(Get-Item src\kvex\kv_stream_manager.cu).LastWriteTime = $now
cmake --build build --target llama llama-cli --config Release
```
Verifica obbligatoria dopo il rebuild: `dumpbin /imports` di ggml-cuda.dll e
llama-kvex.dll deve mostrare `kvex_byte_counter`.

## Da fare

1. [x] specifica congelata salvata in `docs/KVEX_SPEC_CONGELATA.md`
2. [x] questo checkpoint
3. [x] fix contatore condiviso (sopra), verificato con dumpbin
4. [x] rebuild (2026-12-09): `llama` + `llama-cli` verdi; harness `step4_dump`
       ricompilato, SHA256 llama.dll build == harness (237A157D...);
       tier tests: 267 check, 0 fallimenti; `llama-cli.exe --version` exit 0
5. [x] run baseline - **LO ESEGUIE L'UTENTE** (GPU condivise col server Qwen;
       l'agente NON avvia inference GPU). Run 1 2026-12-09: contaminato (fit on).
       Run 2 2026-12-09 con `--fit off`: PULITO (vedi "Run 2 baseline" sotto).
6. [x] analisi JSON vs attese T1 (sotto)

## Analisi attesi (quando arriva il JSON)

- `bytes_per_class.kv_pool`: atteso ~ `512 tok x 16 layer x 2176 B x C_medio`
  (ordine ~29 GB con ctx medio ~16k): e' il numero che T4 deve azzerare (gate A2).
- `metadata`: verificare il sospetto documentato "768 call/token"
  (`docs/KVEX_ARCHITECTURE.md`).
- `alloc.*.peak`: pool ~1.07 GB a 16k q8_0 + work buffers, vs gate A1.
- `pcie_bytes` totale: baseline da battere dopo T4.
- `token_count`: resta 0 - nessun hook per-step pulito (`update_state` non e'
  chiamato dal lato llama); N token si ricava dalle righe di log
  `prompt eval`/`eval` del run. `increment_token()` resta inattivo.
- accoppiare sempre le righe di log prefill/eval t/s col JSON.

## Run 2 baseline (2026-12-09, `--fit off`): PULITO

Comando con `--fit off` (vedi "Comando baseline" sotto). JSON:
`D:\Temp\opencode\kvex_bytes_27b_baseline.json`. Prestazioni: prompt 114.8 t/s,
gen 9.2 t/s (storia completa, "Manager shut down" logged).

Valori misurati (total = 4582573456 B = 4.27 GiB):

| classe | h2d | d2h | p2p | quota |
|---|---|---|---|---|
| kv_pool | 3183157248 (2.96 GiB) | - | - | 69.5% |
| hidden | 292169104 (278.6 MB) | 888172544 (847 MB) | 219074560 (209 MB) | 30.5% |
| alloc peak | vram0=0, vram1=0, ram=0 | | | |

Verifica: 292169104 + 888172544 + 219074560 + 3183157248 = 4582573456 = total. OK.

Conclusioni T1:
- **`kv_pool.h2d` = 2.96 GiB e' la metrica chiave**: 69.5% del traffico PCIe,
  riproducibile tra run 1 e run 2 (stesso valore esatto). E' il numero che T4
  (pool-direct) deve azzerare (gate A2).
- **`hidden.h2d` ora pulito** (278.6 MB = solo runtime: embedding input + buffer
  di calcolo), non piu' contaminato dai pesi (run 1: 16.77 GB).
- **`hidden.d2h` = 847 MB** (>19%): logit/sampling di ritorno, invariato tra i run.
- **`hidden.p2p` = 209 MB** (4.8%): P2P tra le 2 GPU. La spec diceva "P2P expected
  unsupported": se il driver emula il P2P via host, il PCIe reale sarebbe ~2x
  (H2D+D2H) ma il contatore lo registra come P2P. Da verificare se serve.
- **`alloc.peak` = 0**: confermato atteso nel path raw streaming (staging via
  `cudaMalloc` diretto kv_stream_manager.cu:1912 non tracciato; pool VRAM/RAM
  `vram_alloc`/`pool_append_ram` non usate in questa modalita' - il log conferma
  "no materialized KV buffer"). Le pool servono solo alle modalita' compressa/
  materializzata.
- **`token_count` = 0**: by design; N token si ricava dal log (prompt 114.8 t/s,
  gen 9.2 t/s). `increment_token()` resta inattivo.
- Le classi `metadata`/`partial`/`q_replica`/`weight`/`migration`/`other` non
  compaiono nel JSON: non usate nel path raw streaming (solo compressed/materialized).

## Primo run baseline (2026-12-09): risultato e difetti

Run completato (storia generata, 111.7 t/s prompt, 9.2 t/s generation, "Manager
shut down" logged). JSON prodotto: `D:\Temp\opencode\kvex_bytes_27b_baseline.json`.

Valori misurati:
- `total_bytes` = 21064584592 (19.62 GiB)
- `hidden.h2d` = 16774180240 (15.62 GiB) - **CONTAMINATO** dai pesi
- `hidden.d2h` = 888172544 (847 MB)
- `hidden.p2p` = 219074560 (209 MB)
- `kv_pool.h2d` = 3183157248 (2.96 GiB) - **pulito**, metrica chiave T1
- `alloc.*.peak` = 0 (vram0, vram1, ram) - **aspettabile** nel path raw streaming

Difetti diagnostizzati (verificati nel codice):

1. **`hidden.h2d` include l'upload pesi (~16.35 GiB).** Causa: il reset del
   contatore (`kvex_count_setup`, kvex-api.cpp:32-41) scatta al primo
   `kvex_kv_host_attn_init`, che avviene durante il **fit** (`common_fit_params`
   crea un contesto di prova via `llama_init_from_model`, fit.cpp:82/188). Il
   guard `static bool done` (kvex-api.cpp:33-36) impedisce un secondo reset,
   quindi l'upload dei pesi reali viene contato da zero. L'assunzione nel
   commento (kvex-api.cpp:21-23, "reset dopo il load pesi") e' FALSA in questo
   fork: il fit gira prima del load reale.

2. **`alloc.peak` = 0.** Aspettabile nel path raw streaming: la staging usa
   `cudaMalloc` diretto (kv_stream_manager.cu:1912-1915, non tracciato), e le
   pool VRAM/RAM (`vram_alloc`/`pool_append_ram`, hook a line 93/104/154) non
   sono usate in questa modalita' (il log conferma "no materialized KV
   buffer"). Le pool servono solo per le modalita' compressa/materializzata.

Fix: ri-eseguire con `--fit off` (arg.cpp:2976-2982) per escludere il
caricamento di prova; il reset andra' allora al load reale, dopo l'upload pesi.

## Modifiche codice post Run 2 (2026-12-09): P2P check + token_count

Due modifiche alla strumentazione T1, dall'analisi del Run 2:

1. **P2P check** (ggml-cuda.cu): le tre copie `cudaMemcpyPeerAsync` passano ora
   da `ggml_cuda_count_peer_copy()`, che verifica `cudaDeviceCanAccessPeer`
   (risultato cached per coppia di device). Se il P2P NON e' supportato (GeForce
   consumer: 4060 Ti + 3060), la copia e' contata come `h2d + d2h` (lo staging
   via host produce traffico PCIe doppio) invece di `p2p`. Nel Run 3 i 209 MB
   p2p del Run 2 diventano h2d+d2h e p2p=0 (se il driver conferma no-P2P).

2. **token_count hook** (llama-context.cpp `llama_decode` + kvex-api): nuovo C
   API `kvex_byte_counter_add_tokens(n)`, chiamato da `llama_decode` con
   `batch.n_tokens`. Il JSON avra' il conteggio esatto di prompt+gen token (nel
   Run 2 era 0 by design). `increment_token()` accetta ora un parametro n
   (default 1, retrocompatibile).

Verifica post-build: llama + llama-cli verdi; --version exit 0; dumpbin conferma
istanza unica del contatore e il nuovo export/import kvex_byte_counter_add_tokens;
harness step4_dump ricompilato, SHA256 llama.dll motore == harness (D5DFA236...);
tier tests 267 check, 0 fallimenti. RI-ESEGUIRE il baseline (comando sotto) per
il Run 3 con token_count e P2P corretti.

## Run 3 (2026-12-09): P2P no-support CONFIRMED, token_count ancora 0 (fixato)

JSON Run 3 (`D:\Temp\opencode\kvex_bytes_27b_baseline.json`): total = 4801648016
(4.47 GiB). Prestazioni: prompt 89.8 t/s, gen 9.1 t/s.

**P2P check confermato (ipotesi no-P2P verificata):**
- `hidden.p2p` = 0 (era 219074560 nel Run 2): `cudaDeviceCanAccessPeer` dice
  NO-P2P su 4060 Ti + 3060 (GeForce consumer), come dedotto.
- `hidden.h2d`: 292169104 -> 511243664 = +219074560 (esattamente il p2p Run 2)
- `hidden.d2h`: 888172544 -> 1107247104 = +219074560
- Verifica: 511243664 + 1107247104 + 3183157248 = 4801648016 = total. OK.
- Il traffico PCIe fisico e' quindi ~209 MB MAGGIORE del conteggio Run 2: le
  peer copy stagingano via host (h2d + d2h). Baseline fisica corretta ora nel JSON.

**token_count = 0 ANCORA, root-cauzata:** l'hook era in `llama_decode`
(llama-context.cpp:5002) ma il CLI nuovo gira il server embedded
(tools/server), il cui unico sito di decode e' `llama_process(ctx_tgt,
LLAMA_PROCESS_TYPE_DECODE, batch.view.get())` (server-context.cpp:4766), che
chiama `ctx->decode()` DIRETTAMENTE (llama-context.cpp:5087) bypassando
`llama_decode`. In `src/` ci sono solo DUE entry point di decode: `llama_decode`
(gia' hookato) e `llama_process` (ora pure hookato: `kvex_byte_counter_add_tokens
(batch->tokens.size())` nel case DECODE, guard KVEX_HOST_ATTN). Tutti gli altri
tool (perplexity, imatrix, results, mtmd, cvector-generator) passano da
`llama_process`, quindi la copertura ora e' completa. Nessun double-count: i due
entry point sono disgiunti.

Verifica post-build (fix llama_process): llama.dll + llama-cli rebuildati
(13:45); dumpbin: llama.dll importa ancora `kvex_byte_counter_add_tokens`;
harness step4_dump ricompilato, SHA256 motore == harness (9B98E914...);
tier tests 267 check, 0 fallimenti. RI-ESEGUIRE il baseline (comando sotto)
per il Run 4 con token_count funzionante.

## Run 4 (2026-12-09): BASELINE T1 COMPLETA - token_count = 435

JSON: total = 4801648016 (identico al Run 3: greedy + seed fisso = esecuzione
deterministica, byte perfettamente riproducibili - baseline valida per il
confronto A/B con T4). `token_count` = 435 (hook llama_process funzionante:
prompt + gen).

Metriche per token (n = 435):

| classe | byte | quota | MiB/token |
|---|---|---|---|
| kv_pool.h2d | 3183157248 (2.965 GiB) | 66.3% | 6.98 |
| hidden.h2d | 511243664 (487.6 MiB) | 10.6% | 1.12 |
| hidden.d2h | 1107247104 (1056 MiB) | 23.1% | 2.43 |
| **totale** | **4801648016 (4.472 GiB)** | 100% | **10.53** |

**Verifica modello O(ctx) [DERIVATO]**: kv_pool.h2d atteso = bpt(2176) x 16
layer x n^2/2 = 3.294 GB vs misurato 3.183 GB -> rapporto 96.6% (-3.4%). Il
modello di refill quadratico del raw streaming e' CONFERMATO (lo scarto residuo
e' di bookkeeping: primo step/prefill/granularita' staging; non cambia la
conclusione: kv_pool.h2d scala come n^2).

**Conseguenza per T4 (gate A2)**: pool-direct deve portare kv_pool.h2d da
3.18 GB a ~0 nel loop di decode (la KV nuova si scrive una tantum: 435 tok x
2176 x 16 = 15.1 MB, riduzione ~210x su questa run; la riduzione cresce
quadraticamente col ctx - a 16k ctx la penalita' del raw streaming e' enorme).
hidden.d2h (23.1%: logit + meta' dello staging P2P) e hidden.h2d (10.6%) sono
target secondari futuri, fuori dai gate T1.

**Sospetto "768 call/token" (metadata)**: la classe metadata e' ASSENTE dal
JSON (0 byte) nel path raw streaming - non e' un problema di byte; resta una
questione di numero di chiamate CPU-side (docs/KVEX_ARCHITECTURE.md), fuori
dai gate byte.

**alloc.peak = 0**: atteso nel raw streaming (staging via cudaMalloc diretto non
tracciato, pool VRAM/RAM non usate). Gate A1 valuterà' le pool nel design T4.

**T1 = COMPLETA**: strumentazione verde + baseline fisica congelata (questo
JSON) + token_count + P2P fisico. Prossimo task della spec: T4 (pool-direct).

## Comando baseline (da eseguire dall'utente)

```powershell
$env:KVEX_COUNT_FILE = "D:\Temp\opencode\kvex_bytes_27b_baseline.json"
.\build\bin\Release\llama-cli.exe -m D:\models\Qwen3.8-27B-UD-Q4_K_XL.gguf `
  -c 16384 -p "Tell me a story about a llama." -n 512 --temp 0 -s 42 -t 0 `
  -ngl 99 --kvex-balance-vram --kv-host-attn -ctk q8_0 -ctv q8_0 -st --fit off
$env:KVEX_COUNT_FILE = $null
```

NB: il flag anti-hang e' `-st` / `--single-turn` (NON `--no-cnv` né
`--no-conversation`: il nuovo CLI di tools/cli non li ha - entrambi rifiutati
con "error: invalid argument", verificato il 2026-12-09). Con `-p` + `-st` il
loop usa il prompt da args, genera un turno, esce (cli-context.cpp:483-497,
663-665) e il dump atexit scatta. Set argomenti completo testato parseabile
con modello inesistente (parsing OK, nessun "invalid argument").

Scelte del baseline (congelate con l'utente):
- raw streaming `--kv-host-attn` = worst case (fill O(ctx) a ogni token): e' la
  baseline byte del path da sostituire col pool-direct T4
- `--kvex-balance-vram` per lo split pesi
- `-ctk q8_0 -ctv q8_0`: bpt 2176 B/tok/layer-attn (costante della specifica)
- `-c 16384 -n 512`: a 16k tutto sta in VRAM; C_spill ~334k (q8_0) non scatta mai
  sotto ctx_max 262144, quindi il ramo RAM resta spento (regime 1, spec Parte 7)
- `-st` (--single-turn): llama-cli del fork e' un chat client; senza, resta in
  modo interattivo e il dump atexit non arriva
- `--temp 0 -s 42`: greedy, seed fisso (pattern RUNBOOK)
- `--fit off`: esclude il caricamento di prova del fit (che fa scattare il reset
  del contatore prima dell'upload pesi reale, contaminando `hidden.h2d`; vedi
  "Primo run baseline" sopra)

## Vincoli operativi (ricordare)

- I test GPU li fa l'utente (GPU condivise col server Qwen): l'agente non avvia
  inference; si consegnano i comandi da eseguire.
- `run_20_6.ps1` e' canonico e di proprieta' dell'utente: NON modificare.
- Dopo OGNI rebuild di llama.dll: rebuild harness `step4_dump` (hash POST_BUILD;
  le due SHA256 devono combaciare).
- Tier tests (`expert-stream/tier`, 246 check): rete di sicurezza CPU-only,
  devono restare verdi.
- Niente commit senza approvazione esplicita.
- Risposte in italiano; commenti del codice in inglese ASCII.

## File toccati (tutti uncommitted, sovrapposti al workstream expert-stream)

- `src/kvex/kvex_byte_counter.h` (nuovo)
- `src/kvex/kvex_count.cpp` (nuovo, in corso)
- `src/kvex/kv_stream_manager.cu` (hook copy + alloc)
- `src/kvex/kvex-api.h` / `kvex-api.cpp` (API C + KVEX_COUNT_FILE + atexit +
  `kvex_byte_counter_add_tokens`)
- `src/llama-context.cpp` (hook token: `llama_decode` + `llama_process`)
- `src/kvex/CMakeLists.txt` (se serve: sorgente del contatore resta in llama-kvex;
  la definizione dell'istanza vive in ggml-base)
- `ggml/src/ggml-cuda/ggml-cuda.cu` (13 hook)
- `ggml/src/ggml-cuda/CMakeLists.txt` (include dir, riga 136)
- `ggml/src/CMakeLists.txt` (istanza in ggml-base, in corso)
- `tools/measure_pcie.py` (nuovo; PARKED per utente)
- `docs/KVEX_SPEC_CONGELATA.md`, `docs/KVEX_T1_CHECKPOINT.md` (docs)