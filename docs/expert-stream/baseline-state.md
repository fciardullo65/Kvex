# Stato della baseline (Fase 2)

Documento di riferimento per ricostruire esattamente lo stato su cui si basano i
benchmark di Fase 2. Aggiornato dopo la messa in sicurezza del lavoro esistente.

## 1. Git

Branch:

| Branch | Commit | Note |
|---|---|---|
| `feature/modulo-b-skeleton` | `69b3538f2` | lavoro Kvex pre-esperto-stream (33 commit sopra `upstream/master` `ddf48f85c`) |
| `feature/expert-stream` | `597f4a2ed` | branch del nuovo motore; baseline = punta di questo branch |
| `main` | `c9ec23977` | finale modulo A (persistent prefix caching) |
| `master` | `ddf48f85c` | `upstream/master` |

Nessun stash. Prima della messa in sicurezza, `feature/modulo-b-skeleton` era a
`a6439d882` con 3 unità di lavoro non committata. Sono state committate come
3 commit logici (nessun push):

| Commit | Contenuto | File |
|---|---|---|
| `de6ff46e8` | `kvex : add --kvex-balance-vram layer split balancer` (era staged) | `common/arg.cpp`, `common/common.cpp`, `common/common.h`, `common/fit.cpp`, `common/fit.h` |
| `93aa8bf90` | `kvex : add --kvex-fa-q8 in-kernel q8_0 dequant for the native FA` (era unstaged) | `common/arg.cpp`, `common/common.cpp`, `common/common.h`, `ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`, `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.cpp` |
| `69b3538f2` | `kvex : refine the VRAM balance solver for hybrid SSM layers` (era unstaged) | `common/fit.cpp` |

Cosa fanno:

- `--kvex-balance-vram` (off di default): dopo `common_fit_apply`, sceglie i
  conteggi di layer per device in modo che ogni device resti con la stessa VRAM
  libera dopo pesi, pool KV (ctx pieno) e draft MTP. Prende il sopravvento solo
  sullo split di default (niente `--tensor-split`, niente `--fit`).
- `--kvex-fa-q8` (off di default): dequantizza K/V q8_0 in F16 dentro il kernel
  FA MMA, senza buffer di materializzazione F16. Richiede KV q8_0, head dim 256,
  GQA > 4.
- Refinements del solver: buffer F16 come costo fisso per device, metadati
  attention nel sub-namespace `attention.`, suffisso del tensore `attn_v`,
  stato ricorrente DeltaNet/SSM come costo fisso F32 per layer SSM.

## 2. Stato delle build (prima della Fase 2)

| Directory | Stato |
|---|---|
| `build-kvhost` | VS 2022 BuildTools, x64, Release, `GGML_CUDA=ON` (+ `GGML_CUDA_FA=ON`, `FA_QUANTS=q4_0;q8_0;f16;bf16`, `GRAPHS=ON`, `NCCL=ON`, `COMPRESSION_MODE=size`), `LLAMA_BUILD_SERVER/TESTS/TOOLS/APP=ON`, `MTMD=OFF`, `UI=OFF`. Costruita su `0903813fe` (antenata di `a6439d882`): i binari funzionano ma precedono 3 commit + i 3 lavori ora committati. **Obsoleta, non riusata per la baseline.** |
| `build\x64\Release` | vuota, non utilizzabile |
| `build-baseline` | **nuova**, stessa configurazione di `build-kvhost`, costruita sulla punta di `feature/expert-stream`. E' la build della baseline. |

## 3. Ricostruire la baseline

```
git checkout feature/expert-stream
git log --oneline -4   # deve mostrare i 4 commit qui sotto (punta)
597f4a2ed tools : add the Phase 2 baseline benchmark suite
7f4bd1686 tools : add random-read disk benchmark and USB SSD results
ed23fadce docs : expert-stream Phase 1 report, baseline state and analysis tools
69b3538f2 kvex : refine the VRAM balance solver for hybrid SSM layers

cmake -S . -B build-baseline -G "Visual Studio 17 2022" -A x64 ^
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON ^
  -DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16 ^
  -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=ON -DGGML_CUDA_COMPRESSION_MODE=size ^
  -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build-baseline --config Release --parallel
```

## 4. Definizione di baseline

- Codice: punta di `feature/expert-stream` (3 commit kvex + commit di
  docs/tools + suite benchmark di Fase 2 in `expert-stream/bench/`).
- Il benchmark si lancia con `expert-stream/bench/run_baseline.bat` (vedi
  `expert-stream/bench/README-run.md`): serve ~26-28 GB di VRAM libera.
- Build: `build-baseline` (Release, CUDA).
- Percorso di esecuzione: quello **attuale del fork**, senza nuove modifiche:
  esperti su host (`-ncmoe`), MoE cache SLRU esistente (`--moe-cache-mib`),
  PLE lazy (`-lzm`), split 2 GPU.
- Il golden reference (sequenze di token + diagnostica) viene prodotto da
  questa build, **prima** di qualsiasi modifica all'engine di streaming.
- Rollback: tutto il nuovo lavoro sara' committato su `feature/expert-stream`
  sopra la baseline; `feature/modulo-b-skeleton` resta intatto a `69b3538f2`.
