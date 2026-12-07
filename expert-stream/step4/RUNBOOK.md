# Step 4 - section 20.6 runtime verification runbook

The section 20.6 numerical-correctness tests of the streaming MoE engine
(design `expert-stream/design/DUAL_ASYNC_STREAMING_DESIGN.md`, section 20.6).

This runbook is for the human operator: the GPUs are shared with the agent
inference server, so the GPU runs are started only when the GPUs are free.

## 0. Prerequisites (check before starting)

1. The engine build is current (block 4.6/4.7, all uncommitted on
   `feature/expert-stream`):

   ```
   cd D:\AI\llama.cpp
   cmake --build build --target llama --config Release
   ```

2. The harness is built (compile only, no inference):

   ```
   cmake -S expert-stream/step4/harness -B expert-stream/step4/harness/build -G "Visual Studio 17 2022" -A x64
   cmake --build expert-stream/step4/harness/build --config Release
   ```

   Binary: `expert-stream/step4/harness/build/Release/step4_dump.exe`
   (the runtime DLLs are copied next to it at build time).

3. The GPUs are FREE: stop the agent inference server (and any other GPU
   process). The script checks the free VRAM and aborts otherwise:

   ```
   nvidia-smi --query-gpu=memory.free --format=csv --no-header --units=MiB
   nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
   ```

   Required: >= 27 GB free VRAM across the two GPUs (RTX 4060 Ti 16 GB +
   RTX 3060 12 GB), >= 35 GB free RAM.

4. The model and the prompt exist (same single shard as the step 2 capture):

   - model: `D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf`
   - prompt: `expert-stream/bench/prompts/p1_tech.txt`
   - `py -3` available.

## 1. The one-shot run (recommended)

From `D:\AI\llama.cpp`:

```
powershell -NoProfile -ExecutionPolicy Bypass -File expert-stream\step4\run_20_6.ps1 -MinFreeVramMib 26500
```

(the script default, 27000, is too tight when desktop apps hold a few
hundred MiB per GPU; check the free VRAM with nvidia-smi first and lower
the threshold accordingly)

The script is idempotent (a run with an existing `manifest.json` is
skipped, `-Force` re-runs it). Options:

```
-Ngen 256                 decodes per run (default 256)
-Prompt p1_tech           the prompt (p1_tech | p2_code | p3_ita)
-Only all|off|on-all|on-mixed
-VramMibAll 0             on-all VRAM budget per device, 0 = auto (free VRAM)
-VramMibMixed 1536        on-mixed VRAM budget per device (MiB)
-ExpectBitSuffix -1       -1 = auto (Ngen)
-MaxAbsMixed 0.5          mixed-run max abs logit diff threshold
-MinCosineMixed 0.999     mixed-run per-row cosine threshold
-MinFreeVramMib 27000    min free VRAM (MiB) to start
-Force
```

Outputs in `expert-stream/step4/results/`: the three run dirs
(`off`, `on-all`, `on-mixed`), `check_all.json`, `check_mixed.json`,
`summary.txt`, `DONE.txt`/`FAILED.txt`.

## 2. The three runs, manually

Same commands the script runs. `H` =
`D:\AI\llama.cpp\expert-stream\step4\harness\build\Release\step4_dump.exe`,
`P` = `D:\AI\llama.cpp\expert-stream\bench\prompts\p1_tech.txt`,
`R` = `D:\AI\llama.cpp\expert-stream\step4\results`.

Common arguments (the step 0 baseline configuration):

```
-m D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
-ngl 99 -lzm on -ctk q8_0 -ctv q8_0
-c 8192 -b 512 -ub 512 --temp 0 --repeat-penalty 1.0 -s 42
```

a. Baseline (flag off, the S2 SLRU expert cache, the 20.12 flag-off
   regression at the same time; the MoE expert layers stay in the CPU and
   the hot experts are pulled to VRAM by the SLRU):

```
H <common> -ncmoe 48 --moe-cache-mib 20480 --moe-fill-op --dump-out R\off --prompt-file P --n-gen 256 --run-tag step4/off
```

The engine runs (b, c) drop `-ncmoe` and the moe-cache flags: the expert
weights are streamed from the GGUF file by the engine and are never
allocated as tensors.

b. All-resident (the engine, VRAM budget auto from the free VRAM):

```
H <common> --moe-stream --dump-out R\on-all --prompt-file P --n-gen 256 --run-tag step4/on-all
```

c. Mixed CPU/GPU (the engine, small VRAM budget per device, 1536 MiB):

```
H <common> --moe-stream --moe-vram-mib 1536 --dump-out R\on-mixed --prompt-file P --n-gen 256 --run-tag step4/on-mixed
```

## 3. The checks (manual)

```
py -3 expert-stream\step4\check_20_6.py --base R\off --test R\on-all ^
    --expect-bit-suffix 256 --out R\check_all.json
py -3 expert-stream\step4\check_20_6.py --base R\off --test R\on-mixed ^
    --max-abs 0.5 --min-cosine 0.999 --allow-token-divergence --out R\check_mixed.json
```

## 4. The section 20.6 acceptance criteria

The model: L = 48 layers, E = 512 experts, K = 10 (top-k). The full expert
set (~56 GB) exceeds the VRAM of the workstation (28 GB): in every run the
expert weights are streamed from the GGUF file, and "all-resident" means
that every expert SELECTED IN THE CURRENT WINDOW is VRAM-resident, not that
all 512 x 48 experts are.

1. All-resident path (`off` vs `on-all`): once the expert window (256
   tokens) is filled (over the prefix) and the working set is stable, every
   selected expert is VRAM-resident, the row runs GPU units only, and the
   logits must be BIT-IDENTICAL to the baseline (the grouped mul_mat_id
   over the dense bank computes the same per-expert products, the combine
   keeps the original rank order). Acceptance: the longest bit-identical
   suffix >= n_gen (256) AND the token chain identical. The prefix rows
   (the P0 loads during the prefix, the CPU group) may differ: their
   metrics (max abs, cosine) are reported, no threshold.
2. Mixed CPU/GPU path (`off` vs `on-mixed`): the non-resident units run on
   the CPU (different kernels, different accumulation). Acceptance: within
   the tolerance policy - max abs logit diff <= 0.5, per-row cosine >=
   0.999 on all measured non-identical rows; the generated-token agreement
   is reported (divergence allowed after the first non-identical row).
   The thresholds are the documented tolerance policy of 20.6, adjustable
   per quantization format (`-MaxAbsMixed` / `-MinCosineMixed`).
3. Router invariance: the UERM changes where the weights live, never what
   the router selects. The selection tensors are not exposed by the public
   API; the proxy is the logits + the token chain (the same router input
   produces the same sel; a sel difference shows up as a logits difference
   and is caught by the row comparison).
4. Reduction order: the combine in the original rank order - asserted from
   the graph structure (the engine sums the k weighted rows in rank order,
   the ids of the non-resident units point to the zero slot), not measured
   here.
5. Churn (the scenario J) and the missing-expert progress (20.7) are the
   next block (4.8), not part of this runbook.

Note on the warmup: both runs do an identical warmup pass (prefill + 1
decode) followed by `llama_memory_clear`; the measured run starts from an
empty KV. With `--moe-stream` the warmup pass runs the engine warmup path
(the zero-fill, no UERM activity: the warmup runs with k = 512 selected
experts, the engine detects the mismatch and zero-fills). The dumped rows
are the measured run only.

## 5. Interpreting a failure

- A hang in a run (no progress in the console log): a UERM/flow event bug
  (the step-5 wait loop), not a numerical one. The console log ends at the
  last logged layer of the failing row.
- `check_all` FAIL on the bit suffix: inspect `check_all.json`
  (`first_non_identical_row`, the suffix length). If the suffix is short
  and stable across the decodes, the VRAM budget (`-VramMibAll`) is below
  the per-layer working set: raise it and re-run only `on-all`
  (`-Only on-all -Force`). If the rows after the window are still not
  bit-identical with a large budget, it is an engine bug (the block to fix
  is in `run_layer` / the combine).
- `check_mixed` FAIL on max-abs/cosine: the CPU group is numerically off
  (the CPU kernels, the accumulation types) - fix in the CPU group steps.
- The token chain diverges in `on-all`: the logits differ at the first
  non-identical row (the argmax is deterministic with `--temp 0`); chase
  that row, not the chain.

## 6. When done

Report the content of `expert-stream/step4/results/summary.txt` (plus the
two `check_*.json` on failure) to the agent for the checkpoint update
(sections 1 and 12 of `STEP4_WORK_STATE.md`) and for the next block (4.8:
the 20.7 scenarios + the validation report).
