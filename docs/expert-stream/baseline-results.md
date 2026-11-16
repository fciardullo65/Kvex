# Phase 2 baseline results

Definitive run: `20261116_125723` (with `-lv 4`, MoE cache confirmed active).
History: `20261116_093903` (no info logs), `20261116_102120` (`-lv 3`, still hid the cache lines).
Config: `-ngl 99 -ncmoe 48 --moe-cache-mib 20480 -lzm on -st -c 8192 -b 512 -ub 512 --temp 0 --repeat-penalty 1.0 -s 42`
Machine: 64 GB RAM, RTX 4060 Ti 16 GB + RTX 3060 12 GB, model on USB SSD (D:), mmap on (default), agent server stopped.

## MoE cache (confirmed active)

Created at load, 20470 MiB total for 56762 MiB of host experts:

| device | cache | host experts | groups (slots, fill) |
|---|---|---|---|
| CUDA0 (4060 Ti) | 11920 MiB | 33950 MiB | 27 layers iq4_nl: 4855 (35.1%), 2 layers q8_0: 178 each (34.8%) |
| CUDA1 (3060) | 8549 MiB | 22813 MiB | 16 layers iq4_nl: 3070 (37.5%), 3 layers q8_0: 574 (37.4%) |

48 MoE layers total (29 on CUDA0, 19 on CUDA1), all expert weights on the host (`-ncmoe 48`).
PLE (28.8 GB) is on the host too: host model buffer = 84872 MiB, GPU model buffers 2404 + 2055 MiB (attention/dense/output).

Hit rates, decode (ubatch <= 8):

| run | hit rate | hits / misses |
|---|---|---|
| COLD/WARM p1_tech | 91.00% | 113806 / 11256 |
| COLD/WARM p2_code | 90.90% | 113582 / 11369 (plus ubatch>8: 32.95%, 2427/4938) |
| COLD/WARM p3_ita | 87.31% | 109179 / 15865 |
| REGIME (2048 tokens) | 94.05% | 926596 / 58626, uploaded 137048 MiB |
| reference p1/p2/p3 | 87.20 / 87.73 / 82.32% | |

COLD and WARM runs show identical hit/miss counts: the cache lives in VRAM per process,
starts empty every run and refills deterministically (same prompt, seed 42, temp 0).
The COLD/WARM difference is where the misses come from (SSD vs page cache), not the hit rate.

Interpretation: the 20 GB VRAM cache already absorbs ~90% of decode expert traffic.
The residual COLD cost is the 9-13% of expert misses plus the PLE table (28.8 GB, no cache,
pure mmap page faults) - that is the target of the engine's L2 tier.

## VRAM layout (exit-time memory breakdown, 125723)

| device | model | context (MoE cache + KV) | compute | free | unaccounted |
|---|---|---|---|---|---|
| CUDA0 | 2404 | 12064 | 974 | 0 | 935 |
| CUDA1 | 2055 | 8648 | 525 | 0 | 1059 |
| Host | 84872 | 0 | 25 | - | - |

KV buffers on GPU are tiny (112 + 80 MiB, KV lives on host with `-lzm on`).
Both GPUs end at 0 MiB free: VRAM is fully saturated. The Phase 3 L1 tier must reuse
the existing 20 GB cache budget, not add VRAM.

## tok/s (125723)

| run | prompt t/s | gen t/s |
|---|---|---|
| COLD p1 | 2.0 | 5.5 |
| COLD p2 | 6.3 | 8.3 |
| COLD p3 | 13.9 | 7.8 |
| WARM p1 | 15.6 | 12.6 |
| WARM p2 | 7.8 | 10.8 |
| WARM p3 | 14.0 | 7.9 |
| REGIME (n=2048) | 16.1 | 13.1 |

COLD p1 prompt eval: first 42 tokens in 63.4 s (0.66 t/s, page fault storm) vs 6.0 s (7.0 t/s) warm;
total 301 tokens 146.5 s vs 19.3 s. Gen 5.55 vs 12.62 t/s.
The COLD->WARM gap (prompt 8x, gen 2.3x) is what the engine must close with prefetch.

Note: WARM p2 was consistently slower in 102120 and 125723 (7.8-9.8 t/s prompt) than in
093903 (27.6) - it correlates with OS free RAM dropping to 4-6 GB, i.e. page cache pressure
from other apps. For stable numbers, close other apps before benchmarking.

## RAM (sampler 1 Hz, process working set, 125723)

| run | dur (min) | WS peak (GB) | OS free min (GB) |
|---|---|---|---|
| COLD p1 | 3.8 | 38.3 | 14.0 |
| COLD p2 | 2.0 | 47.5 | 4.7 |
| COLD p3 | 1.0 | 41.1 | 11.1 |
| WARM p1 | 0.8 | 38.4 | 13.4 |
| WARM p2 | 1.6 | 47.4 | 4.3 |
| WARM p3 | 1.0 | 41.1 | 10.7 |
| REGIME | 3.0 | 49.1 | 2.6 |
| reference p1 | 0.5 | 36.7 | 14.9 |
| reference p2 | 1.2 | 46.5 | 5.2 |
| reference p3 | 0.8 | 39.0 | 12.6 |
| perplexity | 1.2 | 48.3 | 3.5 |

- Steady-state resident set ~49 GB of the 64 GB machine; OS free dips to 2.6-4.7 GB under load.
- The 14 GB pinned-pool budget is tight: pinning file-backed pages does not add RAM on top
  of the page cache (same physical pages, just made unevictable), but a 49 GB resident set
  leaves little headroom for pages that are not currently in the cache.

## Perplexity

`PPL = 3.4107 +/- 0.46345` (ctx 256, 978 input tokens, 768 evaluated; load 4.08 s,
prompt eval 23.1 t/s). Baseline for the engine to match exactly (deterministic, temp 0).

## Determinism

The 3 golden reference texts (128 tokens, temp 0, seed 42) are content-identical between
runs 093903 and 125723 (only the timing line differs). The MoE cache does not perturb the
numerics - it only changes where the expert bytes come from.

## Findings from the earlier runs (why -lv 4)

- No run before 125723 showed any llama_moe_cache line, even with -lv 3.
- Cause: this fork maps src-level INFO (LLAMA_LOG_INFO: model loader, cache creation at
  llama-moe-cache.cpp:460, hit/miss at :608) to verbosity 4 via common_log_get_verbosity
  (common/log.cpp:548); the cli defaults to verbosity 1 (tools/cli/cli.cpp:36).
  The exit memory breakdown is LOG_TRC (also 4). -lv 4 shows all of it.
- The parameter chain (arg -> cli -> embedded server -> context) drops nothing; the cache
  was active in every run from the start.
- reference p1_tech was skipped once (run 102120, 1 s gap in the sampler timeline); it
  completed normally in 125723 - one-off console interruption, not a batch bug.

## Open questions for Phase 3

- PLE is the only uncached tier: 28.8 GB of pure mmap, responsible with the 9-13% expert
  misses for the COLD first-touch storm (1.4 s/token extra on the first 42 tokens).
  The L2 PLE row bank + prefetch targets exactly this; measure PLE read bytes per token
  in the first engine prototype (no direct disk I/O counter in the baseline batch -
  can be added to the sampler if needed).
- L1 = extend the existing moe_cache SLRU within the same 20 GB (VRAM is saturated at 0 free).
- Pinned pool budget (14 GB) vs 49 GB resident set: keep, shrink, or make it a fraction of
  the page cache - decide from the first engine build's RAM profile, not from this baseline.
