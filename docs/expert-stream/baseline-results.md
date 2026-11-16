# Phase 2 baseline results

Runs: `20261116_093903` (first complete run, no info logs) and `20261116_102120` (with `-lv 3`).
Config: `-ngl 99 -ncmoe 48 --moe-cache-mib 20480 -lzm on -st -c 8192 -b 512 -ub 512 --temp 0 --repeat-penalty 1.0 -s 42`
Machine: 64 GB RAM, RTX 4060 Ti 16 GB + RTX 3060 12 GB, model on USB SSD (D:), mmap on (default), agent server stopped.

## tok/s

### run 093903

| run | prompt t/s | gen t/s | note |
|---|---|---|---|
| COLD p1 | 2.0 | 5.7 | right after 70 GB evict, all expert pages cold |
| COLD p2 | 6.0 | 10.1 | pages re-cached during run |
| COLD p3 | 14.5 | 8.2 | |
| WARM p1 | 18.7 | 17.0 | |
| WARM p2 | 27.6 | 16.0 | |
| WARM p3 | 19.2 | 15.1 | |
| REGIME (n=2048) | 19.9 | 17.1 | steady state |

### run 102120

| run | prompt t/s | gen t/s | note |
|---|---|---|---|
| COLD p1 | 1.9 | 5.1 | first 42 tokens at 0.63 t/s (page fault storm) |
| COLD p2 | 5.9 | 9.4 | |
| COLD p3 | 12.1 | 8.6 | |
| WARM p1 | 15.1 | 13.1 | |
| WARM p2 | 9.8 | 12.3 | |
| WARM p3 | 17.0 | 12.9 | |
| REGIME (n=2048) | 17.4 | 5.5 | slow: OS free RAM min 4.4 GB, likely page cache pressure |

- Cold gen 5-10 t/s, warm/steady-state gen ~13-17 t/s. The disk is the bottleneck when the
  expert pages are not in the page cache.
- The user's manual warm run measured ~15 t/s, matching WARM.
- 102120 is overall a bit slower than 093903 (memory pressure: OS free min 4.4-7.2 GB vs
  5.6-16.4 GB); treat 093903 as the cleaner reference, 102120 as confirmation.

## RAM (sampler 1 Hz, process working set)

### run 093903

| run | dur (min) | WS peak (GB) | OS free min (GB) |
|---|---|---|---|
| COLD p1 | 3.8 | 38.4 | 15.6 |
| COLD p2 | 2.0 | 47.5 | 6.8 |
| COLD p3 | 1.0 | 41.2 | 13.5 |
| WARM p1 | 0.6 | 38.2 | 16.4 |
| WARM p2 | 0.7 | 47.5 | 7.3 |
| WARM p3 | 0.7 | 41.0 | 13.8 |
| REGIME | 2.3 | 49.3 | 5.6 |
| reference p1 | 0.5 | 36.7 | 18.2 |
| reference p2 | 1.1 | 46.4 | 8.6 |
| reference p3 | 0.6 | 38.9 | 16.1 |

### run 102120

| run | dur (min) | WS peak (GB) | OS free min (GB) |
|---|---|---|---|
| COLD p1 | 4.0 | 38.4 | 15.0 |
| COLD p2 | 2.0 | 47.5 | 5.5 |
| COLD p3 | 1.0 | 41.2 | 11.9 |
| WARM p1 | 0.8 | 38.2 | 14.8 |
| WARM p2 | 1.4 | 47.5 | 6.1 |
| WARM p3 | 0.8 | 41.1 | 12.5 |
| REGIME | 6.4 | 49.3 | 4.4 |
| reference p2 | 1.2 | 46.4 | 7.2 |
| reference p3 | 0.8 | 39.1 | 14.6 |

- Steady-state resident set ~49 GB, leaving ~10 GB of headroom on the 64 GB machine
  (as low as 4.4 GB free in 102120 REGIME).
- The 14 GB pinned-pool budget from the design must be re-checked against this: pinned pages
  displace mmap page-cache pages, and 49 GB resident + a large pinned pool risks swap.

## Key finding: the MoE cache log lines need -lv 4, not -lv 3

No run log shows any llama_moe_cache line (creation, hit/miss, or the "disabled" WARN),
even with -lv 3. Traced cause:

- the fork's cli defaults to verbosity 1 (ERROR): tools/cli/cli.cpp:36
- common-level INFO (SRV_INF, COM_INF) maps to verbosity 3, so -lv 3 shows it
- src-level logs (LLAMA_LOG_INFO: model loader, llama_moe_cache creation at
  llama-moe-cache.cpp:460, hit/miss at :608) map to verbosity 4 via
  common_log_get_verbosity (common/log.cpp:548); the exit memory breakdown is
  LOG_TRC (verbosity 4) too
- the batch now passes -lv 4, which shows all of the above (DEBUG stays hidden)

Consequence: all numbers above were measured with the 20 GB MoE cache in an
UNVERIFIED state. The cache was most likely active in every run (no "disabled" or
"budget too small" WARN appeared - those are level 2 and would show even at -lv 1;
the model loaded, which fits only if the expert+PLE weights stayed on the host while
the 20 GB cache took VRAM) - the re-run with -lv 4 confirms creation and gives the
hit/miss rates.

## Gaps fixed for the re-run (committed 0528788a2)

1. -lv 3 -> -lv 4 in ARGS_CLI and ARGS_PPL (see above).
2. Perplexity: needs n_tokens >= 2*ctx; the input is 978 tokens, so -c 2048 failed
   (needs 4096). Now -c 256 (needs 512).
3. reference p1_tech was entirely skipped in 102120 (1 s gap between REGIME end and
   reference p2 start in the sampler timestamps; no summary header, log, CSV or output
   file; p2/p3 ran). A one-off console interruption of that call is the most consistent
   explanation; the re-run will show if it recurs.

## Open questions for Phase 3

- MoE cache hit rate at steady state (REGIME run, -lv 4). It determines how much of the
  1.16 GB/token expert traffic the 20 GB VRAM cache already absorbs.
- Pinned-pool budget: 49 GB resident + pinned pool vs 64 GB RAM.
- Where PLE (28.8 GB) lands (host vs GPU) - the -lv 4 model loader lines will show it.
