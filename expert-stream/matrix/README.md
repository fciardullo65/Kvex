# Step 0 benchmark matrix

Long-context benchmark matrix for Qwen3.8-Flash-Next UD-IQ4_XS (93.67 GB,
48 layers x 512 experts top-10) on the two-GPU box (4060 Ti 16 GB + 3060 12 GB).
No engine changes: this measures the current G / H / HO KV variants.

## What is measured

Per row: a fresh `llama-server` (port 8100), then three requests:

| req | state | prompt | generation | purpose |
|---|---|---|---|---|
| req1 | COLD | sized-256 | 256 tokens | cold prefill + decode |
| req2 | WARM | sized-256 | 256 tokens | determinism check (text must equal req1) |
| req3 | WARM | sized-512 | 512 tokens | decode curve (64K/128K/256K rows only) |

COLD means the OS file cache was evicted before req1 by fully reading the
70 GB scratch file (`bench\scratch\evict70.bin`, created once, reused), and
the coldness is verified by a canary: 1 GB is read from every model shard
larger than 1 GB and the throughput measured (the model is a 3-shard gguf
set, ~87 GiB total; the server loads the whole set via the first shard).
Disk speed (< 1000 MB/s; this host's disk is ~470 MB/s) proves the page
cache is cold. RAM speed on any shard means the eviction was ineffective
and the campaign aborts before req1. The canary itself caches up to 2 GB
of the model, so the scratch read runs a second time right before req1
(both runs are in `evict.log`). This host's Windows disk perf counters are
destroyed (perflib wiped), so the `diskMBs`/`diskIntGB` columns of
`sample.csv` are always 0 and informational only; app cache counters are
never used for coldness.

KV variants: G = GPU KV (default). The H / HO variants
(`--kv-host-attn`, `--kv-host-attn --kvex-comp-kv --kvex-mat-streams 1`)
are deferred to a later step: the kv-host-attn path is not fully tested
(an R64_H run aborted on a MoE cache assert at first decode,
llama-moe-cache.cpp:560), so this campaign measures G only.
All rows: `-ngl 99 -ncmoe 48 -lzm on -ctk q8_0 -ctv q8_0 --parallel 1
-b 512 -ub 512 --temp 0 --repeat-penalty 1.0 --seed 42 -lv 4 --no-warmup`.
MoE cache budget per row is in `rows.tsv` (shrinks with ctx because the
GPU KV buffers take VRAM). KV is q8_0
(8.5 bit/element, ~53% of f16) on all rows: with f16 KV the 256K rows do not
fit in 16 GB on GPU0 at all. `--parallel 1`: the bench is single-stream, so
the RS buffer stays at 1 of 4 cells and ~210 MiB of GPU0 is kept free
(same tokens at temp 0 for a single request).

## Rows and waves

See `rows.tsv` (9 rows). Prompt sizing: `N(ctx) = ctx - 323` for 256-token
requests and `N(ctx) = ctx - 579` for the 512-token request (51 = chat
template overhead, 16 = margin). `N` is the RAW token count of the prefix
(`llama-tokenize -bf --no-escape`; the default escape-aware count under-reports
code files, see quirk 5 in the manifest). The driver asserts
`task.n_tokens + n_gen <= ctx` per request from the server log. Full
provenance: `prompts/corpus-manifest.txt`.

| wave | rows | est. |
|---|---|---|
| 1 | R08_G (anchor), R16_G, R32_G, R64_G | ~1 h |
| 2 | R128_G, R32C_G | ~1.5 h |
| 3 | R256_G, R128C_G | ~2.5 h |
| 4 | R256C_G | ~1.5 h |

Total ~6.5 h. Waves are independent and resumable.

## How to run

1. Stop every other llama process on the GPUs (in particular the 27B
   inference server, port 8082) and close GPU-using desktop apps. The
   preflight aborts if free VRAM is below ~15.75 GB on GPU0 / ~11.8 GB on
   GPU1 (worst case row R08_G with q8_0 KV).
2. One-time, before the first run after the q8_0 KV change: double-click
   `rebaseline_golden.bat` to re-capture `golden\p1_golden.txt` (the old
   golden was captured with f16 KV and would fail the anchor check).
3. Double-click `run_matrix.bat` or run `run_matrix.bat <wave>` from a
   console. The window stays open for the whole wave.

## Anchor protocol (R08_G)

Row R08_G must reproduce the baseline golden text:
- server log `task.n_tokens = 301` (250-token prompt + 51 template overhead),
- req1 stream text (reasoning_content + content deltas in arrival order) must
  start with `golden\p1_golden.txt` (the 128-token thinking text of the
  baseline `-n 128` cli run).

Any mismatch aborts the whole campaign immediately.

NOTE: the committed `p1_golden.txt` was captured with f16 KV. The matrix now
runs with q8_0 KV, which changes the logits slightly, so the golden must be
re-baselined before the campaign: run R08_G once, check req1/req2 text
determinism and that the text is sane, then overwrite `golden\p1_golden.txt`
with the req1 thinking text of that run.

## Abort protocol

Any validity failure aborts the campaign: anchor mismatch, req1/req2 text
mismatch, fit-check failure, coldness gate, server crash during load, HTTP
error, or a request that does not finish within 3 h. On abort:
- the server is killed,
- `results\ABORT.txt` gets the reason,
- `results\<row_id>\metrics.json` keeps the partial data (status != ok),
- re-run `run_matrix.bat <wave>` to continue: rows with a valid
  `metrics.json` (status ok) are skipped; `-ForceRow <row_id>` re-runs one row.

## Results layout

```
results\
  campaign_<ts>.txt     - campaign start info (wave, params, RAM, GPUs)
  summary.tsv           - one line per row (ttft, totals, t/s, canary MB/s)
  ABORT.txt             - only on abort
  DONE.txt              - only on completion
  <row_id>\
    metrics.json        - everything: checks, per-request metrics + per-token
                          curve, log chunks (task.n_tokens, prefill t/s,
                          decode t/s curves), MoE cache lines, KV buffer
                          lines, KVEX lines, graph lines, memory summary
    req{1,2,3}.sse      - raw SSE stream as received
    req{1,2,3}.txt      - assembled text (reasoning + content)
    req{1,2,3}.json     - per-request metrics (ttft, total, usage, curve)
    server.err.log      - full server log (-lv 4)
    server.out.log      - server stdout
    sample.csv          - 1 Hz: time, pid, wsGB, osFreeGB, diskMBs,
                          diskIntGB (always 0 on this host), vram0GB, vram1GB
    evict.log           - file-cache eviction output (two runs: pre-canary,
                          pre-req1)
```

Per-row memory data (actual KV size, MoE cache allocation, free RAM/VRAM)
comes from the `KV buffer size` log lines, the `llama_moe_cache` allocation
and per-batch hit-rate lines, and the `sample.csv` columns. The server is
hard-killed (this fork has no HTTP shutdown endpoint), so the graceful-exit
memory breakdown table is not available.

## Notes

- The MoE cache is preserved unchanged (GPU-resident, `--moe-cache-mib`
  budget as in `rows.tsv`); no weight substitution, no cache warm-up
  (`--no-warmup`), mmap loading.
- req2/req3 reuse the server's page-cache-warm state and the filled MoE
  cache (steady state); req1 is the cold measurement.
- Sampling parameters of every request: temp 0, top_k 40, top_p 0.95,
  min_p 0.05, seed 42, repeat_penalty 1.0, include_usage true (the final SSE
  chunk carries prompt/completion/cached token counts).
- Prompt files and their SHA256s: `prompts/corpus-manifest.txt`.
