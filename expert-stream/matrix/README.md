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
the coldness is verified from the integrated physical-disk read bytes of the
req1 window in `sample.csv` (1 Hz, `diskIntGB` column). Gate: >= 20 GB of
integrated disk reads over the req1 window; below that the campaign aborts
(app cache counters are never used for coldness).

KV variants: G = GPU KV (default), H = `--kv-host-attn`,
HO = `--kv-host-attn --kvex-comp-kv --kvex-mat-streams 1`.
All rows: `-ngl 99 -ncmoe 48 -lzm on -b 512 -ub 512 --temp 0
--repeat-penalty 1.0 --seed 42 -lv 4 --no-warmup`. MoE cache budget per row
is in `rows.tsv` (G rows shrink with ctx because the GPU KV buffers take VRAM;
H/HO keep 20480 MiB).

## Rows and waves

See `rows.tsv` (14 rows). Prompt sizing: `N(ctx) = ctx - 323` for 256-token
requests and `N(ctx) = ctx - 579` for the 512-token request (51 = chat
template overhead, 16 = margin); the driver asserts `task.n_tokens + n_gen <=
ctx` per request from the server log. Full provenance:
`prompts/corpus-manifest.txt`.

| wave | rows | est. |
|---|---|---|
| 1 | R08_G (anchor), R16_G, R32_G, R64_G, R64_H | ~4 h |
| 2 | R128_G, R128_H, R128_HO, R32C_G | ~8 h |
| 3 | R256_G, R256_H, R256_HO, R128C_G | ~11 h |
| 4 | R256C_G | ~4.5 h |

Total ~33-38 h. Waves are independent and resumable.

## How to run

1. Stop every other llama process on the GPUs (in particular the agent's own
   inference server, port 8082). The preflight aborts if free VRAM is below
   ~13 GB on GPU0 / ~9 GB on GPU1.
2. Double-click `run_matrix.bat` or run `run_matrix.bat <wave>` from a
   console. The window stays open for the whole wave.

## Anchor protocol (R08_G)

Row R08_G must reproduce the baseline golden text:
- server log `task.n_tokens = 301` (250-token prompt + 51 template overhead),
- req1 stream text (reasoning_content + content deltas in arrival order) must
  start with `golden\p1_golden.txt` (the 128-token thinking text of the
  baseline `-n 128` cli run).

Any mismatch aborts the whole campaign immediately.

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
  summary.tsv           - one line per row (ttft, totals, t/s, cold GB)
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
                          diskIntGB, vram0GB, vram1GB
    evict.log           - file-cache eviction output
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
