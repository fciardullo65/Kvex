# S2 vs Engine: expert weight memory management comparison

Date: 2026-12-03 (CPU-only code analysis, no GPU run)
Status: the engine path (`--moe-stream`) produces a deterministic NaN signature
in the il=2 down kernel (146 cells, all at output column e=2559, 13 region
rows, reproduced identically in two runs at different physical bases). The S2
path (the `off` baseline, `--moe-cache` + `--moe-fill-op`) is verified clean.
This report compares the two memory management implementations side by side,
all differences ranked by suspicion.

Files:
- S2: `src/llama-moe-cache.cpp` (783 lines, the whole implementation)
- Engine: `src/llama-moe-stream.cpp` (engine + transport),
  `src/llama-moe-tier.cpp` (tier manager), `src/llama-moe-vram.{h,cpp}` (region)

## 1. VRAM allocation

| | S2 | Engine |
|---|---|---|
| unit | one "bank" buffer per (device, layout group), shared by all cached layers of that group | one region buffer per layer (48 buffers) |
| allocation | `llama_memory_bufs::alloc_buf` = a standard ggml CUDA buffer (llama-moe-cache.cpp:483) | custom `dev_alloc` (llama-moe-stream.cpp:~200): ggml buffer + `cuMemsetD8Async(base, 0, bytes)` zero of the whole buffer |
| size | `n_slots + 1` expert rows (llama-moe-cache.cpp:362-368) | exactly `n_rows` rows (llama-moe-vram.cpp:45, 72), 256-aligned stride |
| tail guard | YES: the comment at llama-moe-cache.cpp:361: "one extra slot at the end, CUDA MMQ can read past the last expert" | NO: the buffer is exactly `n_rows * stride`; a read past row `n_rows-1` is out of bounds |
| zero init | YES, whole buffer at init (line 485); the guard row is never written, stays zero | YES, whole buffer at each alloc/relocate (dev_alloc memset) |
| lifetime | fixed size for the whole run | dynamic: grow on demand (+8 rows) and trim, each via `relocate` (llama-moe-vram.cpp:56-125): D2H prefix to pinned staging, free old buffer, alloc new buffer, H2D prefix back. Peak VRAM = max(old, new) |
| buffer usage flag | `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` (line 506) | set by the backend (weights-like, own tracking) |

The kernel sees:
- S2: `mul_mat_id` with src0 = a view of the bank with expert axis = `n_slots`
  (the view excludes the guard row, llama-moe-cache.cpp:466), ids = slot
  indices 0..n_slots-1 (llama-graph.cpp:1691, 2653). A kernel read past the
  last expert lands in the zeroed guard row.
- Engine: `mul_mat_id` with src0 = a view of the region with expert axis =
  `n_rows` (252), ids = region row indices (rows 0..9 are the per-rank zero
  rows for missing experts). A kernel read past row 251 lands past the buffer.

## 2. The upload (write) path

### S2 `fill()` (llama-moe-cache.cpp:665-706) - runs on the compute thread

1. `ggml_backend_tensor_get_async` D2H of the router ids, then
   `ggml_backend_synchronize(backend)` (a full backend drain) - line 673-674.
2. `slru.plan` picks slots on the host (evicting probation-first, line 145-156).
3. Uploads the missing experts with
   `ggml_backend_tensor_set_async(backend, bank, w->data + e*expert_size, slot*expert_size, n*expert_size)`
   (line 692). Consecutive experts going to consecutive slots are merged into
   one copy (line 687-691).
4. `ggml_backend_cuda_set_tensor_async` (ggml-cuda.cu:2739-2747) is a plain
   `cudaMemcpyAsync(H2D)` **on the backend compute stream**
   (`cuda_ctx->stream()`), straight from the model's host weight tensor
   (pageable host memory).
5. The updated slot map is published with another `tensor_set_async` on the
   same stream (line 705) - so the get_rows lookup of the same or later
   compute sees the new map only after the uploads, by stream order.

Ordering guarantee: **GPU stream order**. The copy and the `mul_mat_id` kernel
that reads the slots are in the same stream queue. No host handshake is
involved between them.

### Engine `do_promote()` (llama-moe-tier.cpp:552-584) - runs on a background worker thread

1. `reg.row_alloc(key)` (llama-moe-vram.cpp:180-200): finds a hole or grows the
   region; **marks the row resident immediately** (`row_key_[r] = key`, line 198).
2. `tr_.h2d(row, rptr, sz, ...)` = `cuMemcpyHtoDAsync` (driver API)
   **on a private per-device copy stream** `d.stream`
   (llama-moe-stream.cpp:245), from a **pinned** RAM pool slot
   (`cuMemHostAlloc`, llama-moe-stream.cpp:244, 291-292).
3. `wait_layer(il)` drains the copy stream host-side (line 580).
4. `loader_.drop(key)` frees the RAM slot (a VRAM-resident expert has no RAM
   copy), `PROM_DONE`.

The compute-side gate: `run_layer` calls `activate(il)` (llama-moe-tier.cpp:
689-694) which waits until the worker's claim on the layer is released, and
`wait_layer` again before building the subgraph. So on paper the row is fully
written before the kernel is enqueued.

Ordering guarantee: **host handshakes** (claim/activate + copy stream drain),
across two threads and two streams.

### Differences summary

| | S2 | Engine |
|---|---|---|
| who writes | the compute thread, at fill time, for exactly the experts this batch needs | a background worker, proactively, for the whole scored tier |
| stream | the backend compute stream (same stream as the kernel) | a private copy stream, host-synchronized |
| host source | the model weight tensor (pageable host RAM) | a dedicated pinned RAM pool (SSD-loaded slots, refcounted) |
| copy granularity | merged runs of consecutive experts | one 3.48 MB row at a time |
| resident marking | the slot map is published to the GPU after the uploads (stream-ordered) | the row table is updated on the host before the copy completes (copy completion is host-verified by `wait_layer` before the layer claim releases) |
| RAM copy after upload | the host weights stay (they are the model) | the RAM slot is dropped (single tier) |

## 3. Eviction and lifetime

- S2: SLRU (probation + protected halves) decided synchronously inside `fill()`,
  after the backend sync. No background thread, no timers. Slots are a fixed
  pool; eviction is an overwrite of a slot at the next fill.
- Engine: background manager worker on ticks, hysteresis (3 ticks) + cooldown
  (30 s), steady-state SWAP (D2H out + H2D in of one row,
  llama-moe-tier.cpp:615-661), RAM tier with its own bound
  (`reconcile_ram`, line 407-498), proactive SSD->RAM loads, region grow/trim.

The engine has strictly more moving parts: a second thread, a second stream,
a RAM pool with refcounting, and buffer relocations (new base addresses)
during the run.

## 4. Evidence recap (what the runs showed)

- Two on-all runs (20:41 and 00:34, the second with the monitor moved to the
  other GPU) produced the identical signature: 146 NaN in the il=2 experts
  dump, all at e=2559, the same 13 rows with the same per-row counts; 121 NaN
  in moe_out. The region base was different (0x16EAC00000 vs 0x164A200000).
  => an external writer is ruled out (it would see physical addresses, not
  logical rows); the corruption is tied to row identity or the kernel read.
- The post-kernel slab dump (all 252 rows) is byte-exact vs the GGUF in both
  runs, including the 13 rows. The pre-subgraph scratch dump has zero NaN.
  The kernel wrote 6397440/6400000 cells. => the weights were clean at dump
  time (ms later) and the kernel is what produced the NaN.
- The 13 rows were each written exactly once (a PROM at 11.9-14.5 s,
  interleaved with the RELO growth chain 10 -> ... -> 252 rows). No further
  write to those rows until end of run. The region base has been stable since
  14.4 s.
- The warmup prefill (p1, same T=250, same layer) with the 36-row region state
  was clean; the measured prefill (p2) with the 252-row state has the 13 NaN
  rows. The bug is state-dependent (region row count / ids pattern), which is
  consistent with an addressing/coverage issue in the kernel path, not with
  the weight bytes.
- Old run 16796: the NaN bit pattern was exactly 0x7FFFFFFF (INT32_MAX as
  float32 = NaN), the sentinel pattern used in mmid.cu. Consistent with a read
  that lands on an unwritten/sentinel-filled area instead of weight bytes.

## 5. Differences ranked by suspicion

1. **Tail guard row (S2 has it, the engine does not).** The S2 comment
   (llama-moe-cache.cpp:361) documents that "CUDA MMQ can read past the last
   expert"; S2 absorbs it with the zeroed extra row. The engine region has no
   guard: a read past row 251 is out of bounds (whatever the allocator placed
   next, or pool sentinel bytes - matching the 0x7FFFFFFF NaN bits). Caveat:
   the 13 affected rows are scattered (compact positions 18..191 of 195), not
   just the last row, so the exact over-read site in the kernel still needs to
   be identified in mmid.cu/mmq.cu to confirm the mapping.
2. **The relocate (engine only).** The 13 rows were all promoted while RELO
   growth was in progress. The relocate copies the prefix through pinned
   staging (D2H -> free -> alloc -> H2D, all on the copy stream, ordered), and
   the final state is byte-exact, so the relocate output is verified correct -
   but it is the only mechanism that ever rewrote those rows, and it is
   engine-only.
3. **Two streams + host handshakes (engine only).** The S2 path needs no
   cross-stream reasoning at all. The engine handshake looks structurally
   correct (verified in code), but every extra thread/stream boundary is a
   place where an assumption can be wrong. Reusing the S2 copy mechanism
   (ggml tensor API on the compute stream) would remove the whole class.
4. **Pageable vs pinned host source (S2 vs engine).** The engine's pinned
   source is the faster, more standard choice; not a suspect.
5. **Upload granularity (merged runs vs one row).** Performance only.

## 6. Recommended next steps (one GPU run, then the fix)

Probes (both in the same run, il=2 only, both cheap):
1. **PROM-time readback**: in `do_promote`, after `wait_layer` and before
   `loader_.drop`, D2H the row into a scratch buffer and byte-compare it
   against the RAM slot source; log mismatch count and first offset.
   Answers: "do we write what we mean to write?"
2. **Kernel-time slab readback**: in `run_layer` for il=2, before the subgraph
   is built, D2H the full down portion of the region (252 x 1,740,800 B,
   ~0.5 s) to `down_slab_pre_p{N}.bin`. Compare against the GGUF reference and
   against the post-kernel slab.
   - pre clean => VRAM was correct at kernel time => the kernel read is wrong
     => implement the guard-row fix and pinpoint the over-read in
     mmid.cu/mmq.cu (which (row, column-tile) pairs can land past the buffer).
   - pre dirty on the 13 rows => VRAM was wrong at kernel time => probe 1
     localizes whether the write itself was bad or a later silent modification.

Fixes (S2 code reuse, in order):
a. **Guard row**: allocate the region with `n_rows + 1` rows, keep the last row
   zeroed, never assign it (mirror llama-moe-cache.cpp:362-368 + 485). Small,
   localized change in `llama-moe-vram.cpp` + the view geometry.
b. If probe 1 shows a bad write: switch the promote copy to the S2 mechanism
   (`ggml_backend_tensor_set_async` on the compute stream at fill time) and
   drop the private copy stream + handshakes.
c. Keep the `no_nan` criterion in `check_20_6.py` (done, verified).

## 7. Kernel-side analysis (mul_mat_q), from the code

Both the tiling path (`GGML_CUDA_MMQ_NO_STREAM_K=1`) and the stream-K path
share the same `mul_mat_q` kernel (mmq.cuh:1495, 1528). `NO_STREAM_K=1`
still reproduces the identical NaN signature (the 20:41 and 00:34 runs), so
the defect is inside `mul_mat_q` itself, not in the stream-K fixup. The
`tmp_fixup` zero-fill (mmq.cuh:1522) is irrelevant to the tiling path
(`tmp_fixup` is `nullptr` there, line 1496) - consistent with "stream-K
hypothesis is dead".

Hard constraint from the data type (this narrows the search a lot):
- The down weight is Q8_0. A valid Q8_0 block dequantizes to values in
  roughly [-128, 126]; a dot over 640 such terms with bounded activations is
  always finite. A valid Q8_0 weight CANNOT produce a NaN.
- The input (hidden) is clean (`hidden_full_p2`: 0 NaN), and a non-finite
  hidden value would make EVERY output column NaN, not only column 2559.
  The signature is ONLY column 2559 (the last of the 2560 output channels,
  i.e. the last 680 B = 20 Q8_0 blocks of the row).
- So, for the 13 rows, at kernel time the kernel consumed non-finite bytes
  for the last 680 B of the row: either the weight bytes at the correct
  location were transiently not valid Q8_0, or the kernel read that
  (row, col 2559) tile from the wrong location (OOB / wrong row) and landed
  on pool/sentinel bytes (0x7FFFFFFF = INT32_MAX is the classic sentinel).

MoE addressing in the path the engine uses (mul_mat_id):
- `mm_ids_helper` (mmid.cu) builds the compact row order, `ids_dst` and
  `expert_bounds`. `ids_dst` is a pool allocation padded by `J_best-1` with
  NO initialization (mmq.cu:314, "for unconditional memory access").
- The kernel loads `ids_dst_shared[j] = ids_dst[col_low + jt*J + j]`
  (mmq.cuh:1094/1188/1410) with no bounds check against `col_high`, so the
  last tile of each expert over-reads into the next expert's compact rows,
  and the last expert over-reads into the uninitialized padding. Those
  values index the DST write (`dst[ids_dst[j]*stride + i]`, line 494/1431).
- A garbage `ids_dst` value corrupts the DST (a wild write), not the weight
  read, and it would be non-deterministic (pool garbage). The observed
  signature is deterministic (same 13 rows, same column, same counts, two
  runs at different bases) - this argues for the weight-read side (the last
  680 B location) rather than the `ids_dst` side.

Two mutually exclusive hypotheses remain:
  (W) WRITE-side: the 13 rows' last 680 B were not valid Q8_0 at kernel
      time (the promote/relocate H2D of those bytes completed after the
      kernel read, or wrote them wrong). Probes 1 (readback at write) and 2
      (readback at kernel time) test this directly.
  (R) READ-side: the weight bytes were valid, but the kernel read the
      (row, col 2559) tile from a wrong/OOB location. If probe 2 shows the
      VRAM clean at kernel time, this is the cause; the fix is in the
      `mul_mat_q` weight addressing (last output-channel tile / row stride /
      the tail guard row that S2 has and the engine lacks).

The two probes disambiguate (W) vs (R) in a single run.
