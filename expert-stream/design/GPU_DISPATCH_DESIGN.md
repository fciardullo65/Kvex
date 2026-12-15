# GPU-side dispatch (leva D): design

Status: PROPOSAL, not implemented. Awaiting USER review before any code.

Goal: remove the per-layer host barrier (the `rdsel` sync, ~1204 us, 72% of the
MoE host time) by letting the GPU decide hit/miss and start the hit compute
without waiting for the host. The host learns only the misses, while the GPU
already works, and computes them on the CPU in parallel.

Scope: DECODE ONLY (T == 1). Prefill (T > 1) and the no-VRAM mode keep the
current host-dispatch path unchanged. The barrier cost is amortized over the
batch in prefill, so there is nothing to win there and the risk is not worth it.

## 1. The problem today

Per decode layer the host does (llama-moe-stream.cpp, run_layer):

```
gate claim -> rdsel (D2H selected_experts + ggml_backend_synchronize)
           -> dispatch loop (host reads the k ids, splits hit/miss)
           -> sync (D2H weights + cur)
           -> build hit subgraph + H2D ids + enqueue (async)
           -> cpu_group (misses on CPU, overlaps the GPU hits)
           -> combine (enqueue async) -> gate release (host func)
```

`rdsel` is a hard barrier: `ggml_backend_synchronize` drains the whole stream.
It is unconditional (every layer, any hit rate). Measured steady cost 1204 us
(72% of the 1660 us MoE host time). Part of it is real GPU work draining (the
previous layer's hit + combine, this layer's attention + router), part is the
WDDM sync floor (~320 us), part is co-tenant interference (879-1386 us across
runs, ~808 without the co-tenant).

The root cause: the hit/miss decision is made on the HOST (only the host knows
which experts are resident), but the chosen ids live on the GPU (the router
output). So the host must stop, pull the ids, decide, build the graph, and only
then the GPU can start the hit compute. The GPU idles during the host dispatch.

## 2. The idea (agreed with the USER)

Move the hit/miss decision to the GPU. The GPU has a small map of the VRAM
residents; after the router it looks up the k ids itself, starts the hit compute
immediately, and reports only the misses to the host. The host computes the
misses on the CPU (from the RAM pool, as today) while the GPU is already doing
the hits. The host no longer blocks the GPU per layer.

Two refinements from the USER:

- The GPU map is NOT a full mirror of the host map. It is only the subset of
  VRAM residents (currently ~10-20% of the experts). The host keeps the full
  map (VRAM + RAM + SSD). Movements inside the RAM pool and SSD loads are
  invisible to the GPU.
- A miss marks the expert for PRIORITY PROMOTE: the host flags it so the fill
  thread promotes it to VRAM soonest. The GPU map is updated ONLY when the
  promote is physically realized (the row is filled and the copy is complete).
  Demotes are notified too (delta remove).

## 3. Components

### 3.1 The GPU residency map

Per layer, a device buffer `map[il][n_expert]` of int32:

```
map[il][e] = row   (row > 0)  if expert e is resident in VRAM on row `row`
map[il][e] = 0                if expert e is NOT in VRAM
```

- n_expert = 512, so 2 KB per layer, ~96 KB for 48 layers. Tiny.
- Value 0 means "miss"; the dispatch kernel maps a miss to the per-rank zero
  row (row `r` for rank `r`), exactly like the current host dispatch
  (`min_rows = k`, so rows 0..k-1 are zero rows). The hit subgraph then
  contributes an exact zero for the miss slots, as today.
- The map is a PURE FUNCTION of physical residency. It is updated only by
  deltas emitted when a promote / demote is realized (section 3.3). It never
  reflects a planned-but-not-done move, so the GPU can never believe an expert
  is resident when it is not (no false hit).

### 3.2 The host shadow map and the delta queue

The host (the engine) keeps a shadow `int32[n_expert]` per layer, the source
for the H2D of the map slice. The tier manager owns the physical truth and
emits deltas when it changes it:

- promote realized (`do_promote` fills a row): delta ADD (il, key, row).
- demote / eviction realized (a row is freed or reused): delta REMOVE (il, key).

Deltas go to a per-layer queue (the tier worker is the producer, the stream is
the consumer). The engine drains the queue for layer `il` at the gate claim
(`activate`), applies the deltas to the shadow map, and - if anything changed -
H2Ds the 2 KB slice to the device map on the compute stream BEFORE the dispatch
kernel. Stream order guarantees the dispatch kernel sees the updated map.

Why at the claim: the gate forbids the worker from touching the layer while it
is COMPUTE, so at the claim all realized changes for that layer are queued and
applying them then is race-free. Between a reconcile tick and the next claim the
map may be stale (a just-promoted expert still reads as a miss); that only
costs a suboptimal hit, never a wrong result.

The first fill (block fill at the prefill->decode boundary) and any bulk
reconcile change mark the map fully dirty; the next claim does a full 2 KB H2D
per affected layer.

### 3.3 The dispatch kernel (new, thin CUDA)

A small kernel on the compute stream, run after the router (stream order) and
before the hit subgraph. Inputs and outputs:

```
in :  sel        int32 [k]        the router top-k expert ids (device)
in :  map        int32 [n_expert] the layer's residency map (device)
out:  ids_out    int32 [k]        the mul_mat_id ids (device, the scratch ids tensor)
out:  miss_ids   int32 [k]        the missed expert ids, compacted (pinned host)
out:  miss_cnt   int32            the number of misses (pinned host)
```

Kernel logic (one warp / one thread per slot, k = 10):

```
for r in 0..k-1:
    e   = sel[r]
    row = map[e]
    if row > 0:
        ids_out[r] = row
    else:
        ids_out[r] = r          # the per-rank zero row (exact zero contribution)
        miss_ids[n] = e         # append (atomic append or a per-rank slot)
        n += 1
miss_cnt = n
```

- `ids_out` is the scratch ids tensor the hit subgraph's `mul_mat_id` already
  reads. The host no longer H2Ds it; the kernel fills it on the device.
- The miss list is written to a pinned host buffer so the host can read it
  after the event (section 3.4). Compaction: with k = 10 a per-rank slot
  (miss_ids[r] = e, plus a valid bitmask) is simplest and avoids an atomic
  counter; the host reads the k slots and the mask.
- The kernel also needs nothing else: the router weights and `cur` are D2H'd
  separately (the host needs them for cpu_group only when there are misses).

Integration (open choice, decide at implementation):

- Option A (recommended): a new thin CUDA file (moe-dispatch-thin.cu) exposing
  a C-linkage launch function, called by the engine with the compute stream and
  the buffer pointers. Same pattern as moe-fill-thin.cu. Lightest, no new ggml
  op. Requires the engine to reach the ggml-cuda symbol (same binary); if the
  link is not direct, resolve it through a function pointer at init.
- Option B: a new graph op (GGML_OP_MOE_DISPATCH) enqueued with
  ggml_backend_graph_compute_async, like MOE_FILL. More ggml surface (op enum,
  supports_op, backend dispatch) but no direct symbol dependency.

Both run the kernel on the compute stream, ordered after the map H2D and before
the hit subgraph.

### 3.4 The event-based miss notification

After the dispatch kernel and the small D2H copies (selected_experts for the
scoring, weights + cur for cpu_group), the engine records a CUDA event on the
compute stream. The host then:

1. enqueues the dispatch kernel + the D2H copies + the event;
2. builds and enqueues the hit subgraph (reads ids_out on the device, no H2D);
3. waits on the event (the host stalls until the GPU passes the dispatch
   kernel);
4. reads miss_cnt / miss_ids / sel_host from the pinned buffers;
5. runs cpu_group for the misses (overlaps the GPU hit subgraph);
6. enqueues the contrib H2D (if misses) + the combine + the gate release.

The event wait is the host's only per-layer stall. It is NOT extra wall time:
the GPU is doing real work (draining the backlog, attention, router) during it.
The event fires right before the hit subgraph, so cpu_group overlaps the hits.

Why an event and not a stream sync: a `ggml_backend_synchronize` after the hit
subgraph enqueue would also drain the hits (we want the host to wake up BEFORE
the hits finish). The event is placed right after the dispatch kernel, so the
host wakes as soon as the misses are known and the GPU starts the hits.

tier_tp needs the event API: cuEventCreate, cuEventRecord, cuEventSynchronize,
cuEventDestroy (add to the resolved driver exports). One event per device,
reused (record + synchronize each layer), or a small pool if WDDM serialization
of a single event shows up.

### 3.5 The hit subgraph (unchanged structure)

The hit subgraph build (mul_mat_id over lv.gate_up / lv.up / lv.down, swiglu,
weighted mul) is unchanged. The only difference: ids_t is filled by the dispatch
kernel on the device instead of an H2D from ids_host. The host still builds the
subgraph per layer (the structure is layer-dependent through the lv views and
the scratch offsets); that host cost (~59 us) stays.

### 3.6 The miss path (unchanged) + priority promote

cpu_group is unchanged: it reads the RAM slots, calls load_on_demand for the
SSD misses, computes the matmuls, accumulates the weighted contribution. The
only change is how the misses are learned (the event + the pinned miss list
instead of the host dispatch loop).

Priority promote (the USER's refinement): when the host learns a miss for key,
it marks the key for priority promote in the tier (a score bump or a dedicated
priority flag) so the next VRAM reconcile / flush promotes it ahead of the
colder pending keys. This is host-side policy only; it does not touch the GPU
map or correctness. When the promote is realized (do_promote), the tier emits
the ADD delta (section 3.2) and the GPU map catches up.

## 4. The new decode flow (per layer, T == 1)

```
HOST (inside run_layer, during the main graph compute):
  1. flush_pending / gate claim (activate)            [as today]
  2. drain the layer's delta queue -> update shadow map
     if dirty: H2D the 2 KB map slice (compute stream)
  3. enqueue dispatch kernel (sel + map -> ids_out + miss list)
  4. enqueue D2H: selected_experts (40 B), weights (40 B), cur (10 KB)
  5. record event E
  6. build + enqueue hit subgraph (mul_mat_id reads ids_out on device)
  7. wait event E                                      [overlaps GPU work]
  8. read miss list; record_hit / counters / dbg_hist from sel_host
  9. mark missed keys for priority promote (host policy)
 10. cpu_group (misses, CPU)                          [overlaps the GPU hits]
 11. enqueue contrib H2D (if misses) + combine + gate release (host func)
 12. return; the main graph continues with the next layer

GPU (compute stream, in order):
  ... prev layer hit + combine ...
  attention(il) -> router -> top-k -> sel
  map H2D (if dirty) -> dispatch kernel -> ids_out + miss list -> event E
  hit subgraph (mul_mat_id on ids_out)   [overlaps the host cpu_group]
  combine -> gate release
```

The GPU never idles waiting for the host between the router and the hits. The
host's stall (step 7) is covered by GPU work. cpu_group overlaps the hits.

## 5. Correctness invariants

1. GATE: the layer region is claimed (COMPUTE) for the whole layer compute; the
   worker defers the layer's promote/demote while claimed. The rows the GPU
   reads are physically stable for the layer. (Existing mechanism, unchanged.)
2. MAP ORDER: the map H2D is enqueued before the dispatch kernel on the same
   stream; the deltas are applied at the claim, before the enqueue. The
   dispatch kernel always reads a map that reflects all realized changes up to
   the claim. Stream order, no race.
3. MAP = PHYSICAL RESIDENCY: the map changes only on realized promote/demote
   (delta). A planned move never shows up. The GPU can only under-hit (a
   just-promoted expert reads as a miss until the delta lands), never over-hit.
4. MISS FALLBACK: a miss maps to the per-rank zero row (row r), the same
   semantics as the current host dispatch; the contribution is an exact zero.
5. NO_VRAM / PREFILL: unchanged paths; the new flow is gated on T == 1 and
   tier != nullptr.

## 6. What changes / what does not

Changes:
- run_layer decode path: the dispatch loop + rdsel sync are replaced by the
  dispatch kernel enqueue + the event wait (section 4).
- The tier: emits promote/demote deltas; accepts the priority-promote mark.
- tier_tp: resolves the event API; launches the dispatch kernel (or the engine
  reaches it through the chosen integration).
- New: the per-layer device map + the host shadow map + the delta queue.

Unchanged:
- The hit subgraph structure (mul_mat_id / swiglu / weighted).
- cpu_group and the whole miss path (load_on_demand included).
- The combine, the gate claim/release, the timing/report counters (they read
  the same sel_host / miss list, now sourced from the event).
- Prefill (T > 1) and no-VRAM mode.
- The predictor (head184) and the fill thread: they feed the RAM pool, the GPU
  map does not depend on them.

## 7. Expected gain (honest estimate)

The win is NOT "removing the 10-id PCIe transfer" (40 bytes, negligible). It is:

- Removing the GPU idle window: today the GPU waits while the host dispatches,
  builds the subgraph, and H2Ds the ids (~100 us/layer). The new flow removes it.
- Replacing the full-stream sync (rdsel, WDDM floor ~320 us + drain) with an
  event wait that overlaps GPU work. Part of the 1204 us is real GPU work that
  stays; the removable part is the sync overhead + the idle.

Realistic range: +0.5 to +2 t/s. The upper end needs most of rdsel to be sync
overhead, not real GPU work. This is an ESTIMATE; section 9 measures it. The
USER's reference (~11.5-12 t/s) is close to the "hit rate is not the lever, the
sync structure is" conclusion, so this design targets exactly that gap.

## 8. Risks and open points

- WDDM event latency: the event wait may still pay a round-trip. If it is large,
  the gain shrinks. Measure (section 9). Fallback: batch the event wait (wait
  for 2-3 layers at once) if the pipeline allows, but that complicates the
  miss handling; keep it simple first.
- Dispatch kernel correctness: the miss fallback must match the current zero-row
  semantics exactly (verified: min_rows = k, rows 0..k-1 are zero rows).
- Map staleness window: a promote realized after the claim but before the next
  claim reads as a miss. Suboptimal, safe. The priority promote (3.6) narrows
  the window for the experts that matter.
- The delta queue must not drop or reorder deltas for a layer. A simple
  per-layer lock-free queue (the worker is the single producer per layer, the
  stream the single consumer) suffices.
- Two devices: the map / event / kernel are per device (a layer's dev). The
  engine already splits by dev; the design follows.
- Integration option A vs B (section 3.3): decide at implementation. Option A
  is lighter; option B is more consistent with MOE_FILL.

## 9. Test plan

CPU-only safety net (the tier tests, expert-stream/tier, must stay green):
- The host-side logic (the shadow map, the delta queue apply, the priority mark)
  is testable with the host mock transport (the tests already wire a fake gate /
  transport). Add checks: a delta ADD then a claim updates the shadow; a REMOVE
  clears it; the priority mark bumps the key.
- The dispatch kernel and the event path are GPU-only; they are NOT covered by
  the tier tests.

GPU numerical validation (the USER runs it; the agent must not start inference):
- Build, rebuild the harness (SHA256 match), run the same prompt as the current
  build.
- Correctness: the output tokens must match the current build (the math is the
  same; only the dispatch moved). A token-level diff on a fixed prompt.
- Performance: compare the timing dump (rdsel -> the event wait + dispatch; the
  total t/s). The report dump (vram_hit, tps) must be stable.
- A/B: keep the old path reachable (an internal env gate during development,
  removed before the final) to compare the same build with and without the new
  dispatch, isolating the change.

## 10. Implementation phases (for approval, not started)

1. The host-side skeleton: the device map + the shadow map + the delta queue +
   the tier delta emission + the priority mark. The dispatch still on the host
   (the old path), but the map is kept in sync. Tier tests green. This phase is
   a no-op on the decode path; it only builds the plumbing.
2. The dispatch kernel + the event path, wired behind the env gate. The decode
   path uses the new flow when the gate is on, the old flow when off.
3. The USER validation (section 9): correctness + performance A/B.
4. Remove the old path (and the env gate) if the validation passes; the final
   code carries only the new flow.

Each phase: tier tests green (Release + Debug), rebuild the harness after any
llama.dll rebuild (SHA256 match), no commit without explicit approval.