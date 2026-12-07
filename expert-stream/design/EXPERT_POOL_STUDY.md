# Expert layout study: per-layer regions vs a dynamic slot pool

Date: 2026-12-06. Status: STUDY, no code changed. It answers the USER question
of 2026-12-06: "are we adapting our code to the llama.cpp kernel, and is that
the problem? could we manage the MoE of a layer as a dynamic list (add/remove,
no waste, like a normal object list)?"

## 0. TL;DR (read this first)

1. The kernel is NOT the constraint. `ggml_mul_mat_id` reads the expert weights
   as `src0[ids[b]]`: a fixed-stride weight buffer indexed by ROW IDS. It does
   NOT require one buffer per layer. A single shared per-device slot pool is
   fully compatible. **Zero kernel changes.**
2. The complexity we have been fighting (holes, relocation, compaction, the
   move gates, the NaN race) comes from OUR per-layer region design. That was a
   design choice, not a kernel requirement.
3. A dynamic slot pool is exactly the "dynamic list" you asked for, and it
   deletes that complexity. It is a tier/vram refactor, not a kernel change.
4. BUT the pool does NOT solve the real bottleneck that RUN 11 exposed:
   CAPACITY. In decode the model touches ~357 distinct experts per layer while
   only ~147 fit in VRAM. Most experts miss, whatever the layout.
5. RUN 11 also shows the streaming path (on-all 2.28 t/s) is still ~2.2x
   SLOWER than the off baseline (5.04 t/s). The layout is not why. That needs a
   separate strategic answer (section 6).

So: your instinct is half right. We ARE carrying complexity that the kernel
does not force on us, and the pool removes it. But the pool is a cleanliness
win, not a speed win. The speed problem is capacity + misses, and it is the
one that decides whether this engine can beat the baseline at all.

## 1. RUN 11 facts (verified on the run, 2026-12-06 10:57)

- The NaN fix (item L) WORKED: nan_rows=0 (RUN 10: 256). no_nan PASS.
- Real decode on-all: 2.28 t/s. RUN 10 showed 3.34 t/s, but that was a NaN
  ARTIFACT: with NaN logits the model emitted degenerate repeated tokens, so
  layer 0 touched only 30 distinct experts (high hit rate, fast). RUN 11 has
  real output: layer 0 touches 357 distinct experts. RUN 11 (2.28) ~= RUN 9
  (2.30): the compaction work did NOT move real speed.
- Capacity: layer 0 decode hits=2570, distinct=357, vram=147/157 rows. The
  model wants ~357 experts per layer, VRAM holds ~147. ~210 per layer are not
  resident and miss (RUN 9 MOE_MISS ~75% of decode dispatches had >=1 miss).
- on-all 2.28 t/s < off 5.04 t/s. The streaming path loses to the baseline by
  ~2.2x. on-mixed (1536 MiB cap) is 2.72 t/s, also below off.

## 2. What the kernel actually requires (verified in code)

`ggml_cuda_mul_mat_id` (ggml-cuda.cu:2189) dispatches to mmvq / mmvf / mmq /
mmf. Every one of them takes (src0 = weights, src1 = input, ids) and computes,
per (token, rank) b, the product `src0[ids[b]] @ src1[b]`. The weights are read
through the ids, at a uniform per-expert stride.

Consequences:
- The kernel does not care WHAT the id space is. It can be a per-layer row
  index (current design) or a global slot index into a shared pool. Both are
  just integers in `[0, n_rows)`.
- The kernel does not care whether several layers share one weight buffer.
  Each layer's subgraph passes its own ids; the buffer is just memory.
- The only hard requirements: a fixed per-expert stride, and ids in range.
  Our experts are uniform size (slab 2534400 B), so a uniform-stride pool is a
  perfect fit.

The current per-layer view (repoint_views, stream.cpp:1165) sets
`t->data = region_base + gate_off` and `t->ne[2] = n_rows`. A pool changes only
what `region_base` points at (the pool) and what the ids mean (slot indices).
The ggml tensor plumbing is the same; the CUDA buffer registration
(`tier_tp::buffer_of`) is the same. No kernel diff.

## 3. Where our complexity actually comes from

The per-layer region design forces, one after another:
- a fixed-stride buffer per layer -> each layer has its own committed rows;
- experts come and go -> row_alloc / row_free -> HOLES inside each buffer;
- holes waste VRAM and block growth -> relocate (grow/shrink) and compact();
- relocate moves a whole buffer under a running model -> the move gates
  (can_relocate / claim / release) and the async copy-stream drain (the NaN);
- per-layer buffers cannot share free space -> a starved layer (L47: 16 rows)
  cannot use the holes of a healthy layer -> fair-share slices + starvation.

Every one of these exists to maintain the mapping "expert -> a row of THIS
layer's private buffer" and to keep that buffer a valid fixed-stride tensor.
The kernel never asked for a private per-layer buffer.

## 4. The dynamic slot pool (the "dynamic list")

Model: one pool per device, allocated once at init, never relocated.
- The pool is a flat array of N slots, each slot = one expert row (uniform
  stride, same slab layout as today).
- A layer's resident experts are a LIST of slot indices (the dynamic list).
- add expert  = pop a free slot from the device free list, H2D the row, record
  (layer, expert) -> slot. O(1).
- remove expert = D2H (if a RAM copy is wanted), push the slot to the free
  list, drop the record. O(1).
- The mul_mat_id ids for a layer are that layer's slot indices. The kernel is
  unchanged.

What this DELETES:
- per-layer holes (slots are fungible, a free slot serves any layer);
- relocate / grow / shrink (the pool size is fixed);
- compact() and the whole hole-recovery machinery (item B/K/L);
- the relocate move gates for base changes (no base ever changes);
- the stranded-space / starvation problem (a free slot is global to the device).

What it KEEPS (unchanged or simpler):
- the score / reconcile logic (it decides WHICH experts to keep, not where);
- a slot free-list allocator (trivial);
- the per-layer resident set (now a vector of slots);
- the async copy drain (still needed for slot H2D/D2H, but there is no
  relocation to race, so the gate surface shrinks a lot);
- the miss group (not-resident experts are still computed out of the prefill
  buffer).

This is precisely "togli e metti come in una lista di oggetti": the resident
set is a list, add/remove are list ops on a free list, no waste (no per-layer
holes), and the VRAM that a layer does not use is available to every other
layer on the device.

## 5. What the pool does NOT solve (be honest)

- CAPACITY. The pool has the same total VRAM. It removes stranded holes (a
  marginal recovery, the RUN 10 holes were ~8% of rows), so it might fit a few
  percent more experts. It does NOT close the 357-vs-147 gap. The miss rate
  stays high.
- SPEED vs the baseline. on-all is 2.28 vs off 5.04. The pool removes overhead
  and bugs, but the dominant cost is the miss path (load the expert from RAM,
  compute it out of the prefill buffer). Until the miss rate or the miss cost
  drops, the pool will not make on-all beat off.
- The NaN class of bugs is already fixed (item L); the pool would remove the
  relocation that caused it, but the fix is already in.

## 6. The strategic question the pool does not answer

Why is the off baseline (moe_stream=False) 2.2x FASTER than our streaming path
on the same model and hardware? The model is 93.7 GB (experts ~62 GB) and VRAM
is 28 GB, so the off baseline cannot be holding all experts in VRAM either.
Hypotheses (NOT yet verified, needs a dedicated pass):
- H1: the off baseline computes the MoE on the CPU (experts in RAM) and only
  the attention on the GPU. For this model the experts are small (n_ff=640),
  so a CPU MoE can be cheap, and it has NO miss path at all.
- H2: llama.cpp already has an expert placement / paging strategy that is more
  efficient than ours.
- H3: our streaming path carries avoidable overhead (reconcile, the per-tick
  gates, the miss-group prefill buffer, the D2H/H2D churn).

If H1 is true, the comparison is "GPU streaming with misses" vs "CPU MoE with
no misses", and the bar to beat is not llama.cpp's GPU path but a CPU path that
never misses. That changes what "winning" means and what to optimize.

This must be answered before investing in the pool, because if the ceiling is
set by capacity/misses, the pool is polish on a slow engine.

## 7. Options and recommendation

- Option A - dynamic slot pool (section 4). Impact: tier/vram refactor, ZERO
  kernel change. Wins: simplicity, removes the hole/relocation/compaction/gate
  complexity and the starvation. Loses: none functionally; it is strictly
  simpler. Does NOT fix capacity or the 2.2x gap.
- Option B - answer the capacity / off-baseline question (section 6) FIRST.
  Impact: investigation. Wins: tells us whether the streaming approach can beat
  the baseline at all, and what to optimize (miss rate vs miss cost vs
  overhead). This is the strategic priority.
- Option C - custom gather kernel (a pointer/offset table so experts can live
  anywhere). Impact: kernel change (the one you wanted to avoid). Unnecessary:
  experts are uniform size, so the fixed-stride pool (A) already gives the
  dynamic list with no kernel diff.

Recommendation:
1. Do B first (cheap, decisive): establish why off is 5.04 and whether a GPU
   streaming path can ever beat it. This decides if the project can win.
2. If the answer is "yes, streaming can win with fewer/cheaper misses", then do
   A (the pool) as the clean foundation, and attack the miss rate (better
   expert placement, prefetch, or a larger effective resident set).
3. Skip C (no benefit over A, and it touches the kernel).

The pool is the right long-term shape and it is what you intuitively asked for.
It is just not the thing that will make the number go up. The number is gated
by capacity and by the baseline's strategy, and that is what B is for.

## 8. Open questions for the USER

- Q1: do you want me to run study B (why is off 2.2x faster; can streaming win)
  before touching the pool? It is CPU-only analysis + at most one instrumented
  GPU run that YOU would launch.
- Q2: if B shows streaming can win, do you approve the pool refactor (A) as the
  next code change? It is a tier/vram rewrite of the residency layer, kernel
  untouched, and it would replace the region/compact/relocate code we just
  patched.
- Q3: or do you prefer to keep the current (now NaN-free) region design and
  spend the effort only on the miss/capacity problem?