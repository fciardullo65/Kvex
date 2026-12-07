# Tiered expert streaming - architecture and design

Date: 2026-12-05 (revision). Status: design agreed with the user.
This is the single source of truth for the MoE expert-streaming memory
management. It supersedes the 2026-11-27 plan where the two conflict.
The older designs (FLOW 1 / UERM / size-class bank, DUAL_ASYNC) are RETIRED;
their descriptions are kept only in section 0 (what was retired and why) so
nothing confusing survives in the active sections.

Revision 2026-12-05 adds: the project constraints and the beat-baseline goal
(section 1), the promote/demote/evict cascade (section 2.6), the memory
management redesign P1-P4 (section 3), a correction on the zero rows
(section 3.2), and the future directions: the KV-cache unification and the
compute parallelism (section 8).

## 0. The break from the old project

The old design (DUAL_ASYNC_STREAMING_DESIGN.md, ARCHITECTURE_DECISIONS.md)
built a fixed per-size-class VRAM bank sized at init, driven by the UERM
token-window policy, with FLOW 1 promoting at use time and FLOW 2 prefetching.
That design is RETIRED. What changed:

- The fixed size-class bank is GONE. VRAM is a set of dynamic per-layer
  regions (the module `llama-moe-vram`), no fixed size, no per-class quota,
  exact per-expert sizing, real VRAM return.
- The UERM token-window policy (`moe_window`, `moe_cooldown`) is GONE.
  Residency is driven by a per-expert SCORE (usage frequency over a time
  window) plus the VRAM/RAM budgets.
- FLOW 1 (promote-at-use, UERM events) is GONE. It is replaced by a TIER
  MANAGER: a background thread that moves experts between the RAM and VRAM
  tiers to match the score-driven target, without touching the layer that the
  computation is currently running.
- FLOW 2 (SSD->RAM prefetch with UERM admission) is GONE. It is replaced by
  a small LOADER (SSD->RAM, no admission policy).

What is KEPT (reused as is, or with small changes):
- `llama_moe_ram`: the RAM substrate (committed pool, exact-size free list,
  key->allocation binding, pinned alloc hook, cap). The tier manager is its
  only policy driver.
- `llama_moe_expert_index`: the per-(layer, expert) GGUF region descriptors
  (the SSD layout). Reused by the loader.
- `llama-moe-vram`: the dynamic per-layer region (pure logic, tested).
- The CUDA transport seam (driver API, dynamically bound) and the per-layer
  compute-event gate (no interference with the running layer).

Retired files (deleted): `llama-uerm.*`, `llama-moe-flow1.*`,
`llama-moe-flow2.*`.

## 1. Project constraints and goals

The goal is an ultra-optimized inference engine that runs LLMs on
non-expensive consumer hardware and, at minimum, BEATS llama.cpp.
Integration convenience with the baseline is NOT a goal: it is a cost to
remove wherever the performance justifies it. An engine that ends up below
llama.cpp has no reason to exist. (Agreed with the user, 2026-12-05.)

Four hard constraints govern the memory management (and, by extension, the
future KV-cache management):

- P1. Dynamic memory: the performance must degrade only when a limit is
  physically reached, never before. No layer may starve while VRAM is
  globally free.
- P2. Do not waste VRAM: VRAM is the most precious resource for speed. The
  standing overhead (padding, scratch buffers, guards) must be minimized.
- P3. Keep the hottest MoE in VRAM: the VRAM hit rate must be maximized so
  the performance improves. The VRAM holds the top-score experts per capacity.
- P4. RAM<->VRAM moves as small as possible and async to the compute: the PCI
  transfer is very costly for the inference speed. Moves are overlapped with
  the compute and minimized in volume.

Two performance regimes, both served by this design:

1. The model fits in VRAM (the 20.6 test case): streaming cannot beat the
   "off" baseline here (it only adds overhead). The goal is to MATCH it:
   remove the thrashing, the zero-row padding and the standing scratch so the
   streaming engine approaches the off run (all resident, zero miss). Today
   it is 1.5-2.72 t/s vs off 5.02 t/s; the gap is thrashing + overhead.
2. The model is larger than VRAM (the real use case): here streaming beats
   llama.cpp, which either falls back to the CPU (slow) or pages via mmap
   (slow I/O). The bet: the hot set in VRAM + async cold streaming > llama.cpp
   paging. High hit rate and small/async transfers are everything.

## 2. The settled architecture

### 2.1 Immutable weights, three tiers

Expert weights never change. The SSD always holds the complete authoritative
copy. RAM and VRAM are two cache levels above it. Moving down a tier is
DISCARDING the copy (no writeback anywhere). The per-(layer, expert) state:

```
score    (float,  owned by the tier manager)
hits     (atomic, incremented by the main thread at dispatch)
in_ram   (bool,   a RAM pool slot is bound to the key)
in_vram  (bool,   a region row of the layer is bound to the key)
```

This is an EXCLUSIVE cache: an expert lives in ONE tier at a time (SSD cold,
RAM middle, VRAM hot). A promotion frees the lower tier; a demotion
recreates it.

### 2.2 The score

The main thread, at dispatch, increments `hits[layer][expert]` for every
routed expert (k per layer per token). The tier manager, per tick (~100 ms):

```
decay = exp(-dt / tau)          // once per tick
for every expert: score = score * decay + hits; hits = 0
```

With `tau` = the time window (minutes, a flag) the score is the usage
frequency over that window with an exponential tail. The main thread never
touches the floats (only the atomic hits), so there is no race.

### 2.3 The tiers (from score + budgets)

- VRAM tier: the top-score experts that fit the VRAM budget, allocated FAIR-
  SHARE per layer (section 3.1), not by a greedy global pass.
- RAM tier: the next top-score experts, up to the RAM cap.
- SSD only: the rest.

The VRAM budget is measured at runtime (free VRAM via the backend memory
query); a shrinking budget shrinks the VRAM tier -> demotions -> real VRAM
return. The RAM cap defaults to 90% of the available RAM, overridable by a
flag; 0 = no cap.

### 2.4 No RAM mirror of the VRAM tier

An expert in the VRAM tier does NOT keep a RAM copy. A promotion copies the
RAM slot to VRAM and then FREES the RAM slot. A demotion RECREATES the RAM
copy with an async D2H, then frees the VRAM row. Cost: one D2H per demotion
(~0.3 ms), always on the background thread, never on the main thread. This
keeps the RAM pool from permanently duplicating the whole VRAM footprint.

### 2.5 The tier manager (the sole mutator)

A single background thread, the ONLY mutator of the VRAM regions and of the
RAM pool. Per tick it:

1. Advances the score (2.2).
2. Computes the target tiers (2.3) with the fair-share allocation (3.1) and
   the hysteresis (2.8).
3. Reconciles the current state toward the target, per layer, SKIPPING the
   layer that the computation is currently running (the per-layer compute
   event gate), using the promote/demote/evict cascade (2.6):
   - PROMOTE (RAM -> VRAM): only if the score beats the coldest in VRAM;
     makes room by demoting the coldest (cascade), then H2D into the freed
     row and free the RAM slot.
   - DEMOTE (VRAM -> RAM): async D2H to recreate the RAM copy, then free the
     VRAM row. If the RAM pool is full, it evicts the coldest in RAM first
     (cascade).
   - EVICT (RAM -> SSD): discard the lowest-score RAM-tier copy (pool over
     the cap, or to make room for a demote).
   - RAM FILL (SSD -> RAM, proactive): load via the loader.
   - SLOW REBALANCE (rare): trim a layer's region to its resident count when
     it stays below for a sustained period; grow only when a layer
     persistently needs more rows.
4. The main thread, at dispatch, only: reads the region row / RAM slot of the
   active layer (lock-free, safe because the gate forbids the manager from
   mutating an active layer), loads a missing expert SSD->RAM on demand (the
   only blocking work, an NVMe read), updates the hits, and measures the
   free-VRAM budget.

Non-interference: the manager checks the per-layer compute event gate before
any mutation (DMA, row alloc/free, relocate) of a layer; an active layer is
skipped and retried at the next tick.

### 2.6 The promote / demote / evict cascade (the confirmed rules)

The guiding rule: "the coldest is pushed down one step". A promote of a hot
expert can cascade: free a VRAM row (demote the coldest VRAM->RAM) and, if
the RAM pool is full, free a RAM slot (evict the coldest RAM->SSD). The VRAM
converges to "the hottest experts per capacity" and the `region_full`
thrashing disappears (the promote makes room instead of deferring).

| Move | Condition | Victim | If the target is full |
|---|---|---|---|
| PROMOTE RAM->VRAM | `score(new) > score(min in VRAM)` (+ hysteresis, cooldown) | the coldest IN VRAM | demote the coldest (maybe more) until a row is free |
| DEMOTE VRAM->RAM | (consequence of the promote) | - | EVICT the coldest in RAM (maybe more) until a slot fits the WHOLE expert |
| EVICT RAM->SSD | pool over the bound, or to make room for a demote | the coldest IN RAM | - |

The rules (verbatim from the user, 2026-12):

- "A MoE is promoted only if its score is higher than the lowest score among
  the MoEs in VRAM; in that case the MoE in VRAM that undergoes a demote is
  precisely the one with the lowest score among all the MoEs in VRAM; if the
  space is not sufficient, also demote other MoEs among those with the lowest
  value." (VRAM = always the hottest MoEs per capacity.)
- "If the RAM is exhausted and you have to demote from VRAM, then you must
  free space in RAM, by evicting one or more MoEs with the lowest score among
  those in RAM." (The freed space might not be enough for the whole demoted
  expert, so one or more evicts.)

The implementation (where it intervenes in `llama-moe-tier.cpp`):

- `do_promote`: if the region is full and cannot grow, find the coldest
  resident (row_of > 0, min score), DEMOTE it (with RAM eviction if needed),
  then retry the row alloc. No more `region_full` + return.
- `do_demote` / `do_swap`: if `ram_.allocate` returns nullptr (RAM full),
  call `make_ram_room(sz)` which evicts the coldest in RAM until allocate
  succeeds.
- `make_ram_room` (new, private): iterate `ram_.for_each_bound`, sort by
  score ascending, `loader_.drop` the coldest until there is room for the
  whole demoted expert. EXCLUDE the experts that are VRAM targets (`in_set`),
  as `reconcile_ram` does: evicting an expert being promoted would force an
  SSD reload (churn). The VRAM residents have no RAM copy (exclusive cache),
  so they are not at risk.
- The make-room demote and its eviction have NO `cross_ok` gate of their own
  (otherwise the promote could never make room). The hysteresis (2.8) stays
  on the promote decision (already approved by cross_ok).

### 2.7 The prefill: accumulate, then a block fill

- CASE 1 (no expert VRAM): the router requests the experts, they are read
  from the SSD at dispatch and computed on the CPU. No pool, no fill.
- CASE 2 (VRAM on one or more devices):
  - DURING prefill: experts load into RAM on demand, computed (CPU for the
    no-VRAM experts, GPU for the resident ones). The score accumulates. No
    promotion during the prefill.
  - AT the prefill->decode boundary, a BLOCK FILL (per layer), executed by
    the tier manager (the main thread signals it and waits for completion
    before the first decode step; no layer is active at the boundary):
      1. VRAM set = top-score experts under the fair-share budget (3.1).
      2. Per layer: create the region (that layer's VRAM-set experts + the
         zero rows, 3.2) in one allocation, H2D each expert directly from its
         pinned RAM slot, free the slot.
      3. The rest of the pool stays in RAM (the RAM tier).
  - The block fill creates regions fresh (no resize, no D2D). The score is
    used once (at the boundary) for the selection.

The large-batch prefill (T beyond the S2 cache max_batch) uses the per-device
prefill buffer (section 3.2): the touched experts are materialized there and
computed with raw ids (the same bytes and the same kernels as the off prefill).

### 2.8 Hysteresis

A tier crossing (promote / demote / evict) happens only when the expert stays
on the other side of the cutoff for N consecutive ticks (default 3) AND a
cooldown (default 30 s) has passed since its last move. This stops a boundary
expert from ping-ponging every tick. Both values are flags.

### 2.9 The staging buffer

A pinned RAM buffer, at most one full layer of the layer being relocated. It
is used ONLY by the rare post-fill resize (the region relocate), allocated on
demand at the first relocate and sized per layer. The block fill does not use
it (the source is the RAM pool itself, pinned).

### 2.10 The region (`llama-moe-vram`)

The dynamic per-layer region: one contiguous buffer (its own allocation), so
the explicit trim really returns the excess VRAM (the old buffer is freed).
Key facts (verified on the code, 2026-12):

- The contiguous fixed-stride layout is a KERNEL constraint: the MMQ indexes
  `base + row * stride`, one view per layer. Changing it (a segmented region,
  indirect addressing) is a kernel change, deferred.
- The slab is the EXACT expert size from the index plus a small guard tail
  (one align unit) so the MMQ, which reads past the nominal K ("phantom K"),
  hits zeros instead of the next row (the NaN fix). The per-slab waste is a
  few hundred bytes to a few KB; it is NOT the big overhead.
- `row_free` marks the row free (a hole), reused by the next promotion (no
  grow). The trim (the real VRAM return) is an explicit `trim()` called by
  the slow rebalance (rare).
- The zero rows (rows 0..min_rows-1) and the region sizing are redesigned in
  section 3.2 and 3.4.

## 3. The memory management redesign (P1-P4)

This section is the agreed revision (2026-12). Where it conflicts with the
earlier plan, it wins.

### 3.1 P1: fair-share allocation (replaces the greedy global selection)

The current `select_vram_set` is a greedy global per-score pass under a
per-device budget: it sorts ALL experts (all layers) by score and assigns
them until the budget runs out. It does not know the real capacity of each
region, so the target exceeds the capacity, the promotes fail (`region_full`)
and they retry every tick (thrashing). It also starves 15 layers (16-20 rows
vs 120-250 distinct experts, ~90% miss) even when the VRAM is globally free:
a degradation before the limit (P1 violation, measured in RUN 7).

The redesign: FAIR-SHARE. Each layer gets a target of
`budget_dev / n_layers_on_dev`. Each layer promotes its own top-score experts
within its own cap. No layer can devour another's budget, so there is no
starvation. The degradation (miss) appears only when a layer's cap is
physically exhausted. This is the simple baseline (agreed: start here); the
feedback-driven marginal reallocation (move VRAM toward the layer with the
highest marginal hit-rate gain) is a later evolution.

### 3.2 P2: overhead reduction

#### The zero rows (CORRECTION, 2026-12-05)

Every MoE layer reserves `min_rows = k` zero rows (rows 0..k-1) per region so
a not-resident (rank, token) pair can map to a valid zero row (the hit group
contributes 0, the miss group provides the real value). At k=10 and ~48 MoE
layers this is ~1.1 GiB of standing VRAM (P2 cost).

An earlier note in this doc claimed the "unique (row, token)" requirement was
a convention. THAT WAS WRONG. Verified on the primary source
(`ggml-cuda/mmid.cu`, the `mm_ids_helper` kernel, used by the MMQ path in
`ggml-cuda/mmq.cu`): the kernel launches one block per expert and counts
`it_compact` ONCE PER TOKEN (the warp-reduce at mmid.cu:62-64,98). If two
ranks of the SAME token reference the SAME row (a shared zero row), one of the
two pairs is lost or miscounted. The per-rank zero rows (row r for rank r)
keep every token's missing pairs on DISTINCT rows, so the kernel never sees
two pairs of a token on one row. The constraint is REAL; `min_rows = k` is a
kernel-safety design, not a free choice.

(Note: the decode miss group points every HIT pair to row 0, which looks like
a violation; there the lost contributions are 0 anyway (hit pairs contribute
0 in the miss group), so it happens to work. It is NOT a proof that a shared
zero row is safe for the hit group.)

The elimination options, with their REAL costs (no cheap win):

- (A) Reduce `min_rows` from k to 1 (shared zero row). Saves ~90% (~1 GiB),
  BUT it is UNSAFE for the hit group's MMQ path unless verified that the
  dedup kernel is never exposed to duplicate ids. Decode (T=1) likely uses the
  mmv path (no dedup), but the prefill (T <= 32) path must be checked. Gated
  on a kernel-path verification; do NOT assume it is safe.
- (B) promote-on-miss: on a decode miss, promote the expert into the region
  (demoting the coldest) and compute from the region row, so the pair is not
  "missing". More tier-native, can remove the zero-row references, BUT it
  conflates compute with cache management (evicts a hot expert on every miss)
  and the tier manager promotes asynchronously, so missing pairs can still
  exist at dispatch. A design change, not a trivial one.
- (C) Kernel fix: make `mm_ids_helper` handle multiple ranks per token per
  expert (the "correct" fix if we want to remove the zero rows cleanly). A
  CUDA change, moderate cost, must preserve bit-identity.
- (D) Accept the zero rows for now (~1.1 GiB). The current safe state.

Recommendation: (D) for now (it is kernel-forced and safe); if the VRAM
pressure becomes critical, do the (A) verification first (cheap), and only if
that fails, the (C) kernel fix. Do NOT do the risky min_rows->1 blind.

#### The prefill buffer

The per-device prefill buffer (`n_expert x slab_max`) is allocated at init
and held for the whole session (~1.2-1.8 GiB per device). It serves two
different needs:
- The large-batch prefill (T > 32): the batch touches up to 512 experts, the
  region (~136 rows) cannot hold them all, so they are materialized in the
  buffer and computed with raw ids.
- The decode-miss scratch (T=1): the misses (<= k=10) fill rows 1..m.

llama.cpp does not have this buffer (its weights are resident); it is an
artifact of the streaming design. The redesign (least cost now):
- The decode uses a SMALL scratch (k rows, ~25 MB), not the big buffer.
- The big prefill buffer is lazy-allocated at the first large-batch prefill
  and FREED after the prefill (it is not needed during the decode, which is
  the long phase). This frees ~1.2-1.8 GiB per device during the decode.
- The prefill "waves" through the region (promote->MMQ->evict, waves of
  ~136 experts) would remove the buffer entirely, but change the MMQ
  accumulation order (bit-identity risk). Deferred as a later optimization.

### 3.3 P3: the hottest per capacity (the promote cascade)

See 2.6 for the detailed rules. The VRAM holds the top-score experts per
layer capacity; the fair-share (3.1) guarantees no layer starves. Together
they maximize the effective hit rate at a given capacity.

### 3.4 P4: minimal + async moves (the region sizing)

The current region grows on demand, but each grow is a RELOCATE: it copies the
whole prefix via staging (D2H + H2D), hundreds of MB over PCIe. Frequent
grows saturate the bus (P4 violation). The contiguous fixed-stride layout is a
kernel constraint (2.10); changing it is a kernel change, deferred.

The redesign: size the region ONCE to the fair-share at init (based on the
real free VRAM). In the steady state the promotes REUSE the holes
(row_free/row_alloc), so there is NO relocate. A slow, rare rebalance (one
relocate per layer, amortized) handles the large hot-set changes. The
thrashing is gone with the promote cascade (2.6): the promote no longer fails
with `region_full`, it makes room. This is "dynamic at init" (depends on the
free VRAM at load) + "stable in steady state" (zero relocate churn); it is
NOT a fixed per-class size (the old retired design).

## 4. Module map

| module | action | role |
|---|---|---|
| `llama-moe-score.{h,cpp}` | KEEP | the per-(layer, expert) score + hits, the decay |
| `llama-moe-tier.{h,cpp}` | KEEP + rework | the tier manager: background thread, tick, reconcile, the promote/demote/evict cascade, `make_ram_room`, the fair-share target, the block fill, the hysteresis; the sole mutator of the regions + RAM pool |
| `llama-moe-loader.{h,cpp}` | KEEP | the SSD->RAM read (and `drop` = the evict); no admission policy |
| `llama-moe-ram.{h,cpp}` | KEEP | the RAM tier pool (the substrate); the tier manager drives it |
| `llama-moe-index.{h,cpp}` | KEEP | the SSD layout (expert region descriptors, `alloc_bytes` = the slab + guard) |
| `llama-moe-vram.{h,cpp}` | KEEP | the dynamic per-layer region (grow/trim/reserve/relocate, the holes) |
| `llama-moe-stream.{h,cpp}` | KEEP + rework | the engine: per-layer regions, run_layer reads, dispatch (hits, on-demand SSD->RAM load, budget), the prefill buffer (lazy/free), the boundary block fill |
| `kvex` (`src/kvex/`) | EXISTING (parallel) | the dynamic KV-cache management (section 8.1); to be unified with the MoE management in the future |

Test targets (CPU-only, no GPU):
- `expert-stream/score/test_score.cpp`
- `expert-stream/vram/test_vram.cpp`
- `expert-stream/tier/test_tier.cpp` (mock transport + fake RAM backend)
- `expert-stream/loader/test_loader.cpp` (fake reader + fake RAM backend)

## 5. Implementation status and plan

### 5.1 Done (the original plan, steps 1-11)

The score, the loader, the region, the tier manager skeleton, the
steady-state reconcile, the RAM fill/evict, the block fill, the no-VRAM case,
the engine wiring and the old-module retirement are built and the CPU suites
pass (tier 168, loader 69, vram 419, score 22 checks). The 20.6 GPU
acceptance is the user's hand-off (the GPUs are shared; no autonomous GPU
work). The prefill GPU fix (B) and the decode miss GPU fix (B) are in; the
decode bit-identity is still open (a structural divergence, not in the miss).

### 5.2 The redesign plan (new, in order)

Each step: build CPU-only, run the CPU suites, hash, then the USER runs
`run_20_6.ps1 -Force` (the GPUs are shared). One thing at a time.

1. FAIR-SHARE allocation: `select_vram_set` -> a per-layer cap
   (`budget_dev / n_layers_on_dev`); each layer promotes its own top-score.
   Kills the starvation (P1) and the `region_full` target overflow.
2. The PROMOTE CASCADE: `do_promote` demotes-to-make-room (the coldest in
   VRAM) instead of failing with `region_full`. Kills the thrashing.
3. `make_ram_room`: `do_demote`/`do_swap` evict the coldest in RAM (excluding
   `in_set`) until the RAM slot fits the whole demoted expert.
4. The ZERO-ROW decision: do the (A) kernel-path verification (3.2); based on
   the result, either the min_rows reduction, the (C) kernel fix, or accept
   (D). No blind change.
5. The PREFILL BUFFER: a small decode scratch + a lazy-alloc/free prefill
   buffer. Frees ~1.2-1.8 GiB during the decode.

(Deferred: the feedback-driven marginal allocation, the prefill waves, the
tick-frequency tuning, the KV-cache unification, the compute parallelism.)

## 6. Testing and acceptance

- CPU-only (this project, no GPU): the score, loader, vram and tier test
  targets must all pass. They cover the pure logic: the decay, the SSD read,
  the region grow/trim/reserve/relocate, the reconcile (the cascade), the
  hysteresis, the block fill, the eviction, `make_ram_room`, the fair-share.
- GPU (the user): 20.6 on-all (bit-identical suffix >= n_gen + the token
  chain identical vs the off baseline) and on-mixed (max-abs <= 0.5, cosine
  >= 0.999). The block fill must complete before the first generated token
  for on-all. The thrashing counters (`region_full`) must go to ~0 after the
  cascade.

## 7. Risks and open notes

- Bit-identity coverage: at the cutover the VRAM holds everything seen so
  far (maximal). A generated token that requests a never-before-routed expert
  loads it into RAM and computes it, which can break bit-identity from that
  token. The guarantee is "no new experts in the generated tokens".
- The decode divergence (the 20.6 blocker): on-all and on-mixed diverge from
  off IDENTICALLY (same row 251, same token), so the divergence is
  STRUCTURAL, common to both tier runs, NOT in the miss path. Still open.
- The zero-row elimination is kernel-gated (3.2): do not reduce `min_rows`
  without the kernel-path verification. The ~1.1 GiB is the current safe cost.
- The prefill waves (3.2) change the MMQ accumulation order: bit-identity
  must be re-verified before adopting them.
- The RAM cap default (90% of the available RAM) is a safety net, not a
  target. Eviction only if it is actually hit.
- All work stays uncommitted on `feature/expert-stream` until the user
  approves a commit.

## 8. Future directions

### 8.1 The unified memory management (MoE + KV-cache)

The KV cache is ALREADY managed dynamically on this system (the `kvex` module,
`src/kvex/`: the LZ4-compressed host KV cache in VRAM, the materialized KV
buffer that grows on demand, the native FA over the dense raw pool). It is a
parallel, working system. In the future the MoE and KV-cache memory
management will be UNIFIED into a single dynamic manager, so the VRAM/RAM
budgets are shared and the degradation is global (a single limit), not per
subsystem. The MoE design here (the fair-share, the score-driven residency,
the async moves) is the template for that unification.

### 8.2 The compute parallelism

For each layer, the MoEs in RAM and in VRAM must be computed IN PARALLEL:
under certain limits the compute on the RAM can even be an ADVANTAGE (not
just a fallback). Also, the MoEs must be exploited in parallel across the
GPU cores. This is a future theme (it changes the dispatch and the kernel
scheduling), but it is recorded now because it changes the project strategy:
the memory design (P1-P4) must not block it. The fair-share (3.1) and the
async moves (3.4) are compatible with a parallel compute (the RAM-resident
experts can be computed while the VRAM ones are, on separate streams/cores).