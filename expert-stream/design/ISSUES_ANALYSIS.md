# Tiered expert streaming - issues analysis and remediation schedule

Date: 2026-12-05. Status: analysis verified on the code; schedule proposed.
This complements TIERED_EXPERT_STREAMING_PLAN.md (the canonical design). It
lists the measured and code-verified inefficiencies/bugs in the MoE memory
management, their severity, the relationship with the kvex KV-cache module,
and the proposed resolution order.

Issue IDs: I1..I13 are the memory issues; D1 is the decode divergence (the
acceptance blocker). The redesign steps of plan section 5.2 map onto these.

## 1. Module architecture (recap)

The pipeline is a single-responsibility chain, SSD to kernel:

```
llama_moe_expert_index   SSD layout: per-(layer,expert) region descriptors,
                         no weight data read at build time
llama_moe_loader         SSD -> RAM read into exact-size slots bound to the
                         key; drop = evict; transient read (no slot) for the
                         no-VRAM path; one mutex serializes the file reads
llama_moe_ram            RAM substrate: committed pool + exact-size free list,
                         bind/unbind with deferred reader refs, pinned hook,
                         cap, physical contraction (contract, see I5)
llama_moe_score          per-(layer,expert) score float + atomic hits, the
                         exponential decay folded by the manager per tick
llama_moe_tier           the tier manager: background thread, the SOLE mutator
                         of the VRAM regions and the RAM pool; select_vram_set,
                         reconcile, promote/demote/swap, the block fill
llama_moe_vram::region   the per-layer VRAM region: contiguous buffer, fixed
                         stride, per-rank zero rows, holes, grow/relocate/trim/
                         reserve
llama_moe_stream         the engine: per-layer geometry, the CUDA transport
                         (driver API, dynamically bound), the ggml views, the
                         scratch, the prefill buffers, the dispatch (run_layer
                         via GGML_OP_MOE_FILL)
```

Key facts:
- Immutable weights, EXCLUSIVE cache: an expert lives in ONE tier at a time
  (SSD cold, RAM middle, VRAM hot). A promotion frees the lower tier; a
  demotion recreates it. No writeback.
- Single mutator: only the tier manager (background thread) mutates the
  regions and the RAM pool. The main thread at dispatch reads lock-free (safe
  because the per-layer gate forbids the manager from mutating an active
  layer), records the hits, and loads a missing expert SSD -> RAM on demand
  (the only blocking work).
- Two seams: `transport` (dev_alloc/dev_free/h2d/d2h/wait/free_bytes) and
  `gate` (can_touch/activate/claim/release). The engine wires the CUDA path;
  the tests wire host mocks. This is why the CPU suites run without a GPU.
- Per-layer 3-state gate (IDLE/COMPUTE/WORKER): the compute claims (waits for
  the worker op, marks COMPUTE, releases via cuLaunchHostFunc after the GPU
  work); the worker claims (marks WORKER when idle, else defers). can_relocate
  = state != COMPUTE. Serializes the manager ops with the compute, no lock.
- Graph integration: llama-context builds the engine when cparams.moe_stream
  and not no_alloc and ctx DEFAULT; llama-graph replaces the standard MoE FFN
  with GGML_OP_MOE_FILL for the handled layers (validates the constraints:
  no expert bias, no per-expert scale, SILU only, no LoRA/amax).

## 2. Budget allocation (recap)

VRAM (per device):
- Initial: free VRAM via ggml_backend_dev_memory, scaled by moe_vram_cap.
- Runtime, re-measured at EVERY dispatch (stream.cpp run_layer step 3):
  budget_dev[d] = free VRAM + tier occupancy (sum of region rows * slab bytes
  per device). Re-adding our own occupancy keeps the budget stable while a
  co-tenant moves. This is the co-tenant adaptation mechanism.
- select_vram_set (fair-share, tier.cpp): per-layer slice = budget_dev /
  n_live_layers_on_dev; per layer, top-score experts under the slice (uniform
  rows, so the byte cap is the row cap). Replaces the global greedy that
  starved the low-score layers.
- Real-time cap: do_promote measures free_bytes before growing a full region
  (needs grow_rows*stride + headroom); block_fill_layer cuts the keys to the
  free VRAM minus the headroom. No OOM attempt.

RAM:
- Pool cap = moe_ram_cap flag, else 90% of the available OS memory (a safety
  net, not a target).
- ram_bound_bytes = min(total VRAM budget, RAM cap): the RAM tier cannot hold
  more than VRAM can take (it is the block fill source).
- reconcile_ram: (a) EVICT - if the pool is over the bound, discard the
  lowest-score RAM copies (exclude in_set); (b) FILL proactive - load the
  top-score (score > 0) non-resident, not-already-in-RAM experts under the
  bound. NOTE: the fill has no per-tick cap (see I6).
- Pool footprint = committed_bytes - free_list_bytes. Deferred unbinds (live
  reader refs) keep their bytes occupied.

## 3. Score and hotness (recap)

- Main thread at dispatch: record_hit(key) for every routed expert (k per
  layer per token), an atomic counter.
- Manager per tick (~100 ms): score = score * exp(-dt/tau) + hits; hits = 0.
  tau = the time window (default 300 s). The score is the usage frequency over
  that window with an exponential tail.
- No race: the main thread touches only the atomics; the manager is the sole
  writer of the floats.
- The score drives: select_vram_set (top per layer slice), reconcile_ram fill
  and eviction order, the swap pairing (best in / worst out), and the
  hysteresis (pend_ consecutive ticks on the crossing side, hyst_ticks = 3)
  plus the cooldown (30 s since the last move per key).

## 4. Data flow (recap)

Dispatch (run_layer):
1. tier->activate(il) (compute claim) + tier->wait_layer(il) (copy-stream
   sync: the manager may have enqueued a copy just before).
2. prefill -> decode boundary (first T == 1, fill not done): request_fill_and_
   wait -> the manager runs the one-shot block fill (select_vram_set, per
   layer reserve + H2D from the RAM slots, drop the slots), then steady on.
3. VRAM budget re-measured (section 2).
4. D2H of selected_experts + weights (+ cur if there are misses).
5. Classification: per (rank r, token t): record_hit; if T > 32 -> raw id
   (large-batch path); else id = the region row, or the rank r zero row if not
   resident (the pair goes to `missing`).
6. Large-batch path (T > 32): touched set (dedup ascending), fill the per-
   device prefill buffer from the RAM slots, raw ids, mul_mat_id over the
   buffer views, rank-order add chain, sync, release refs, gate release.
7. T <= 32 path:
   - Hit group: mul_mat_id over the region views (misses point to the rank's
     zero row).
   - Miss group: the misses computed on GPU over the prefill buffer (rows
     1..m), the hits point to zero row 0; then the per-rank combine (hit +
     miss, one is an exact zero) and the rank-order add chain (the same order
     as the off tail).
8. Miss-group sync, release refs, gate release via host callback.

No-VRAM mode: every pair on the CPU (cpu_group), transient SSD buffer, H2D of
the contribution.

Steady-state reconcile (per tick): select_vram_set -> hysteresis -> per layer
(worker claim, skip if compute-active): in-place swaps (row rebind, D2H
key_out + H2D key_in), surplus promotes (RAM -> VRAM, drop RAM), surplus
demotes (VRAM -> RAM D2H, hole). Then reconcile_ram.

## 5. Issues (verified on the code)

Severity: HIGH = measured or a concrete latency/correctness risk; MED =
overhead or a real but bounded cost; LOW = minor churn or slow convergence.

- I1. THRASHING region_full. HIGH (measured). The global greedy select_vram_set
  exceeded the region capacity -> promotes failed (region_full = 562537 in RUN
  7) -> retried every tick. The fair-share fixes the target overflow. The
  promote cascade is IMPLEMENTED (2026-12-06 night): do_promote demotes-to-
  make-room (the coldest resident, score-guarded) instead of deferring on a
  full region + short device; make_ram_room backs the demote with the
  coldest-RAM eviction at the cap. The demand-driven compaction (hole
  recovery) complements it on the raw-VRAM side. GPU verification pending.

- I2. STARVATION. HIGH (measured). 15 layers held 16-20 rows vs 120-250
  distinct experts (~90% miss) even with VRAM globally free: a P1 violation
  (degradation before the limit). Fixed by the fair-share (code done, not yet
  GPU-tested).

- I3. ZERO ROWS ~1.1 GiB. MED (P2). min_rows = k = 10 per MoE layer is a
  kernel constraint (mmid.cu counts once per token; a shared zero row would
  lose pairs). Not cheaply removable. Options A-D in plan section 3.2; the
  decision is kernel-gated.

- I4. PREFILL BUFFER ~1.2-1.8 GiB/device, allocated at init, held for the whole
  session (stream.cpp build_scratch). It serves both the large-batch prefill
  and the decode-miss scratch. Redesign: a small decode scratch + lazy
  alloc/free of the big buffer. Redesign step 5.

- I5. contract() NEVER CALLED. MED (RAM waste). llama_moe_ram::contract
  (ram.cpp:111) has no caller in the tier manager. drop returns bytes to the
  free list; the committed bytes stay high (RUN 7: 19.1 GB committed) and are
  never returned to the OS except via unbind_os/contract. No steady-state RAM
  contraction.

- I6. RAM FILL HAS NO PER-TICK CAP -> LOADER MUTEX BLOCKS. HIGH (latency).
  reconcile_ram's FILL loop loads top-score experts until the pool reaches the
  bound, with no cap. Each loader_.load takes the loader mutex (serializes the
  file reads) and does an NVMe read (~1 ms+). A bulk fill can hold the mutex
  for SECONDS, blocking the main thread's on-demand load (expert_host ->
  loader->load) exactly when a miss arrives. The fill is most aggressive right
  after the block fill (the pool needs repopulating), when misses are likely.
  FIX (done 2026-12-05): a per-tick load cap, tier config `ram_fill_per_tick`
  (default 16, 0 = unbounded). The fill loop counts the load attempts and
  breaks at the cap, so the manager never holds the loader for more than ~cap
  loads per tick; the pool still converges over ticks. Test 19 (tier suite)
  verifies the cap bounds the per-tick loads and the multi-tick convergence.
  NOT yet a CLI flag (config default only); a cparams field + flag can be
  added if tuning is needed. Follow-up option: loader priority for on-demand
  loads (a more complete fix than the cap).

- I7. wait_layer PER EXPERT (manager bottleneck). MED. do_promote/do_demote/
  do_swap each do a full cuStreamSynchronize of the copy stream per expert. At
  a high promote rate (RUN 7 on-mixed: 20107 promotes) the manager thread
  serializes ~0.3 ms + sync per expert; it can become the bottleneck. Could
  use events or batching.

- I8. wait_layer PER DISPATCH. LOW. run_layer syncs the layer's copy stream on
  every dispatch. Cheap on an idle stream (~us) but not free; 48 layers * sync
  per token.

- I9. BUDGET RE-MEASURED PER LAYER, NOT PER TOKEN. LOW. run_layer calls
  ggml_backend_dev_memory (cuMemGetInfo, ~10-100 us) per device per layer: 48
  layers * 2 devices = 96 calls per ubatch. Could move to once per token.

- I10. SKIPPED SWAP DELAYS PROMOTE EVEN WITH A HOLE. LOW (slow convergence).
  reconcile_layer pairs to_add/to_remove as swaps (n_swap = min sizes); a
  skipped swap (score guard or cross_ok) leaves key_in unprocessed, and the
  promote loop starts at n_swap. If |to_add| <= |to_remove|, NO promote is
  attempted even if the region has holes. Converges (demote creates a hole ->
  next tick to_remove shrinks -> promote) but serializes demote -> promote
  across ticks, adding latency.

- I11. ZERO-ROW HIT vs MISS GROUP INCONSISTENCY. LOW. The hit group uses
  per-rank zero rows (unique, satisfies the kernel constraint); the miss group
  points every HIT pair to shared zero row 0 (duplicates across the ranks of a
  token). It works because the lost contributions are zero anyway, but it
  relies on a fragile observation - the same class as the zero-row problem,
  masked. Fix together with the zero-row decision (I3).

- I12. do_swap HALF-FAILURE LEAVES A TEMPORARY DOUBLE TIER. LOW. If the H2D of
  key_in fails after key_out is bound, key_out stays in RAM and VRAM.
  reconcile_ram skips VRAM residents in the fill, so the stale RAM copy stays
  bound until key_out is demoted/evicted. Self-healing, minor waste.

- I13. select_vram_set CHURN. LOW. Allocates the full in_set vector
  (n_layer*n_expert bytes) + a per-layer sort every tick. At 48*512 = 24576
  keys it is fine, but it is recurring churn; could be incremental.

- D1. DECODE DIVERGENCE (row 250+). CRITICAL (the 20.6 acceptance blocker).
  on-all and on-mixed diverge from the off baseline IDENTICALLY (same row 251,
  same token: off = 369, test = 27980, max_abs = 30.6, min_cosine = -0.189,
  nan = 0). Because both tier runs diverge the same way, the divergence is
  STRUCTURAL and common to both, NOT in the miss path. Diverging at row 250
  (not row 0) suggests something that changes over generation: a score-driven
  eviction, a never-before-routed expert, or an accumulating numerical effect
  (the zero-row handling in the hit-group MMQ). OPEN, research-heavy. Was
  deprioritized behind the redefinition; it gates the 20.6 acceptance.

## 6. Relationship with the kvex KV-cache module

No direct code coupling - separate subsystems, separate budgets. Indirect
interactions:
- kvex (src/kvex/, kvex-api.h): the dynamic KV-cache manager - LZ4-compressed
  host KV in VRAM, a materialized KV buffer that grows on demand, native FA
  over the dense raw pool, the gather-FA pool (VRAM-only, no tiering). The
  pool grows via cudaMalloc and routes a chunk to the pinned RAM pool when
  cudaMalloc fails - a mini-tier for KV.
- Implicit VRAM contention: the tier budget measures the free VRAM, so it sees
  the kvex allocations as used and shrinks accordingly. Coordination is
  implicit (via the measurement), not explicit.
- Pinned RAM contention: kvex has its pinned RAM pool; llama_moe_ram uses
  cudaMallocHost for the slots. Both consume pinned host memory.
- PCIe / copy-stream contention: both transfer over PCIe during decode
  (expert H2D vs KV decompress/materialize) - bandwidth contention.
- Future (plan section 8.1): UNIFY the MoE and KV-cache memory management into
  a single dynamic manager, so the VRAM/RAM budgets are shared and the
  degradation is global (one limit), not per subsystem. The MoE design here
  (fair-share, score-driven residency, async moves) is the template. The kvex
  gather-FA pool (VRAM-only, fixed per-offset layout) is the simplest
  unification candidate.

## 7. Remediation schedule (proposed order)

The order merges the redesign steps (plan 5.2) with the new issues. Each step:
build CPU-only, run the CPU suites, hash, then the USER runs run_20_6.ps1
(the GPUs are shared). One thing at a time.

Phase 1 - measured performance bugs (concrete, well-understood):
- 1a. PROMOTE CASCADE (fixes I1; redesign step 2). DONE 2026-12-06 night.
   do_promote demotes-to-make-room (the coldest in VRAM, score-guarded: the
   incoming must be strictly hotter) instead of deferring on region_full; the
   promote reuses the hole (no grow, no raw VRAM needed). No cross_ok gate on
   the make-room demote; the cooldown gates the reverse promote. Tests 21/22.
- 1b. make_ram_room (part of I1/I2; redesign step 3). DONE 2026-12-06 night.
   do_demote/do_swap allocate with the coldest-RAM eviction fallback (one
   pass, score asc, skipping in_set) until a slot fits the WHOLE demoted
   expert; the exact-size free list serves it even at the cap. Test 23.
- 1c. RAM FILL PER-TICK CAP (fixes I6). DONE 2026-12-05. Bound the proactive
   fill so the loader mutex is not held for seconds. Implemented as the tier
   config `ram_fill_per_tick` (default 16); the fill loop breaks at the cap and
   converges over ticks. Test 19 added; the tier suite is 181 checks / 0 fail.
- 1d. DEMAND-DRIVEN COMPACTION (the I2 hole recovery, the approved "pezza").
   DONE 2026-12-06 night. region::compact() (two-phase: in-place row
   rearrange via staging + relocate shrink, peak max(old,new), partial fail
   keeps the region valid); the region_full promote gate posts a per-device
   demand, the reconcile compacts the max-holes layer (>= compact_min_holes,
   default 16) of each demanding device. Instrumentation: DBG_TICK per-device
   budget/free, moe_dbg.txt dev column + compaction counters. Tests vram
   10-12, tier 20/20b. GPU verification RUN 9: compaction NEVER FIRED (the
   threshold 16 > the real per-layer hole count, max 10). PATCHED 2026-12-06
   morning (item K): compact_min_holes 16 -> 4 (at or below the per-device hole
   count, dev0 max 7 / dev1 max 10) so both devices compact. RUN 10: compaction
   FIRED (cmp ok=75), decode 3.34 t/s (+45%), but a NaN regression appeared
   (nan_rows=256): compact() left its async copy-stream copies in flight at
   release, the compute read the new base mid-copy. FIXED 2026-12-06 midday
   (item L): wait_layer drain after compact() + in the do_promote grow rollback
   paths (restores the copy -> wait -> release invariant). RUN 11 pending.

Phase 2 - memory overhead (P2):
- 2a. PREFILL BUFFER lazy/free (fixes I4; redesign step 5). A small decode
  scratch + lazy-alloc/free of the big prefill buffer. Frees ~1.2-1.8 GiB
  during the decode.
- 2b. ZERO-ROW DECISION (I3 + I11; redesign step 4). Kernel-gated: do the (A)
  kernel-path verification first; based on the result, the min_rows reduction,
  the (C) kernel fix, or accept (D). Fix the hit/miss zero-row inconsistency
  (I11) together with it. No blind min_rows -> 1.
- 2c. contract() WIRING (fixes I5). Wire the RAM physical contraction to the
  tier manager (steady-state RAM return), or document why it is not needed.

Phase 3 - correctness blocker:
- 3a. DECODE DIVERGENCE (D1). Diagnose the structural divergence (row 250+).
  Open-ended. Can run in parallel with Phase 1, or first if correctness is
  the priority. Hypotheses: the zero-row handling in the hit-group MMQ, the
  combine order, or a score-driven eviction at row 250.

Phase 4 - polish (minor inefficiencies):
- 4a. wait_layer batching / events (I7).
- 4b. skipped-swap promote with a hole available (I10).
- 4c. budget measurement per token, not per layer (I9).
- 4d. do_swap rollback double-tier (I12).
- 4e. select_vram_set incremental (I13).
- 4f. wait_layer per dispatch (I8).

Note on D1: it is the acceptance blocker but open-ended and previously
deprioritized behind the redefinition. Recommendation: diagnose it in parallel
with Phase 1 (the memory fixes are concrete and unblock the performance
goal), or do it first if correctness is the priority. User decision.

## 8. Priority summary

| ID  | Issue                                  | Severity | Status / fix            |
|-----|----------------------------------------|----------|-------------------------|
| D1  | decode divergence (row 250+)           | CRITICAL | open, acceptance blocker|
| I1  | thrashing region_full                  | HIGH     | IMPROVED RUN 9 (753930 -> 326419) then RUN 10 (-> 190887, compaction fired); residual = starved layers; next = cross-layer rebalance |
| I2  | starvation                             | HIGH     | RUN 10: compaction (threshold 4) fired, starved layers grew (L25 67->115, L43 75->125); partial, cross-layer rebalance pending |
| I6  | RAM fill no cap -> loader mutex block  | HIGH     | FIXED (cap + test 19)   |
| I4  | prefill buffer always resident         | MED      | redesign 2a             |
| I3  | zero rows 1.1 GiB                      | MED      | kernel-gated, 2b        |
| I5  | contract() never called                | MED      | new, fix 2c             |
| I7  | wait_layer per expert                  | MED      | polish 4a              |
| I10 | skipped swap delays promote            | LOW      | polish 4b              |
| I9  | budget per layer not per token         | LOW      | polish 4c              |
| I11 | zero-row hit/miss inconsistency        | LOW      | with 2b                |
| I12 | do_swap rollback double-tier           | LOW      | polish 4d              |
| I13 | select_vram_set churn                  | LOW      | polish 4e              |
| I8  | wait_layer per dispatch                | LOW      | polish 4f              |

## 9. Run history (GPU acceptance runs, USER-run)

- RUN 7 (greedy select_vram_set): decode 1.5 t/s on-all; region_full = 562537
  (the I1 thrashing, measured); D1 FAIL (row 250+).
- RUN 8 (fair-share + I6 cap, 2026-12-05, llama.dll C3BD12F5): decode 1.11
  t/s on-all (REGRESSION vs RUN 7), ttft 24586.9 ms, off 5.04 t/s. D1 FAIL
  unchanged (bit-identical 250/506, first_div row 325, max_abs 28.96 row 402,
  min_cosine -0.1696 row 465, nan=0). Counters: promote 5964/1029493,
  region_full = 753930, not_in_ram = 269598; vram 4220/6384 rows (2164 holes,
  ~5.5 GB wasted). Diagnosis: the fair-share gives fair TARGETS but the
  physical allocation is first-come-first-served; the starved layers (15-28,
  39-47: 16-20 rows vs cap 26-36) cannot grow (region_full gate: no holes +
  raw free VRAM < grow_rows*stride + 256 MiB) while the healthy layers waste
  VRAM in intra-buffer holes (trim recovers only the tail, never called).
  Full detail: CHECKPOINT.md sections 1-2.
- RUN 9 (compaction 1d + cascade 1a + make_ram_room 1b, 2026-12-06 09:06,
  llama.dll 0ECDA46E8304C688...): decode 2.30 t/s on-all (2x vs RUN 8 1.11,
  RUN 7 1.5), ttft 11930.5 ms (RUN 8: 24586.9), off 5.04 t/s. D1 FAIL
  unchanged (bit-identical 250/506, first_div row 301, max_abs 29.73 row 355,
  min_cosine -0.106 row 446, nan=0). Counters: promote 5401/497070, demote
  391/391, swap 1717/16884; region_full = 326419 (-57% vs RUN 8), not_in_ram
  = 165249 (-39%); vram 5858/6520 rows (holes 2164 -> 662, the cascade filled
  them). compaction ok=0/blocked=0 - NEVER FIRED. Diagnosis: the demote churn
  spreads the holes thin (max 10 per layer, dev0 max 7 / dev1 max 10) so the
  compact_min_holes=16 threshold never qualified a layer; the starved layers
  (25-28: 24-67 rows, 43-47: 16-75 rows, all FULL/0 holes) stayed blocked
  behind the region_full gate (free 263 MiB < need ~275 MiB, ~12 MiB short,
  headroom = 93% of need). region_full = the starved layers spinning (the
  cascade finds no resident colder than the incoming). Full detail:
  CHECKPOINT.md section 2b.
- RUN 10 (compaction threshold 16 -> 4, 2026-12-06 10:29, llama.dll
  6918D993D74228EA...): on-all decode 3.34 t/s (RUN 9: 2.30, +45%), ttft
  11016.2 ms; off 5.04, on-mixed 2.72. Compaction FINALLY FIRED (cmp ok=75 /
  blocked=0). region_full 190887 (RUN 9: 326419, -41%), not_in_ram 62867
  (RUN 9: 165249, -62%), vram 6014/6525 rows. Starved layers grew: L25 67->115,
  L43 75->125, L44 65->97 (L26-28, L45-47 unchanged). The threshold patch
  WORKED. BUT a NEW NaN regression: nan_rows=256 (EVERY decode row, first_nan
  row 250), token agree=0.496, first_div row 250. on-mixed nan_rows=0, RUN 9
  (cmp=0) nan=0. Root cause (code-verified): compact() enqueues async copies on
  the copy stream (rearrange + relocate prefix H2D into the NEW buffer) but
  compact_requested() released the layer WITHOUT a wait_layer drain; the compute
  activated on the new base (repoint_views) and read the rows mid-copy ->
  uninitialized VRAM -> NaN; the first bad token poisoned the KV cache so every
  later row was NaN. The same latent race was in do_promote's rptr-null / h2d-
  fail rollback paths after a row_alloc grow. FIX (item L): wait_layer after
  compact() in compact_requested() + wait_layer in the two do_promote rollback
  paths (restores the copy -> wait -> release invariant). Tier suite green 246/0.
  llama.dll + harness rebuilt: 3F9B9C1E308B0CED... (2026-12-06 10:45:36).
- RUN 11 (PENDING, USER): compact async-drain NaN fix (item L) on top of RUN 10.
  llama.dll 3F9B9C1E308B0CED... (harness synced). Expect: nan_rows back to 0,
  the RUN 10 perf KEPT (decode ~3.34 t/s, cmp ok>0, region_full ~190k, starved
  layers grown). D1 still FAIL expected (the token chain diverges in the decode
  rows but WITHOUT NaN). If clean: the next perf step is the cross-layer
  rebalance (demote healthy coldest residents to feed the starved), a bigger
  change needing USER sign-off.