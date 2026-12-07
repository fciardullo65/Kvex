# CHECKPOINT - tiered expert streaming (live work state)

> Persistent checkpoint, updated at every milestone. Supersedes the old
> STEP4_WORK_STATE.md (UERM-era, GONE design). Canonical design:
> TIERED_EXPERT_STREAMING_PLAN.md. Issues: ISSUES_ANALYSIS.md.

Last updated: 2026-12-06 (afternoon, RUN 12: Step A did not change the speed,
so the miss compute is not the bottleneck; added the decode timing diagnostic).

## 0. Ground rules (unchanged)

- GPUs shared with the Qwen server: NO GPU runs by the agent. Build/test/
  analysis CPU-only OK. The USER frees the GPUs, runs the tests, pastes results.
- 20.6 acceptance: `expert-stream/step4/run_20_6.ps1` (USER-owned, do NOT
  modify). Launch: `powershell -NoProfile -ExecutionPolicy Bypass -File
  "D:\AI\llama.cpp\expert-stream\step4\run_20_6.ps1" -Only on-all -Force`.
- No commits without explicit user approval. All work uncommitted on
  `feature/expert-stream`, HEAD `ccec6c466`.
- Project docs/comments in English ASCII (no emdash/arrows/unicode). Replies
  to the USER in Italian.
- PowerShell 5.1: no `&`/`&&` inline; no `VAR="..."` at line start.
- User principle: SSD = repository, RAM/VRAM = limited cache - an OOM must
  never surface. P1-P4 constraints (see plan doc).

## 1. State snapshot

- Steps 1-11 green; FIX #1/#2/#3; differential 512-expert bit-identical;
  prefill GPU 100%; guard 4352 B/slab; TEMP instrumentation complete.
- Canonical doc rewritten 2026-12-05. ISSUES_ANALYSIS.md (I1-I13, D1) +
  remediation schedule phases 1-4 done.
- Step 1 fair-share IMPLEMENTED (select_vram_set slice = budget_dev/n_live)
  + test 18. Fix I6 IMPLEMENTED (ram_fill_per_tick cap, default 16) + test 19.
- COMPACTION PATCH ("pezza", item B) IMPLEMENTED 2026-12-06 night:
  - region::compact() (vram.cpp): two-phase - in-place row rearrange down
    via staging (one row at a time, row_key_ updated per row, partial fail
    leaves the region valid: the moved prefix is dense, holes are dead rows)
    then relocate(w) shrink (old freed before new alloc: zero extra VRAM).
    Gate checked up front. region::n_holes() = free expert rows (incl. the
    grow slack = the recoverable amount).
  - Tier hook: do_promote region_full gate posts compact_req_mask_ (bit per
    device, dev_of_layer clamp 0..63); reconcile calls compact_requested()
    after the per-layer loop (steady only): per demanding device, claims the
    max-holes layer (>= compact_min_holes, default 16), compacts, releases.
    Fail -> demand re-posts at the next gate. Counters dbg_compact_/
    dbg_compact_fail_ in dbg_snap + DBG_TICK (cmp=ok/fail) + moe_dbg.txt.
  - Instrumentation: DBG_TICK now prints per-device budget/free (dev=d=budget/
    free, free measured on the first active layer of the device); moe_dbg.txt
    layer lines carry dev=%d; new "# compaction: ok=/blocked=" line.
  - Tests: test_vram 10-12 (integrity/data-follows-keys/shrink/return, gate
    + dense no-op, failed move keeps the region valid + retry completes);
    test_tier 20 (demand-driven: region_full posts demand, layer 1 compacted,
    starved layer untouched, data + zero row intact) + 20b (no demand, no
    compaction). mock_tr extended: free_ok/free_now + mock_free_bytes hook
    (off = cap skipped, old behaviour; env wires it, existing tests safe).
- STEP 1a promote cascade + 1b make_ram_room IMPLEMENTED 2026-12-06 night
  (items E/F): do_promote demotes-to-make-room on the region_full gate
  (coldest resident, score-guarded) instead of deferring; make_ram_room backs
  the demote/swap with a coldest-RAM eviction at the cap. Tests 21/22/23.
- CPU suites green: score 22, loader 69, vram 502, tier 246 = 839 checks,
  0 failures (full suite re-run after 1a/1b).
- llama.dll rebuilt with compaction + 1a + 1b: hash 0ECDA46E8304C688...,
  2026-12-06 01:34:36. Harness DLL sync DONE (item J): the harness dir had a
  stale llama.dll; rebuilt so the USER GPU run tests the new code.
- COMPACTION THRESHOLD PATCH 2026-12-06 morning (item K): compact_min_holes
  default 16 -> 4 (llama-moe-tier.h). RUN 9 showed the demote churn spreads the
  holes thin (max 10 per layer, dev0 max 7 / dev1 max 10), so the 16 threshold
  never fired (cmp ok=0/blocked=0) and the starved layers stayed blocked behind
  the region_full gate. 4 is at or below the per-device hole count so both
  devices compact. Tests 20/20b override to 2 (unaffected); tier suite re-run
  green 246/0. llama.dll rebuilt: hash 6918D993D74228EA..., 2026-12-06
  10:11:00. Harness synced (same hash).
- COMPACT ASYNC-DRAIN NaN FIX 2026-12-06 midday (item L): RUN 10 (threshold
  patch) FIRED the compaction (cmp ok=75) and the perf jumped (decode 3.34 t/s,
  +45% vs RUN 9) BUT introduced a NaN regression (nan_rows=256, all decode
  rows, first_nan row 250). Root cause (code-verified): compact() enqueues
  async copies on the per-device copy stream (the rearrange D2H/H2D + the
  relocate prefix H2D into the NEW buffer) but compact_requested() released the
  layer WITHOUT a wait_layer drain. The compute then activated on the new base
  (repoint_views) and read the rows mid-copy -> uninitialized VRAM -> NaN; the
  first bad token poisoned the KV cache so EVERY later decode row was NaN. The
  same latent race existed in do_promote's two early-return paths (rptr null /
  h2d fail) after a row_alloc grow (relocate). FIX: wait_layer(best) after
  compact() in compact_requested(); wait_layer(il) in the do_promote rptr-null
  and h2d-fail rollback paths. This restores the invariant every other op
  already keeps (copy -> wait -> release). Tier suite re-run green 246/0.
  llama.dll rebuilt: hash 3F9B9C1E308B0CED..., 2026-12-06 10:45:36. Harness
  synced (same hash). NOTE: the CPU tests use a no-op mock wait, so they cannot
  exercise the real stream-drain; the fix is verified by code inspection + the
  invariant match, the GPU run confirms it (nan_rows back to 0).

## 2. RUN 8 (fair-share + I6 cap) - RESULTS and diagnosis

USER ran 2026-12-05 23:28-23:32 (results in expert-stream/step4/results/).

- RESULT: FAIL expected on D1 (not addressed by this run): bit-identical
  250/506, first_non_identical=250, suffix=0; token agree=0.652, first_div
  row 325; max_abs=28.96 (row 402), min_cosine=-0.1696 (row 465), nan=0.
  D1 unchanged (structural, row 250+, on-all == on-mixed divergence).
- Perf: on-all decode 1.11 t/s (RUN 7: 1.5), ttft 24586.9 ms; off 5.04 t/s;
  on-mixed 2.72 t/s (old run). REGRESSION vs RUN 7.
- Counters: promote=5964/1029493 (0.58%), demote=2592/2592, swap=667/1085;
  fail: region_full=753930, not_in_ram=269598 (warmup-accumulated, then
  static), row_alloc_null=0, h2d_fail=0. RAM committed=18.38 GB, max=19.5,
  avail_os=16.3, bound=6654, pending=0. vram=4220/6384 rows (2164 holes).
- 5 transient cuMemHostAlloc OOM (t=113-117 s, pinned pool ~18.5 GB) -
  self-healed (bound=6659 end). Pinned-RAM cap 90%-of-available is aggressive.
- MOE_MISS: 9240 rows (~75% of 12288 decode dispatches with >=1 miss).
- Layer pattern: healthy 0-14 + 29-38 (vram 84-205, cap 163-325); starved
  15-28 + 39-47 (vram 16-20, cap 26-36). Contiguous blocks.

### Root cause (code-verified)

1. Starved layers cannot grow: do_promote gate (tier.cpp:566) fires when
   n_used >= n_rows - min_rows (no holes) and raw free VRAM (free_bytes,
   stream.cpp:285, ggml_backend_dev_memory) < grow_rows*stride + 256 MiB
   headroom (~380 MB). dbg_promote_row_=0: row_alloc never reached.
2. Healthy layers waste ~5.5 GB in holes: regions committed 6384 rows, used
   4220. Holes are intra-buffer (trim recovers only the tail, and trim is
   never called - dead code). Starved layers cannot use them (per-layer
   buffers, no cross-region sharing).
3. Fair-share alone is not enough: the target slice is fair, but the physical
   allocation is first-come-first-served (sequential block fill + region_full
   gate). Total committed approaches free VRAM; early layers take it, later
   ones starve. Greedy (RUN 7) concentrated VRAM on hot experts; fair-share
   spreads targets but VRAM still runs out -> more layers short.

## 2b. RUN 9 (compaction + cascade 1a + make_ram_room 1b) - RESULTS and diagnosis

USER ran 2026-12-06 09:06 (results in expert-stream/step4/results/).

- RESULT: FAIL expected on D1 (structural, not addressed): bit-identical
  250/506, first_non_identical=250, token agree=0.603, first_div row 301
  (RUN 8: 325); max_abs=29.73 (row 355), min_cosine=-0.106 (row 446), nan=0.
- Perf: on-all decode 2.30 t/s (RUN 8: 1.11, RUN 7: 1.5) - 2x vs RUN 8; ttft
  11930.5 ms (RUN 8: 24586.9); off 5.04 t/s. The cascade + fair-share + I6
  more than doubled the decode vs RUN 8.
- Counters: promote=5401/497070, demote=391/391, swap=1717/16884; fail:
  region_full=326419 (-57% vs RUN 8 753930), not_in_ram=165249 (-39%),
  row_alloc_null=0, h2d_fail=0. RAM committed=18.85 GB, bound=6682, pending=0.
  vram=5858/6520 rows (RUN 8: 4220/6384): the holes fell from 2164 to 662
  (the cascade filled them). compaction ok=0/blocked=0 - NEVER FIRED.
- Layer pattern (vram=used/rows, holes = rows-10-used): healthy 0-24 + 29-42
  at the fair-share target (dev0 ~147, dev1 ~138) with 0-10 thin holes (max
  10, L34/L40; dev0 max 7); STARVED 25:67/77, 26:24/34, 27:28/38, 28:28/38,
  43:75/85, 44:65/75, 45:57/67, 46:48/58, 47:16/26 - all FULL (0 holes),
  just small. They are the LAST layers per device.

### Root cause (code-verified)

1. Compaction never fired: compact_requested() (tier.cpp:389) needs
   n_holes() >= compact_min_holes (default 16). The demote churn spreads the
   holes thin (max 10), so no layer qualifies; best stays -1, continue with no
   counter -> ok=0/blocked=0. The "slow rare rebalance" never ran.
2. Starved layers cannot grow: do_promote gate (tier.cpp:696-700) fires when
   the region is full (0 holes) and free_now < grow_rows*stride + headroom
   (256 MiB). need ~ 8*2.53MB + 256MiB = ~275 MiB; DBG_TICK free dev0 = 263
   MiB (dev0=10849223936/275775488), dev1 = 260 MiB. Blocked by ~12 MiB. The
   headroom is 93% of need.
3. region_full = the starved layers spinning: every tick the reconcile retries
   promoting mid-frequency experts into L25-28/L43-47; make_room (cascade)
   needs a resident COLDER than the incoming, but their few residents (16-75)
   are the hottest, the incoming is colder -> no victim -> region_full + a
   compaction demand. The demand posts, but compaction never runs (point 1).
   Deadlock. The block fill is first-come-first-served with the real-time cap
   (tier.cpp:233 avail/row), so the last layers per device starve when the raw
   VRAM runs out; the budget is consumed by the healthy layers at target.

### Fix applied (item K): compact_min_holes 16 -> 4

Lowering the threshold below the per-device hole count (dev0 max 7, dev1 max
10) lets the compaction fire on both devices. It reclaims the ~182 thin holes
(~462 MB) back to the backend without losing healthy-layer capacity (the rows
pack down, the layer keeps its set), opening the gate (only ~12 MiB short) and
letting the starved layers grow. This is the design's "slow rare rebalance",
just with the threshold finally matched to the real hole distribution.
Honest limit: it recovers ~177 rows of growth for the 9 starved + 3 mid layers
(~15-20 rows each), ~20% of the gap to fair-share. The full fix is a rebalance
that demotes healthy-layer residents (cross-layer), a bigger change.

## 2c. RUN 10 (compaction threshold 16 -> 4) - RESULTS and the NaN regression

USER ran 2026-12-06 10:29 (results in expert-stream/step4/results/).

- PERF (the goal, hit): on-all decode 3.34 t/s (RUN 9: 2.30, +45%; RUN 8:
  1.11), ttft 11016.2 ms; off 5.04 t/s; on-mixed 2.72 t/s.
- Compaction FINALLY FIRED: cmp ok=75 / blocked=0 (RUN 9: 0/0). region_full
  190887 (RUN 9: 326419, -41%), not_in_ram 62867 (RUN 9: 165249, -62%),
  promote attempts 259264 (RUN 9: 497070). vram 6014/6525 rows. The starved
  layers grew: L25 67 -> 115, L43 75 -> 125, L44 65 -> 97 (L26-28, L45-47
  unchanged, the recovered VRAM was not enough for all). The threshold patch
  WORKED as designed.
- REGRESSION (new): nan_rows=256 - EVERY decode row NaN (first_nan row 250,
  the first decode row). token agree=0.496, first_div row 250 (base 6297 vs
  test 0), bit-identical 250/506 (only the prompt rows). checks: no_nan FAIL
  (new), token_chain/bit_suffix FAIL (as before), max_abs/min_cosine PASS
  (the NaN rows are skipped by the diff). on-mixed nan_rows=0 (the small budget
  fired few compactions). RUN 9 (cmp=0) had nan=0.

### Root cause (code-verified) - the compact async-drain race

1. tier_tp::h2d/d2h are cuMemcpyHtoD/DtoHAsync on the per-device copy stream
   (stream.cpp:242-267); wait = cuStreamSynchronize (stream.cpp:269). dev_free
   syncs the stream before freeing (stream.cpp:225), so the D2H side of a
   relocate is safe.
2. compact() (vram.cpp:225) enqueues async copies: the one-row-at-a-time
   rearrange (D2H src->staging, H2D staging->dst) then relocate(w) which
   D2Hs the old prefix, frees the old buffer, allocs the new, and H2Ds the
   prefix into the NEW buffer (up to a full layer ~400 MB = tens of ms). It
   never waits.
3. compact_requested() (tier.cpp:406) called release_layer(best) right after
   compact() -> the layer went IDLE while the final H2D was still in flight.
4. The compute activated (gate_activate IDLE->COMPUTE), repoint_views re-pointed
   the views at the NEW base, and the mul_mat_id kernel was enqueued on
   comp_stream - there is NO ordering between comp_stream and the copy stream.
   The kernel read the new buffer mid-copy -> uninitialized VRAM -> NaN logits.
5. The first bad decode token (row 250) poisoned the KV cache, so every later
   decode row was NaN. The prompt rows (0-249) are bit-identical because the
   compaction only runs in the steady state (after the prefill block fill).
- Why RUN 9 / on-mixed had no NaN: RUN 9 never fired a compaction (cmp=0);
  on-mixed (1536 MiB cap) fired few. The race needs a compaction to land during
  a decode step.
- The same latent race (grow + early return, no drain) existed in do_promote's
  rptr-null and h2d-fail rollback paths after a row_alloc grow.

### Fix applied (item L): drain before release

- compact_requested(): wait_layer(best) after compact(), before release_layer.
- do_promote(): wait_layer(il) in the rptr-null and h2d-fail rollback paths
  (the row_alloc grow may have relocated; drain the copy).
- This restores the invariant every other op already keeps: copy -> wait ->
  release. The copies complete on the device before the compute can activate on
  the new base. Cost: one cuStreamSynchronize per compaction (rare) and per
  promote error path; the happy paths already waited per op.
- Tier suite green 246/0. llama.dll + harness rebuilt: hash 3F9B9C1E308B0CED...,
  2026-12-06 10:45:36.

## 3. Night session plan (autonomous, CPU-only)

USER directive 2026-12-06 night: "pezza" = hole recovery (compaction) now,
serious memory redesign later. Do as much as possible.

- [x] A. CHECKPOINT.md created (this file), update constantly.
- [x] B. Compaction patch: region::compact() + n_holes(), tier demand hook
       (compact_req_mask_ + compact_requested), dbg counters, per-device
       DBG_TICK instrumentation, moe_dbg.txt dev column + compaction line.
- [x] C. Tests: test_vram 10-12 + test_tier 20/20b. Suites green:
       score 22, loader 69, vram 502, tier 208, 0 failures.
- [x] D. Rebuild llama.dll, hash. Report for the USER GPU run.
       DONE: hash A05BB9E36A410CD3..., 2026-12-06 01:16:55 (compaction included).
- [x] E. Step 1a promote cascade (I1) IMPLEMENTED: do_promote region_full
       gate -> make_room(il, key, in_set): coldest resident (score < incoming,
       region::key_at row scan) demoted via do_demote, promote reuses the hole
       (no grow). No cross_ok on the make-room demote; the cooldown gates the
       reverse promote. Fail -> defer + compaction demand as before.
- [x] F. Step 1b make_ram_room IMPLEMENTED: allocate + coldest-RAM eviction
       (one pass, score asc, skip in_set) until the slot fits; used by
       do_demote and do_swap (signatures now take in_set). Exact-size free
       list: a dropped same-size slot serves the allocate even at the cap.
- [x] H. Tests 21 (cascade promote), 22 (cascade defer, no colder resident),
       23 (make_ram_room at the RAM cap). Full suite green: score 22, loader
       69, vram 502, tier 246 = 839 checks, 0 failures.
- [x] G. ISSUES_ANALYSIS.md updated: I1 status, schedule 1a/1b/1c/1d marked
       done, priority table, new section 9 run history (RUN 7/8/9).
- [x] I. Rebuild llama.dll with 1a+1b: hash 0ECDA46E8304C688..., 2026-12-06
       01:34:36 (build\bin\Release\llama.dll).
- [x] J. CRITICAL: harness DLL sync. The harness POST_BUILD (CMakeLists)
       copies build\bin\Release -> harness\build\Release ONLY at harness
       build time; run_20_6.ps1 runs step4_dump.exe directly. The harness dir
       had a STALE llama.dll (05/12 18:53, pre-compaction). Rebuilt the
       harness (CPU-only): harness llama.dll now 0ECDA46E8304C688... = the
       new build. WITHOUT this the USER GPU run would test stale code.
       NOTE for future rebuilds: after any llama.dll rebuild, ALSO rebuild the
       harness (or copy the DLL) before a GPU run.

Deferred (USER decisions pending): zero-row A/B/C/D; D1 decode divergence
diagnosis; prefill lazy buffer (2a); contract() wiring (2c); tick tuning.

## 4. Key code facts (verified, do not re-investigate)

- region (llama-moe-vram.{h,cpp}): contiguous buffer, stride = align256(row),
  rows 0..min_rows-1 = per-rank zero rows; row_key_ map (UINT32_MAX = free);
  relocate(new_n_rows) = gate check + staged prefix copy (peak max(old,new));
  row_alloc reuses holes (find_free_row) else grows by grow_rows; trim()
  recovers only the TAIL (never called); reserve() single-alloc grow.
- Staging: shared, (n_expert + max_min_rows) * max_stride bytes (>= one full
  layer). compact() must move one row at a time through it.
- do_promote (tier.cpp:560): region_full gate -> row_alloc -> h2d -> wait ->
  drop RAM copy. do_demote (tier.cpp:599): D2H to RAM slot -> row_free.
  do_swap (tier.cpp:626): in-place row rebind.
- reconcile (tier.cpp:354): select_vram_set -> hysteresis -> per layer under
  claim_layer: reconcile_layer (swaps, promotes, demotes) -> reconcile_ram.
- Gate: claim_layer/release_layer (worker), can_relocate = state != COMPUTE.
  relocate checks can_relocate internally. Copies are async on the per-device
  copy stream (cuMemcpy*Async); dispatch does wait_layer (stream sync).
- Transport (stream.cpp): h2d/d2h = cuMemcpyHtoD/DtoHAsync on d.stream;
  free_bytes = ggml_backend_dev_memory (raw device free); dev_alloc/free =
  ggml backend buffer (free returns to the driver pool, cross-size reuse).
- Device mapping: model.dev_layer(il) matched to gpu_devices (stream.cpp:612);
  tier knows it via cfg.dev_of(il, geom_user).
- Budget (stream.cpp:1397-1427): budget_dev[d] = free_mem(d) + region rows*slab
  per device (re-measured per dispatch).
- Geometry: slab=2534400 B, n_expert=512, k=10, n_embd=2560, n_ff=640,
  n_layer=48, n_vocab=248320; model 93.7 GB; RTX 4060 Ti 16 GB + RTX 3060 12 GB.

## 5. Dead leads (cumulative, CPU-verified) - do not re-investigate

shexp scaling; Hadamard; swiglu clamp; kernel CPU MoE; loader race (FIX #3);
staged-bytes layout; top-k/ids/weights divergence; on-prefill nondeterminism;
hc/attention branches; moe_in tap; GLU vs swiglu_split; race gate residency
read; mismatch key mapping; pool RAM OOM as root cause; stream_k as NaN cause;
VMM pool corruption; display-driver interference.

GONE designs (do not restore): DUAL_ASYNC_STREAMING_*.md, ARCHITECTURE_
DECISIONS.md, UERM token-window, FLOW 1/2, size-class bank, STEP4_WORK_STATE.md
(old UERM-era work state; superseded by this file).

## 6. Next steps (USER)

1. GPU run (USER frees the GPUs first):
   `powershell -NoProfile -ExecutionPolicy Bypass -File
   "D:\AI\llama.cpp\expert-stream\step4\run_20_6.ps1" -Only on-all -Force`
   Tests the compact async-drain NaN fix (item L) on top of the compaction
   threshold patch (item K). llama.dll hash 3F9B9C1E308B0CED... (harness
   synced). Expect: nan_rows back to 0 (the RUN 10 NaN regression gone), the
   RUN 10 perf KEPT (decode ~3.34 t/s, cmp ok>0, region_full ~190k, starved
   layers grown). D1 still FAIL expected (structural, the token chain will
   diverge somewhere in the decode rows but WITHOUT NaN this time).
2. After the run: paste results; confirm nan_rows=0 and the decode did NOT
   regress vs RUN 10 (the drain adds a sync per compaction, should be negligible).
   If clean: the next perf step is the cross-layer rebalance (demote healthy-
   layer coldest residents to feed the starved) - a bigger change, needs USER
   sign-off. Then diagnose D1 (the acceptance blocker); decide zero-row A/B/C/D;
   then Phase 2 (prefill lazy buffer 2a, contract 2c).
3. On a full 20.6 PASS: strip ALL TEMP instrumentation, rebuild, hash, clean
   confirmation run.

## 7. RUN 11 + the Strata pivot + STEP A (decode misses on the CPU)

> NOTE: sections 2/2b/2c/6 are the pre-pivot history (they still frame the
> goal as bit-identity vs off). This section supersedes them on the goal.

### RUN 11 results (the item L NaN fix confirmed)

USER ran 2026-12-06 (results in expert-stream/step4/results/). llama.dll hash
3F9B9C1E308B0CED (item L).

- RESULT: nan_rows=0 (the RUN 10 NaN regression GONE - the wait_layer drain
  fix worked). D1 still FAIL (structural, token chain diverges, 250/506
  bit-identical). The RUN 10 3.34 t/s was a NaN artifact; the real decode is
  2.28 t/s.
- Perf: on-all decode 2.28 t/s - SLOWER than the off baseline (5.04 t/s).
- Diagnosis: layer 0 touches 357 distinct experts, only ~147 fit in VRAM.
  Capacity + misses are the bottleneck, not the layout. The dynamic slot pool
  (EXPERT_POOL_STUDY.md) simplifies the code but does NOT close the gap.

### The Strata pivot (the strategic finding)

Web research + the user's Strata-served model dir (D:\models\models\
qwen4-35b-a3b) + the Strata paper established the real architecture gap:

- Strata runs on ONE GPU (PCIe inter-GPU transfers are the bottleneck). The
  CPU is a coprocessor: ALL experts stay in pinned RAM; per layer the GPU does
  the router, the CPU computes the miss experts in RAM (AVX), the GPU computes
  the VRAM-resident hits. GPU and CPU overlap. One captured CUDA graph per
  window (no per-layer host sync). MTP speculative decoding. Static expert
  profile init + adaptive swap (not purely static).
- The n-gram/PLE table (trunk40.gguf, the hashed n-gram embedding at layer 2)
  is NOT the speed bottleneck (16 rows/token, ~0.5 ms; a memory concern, not
  speed). Expert misses are.
- Our 2.28 vs Strata 80-130 t/s is ARCHITECTURAL, not a layout problem.

### The bit-identity removal (USER decision 2026-12-06)

The 20.6 bit-identity requirement (on-all == off, bit for bit) was imposed by
a previous assistant WITHOUT the user asking (the user opposed it). It is a
MEANS, not an end: correct output is defined by the model, not by one engine's
float arithmetic. It excludes streaming/parallelism by design (any reordering
breaks it) and Strata does not pursue it. The USER decided to REMOVE it and
prioritize speed. NOTE: run_20_6.ps1 / check_20_6.py are USER-owned; the
acceptance redefinition (quality-within-tolerance instead of bit-identity) is
the USER's call.

### STEP A IMPLEMENTED (2026-12-06, this change)

The decode miss path moved from the GPU (H2D of every miss expert over PCIe +
mul_mat_id + a per-layer synchronize) to the CPU (cpu_group, from the RAM
slots). The GPU hit group is enqueued async (the CUDA backend graph_compute
does NOT sync - verified in ggml-cuda.cu), so the CPU miss compute OVERLAPS
the GPU hits. Changes in src/llama-moe-stream.{h,cpp}:

- run_layer decode path: the GPU miss group (the prefill-buffer H2D fill, the
  ids_m, the miss mul_mat_id, the wmiss combine branch, the held refs + the
  per-layer synchronize) REPLACED by: (1) the hit group graph compute (enqueue,
  async), (2) cpu_group(il, g, T, missing) when there are misses (the CPU
  computes them from the RAM slots, the refs taken/dropped inside cpu_group),
  (3) the combine: the rank-order chain over the hit group + the CPU
  contribution (contrib_host H2D into off_contrib, a final add into moe_out).
- The per-layer miss synchronize is GONE (the refs are handled inside
  cpu_group; the slot read ends with the synchronous CPU compute).
- Dead code removed: the decode miss scratch offsets (off_ids_m/off_gu_m/
  off_up_m/off_hidden_m/off_experts_m/off_wmiss/off_comb) from build_scratch
  + the header; ids_miss_host; zero_buf; slab_max_all. The scratch shrinks (the
  miss-group buffers were sized for T_max, a real VRAM saving).
- The router D2H synchronize (run_layer step 4) REMAINS (the host needs the
  router output to dispatch); removing it needs the Strata doorbell (later).
- cpu_group is still SINGLE-THREADED (the miss experts computed sequentially).
  The GPU/CPU overlap is real, but the CPU side is not yet parallel.

Build: llama.dll rebuilt, hash 54799CD7AD53B22E..., 2026-12-06 12:40:08.
Harness (step4_dump) rebuilt, POST_BUILD synced (same hash). Compiles clean
(only the pre-existing MSB8027/C4244 warnings).

### Expectation (honest)

Step A removes the miss H2D storm (the ~720 MB/token of expert bytes over PCIe)
and the per-layer miss sync, and overlaps the CPU misses with the GPU hits.
BUT the CPU misses are single-threaded and the router D2H sync remains, so the
gain is expected to be MODERATE (not the full 80-130 t/s). The jump toward
100 t/s needs:
- STEP B: parallelize cpu_group (the ~6 misses/layer across CPU cores, with a
  per-thread scratch + a contribution reduction; the CPU becomes the real
  coprocessor). This is the "MoE in RAM computed in parallel" the user asked
  for.
- STEP C: the doorbell (remove the router D2H sync) + possibly one captured
  graph per window (the Strata model).

### Next steps (USER)

1. GPU run (USER frees the GPUs): run_20_6.ps1 -Only on-all -Force. llama.dll
   hash 54799CD7AD53B22E (harness synced). Expect: the decode t/s vs the 2.28
   baseline; nan_rows=0 (no new NaN - the CPU path is synchronous, the refs are
   safe); the output is greedy-correct but NO LONGER bit-identical to off (the
   bit-identity is removed by design). The D1/token-chain checks will FAIL -
   expected, the acceptance is being redefined.
2. Paste the results. If the decode improved and is clean: STEP B (parallel
   cpu_group) is the next big win. If the CPU misses dominate (likely), B is
   where the 100 t/s lives.
3. The acceptance redefinition (check_20_6.py: token agreement + cosine + no
   NaN instead of bit-identity) - the USER's call (the scripts are USER-owned).

## 8. RUN 12 (Step A on the GPU) - the result and the diagnosis pivot

### RUN 12 results (2026-12-06, llama.dll 54799CD7AD53B22E)

- on-all decode 2.22 t/s (RUN 11 was 2.28; off baseline 5.04). NO CHANGE.
- nan_rows=0 (clean). D1/token-chain FAIL (expected, the bit-identity is gone):
  agree=0.508, first_div row 251, min_cosine=-0.19.
- Hardware: 2 GPUs (RTX 4060 Ti 16 GB + RTX 3060 12 GB = 28 GB VRAM).
- moe_dbg: promote 5707/511700 (1.1%), region_full=179125, not_in_ram=326867,
  RAM bound=6787/24576 experts, 80 "failed to load expert" (SSD).

### The decisive finding

Moving the miss compute from the GPU (H2D + mul_mat_id) to the CPU (cpu_group)
did NOT change the speed (2.28 -> 2.22). If the miss compute were the
bottleneck, moving it to the slower single-thread CPU would have SLOWED it. It
did not. Therefore the miss compute is NOT the (sole) bottleneck. STEP B
(parallel cpu_group) attacks a cost that is apparently hidden/overlapped, so it
is PUT ON HOLD until the timing says otherwise.

### The real suspects (common to RUN 11 and RUN 12)

- The per-layer router D2H synchronize (run_layer step 5): a full stream drain,
  48x per token. The one true serialization point.
- The tier gate (run_layer step 1): tier->activate + wait_layer waits for the
  worker's per-layer op every layer.
- The VRAM budget query (run_layer step 3): ggml_backend_dev_memory (a CUDA
  driver call) + a 48-layer loop, EVERY layer EVERY token (12288x per run).
- The SSD/RAM fetches in cpu_group: not_in_ram=326867, RAM holds only 27% of
  the experts; each miss not in RAM is a synchronous serialized SSD read.
- The tier thrash: promote fails 98.9% (region_full + not_in_ram).

### The diagnostic instrumentation (this change, llama.dll B35FCD530A913E4F)

Added a decode-only timing breakdown (T == 1) to run_layer + cpu_group +
expert_host, dumped by dbg_dump into moe_dbg.txt. Per decode layer visit (us):
gate, budget, sync, dispatch, cpu (fetch vs matmul), combine, total; plus
ssd_loads, miss_pairs, miss_per_layer, and the host ms per token. This pins
WHERE the decode wall time goes on the next GPU run. Plain counters (the decode
is single-threaded). TEMP, removed before the final acceptance.

Build: llama.dll B35FCD530A913E4F, 2026-12-06 13:20:45. Harness synced (same
hash). Compiles clean.

### Next steps (USER)

1. GPU run (USER frees the GPUs): run_20_6.ps1 -Only on-all -Force. llama.dll
   B35FCD530A913E4F (harness synced). This run is a DIAGNOSTIC: paste the
   moe_dbg.txt "# decode timing" lines. They say which region dominates.
2. Read the timing: if sync/gate/budget dominate -> the fix is the serialization
   (the doorbell / fewer syncs / hoist the budget out of the hot path), NOT
   Step B. If cpu (fetch or matmul) dominates -> Step B (parallel cpu_group) or
   the SSD/RAM residency. The data decides; no more blind optimization.
---

## 9. RUN 13 timing read + the promote bug fix + the quick wins (2026-12-06 14:00)

### The RUN 13 timing read (llama.dll B35FCD530A913E4F)

Per decode layer visit (us): gate=986.8 budget=1362.8 sync=278.2 dispatch=2.0
cpu=2406.5 (fetch=2030.5 matmul=366.1) combine=420.2 total=7253.1. Host
348.15 ms/token vs the ~420 ms wall (2.38 t/s): the decode is HOST-bound
(~83%). Per token: fetch=97.5 ms (28%), budget=65.4 (19%), gate=47.4 (14%),
combine=20.2, matmul=17.6, sync=13.4, and 86.3 ms (25%) UNATTRIBUTED (the
subgraph rebuild + the hit-group enqueue + the MOE_MISS stderr log were not
timed). The miss compute (matmul 17.6 ms) confirms RUN 12: not the problem.
The PCIe is not the problem either (the misses compute on the CPU from RAM).
The traffic that costs is the SSD/RAM read of the expert bytes (fetch).

### The promote bug (the tier thrash root cause)

not_in_ram=1026684 was 83% of the promote failures. Root cause: the RAM FILL
skipped the whole in_set ("the VRAM tier has no RAM copy"), but the promote
is RAM -> VRAM: a target must be in RAM first. The targets starved (never in
RAM), the promote failed, and it retried every tick forever. FIX
(llama-moe-tier.cpp, reconcile_ram): the fill now loads the pending targets
(in_set, not yet VRAM-resident); a VRAM-resident expert is skipped by the
row check (no double tier); the EVict already protects in_set (no fill/EV
thrash). The unused `steady` param of reconcile_ram is removed.

### The quick wins (this change, evidence: the RUN 13 numbers)

1. The VRAM budget (65.4 ms/token, 19%): the driver query + the 48-layer
   sweep ran EVERY layer. The budget feeds the tier reconcile, which runs at
   the tick rate (100 ms), so it is now recomputed at most every 100 ms
   (budget_valid/budget_t cache in run_layer step 3).
2. The MOE_MISS stderr log: the string build + the unbuffered write ran per
   layer with misses. Now behind the MOE_DBG_MISS env (off by default).
3. The `hit` timer: attributes the 86.3 ms blind zone (the miss log + the
   subgraph rebuild + the H2D + the hit-group enqueue) on the next run.

### Build

llama.dll 73638F03FF11E30A, 2026-12-06 14:00:18. Harness synced (same hash,
14:01:09, "copying llama.cpp runtime DLLs next to step4_dump"). Compiles clean.

### Next steps (USER)

1. GPU run: run_20_6.ps1 -Only on-all -Force. Check the moe_dbg.txt lines:
   promote done/attempted (the success rate must rise, not_in_ram must fall),
   budget (must drop to ~0), hit (the blind zone, now measured), fetch.
2. If the misses stay high after the fix: the static pre-load (the Strata
   approach) with the tcclaviger/Qwen3.8-Flash-Next-expert-activation-map
   profile at init, sized to the free VRAM. The dataset is verified to exist
   (per-(layer, expert) hits + importance, 2751 prompts / 28 domains).
3. The gate (47 ms/token) and the hit zone: the data of the next run decides.

## 10. RUN 14 (budget TTL + promote fill fix) - the result and the region_full root cause (2026-12-06 14:54)

### RUN 14 results (llama.dll 73638F03FF11E30A)

on-all 2.37 t/s (unchanged), ttft 15.3 s. Host 350.31 ms/token. The two fixes
of section 9 landed:

1. The budget TTL worked: budget 1362.8 -> 149.8 us/layer (the 48-layer sweep
   is now amortized over the 100 ms tick).
2. The promote fill fix was PARTIAL: not_in_ram 1026684 -> 345338, attempts
   1.24M -> 547K. But the promote is still 5690/547480 (1%). The failure moved:
   region_full=196452 now DOMINATES (was buried under not_in_ram).

Per-layer us: gate=1121.8 budget=149.8 sync=611.9 dispatch=1.7 hit=1047.4
cpu=2436.1 (fetch=2060.8 matmul=366.1) combine=372.7 total=7298.2. The new
`hit` timer exposes the 1047.4 us/layer blind zone. ssd_loads=26103,
miss_pairs=21064, miss_per_layer=1.71. RAM committed=18.97 GB, bound=6811,
max=19.5 GB. vram used_rows=6122/6675.

### The region_full root cause (spec-confirmed, plan 3.1)

`select_vram_set` gives each layer a fair-share budget slice
(budget[dev] / n_live[dev]) but does NOT cap it by the region's REAL data
capacity. The budget counts the whole region (zero rows included) plus the
free VRAM, so the slice implies ~165 rows/layer, but each region's data
capacity is only n_rows - min_rows (~105-154; the per-rank zero rows, min_rows
= k = 10, are kernel-forced, plan 3.2). The per-layer fill confirms it: the
layers sit exactly AT data capacity (150/160, 109/119, 105/115 with min_rows=10,
dbg_vram_fill cap = n_rows). The excess targets are colder than every resident,
`make_room` finds no victim, and the promote retries region_full every tick.
Plan 3.1 names this bug; P3: "VRAM holds the top-score experts per capacity".

### The cuMemHostAlloc OOM (the user's "errori di allocazione")

console.log: `ram_alloc cuMemHostAlloc failed: CUresult=2 CUDA_ERROR_OUT_OF_MEMORY`
x5 at t~98-141 s (the prefill start). The pinned-memory driver limit is BELOW
the pool's bound model (which is OS-free based), so the pool can OOM before the
logical bound. The loader contract: `load` returns false on a bounded alloc
("the caller evicts and retries"), but the FILL just skipped on failure and the
on-demand `expert_host` only WARN + nullptr (a miss pair contributes 0).

### The fix attempts (this session) - BOTH reverted, baseline restored

The tier unit tests (expert-stream/tier, CPU-only, host-mock transport + fake
gate, 246 checks) are the safety net. Both fixes were implemented, tested, and
REVERTED because they broke the tests. The findings are the value here.

1. The capacity cap (select_vram_set, plan 3.1): cap each layer's slice at the
   region's real data capacity `(n_rows - min_rows) * cost`.
   - Attempt 1 (cap on the current n_rows): CRASHED the tier tests (access
     violation). Root cause: a DEADLOCK. A fresh region starts at min_rows
     (data capacity 0), so the cap targets nothing, so no promote is triggered,
     so the on-demand row_alloc that grows the region never runs. The region can
     never grow. (Test 4: n_rows=1, min_rows=1 -> cap 0 -> no promote.)
   - Attempt 2 (cap only when data_rows > 0, i.e. skip a fresh region): the
     deadlock is gone, but 7 checks FAIL in tests 20 / 20b / 21 / 22 (the
     region_full gate + the promote cascade + the compaction demand). Those
     tests set up a region that is full with a target LARGER than the capacity
     and EXPECT the region_full to fire; the cap shrinks the target to the
     capacity, so the region_full never fires and the cascade/compaction paths
     are never exercised. The cap is fundamentally at odds with the region_full
     scenario the tests encode.
   - CONCLUSION: capping the target in select_vram_set is the right DIRECTION
     (plan 3.1) but the implementation must not block the on-demand growth AND
     must leave the region_full safety net reachable. Open design question: cap
     the target by the ACHIEVABLE capacity (current + the growth the free VRAM
     allows) rather than the current n_rows, or handle the region_full excess
     in do_promote/make_room instead of in the target.

2. The evict-before-alloc (reconcile_ram FILL, plan 2.6 EVICT): when a fill
   candidate does not fit under the bound, drop the coldest non-in_set RAM copy
   until it fits.
   - FAILED test 12 (the RAM eviction at the bound): the FILL re-loaded the very
     key the EVICT step had just dropped (thrash). The FILL iterates score-desc
     and loads every score>0 expert; the evicted key is cold but still score>0,
     so the FILL tried to re-load it and evicted a HOTTER resident to make room.
     WRONG: the FILL loads hottest-first, so it never needs to evict to load a
     colder expert. The evict-before-alloc belongs in the promote/demote path
     (make_ram_room, which already does it) and the on-demand path, NOT the FILL.
   - REMOVED. The FILL is back to "skip a candidate that does not fit".

3. The on-demand expert_host eviction: NOT attempted. The score floats are
   manager-only ("the main thread never touches the floats", llama-moe-score.h),
   so a score-based eviction on the compute thread would race. The on-demand
   path relies on the manager's fill and retries at the next dispatch (its
   comment already says so). The cuMemHostAlloc OOM (5x, prefill) is better
   addressed by sizing the RAM bound below the driver's physical pinned limit.

### Current state (baseline, clean)

All of the above reverted. select_vram_set / reconcile_ram are back to the RUN
14 state. The tier tests pass: 246 checks, 0 failures. Rebuilt + harness
synced: llama.dll D6596B8303C87C8E466559328CFAA30D71AEEB4127945EF08E0C6BFEB85252C4
(POST_BUILD copied it next to step4_dump, hashes match). This is the RUN 14
behaviour; the region_full is NOT yet fixed.

### Next steps

1. The region_full fix (the main open item). Two candidate directions, both
   need the tier tests to stay green:
   a. Cap the target by the ACHIEVABLE capacity (current data rows + the growth
      the per-device free VRAM allows), not the current n_rows. Needs the
      free_bytes signal in select_vram_set (or a precomputed per-device grow
      headroom). Must keep the region_full safety net reachable (tests 20-22).
   b. Leave the target uncapped and fix the region_full excess in do_promote /
      make_room: when make_room finds no colder resident, the excess target is
      redundant (the residents are hotter); drop it from the working set for
      this tick instead of counting region_full and retrying every tick.
2. The not_in_ram (345338): the FILL is capped at ram_fill_per_tick=16/tick and
   the RAM bound is min(vram_budget, ram_cap). Check whether the bound or the
   per-tick cap starves the promote targets; the FILL already loads the in_set
   targets (the section 9 fix).
3. The cuMemHostAlloc OOM: size the RAM bound/cap below the driver's physical
   pinned limit (a tuning follow-up).
4. Only if the misses stay high after the region_full fix: the static pre-load
   (the Strata approach, tcclaviger dataset) at init, sized to the free VRAM.

## 11. Pivot to the dynamic expert list + the region_full is NOT the bottleneck (2026-12-06, session close)

### The pivot

The user set the inference / promote performance aside "for a bit" and went to
the ROOT: the VRAM management of the MoE. The ask: the experts of one layer
should live in a DYNAMIC LIST with elementary add / remove / replace operations,
instead of the structure the baseline forces. Deliverable: a report on what
blocks that structure in the baseline integration and the simplest way to remove
the limit, on a SEPARATE branch, without breaking the baseline of other models.

### The report

expert-stream/design/DYNAMIC_EXPERT_LIST_REPORT.md (204 lines, ASCII). The key
finding: THE DYNAMIC LIST ALREADY EXISTS. `moe_vram::region`
(src/llama-moe-vram.h:51-138) is a per-layer dynamic row list with the
elementary operations: add `row_alloc`, remove `row_free` (a hole), replace
`row_rebind`, lookups `row_of` / `key_at` / `row_ptr`, resize `reserve` /
`trim` / `compact`. Bookkeeping is `row_key_` (row -> key). Uniform rows, no
size class, no fixed size.

The kernel contract is ALREADY compatible: `mm_ids_helper`
(ggml/src/ggml-cuda/mmid.cu:33-128) takes `ids` as ROW INDICES into the view's
expert axis (ne[2] = n_rows), NOT as dense model-expert ids. The tier engine
already exploits this (dispatch writes `ids = vram_row(...)` for a resident,
`ids = r` the rank zero row for a miss, src/llama-moe-stream.cpp:1483-1489).
So NO kernel change is needed for a dynamic list. The limit is NOT in the kernel.

What actually wraps the list (the report's sections 4-7): the list is
bookkeeping only (the expert BYTES move in the caller, the promote / demote
H2D / D2H); the policy (select_vram_set / reconcile / budget) is entangled with
it; the per-rank zero rows (min_rows = k); the base is not stable (relocate on
grow). The simplest path: keep the region as the list, EXTRACT the policy, and
STABILIZE the base (reserve the steady set). Additive, on a branch.

### The branch + the first increment

Branch `feature/expert-list` off `feature/expert-stream` (additive, baseline
untouched). First increment (Step 1 of the report): named the membership
operation that was implicit. Added `bool has(uint32_t key) const { return
row_of(key) > 0; }` to the region (src/llama-moe-vram.h, after row_of), with a
comment naming the elementary list operations (add / remove / replace) and the
bookkeeping-vs-bytes split. Tier tests rebuilt: 246 checks, 0 failures.

Build state: `has()` is a SOURCE-ONLY inline addition, UNUSED, so llama.dll was
NOT rebuilt (it is a no-op; the DLL on disk is still the RUN 14 baseline
D6596B8303C87C8E466559328CFAA30D71AEEB4127945EF08E0C6BFEB85252C4, harness in
sync). The next behaviour-changing edit triggers the full llama.dll + harness
rebuild (the POST_BUILD hash-check rule).

### THE KEY INSIGHT: region_full is NOT the t/s bottleneck

Before touching the region_full fix (the section 10 open item), the user asked
"does the promote work?". The honest answer, from the code + the RUN 14 timers,
is that the region_full is mostly NOT the problem, and fixing it will NOT move
the 2.37 t/s. The evidence:

1. The region_full root cause (section 10) is real: `select_vram_set` slice =
   budget / n_live, budget = free VRAM + region occupancy (n_rows * slab, zero
   rows INCLUDED), so the slice over-estimates the data capacity (n_rows -
   min_rows); the excess targets are colder than every resident, `make_room`
   (src/llama-moe-tier.cpp:638-659) finds no victim, region_full retries.

2. BUT the failures are mostly CORRECT. The resident set is already the hottest
   N experts (make_room keeps the hottest; a promote only lands when the
   incoming expert is strictly hotter, the ratchet at src/llama-moe-tier.cpp:632).
   The excess targets are COLDER than the residents: promoting them would EVICT
   a HOTTER expert, which is WRONG. So fixing region_full does NOT change the
   resident set, does NOT change the hit rate, does NOT change the t/s.

3. The retry is cheap: an O(n_rows) scan + one free_bytes query, on the manager
   reconcile (100 ms tick), NOT on the per-token compute critical path.

4. The clean cap (section 10 attempt 2) breaks tests 20-22, which codify the
   region_full scenario on purpose. So the cap is at odds with the safety net.

The REAL bottlenecks (RUN 14, per-layer us, total 7298.2 = 350.31 ms/token):

| timer       | us/layer | share | what it is (source) |
|-------------|----------|-------|---------------------|
| fetch       | 2060.8   | 28%   | load the miss experts from RAM/SSD (inside cpu) |
| gate        | 1121.8   | 15%   | `tier->activate(il)` + `wait_layer(il)`: the compute thread WAITS for the tier manager to release the layer (src/llama-moe-stream.cpp:1392-1401) |
| hit         | 1047.4   | 14%   | "everything between the router sync and the cpu_group": the SUBGRAPH REBUILD + the H2D + the hit-group enqueue (src/llama-moe-stream.cpp:1518-1520, 1798) |
| sync        | 611.9    | 8%    | the router D2H + the backend synchronize |
| combine     | 372.7    | 5%    | the rank-order add chain |
| budget      | 149.8    | 2%    | the amortized budget sweep |

60%+ of the time is fetch + gate + hit, NOT region_full. The `hit` 1047.4 us/
layer is the subgraph rebuild: the MoE sub-graph is rebuilt from scratch every
invocation (`ggml_reset(scctx)` + the tensor rebuild, src/llama-moe-stream.cpp:1723,
1743-1781). That is the most concrete optimisation target (cache the subgraph,
re-point the tensors instead of rebuilding).

### The decision + the next steps

The user chose POINT 1: investigate hit / gate / fetch (the real bottlenecks),
NOT the region_full cleanup. The region_full is documented (sections 10-11) and
left as-is (it is mostly correct behaviour; the cap would break tests 20-22).

Next steps (the next session starts HERE):

1. `hit` (1047.4 us/layer, the subgraph rebuild): the MoE sub-graph is rebuilt
   every invocation. Investigate caching the sub-graph + the tensors and
   re-pointing them (the views are already re-pointed on a base/row change,
   repoint_views, src/llama-moe-stream.cpp:1152-1188; the rest of the subgraph
   could be cached the same way). This is the most concrete win. Gated by the
   tier tests + a GPU run (the USER runs it, GPUs shared with the Qwen server).
2. `gate` (1121.8 us/layer, the compute-awaits-manager sync): investigate
   whether the manager reconcile (or the region_full retries / free_bytes
   queries) inflates the per-layer gate wait. If the gate is general
   compute-vs-manager sync, look at the activate / wait_layer handshake.
3. `fetch` (2060.8 us/layer, the miss load): tied to not_in_ram=345338 (the
   targeted expert is not in RAM -> SSD load) and miss_per_layer=1.71. Check
   the RAM bound / the FILL per-tick cap (section 10 next-step 2) and whether
   the fetch path can be cheaper (the pinned-memory OOM, section 10).
4. The region_full cleanup (section 10 direction b: drop the redundant excess
   target in make_room instead of retrying) is OPTIONAL, for diagnostics /
   targeting cleanliness only. It will NOT move the t/s. Do it only if the
   user wants the promote numbers to look sane.

Constraint reminders (unchanged): the USER runs the GPU tests (GPUs shared with
the Qwen server, the agent must NOT start GPU inference); run_20_6.ps1 is
CANONICAL and USER-owned (do NOT modify); reply in ITALIAN, docs / comments in
English ASCII; NO commit without explicit approval; after ANY llama.dll rebuild
ALSO rebuild the harness (the POST_BUILD hash-check); the tier tests
(expert-stream/tier, 246 checks) are the CPU-only safety net and must stay
green.

## 12. The hit-group sync was the enq cost + the async fix (2026-12-06, session close)

### The instrumentation (first half of the session)

The section 11 plan was to attack the real decode bottlenecks (hit / gate /
fetch), not region_full. Before changing anything, the two big timers were
split so the data would localise the cost:

- `hit` split into `build` (the subgraph rebuild: reset + leaves + H2D +
  repoint + build) and `enq` (the ggml_backend_graph_compute enqueue).
- `gate` split into `act` (the activate busy-wait for the worker to release the
  layer) and `wait` (the wait_layer sync of the worker's last DMA).

New counters in src/llama-moe-stream.h (dbg_t_hit_build_ns, dbg_t_hit_enq_ns,
dbg_t_gate_act_ns, dbg_t_gate_wait_ns), captures + the timing line in
src/llama-moe-stream.cpp. Debug-only, no behaviour change. Tier tests 246/0.

### THE KEY FINDING: ggml_backend_graph_compute is SYNCHRONOUS

ggml/src/ggml-backend.cpp:799-803: `ggml_backend_graph_compute` =
`graph_compute_async` + `ggml_backend_synchronize`. It BLOCKS the host until the
GPU finishes. The decode hit group (src/llama-moe-stream.cpp, the hit-group
block) called the SYNC version, while its own comment said "the CUDA backend is
async, no stream sync here, so the CPU miss group below overlaps the GPU hits".
So the intended overlap never happened: the hit group's GPU time was serialized
before the cpu_group, and the `enq` timer measured the GPU execution, not the
enqueue. The four graph_compute calls in the file: the cpu_group one (backend_cpu,
sync by nature, correct), the big-batch one (has its own explicit sync, correct),
the decode hit group (THE BUG), the combine (sync, the drain point, correct).

### THE FIX (one line): async hit-group enqueue

Changed the decode hit group from `ggml_backend_graph_compute(be, graph)` to
`ggml_backend_graph_compute_async(be, graph)`. Correctness analysis (done before
the change, not after):

- The hit group and the combine are on the SAME CUDA stream -> FIFO order
  unchanged -> the combine reads `weighted` only after the hit group wrote it.
  The numerical results are IDENTICAL to the sync version; only the host-side
  wait is removed.
- No shared data between the hit group (GPU: reads the region views + cur_t,
  writes the scratch) and the cpu_group (host: reads cur_host + the RAM slots,
  writes contrib_host) -> the overlap is legal.
- The gate holds the layer COMPUTE from activate until the gate_release (which
  is enqueued on the stream AFTER the combine) -> the region cannot move while
  the hit group runs.
- The combine stays SYNC: it drains the stream each layer, so the GPU work does
  not accumulate across layers.
- contrib_host: the H2D of contrib_t is enqueued after the cpu_group (unchanged
  order), so its visibility is unchanged.

### The run results (the user ran it; GPUs shared)

Build: llama.dll 2844650AAD94D66D9712045E0AFEC90EA731E9787189E616133265328C2B885A,
harness rebuilt + hash MATCH, tier tests 246 checks / 0 failures.

Two runs, same model/prompt, ~1.5 h apart. The FIRST is the instrumentation-only
build (sync hit group), the SECOND is the async fix:

```
                 gate(act/wait)      budget  sync   dispatch  hit(build/enq)        cpu(fetch/matmul)      combine  total    ms/tok   t/s
RUN A (sync)     772.3(567/205)      96.5    311.0  1.8       765.8(311/454)       1863.0(1559/296)       475.9    5748.0   275.90   3.10
RUN B (async)    536.3(441/95)       95.7    301.8  1.8       346.6(318/29)        1754.1(1457/289)       879.9    5486.3   263.34   3.23
```

RUN 14 reference (section 10, before the instrumentation): gate=1121.8
hit=1047.4 cpu=2436.1(fetch=2060.8) combine=372.7 total=7298.2, 350.31 ms/tok,
2.37 t/s. The runs vary with the co-tenant (free VRAM / RAM residency), so the
absolute numbers move; the RATIOS and the enq split are the signal.

What the async fix did:

1. `enq` 454.3 -> 28.7 us. CONFIRMED: the enq cost was the GPU execution that
   the sync call was waiting for. Now the enqueue is 29 us (pure). The section 11
   hypothesis ("enq dominates -> the CUDA graph enqueue / GPU") is resolved: it
   was the SYNC wait, not the CUDA-graph recapture.
2. `hit` 765.8 -> 346.6 (build unchanged ~311-318, enq collapsed).
3. `total` 5748.0 -> 5486.3 us/layer (-261.7). host/token 275.90 -> 263.34 ms
   (-12.56 ms, -4.6%). decode 3.10 -> 3.23 t/s (+4.2%). A REAL but MODEST win.

### The open puzzle: combine went UP (475.9 -> 879.9)

The hit group's GPU time did NOT fully hide under the cpu_group: it re-appeared
in the combine's sync (combine +404 us, roughly the hit group's ~425 us GPU). So
the overlap is only PARTIAL. If the hit group's GPU (~425 us) really ran during
the cpu_group (~1754 us host), the combine's sync should have waited only for the
combine's own GPU (~430 us), not ~880. Candidate explanations to check next
session (NOT resolved): (a) the hit group's GPU is longer than the enq split
suggested; (b) the GPU work queues behind something (the H2D, the previous
layer); (c) co-tenant GPU contention between the two runs; (d) the cpu_group and
the hit group contend for memory bandwidth. The net is still +4%, so the fix is
a win, but the full overlap is not achieved yet.

### The errors in the run (NOT caused by the changes)

The user asked to check the errors. Two classes, both pre-existing / known:

1. 716 x `tier_tp: ram_alloc cuMemHostAlloc failed ... CUDA_ERROR_OUT_OF_MEMORY`
   (all the console.log errors, one class). The pinned-memory driver limit issue
   already documented in section 10 ("The cuMemHostAlloc OOM"). The RAM pool
   pushes past the driver's physical pinned limit; it is a PERFORMANCE issue
   (experts stay on the SSD), not correctness. The fix is the section 10
   follow-up: size the RAM bound below the driver's pinned limit. The count
   (716, spread over the run) varies with the RAM pressure; it is not a
   regression from the timer/async changes (they allocate nothing).
2. The 20.6 check FAIL (token_chain, bit_suffix, min_cosine; config_identity /
   max_abs / no_nan PASS). This is the OLD bit-identity acceptance criterion.
   Bit-identity was ELIMINATED (the target is quality-within-tolerance) and the
   redefinition of check_20_6.py is the USER's call, still open. The timer and
   the async changes add no computation, so they cannot change a token / logit /
   cosine. The divergence is inherent to the tiered path vs the baseline.

### Build state + what is committed

Branch `feature/expert-list`. ALL work UNCOMMITTED (no commit without explicit
approval). The changes of this session, all in src/llama-moe-stream.{h,cpp}:
the 4 debug timer counters + captures + the timing-line fields, and the one-line
async hit-group fix. The region `has(key)` of section 11 is also still there
(unused). llama.dll 2844650A... on disk, harness in sync, tier tests 246/0.

### Next steps (the next session starts HERE)

1. Resolve the combine puzzle (section 12 above): why the hit group's GPU is not
   fully hidden under the cpu_group. If the GPU work is genuinely ~880 us and
   cannot overlap, the win is capped; if it CAN overlap, find the blocker
   (queueing / contention) and the t/s rises further.
2. The `build` timer (~311-318 us, now the bigger half of `hit`): the subgraph
   rebuild. The cache-the-subgraph + re-point idea (section 11) is still open,
   but note the enq finding reframed it: the win was the async, not the rebuild.
   Re-assess whether the subgraph cache is worth it now that enq is 29 us.
3. `gate/act` (~441 us): the compute busy-waits for the worker. The worker holds
   the layer for the promote/demote copies. Look at whether the reconcile holds
   the layer too long.
4. `fetch` (~1457 us, the biggest single piece): the SSD loads, tied to the
   pinned-memory OOM (the pool cannot pin enough, experts stay on the SSD). The
   section 10 follow-up (size the RAM bound below the driver's pinned limit) is
   the lever here, and it also clears the 716 errors.
5. region_full (section 10-11): still documented, still NOT the t/s bottleneck,
   still optional. Do not touch unless the user wants the promote numbers sane.

Constraint reminders: unchanged from section 11 (the USER runs the GPU tests;
run_20_6.ps1 canonical / USER-owned; reply in ITALIAN, docs / comments in English
ASCII; NO commit without explicit approval; rebuild llama.dll AND the harness
after any llama.dll change; the tier tests 246 checks are the CPU-only safety net
and must stay green).

## 13. The gap was the router D2H + the copies are pageable-slow + pin the buffers (2026-12-06, session close)

### What was added (instrumentation, debug-only)

Five new counters in src/llama-moe-stream.h + captures in src/llama-moe-stream.cpp:

- `dbg_t_rdsel_ns`: the selected_experts D2H enqueue (the gap window [1458-1476]).
- `dbg_t_hit_h2d_ns`: the two H2D copies inside the build (w_dev + ids).
- `dbg_t_precomb_ns`: the contrib H2D + the drain probe + the combine graph build.
- `dbg_t_drain_ns`: the DRAIN PROBE - a `ggml_backend_synchronize(be)` right before
  the combine enqueue (debug-only, gated by dbg_t). It moves the wait from the
  combine into the probe; no functional change (the combine synced right after anyway).
- `dbg_t_rel_ns`: the gate_release host-func enqueue (the gap window [1926-1936]).

The timing line now prints: gate budget rdsel sync dispatch hit (build h2d enq)
cpu (fetch matmul) precomb (drain) combine rel total.

Build: llama.dll A1369B06CAB90FF1FB9F9C5C2EF935B12AAC9D8A96EF039D68BE60F8041C977F,
harness rebuilt + hash MATCH, tier tests 246 checks / 0 failures.

### The run (the user ran it; RUN 16)

2.89 t/s (SLOWER than RUN B's 3.23 - the co-tenant conditions were worse; the
absolute numbers between runs are NOT reliable, the ratios are the signal). Only
4 cuMemHostAlloc OOM errors (vs 716 in RUN 15). ssd_loads=24363, not_in_ram=127957,
fetch=1733. The system was under more load this run.

Timing (us/layer, total=6209.8):

```
gate=607.1 (act=454.2 wait=152.9) budget=102.8 rdsel=1523.4 sync=322.8 dispatch=1.6
hit=373.0 (build=346.6 h2d=344.9 enq=26.3) cpu=2026.8 (fetch=1733.0 matmul=286.0)
precomb=703.3 (drain=566.1) combine=453.7 rel=8.0 total=6209.8
```

Residual = total - sum(all windows) = 87.3 us (the gap is CLOSED; was 1570).

### MYSTERY 1 SOLVED: the 1570 us gap = rdsel (the router D2H wait)

The selected_experts D2H (`cudaMemcpyAsync` D2H to PAGEABLE memory) BLOCKS the host
until the copy completes, and the copy is stream-ordered BEHIND the main graph's
pending GPU work (this layer's attention + router kernels, ~1500 us on this GPU).
So `rdsel=1523.4` is the router wait, previously uninstrumented. It matches the old
gaps (RUN A 1461.7, RUN B 1570.1). It is NOT a bug - it is inherent (run_layer needs
the router output for the dispatch). The gap is the router wait, full stop.

### MYSTERY 2 SOLVED: the combine rise = drain (the hit GPU does not overlap)

`drain=566.1`: the hit group's GPU work was STILL PENDING on the stream at combine
time. With the probe, combine drops to 453.7 (normal, matches RUN A's 475.9) and the
drain shows the 566.1. In RUN B (no probe) combine was 879.9 ~ drain + combine. So
the async fix MOVED the hit-GPU wait from enq into combine, but did NOT eliminate it:
the hit group's GPU (~425 us of work) is stretched to ~2592 us of wall time (cpu_group
2026.8 + drain 566.1) by GPU contention (the co-tenant Qwen server shares the GPU).
The overlap is real but the GPU work is contention-stretched beyond the cpu_group window.

### NEW FINDING: the pageable copies have a ~135-172 us fixed overhead

- `h2d=344.9`: the two H2D pageable copies (w_dev 440B + ids 40B) inside the build
  take 345 us (~172 us each). build=346.6, so the graph construction is only ~1.7 us!
  The "subgraph cache" idea (section 11/12 next-step 2) is DEAD - build is NOT the
  graph build, it is the H2D copies.
- `sync=322.8`: weights D2H (440B) + cur D2H (16KB) pageable, ~160 us each.
- `precomb - drain = 703.3 - 566.1 = 137.2`: contrib H2D (16KB pageable) ~135 us +
  graph build ~2 us.

The overhead is ~FIXED per copy (40B, 440B, 16KB all ~135-172 us) regardless of size:
the signature of the driver's pageable staging / synchronous path under load.
`cudaMemcpyAsync` with pageable memory is effectively synchronous (the host blocks on
the staging round trip). kvex::on_copy was ruled out (mutex + map, ~0.5 us).

### THE NEXT LEVER: pin the host buffers

The 5 host buffers (sel_host, weights_host, cur_host, ids_host, contrib_host) are
`std::vector` = PAGEABLE, resized at setup (src/llama-moe-stream.cpp lines 1020-1024,
sized to Tm). Pinned copies (cudaHostAlloc / cuMemHostAlloc) are true async (~2-5 us),
no staging. Potential saving: h2d (345) + sync (322) + contrib H2D (~135) ~ 800 us/layer
(~13%). The buffers are tiny (~33 KB at decode T=1; Tm-sized at setup), so the pinning
OOM risk is negligible (vs the RAM pool in GB). NOTE: rdsel (1523) would NOT be fixed
by pinning - the wait is for the router kernels (stream ordering), not the copy.
Pinning moves the rdsel wait into the sync (better attribution, same total).

### Where the investigation stopped (the next session starts HERE)

I was checking the buffer allocation (lines 1019-1024: the resize at setup, sized to
Tm) to plan the pinning. The plan: replace the std::vector allocation with a pinned
allocation at setup (cudaHostAlloc or via the tier_tp transport), keep the same .data()
usage. The buffers are used at: the D2H (1466, 1519, 1521), the H2D (1751, 1765, 1850),
the cpu_group reads (1280, 1336), the no_vram path (1719). The pinning must cover all.
The resize is at setup only (Tm = max T), so a one-time pinned alloc at setup works.

### The other levers (deferred)

- fetch=1733 (28%, the biggest item): the SSD loads, tied to the RAM bound sizing
  (section 10 follow-up). not_in_ram=127957 (the worker could not promote because the
  expert was on SSD). Bigger change, tuning-dependent.
- drain=566: the hit GPU contention-stretched. Hard (the co-tenant is not in our
  control). Defer.
- gate/act=454: the busy-wait for the worker. Defer.
- The residual 87.3 us: small, not chased.

### Build state

Branch `feature/expert-list`. ALL work UNCOMMITTED (no commit without explicit
approval). This session's changes: src/llama-moe-stream.{h,cpp} (the 5 new debug
counters + captures + the drain probe + the timing-line fields). llama.dll
A1369B06... on disk, harness in sync, tier tests 246/0.

Constraint reminders: unchanged from section 12 (the USER runs the GPU tests;
run_20_6.ps1 canonical / USER-owned; reply in ITALIAN, docs / comments in English
ASCII; NO commit without explicit approval; rebuild llama.dll AND the harness after
any llama.dll change; the tier tests 246 checks are the CPU-only safety net and must
stay green).

## 14. RUN 17 + the clean run: the copies are latency-bound, the pinning lever is DEAD, pivot to fetch (2026-12-06)

### The pinned staging (section 13 next-step) - implemented and VERIFIED pinned

The five staging buffers moved to host_stage<T> (ptr/pinned/data()), allocated
via tier_tp::ram_alloc at build_scratch (after build_tier sets tier_state),
fallback to std::malloc. An explicit ggml_backend_synchronize(be) after the
selected_experts D2H (the pinned D2H is truly async now).

The MOE_STAGE stderr diagnostic (build_scratch) proved it: `pinned cur=1
weights=1 sel=1 ids=1 contrib=1`, page-aligned ptrs. 5/5 pinned.

### RUN 17 (co-tenant) and the CLEAN run (GPU free) - the verdict

- RUN 17: 2.91 t/s, total=6072.8. h2d=399, sync=381, precomb-drain=139 - NO
  drop vs the pageable RUN 16 (h2d=345, sync=322). The pinned copies did not
  speed up.
- Clean run (no co-tenant): 3.05 t/s, total=4674. The 1400 us gain vs RUN 17
  is the co-tenant absence (rdsel 1307->808, gate act 454->277, combine
  453->263, drain 654->425), NOT the pinning. h2d=372, sync=295 UNCHANGED.

VERDICT: the per-copy cost is a FIXED driver-call latency (~150-185 us per
cudaMemcpyAsync call on this WDDM stack), independent of pinned vs pageable.
Pinning is a bandwidth optimization; these copies are 40B-16KB. The copy lever
(section 13) is DEAD. The pinning code stays (correct, tested, benign) but is
NOT the win. The per-copy latency could only be attacked by FEWER copies
(fusing the H2D into one, or the graph taking host pointers - both big).

### The MOE MISS question (answered)

The user saw no MOE_MISS lines and feared promote was off. NO: MOE_MISS
printing is gated by the MOE_DBG_MISS env var, which run_20_6.ps1 does not
set (verified 0 occurrences). Promote is ACTIVE: promote=5612/325346,
ram_experts growing, miss_per_layer=1.34. The misses are real (ssd_loads).

### The cuMemHostAlloc OOM errors + the SSD pressure: ONE root cause

3x `tier_tp: ram_alloc cuMemHostAlloc failed ... OUT_OF_MEMORY` (worker tid,
after warmup) + ram_committed=18.97GB vs the driver pinned cap ~19.5GB. The
expert working set (~24576 x ~2.8MB ~ 69GB) far exceeds the pinned RAM cap:
not_in_ram=168126, ssd_loads=22712, fetch=1486 us/layer (32% of total, the
biggest item). Same root cause, three symptoms.

### The pivot to fetch: the load path (read-only analysis)

expert_host (src/llama-moe-stream.cpp:1251): ram->acquire_ptr hit = fast;
miss -> loader->load(key) (src/llama-moe-loader.cpp:23): the global mutex,
src.desc + alloc_bytes, ram.allocate (PINNED cuMemHostAlloc, free-list reuse
first), then 3 region reads (gate/up/down slabs, ~2.8MB total) via
llama_file::seek + read_raw (FILE*, no direct I/O; the model files are open
"rb", the harness loads with mmap but the loader reads through the FILE
handles = page cache or disk), the guard-tail memset, ram.bind.

Average per-load cost from the clean run: fetch total 18.3s / 22712 loads
~= 807 us per 2.8MB load. Suspects: the NVMe read itself (~800 us at NVMe
speed), the pinned alloc, the FILE* read path (syscall + kernel copy per
region), the mutex with the manager fill. NO failed loads in the log
(failed to load: 0, evicted at the fetch: 0).

### The increment in flight: the loader phase split

llama_moe_loader gained dbg_load_n / dbg_alloc_ns / dbg_io_ns (atomics);
load() times ram.allocate vs the region read loop; the dump prints a
`# loader: loads=N alloc=X us/load io=Y us/load (alloc share Z%)` line after
the decode timing. This decides between: prefetch overlap (io dominates),
alloc fix (alloc dominates), or the read path (io high but below NVMe speed
= the FILE* overhead).

### Where the investigation stopped (the next session starts HERE)

The loader-split build was running when the session ended. Next: rebuild
llama.dll + harness (hash match), tier tests, USER run, read the `# loader`
line, then choose the fetch lever (prefetch vs alloc vs read path).

### Build state

Branch `feature/expert-list`. ALL work UNCOMMITTED. Pre-loader-split dll:
861576F0D3A36B9C4C2F31E590C444F9A75B836A6DD5CFC98AC2B0F01412D232 (harness in
sync, tier 246/0). The loader-split build was in flight.

Constraint reminders: unchanged (USER runs the GPU tests; run_20_6.ps1
canonical / USER-owned; reply in ITALIAN, docs / comments in English ASCII;
NO commit without explicit approval; rebuild llama.dll AND the harness after
any llama.dll change; the tier tests 246 checks must stay green).

### The final goal (the user's target, from the Strata monitor 2026-12-06 20:23)

Strata (the co-tenant server, serving the agent itself) runs qwen4-35b-a3b-ud-q4_k_xl
on the same RTX 4060 Ti: decode 143 t/s, VRAM hit rate 86-95% + ~0.2% PCIe,
DISK READ 0.0 MB/s, 4868 experts cached in 15.4/16 GB, GPU load 98%, 108 W.
The goal for the expert-stream engine: the decode latency dominated by the GPU
compute, the miss cost near zero, NO SSD reads in the decode steady state.
Note: Strata is a different, smaller model (3B active) - the comparison is the
SHAPE of the numbers (hit rate ~90%, zero disk), not the absolute t/s.

## 15. The loader split verdict + the pool is pinned-capped + the pageable fallback (2026-12-06)

### The loader phase split (the section 14 instrument) - the verdict

The run (Strata co-tenant active) printed:

```
# loader: loads=26844 alloc=273.8 us/load io=2882.6 us/load (alloc share 9%)
```

VERDICT: the SSD read I/O is 91% of the load cost, the pinned alloc only 9%.
The "alloc fix" lead is DEAD. Each load costs ~2.9 ms (2.8MB at ~1 GB/s).

### The real bottleneck: the pool is pinned-capped, the working set thrashes

- decode 2.72 t/s, total=6741.7 us/layer (Strata co-tenant inflates the absolutes;
  the ratios and the loader split are the signal).
- `ssd_loads=25508` in decode, `miss_per_layer=1.49`, `fetch=1951 us/layer` (29%).
- RAM pool: `committed=18.6GB max_committed=19.5GB bound=6822`, `avail_os=15.9GB`.
- Working set (from DBG_HIST): 90% of the hits in the top 5548 experts, 99% in
  the top 9274 (= 25.4GB). The pool holds 6822 (18.6GB) -> ~2450 hot experts
  are always out -> they thrash SSD (the 25508 loads).

WHY the pool stopped at 19.5GB (not the ~43GB cap = 90% of the 48GB avail at
build): the driver PINNED budget. Evidence: committed plateaued at 19.5GB well
below the cap, with OS RAM still free, + 2 `cuMemHostAlloc OUT_OF_MEMORY`
errors. The pool slots are 100% cuMemHostAlloc; past the driver pinned budget
the alloc fails; make_ram_room evicts the coldest expert to free a slot (so
"failed to load: 0" - the eviction fallback always finds room) but the evicted
expert reloads from SSD next use. Hence the thrash.

### The Strata comparison (the user's target, from its startup log)

Strata (qwen4-35b-a3b, same 4060 Ti): "loading the experts into RAM (about
24 GB) and locking part of them for the GPU" -> the WHOLE expert set in pageable
RAM (19.92 GiB), the GPU cache (4868 experts, 9.47GB VRAM) is only a hot cache.
Decode: DISK READ 0.0 MB/s, VRAM hit 86-95%. Strata never pins the bulk (only
"part" is locked for the GPU), so its RAM tier is not pinned-capped.

THE DIFFERENCE: Strata keeps the working set in (pageable) RAM; our pool is
pinned-capped below the working set -> SSD thrash. The goal shape: RAM holds the
working set, VRAM is the hot cache, decode touches no disk.

### THE FIX: the pageable fallback in the pool (implemented)

ram_alloc (src/llama-moe-stream.cpp): try cuMemHostAlloc; on failure (the pinned
budget exhausted) fall back to _aligned_malloc(bytes, 4096) (pageable, the
cuMemHostAlloc page alignment). The pool grows past the driver pinned cap into
the OS RAM (the cap ~43GB > the 25.4GB working set), the eviction thrash stops,
the SSD loads collapse. Why it is safe:
- the decode reads the pool on the CPU (matmul): pinned is irrelevant;
- the pinned only helps the promote H2D (the worker thread, off the decode
  path; and section 14 showed the copy latency is fixed ~150us anyway);
- the staging buffers (the 5 host_stage ~33KB + the shared 1.5GB) allocate at
  build time, the pinned budget still free -> they stay pinned (the decode
  critical path keeps the async copies).

The free must match the alloc: tier_tp::state gained `pinned_ptrs`
(unordered_set) + `pinned_mu` + `ram_fb` (the fallback counter). ram_alloc
inserts the pinned ptrs; ram_free erases -> cuMemFreeHost, else _aligned_free.
The dump prints `# ram pool: pageable fallbacks=N`.

NOTE: the host_stage `pinned` flag now means "allocated via tier_tp" (the
ram_free is self-aware via the set), not strictly "cuMemHostAlloc"; the
MOE_STAGE diagnostic stays accurate for the staging buffers (build-time, pinned).

### Where the investigation stopped (the next session starts HERE)

The pageable-fallback build is COMPLETE and green: llama.dll + harness rebuilt,
SHA256 MATCH (C47D69A2EC1577874B8C62414FEBA734A3EE8B5B1D0AC79AF1430C150FCB497A),
tier tests 246/0. The next step is the USER on-all run (shared GPUs, the agent
must not run it). Read, from the new run: the `# ram pool: pageable
fallbacks=N` line + the `# loader` split + ssd_loads. Expected: the fallbacks
N > 0 (the pool grew past the pinned cap), ssd_loads collapse toward 0, fetch
drops. If the pool still thrash -> the cap or the eviction policy binds (next
lever). If the fallbacks are 0 -> the pinned budget was not the cap
(re-investigate). Follow-up if the SSD loads persist anyway: keep the RAM copy
at promote (the drop at src/llama-moe-tier.cpp:745) - Strata keeps a RAM copy
of every expert; check the demote/swap/make_room impact first.

### Build state

Branch `feature/expert-list`. ALL work UNCOMMITTED. Files touched:
src/llama-moe-stream.cpp (ram_alloc/ram_free fallback + the pinned_ptrs set +
the ram_fb counter + the dump line), src/llama-moe-loader.{h,cpp} (the section
14 phase-split timers, already in).

Constraint reminders: unchanged (USER runs the GPU tests; run_20_6.ps1
canonical / USER-owned; reply in ITALIAN, docs / comments in English ASCII;
NO commit without explicit approval; rebuild llama.dll AND the harness after
any llama.dll change; the tier tests 246 checks must stay green).

## 16. The pageable-fallback run: the REAL cap was the tier bound (2026-12-06)

### The run with the pageable fallback (the section 15 fix) - the result

Clean run (both GPUs fully allocated, ~51GB RAM total incl. Strata):

```
# ram pool: committed=19.87GB max_committed=19.87GB avail_os=13.5GB bound=6809
# ram pool: pageable fallbacks=150
# decode timing: ssd_loads=24634 miss_per_layer=1.57
# loader: loads=25842 alloc=238.6 io=3195.5 us/load (alloc share 7%)
total=6017.4 us/layer, host=288.84 ms/token
```

The fallback WORKED (150 pageable allocs, no OOM) but the pool grew only to
19.87GB (from 19.5GB) and the SSD loads stayed (~24634). The pinned budget was
NOT the only cap - it was nearly equal to the real one by coincidence.

### The REAL cap: ram_bound_bytes = min(vram_budget, ram_cap)

src/llama-moe-tier.cpp ram_bound_bytes(): the RAM tier bound was
min(the VRAM budget, the tier cap), rationale "the pool cannot hold more than
what VRAM can take (the block fill source)". With moe_ram_cap=0 (the manifest
confirms) the bound = the VRAM budget ~ 19.9GB (6680 rows). The pool committed
plateaued EXACTLY at the bound: reconcile_ram refuses to fill past it and
evicts past it. The working set (99% = 9274 experts = 25.4GB) > the bound ->
the surplus thrashed the SSD. The pinned budget (~19.5GB) was just BELOW the
bound, which is why both looked like the cap.

The user's reconstruction (correct): we track residency per expert already
(the tier); VRAM+RAM could hold the working set with room to spare; the SSD
reads were the tier POLICY evicting/failing to keep the surplus, not a
capacity wall. (Strata's model has ~half the experts, so its RAM tier holds
everything trivially; ours needs the bound raised.)

### THE FIX: the tier bound = the pool cap (implemented)

1. src/llama-moe-stream.cpp build_tier: the pool cap (moe_ram_cap flag, else
   90% of the available OS at build) is now ALSO the tier cap (cfg.ram_cap_bytes
   = ram_cap, was: cparams.moe_ram_cap = 0).
2. src/llama-moe-tier.cpp ram_bound_bytes(): the cap when set (NOT min with the
   VRAM budget); the VRAM budget only as the legacy fallback when cap=0.

Effect: the RAM tier holds the whole working set (the Strata shape); the VRAM
stays the hot cache; reconcile_ram eviction never fires (the pool cannot pass
its own alloc cap); the proactive fill (score > 0, tau=300s decay) preloads the
working set into RAM in the background.

Safety: the pool alloc cap (90% of avail at build, ~43GB) is unchanged; the
fill converges to the hit working set (~10500 experts ~ 29GB for a 257-token
run); the OS pressure path is the graceful one (alloc fail -> load fail ->
retry next tick, no OOM surfacing).

Tier tests: the cap>0 tests all had budget >= cap (min == cap, unchanged); the
cap=0 tests keep the budget fallback. 246/0 green, no test edits.

### Build state

Branch `feature/expert-list`. ALL work UNCOMMITTED. dll + harness rebuilt,
SHA256 MATCH: 78AB6C71C9AD0AD19C0789BBA63AA07362741F109C8112A56928920AEF459439.
Tier 246/0. Files touched (this session): src/llama-moe-stream.cpp (the
pageable fallback + ram_cap wiring), src/llama-moe-tier.cpp (ram_bound_bytes).

### Next steps (the next session starts HERE)

USER on-all run. Expect: committed grows past 19.9GB toward the working set
(~25-30GB), ssd_loads collapse toward 0 in the second half of the run, fetch
drops, fallbacks stay small (the bound, not the pinned budget, was the cap).
If the SSD loads persist: the fill rate (ram_fill_per_tick) or the dispatch
path may still bypass the RAM tier - check the fill counters. If RAM pressure
gets tight with Strata co-tenant: the cap is the 90%-of-available safety net,
the user can set moe_ram_cap explicitly (the flag exists, run_20_6.ps1 is
USER-owned, we do not touch it).

## 17. The 21:28 run verdict, the tracking analysis, the runtime invariant probe (2026-12-06)

### The 21:28 run (the section 16 fix) - the bound fix CONFIRMED

```
# ram pool: committed=28.8GB bound=10886 fallbacks=3509 avail_os=5.7GB
# decode: ssd_loads=16575 promote=5598/605362 demote=294/294 swap=1469/1469
# decode timing: total=5911.3 us/layer, host=283.74 ms/token (~3.5 t/s), 257 tokens
```

The pool grew 0.78GB -> 28.8GB (10886 experts), the bound fix works, the
pageable fallback carried 3509 allocs past the pinned cap, zero OOM surfaced.
The working set of the run (~16484 distinct experts, ~46GB) vs the capacity:
RAM tier ~29GB + VRAM ~6155 experts (~17GB) = ~46GB resident at the end.

### The SSD activity is the RAMP-UP FILL, not thrashing (the accounting proof)

- loads=17746 total ~= RAM bound 10886 + promotes 5598 + transient ~1200.
  Each expert was read from SSD ~ONCE and is still resident at the end.
- DBG_TICK: the pool grows LINEARLY 0 -> 28.8GB over the whole 191s, no
  plateau; avail_os fell 48.5GB -> 5.7GB. The run (257 tokens) is too short
  to reach the steady state (the disk should stop once the pool covers the
  working set; the run ended mid ramp-up).
- Only ~1171 of the 17746 loads came from the manager fill
  (ram_fill_per_tick=16, never overridden); 16575 were decode on-demand
  (expert_host -> loader->load, synchronous on the critical path).

### The tracking question (the USER asked twice): the entity exists, the invariant holds

The tier manager (llama_moe_tier) tracks EVERY expert location; the one
location invariant (an expert lives in ONE tier) is enforced on every path:

- do_promote (tier.cpp:721-743): row_alloc -> h2d -> wait_layer ->
  loader_.drop(key) - the RAM copy is dropped IMMEDIATELY after the H2D.
- do_demote (tier.cpp:746-768): D2H into a fresh slot -> ram_.bind ->
  reg.row_free(key). The defensive branch at :765 (bind fails = already
  bound) keeps the existing slot; it would HIDE a double tier, so the
  runtime probe below is the detector, this path is only a symptom handler.
- do_block_fill (tier.cpp:251-265): same pattern, loader_.drop(key) after
  the H2D - no legit double tier from the block fill either.
- the loader->load is serialized (mutex) + the in_ram check + the
  bind-fail-safe (loader.cpp:29-31/70-72).
- the proactive fill SKIPS the VRAM-resident keys (tier.cpp:548-551, with
  the explicit comment "no double tier").
- the evict skips the in_set keys; a stale RAM copy of a VRAM expert (the
  anomaly) would be dropped by the evict (self-healing when pool > bound).
- the reader refs (acquire_ptr/release_ref, cpu_group balanced: fetch
  acquire :1364 -> matmul -> release_ref :1423/:1804) make the transient
  overlap safe; the gate (LAYER_COMPUTE vs claim_layer CAS) serializes the
  manager moves against the decode on the same layer.

The GPU inference doubt (the USER: "sei sicuro che l'inferenza GPU funzioni?
se non funzionasse il fallback sarebbe caricamento da disco!"): NO disk
fallback exists for a GPU failure. The dispatch (stream.cpp:1593) reads the
REAL residency map (tier->vram_row = regions_[il]->row_of(key)); row > 0 ->
the GPU multiplies the real VRAM row, else the pair goes to the CPU (missing
list). Disk is touched ONLY when the expert is in neither tier. The run
numbers prove the GPU works: miss_per_layer=1.37 on k=10 -> 86.3% of the
pairs computed by the GPU; the logits are coherent over 257 tokens.

### The "disable the promote" proposal: DECLINED with numbers

The promote never causes SSD reads (it is H2D, PCIe). Disabling it would
force the whole ~46GB working set into the RAM tier alone (~34GB avail with
Strata co-tenant) -> the pool would exceed the bound -> the evict would
rotate -> the SSD loads would INCREASE. The promote offloads the hot set to
the VRAM; it is what makes the working set fit. (Explained to the USER.)

### THE NEW INSTRUMENT: the runtime invariant probe (dup_tier_max)

The USER asked for certainty between "the promote corrupts the distribution"
and "everything works". Code reading says it works; the probe proves it at
RUNTIME on every tick of the next run:

- src/llama-moe-tier.cpp reconcile(): at the END (the quiescent point of the
  tick: every move - block fill, promote, demote, swap, compaction, evict,
  fill - is done), scan the RAM-bound keys and count the ones ALSO
  VRAM-resident (row_of(key) > 0). The worst count over the ticks is kept in
  dbg_dup_tier_ (the single writer is the manager thread).
- the scan cost: ~11k keys x the row_of linear scan (~150 rows/layer) ~ a
  few ms per 100ms tick; the existing hysteresis loop already does row_of on
  all 24576 keys per tick, so this is lighter than what is already there.
- the dump prints `# invariant: dup_tier_max=N (worst tick: experts in BOTH
  RAM and VRAM; 0 = consistent)`.
- verdict rule: 0 = the distribution is consistent for the whole run (the
  USER possibility 2); >0 = possibility 1 (a corrupt distribution), and the
  scan point + the move counters localize it.

NOTE: the one-shot scan in dbg_snap was the first attempt; REMOVED (the dump
is a public API, llama_dump_moe_debug, the manager thread may still run ->
the scan could race). The cumulative end-of-reconcile scan is the correct
point (quiescent, per-tick, catches the one-tick transients too).

### Build state

Branch `feature/expert-list`. ALL work UNCOMMITTED. dll + harness rebuilt,
SHA256 MATCH: C04BB10BC7347648C05830616CC1896DD055C7C7AF7599C1CFF6D1EB44DD0C84.
Tier 246/0. Files touched (this session): src/llama-moe-tier.{h,cpp} (the
dup_tier probe: the snapshot field, the dbg_dup_tier_ atomic, the end-of-
reconcile scan), src/llama-moe-stream.cpp (the dump line).

### Next steps (the next session starts HERE)

1. USER on-all run. Read the new line `# invariant: dup_tier_max=N`:
   - N=0 -> the distribution is PROVEN consistent; the SSD activity of the
     21:28 run was the ramp-up; the next lever is the fill rate / preload so
     the steady state is reached before the decode ends (ram_fill_per_tick
     or a Strata-style RAM preload at the prefill->decode boundary; watch
     avail_os: 5.7GB left with Strata).
   - N>0 -> possibility 1 confirmed; localize with the move counters.
2. Do NOT disable the promote (the numbers above). Do NOT touch
   run_20_6.ps1 (USER-owned).

## 18. The 22:21 run verdict: the invariant IS BROKEN (dup=5991), the static audit is exhausted, the enriched probe (2026-12-06)

### The 22:21 run: the USER was RIGHT

- `# invariant: dup_tier_max=5991` of 6164 VRAM rows: 55% of the RAM pool
  is ALSO VRAM-resident. Unique RAM keys = 10925 - 5991 = 4934.
- Counters: prom=5641, dem=328, swap=1540, bound=10925, pending=0 at the
  end, ssd_loads=16385, avail_os=6.3GB. dup ~= prom: the duplication tracks
  the promotes (observation, not yet attributed).
- The USER screenshot also shows SHARED GPU memory 22.3/31.9 GB in use
  (possible WDDM spill; cause not verified - may be Strata or our regions).

### The static audit: every path is clean (reading found no bug)

Audited and clean: loader.load (serialized + in_ram + pending_refs checks +
rollback), do_promote/do_demote/do_swap/block_fill_layer (the drop/bind/
row_free ordering is correct), the region row_of/row_alloc/row_free/compact/
relocate/init (row_key_ = UINT32_MAX at init), the main decode path (the
gate COMPUTE from activate :1492 through combine :2021 to release :2030),
the large-batch prefill (the gate held until sync :1802-1813), the
on_release callback (never set in production). The "pending resurrection"
hypothesis is RULED OUT: release_ref (ram.cpp:176-196) frees the slot at
refs=0 and erases the pending entry; it never re-binds.

Known remaining hole (potential dup source, unproven): expert_host
(stream.cpp:1290-1321) calls loader->load with NO VRAM-residency check;
safe in single-prompt decode (the layer is gated COMPUTE) and the first
prefill (VRAM empty), but it would dup if ever called with a VRAM-resident
key (e.g. a later prefill touching still-resident experts).

Duplicates are never cleaned by design: evict (tier.cpp:560-562) and
make_ram_room (:731-733) both skip in_set keys, so a dup with in_set=1
persists forever (evict never fires anyway: pool 28.9GB < cap ~43GB).

Minor bug (NOT the dup cause): the reconcile_layer liveness gap
(tier.cpp:652-677): swap pairs skipped by `continue` (score guard / cross_ok)
are never retried in the same tick, because the promote/demote loops start
at index n_swap.

### The tier-test DUP_FIRST is NOT a production repro

The DUP_FIRST stderr line from the tier tests comes from test 13
(test_tier.cpp:636-660), which INTENTIONALLY binds a "stale VRAM mirror"
(`e.bind_ram(0, 0x33)`) to pin the evict behavior. The tests still pass
246/0; the probe works correctly.

### console.log is NOT the 22:21 data

240 lines, contains OLDER appended runs (the DBG_TICK formats predate the
prom/vram/dup fields) and NO `dup_tier`/`invariant` lines. The 22:21 numbers
live in moe_dbg.txt (the final dump). Do not use console.log for attribution.

### The enriched probe (shipped, awaiting the USER run)

- dbg_dup_now_ + dbg_dup_max_tick_ atomics (tier.h:241-245).
- The end-of-reconcile scan now logs DUP_FIRST on first detection
  (tier.cpp:464-515): tick, t, dup, the prom/dem/swap counters, bound,
  steady, plus up to 8 sample keys with in_set and pending_refs.
- Per-tick `dup=` in DBG_TICK (tier.cpp:929).
- Rebuilt green: llama.dll + test_tier.exe; tier tests 246 checks / 0
  failures (the test-13 DUP_FIRST stderr line is expected noise).

### Build state

Branch `feature/expert-list`. ALL work UNCOMMITTED. dll + harness rebuilt,
SHA256 MATCH: C24A30C8B2068C92D05BD58F55D90BC96538B16517905ED799A1E383A64B26C4
(the C04BB10B... hash of section 17 is STALE, pre-probe-enrichment).
Tier 246/0.

### Next steps (the next session starts HERE)

1. USER on-all rerun (run_20_6.ps1, USER-owned). Analyze:
   - DUP_FIRST: WHEN the dup first appears (warmup? the block-fill/steady
     transition? gradual growth with the promotes?), WHICH keys (the
     samples), and the prom/dem/swap counters at that moment.
   - The dup= DBG_TICK series: a step vs gradual growth.
   - Discriminator: dup at warmup -> loader.load / expert_host path; a jump
     at the block-fill transition -> block_fill_layer; growth with the
     promotes -> do_promote/do_demote/do_swap.
2. If the probe still cannot attribute: per-key last-operation tracing, or
   a bind-while-resident counter at each bind site (do_demote/do_swap
   legitimately hold resident+bound mid-move; the invariant is the END state).
3. Fix the root cause keeping the one-location invariant; consider
   self-healing at the scan point (unbind the redundant RAM copy of a dup -
   evict/make_ram_room currently spare in_set keys, which is why dups
   accumulate).
4. Optional: fix the reconcile_layer liveness gap (skipped swap pairs not
   retried in the same tick).
5. The USER mechanism request is still open: fill-rate / VRAM-first
   ordering (do not fill RAM with experts while VRAM has room); watch
   avail_os (6.3GB left with Strata).
6. Do NOT disable the promote. Do NOT touch run_20_6.ps1 (USER-owned).

## 19. ROOT CAUSE FOUND: the large-batch prefill re-binds VRAM-resident experts (2026-12-06, the 23:12 run)

READ THIS FIRST next session. The dup_tier invariant violation is root-
caused. The fix is NOT yet written. This section is the hand-off.

### The verdict (one location invariant broken by ONE path)

The large-batch prefill fill calls expert_host for EVERY touched expert with
NO VRAM-residency check, so it re-binds into the RAM pool the experts that
the block fill / promote already moved to VRAM (and dropped from RAM). One
expert ends up in BOTH tiers = the dup. The decode path does NOT do this.

- The call site: src/llama-moe-stream.cpp:1688-1702 (the large-batch fill,
  T > MOE_S2_MAX_BATCH && !no_vram). For each touched expert e:
  `char * slot = expert_host(key);` then H2D the RAM slot into the prefill
  slab (pf_t) and `held.push_back(key)`.
- expert_host (src/llama-moe-stream.cpp:1290-1321): if the key is not in RAM
  it calls `loader->load(key)` (SSD -> RAM slot -> ram.bind). loader.load
  (src/llama-moe-loader.cpp:24-74) checks in_ram and pending_refs but NEVER
  checks VRAM residency. So a key that is VRAM-resident (region row > 0) and
  not in RAM gets RE-BOUND into the RAM pool -> dup.
- The prefill slab is a SEPARATE buffer from the region (the comment at
  :1645-1648 "the slab layout, the same as the region"); the H2D is RAM ->
  slab. The design never anticipated a region-resident expert here.

### Why this is the ONLY dup path (the others are excluded by code + data)

- unbind (src/llama-moe-ram.cpp:198-214) ALWAYS removes the key from bound_
  immediately (refs>0 -> pending_, refs==0 -> free list). The dup scan
  (for_each_bound) only counts bound_. So after any drop the key is not a dup.
- do_promote (tier.cpp:743-795), do_demote (:797-822), do_swap (:824-865),
  block_fill_layer (:205-267): every move ends clean (the transient
  resident+bound is resolved by the final drop / row_free / row_rebind).
- the proactive RAM fill (reconcile_ram, tier.cpp:588-623) SKIPS the
  VRAM-resident keys (`regions_[il]->row_of(key) > 0` -> continue, :599-602)
  with the SAME predicate the dup scan uses, so the fill cannot bind a
  resident key, and cannot disagree with the scan in the same tick.
- the decode path (T==1): dispatch (stream.cpp:1593) reads vram_row(il,key)
  = regions_[il]->row_of(key) and only the row==0 keys go to the missing
  list; cpu_group -> expert_host only processes the missing list. The gate
  (activate :1492 .. gate_release :2030, LAYER_COMPUTE) is held across
  dispatch + expert_host, so the manager cannot promote the layer mid-visit.
  => decode expert_host only binds NON-resident keys. NO dup from decode.
- The large-batch prefill is the ONLY caller of expert_host over a set that
  includes VRAM-resident keys (the touched set comes from the router ids,
  sel_host, NOT from residency).

This matches the section-18 note that flagged expert_host as the remaining
hole "would dup if ever called with a VRAM-resident key (e.g. a later
prefill touching still-resident experts)". The MEASURED prefill is exactly
that later prefill: it runs AFTER the one-shot block fill populated the
region, and its touched set overlaps the VRAM hot set.

### The evidence (the 23:12 run, results/on-all/)

- `# invariant: dup_tier_max=6008` (bound=11340, pending=0, ssd_loads=16686,
  avail_os=4.1GB, pageable fallbacks=3964).
- DUP_FIRST tick=62 t=7.3 dup=14 prom=3 dem=0 swap=0 bound=403 steady=1;
  the 8 sample keys are all il=0, in_set=1, pending_refs=0. steady=1 means
  do_block_fill just ran (steady_ is set only there, tier.cpp:181-185): the
  dup appears AT the block-fill boundary, before any steady promote.
- The dup= DBG_TICK series (t, ram_experts, vram, prom, dup):
    t=  6.0 ram_e=  851 vram=   0/480 prom=    0 dup=    0   (pre block fill)
    t= 11.9 ram_e=  558 vram=1215/2067 prom= 364 dup=    9   (block fill done)
    t= 42.2 ram_e= 2790 vram=4062/4803 prom=3228 dup=  118
    t= 71.7 ram_e= 7125 vram=6021/6655 prom=5275 dup= 3262
    t= 85.7 ram_e= 8802 vram=6022/6655 prom=5276 dup= 4940
    t=100.0 ram_e=10030 vram=6037/6660 prom=5313 dup= 5987
    t=188.9 ram_e=11337 vram=6163/6679 prom=5619 dup= 5345
- The smoking gun: t=71.7 -> 85.7 the promote is FROZEN (region saturated,
  prom 5275->5276 = +1, attempts 709575->723988), dem/swap ~flat, yet
  ram_experts +1677 and dup +1678 (1:1). Every new RAM bind in the measured-
  prefill window binds a VRAM-resident expert. The dup peaks (~6008) at the
  end of the prefill window and DECAYS during decode (5987->5345) as
  demote/swap free region rows of some dup keys.
- The USER watched Task Manager: during warmup RAM and VRAM grow together;
  after warmup the VRAM jumps (the block fill + the prefill slab) while the
  RAM stays flat (the pool is a committed arena: drop returns the slot to the
  free list, the committed bytes do not move). Consistent with the above.

### The fix (NOT written yet - the next session starts HERE)

The expert must keep ONE location. The prefill needs the expert BYTES in the
slab for the mul_mat_id. For a VRAM-resident expert the bytes are already in
the region row (VRAM), so the prefill must NOT re-load them from SSD into a
new RAM slot. Two viable approaches:

- A (clean, preferred): in the large-batch fill loop (stream.cpp:1688-1702)
  check residency first: `if (tier->vram_row(il, key) > 0)` the expert is in
  the region row -> copy region row -> slab row DEVICE-TO-DEVICE (no RAM
  bind, no SSD read, no dup); else expert_host(key) as today (RAM load + H2D).
  BLOCKER: the tier runtime (src/llama-moe-tier.h:97-98) only has h2d and
  d2h - there is NO d2d. Need a d2d copy (cudaMemcpyAsync D2D on the compute
  stream, or a ggml_backend_tensor_copy between the region buffer and the
  prefill buffer), wired like h2d/d2h. The region row pointer is
  tier->vram_ptr(il, key) (tier.cpp:1020-1022).
- B (simple, wasteful): let the prefill re-bind, but after the sync +
  release_ref (:1802-1805) DROP the RAM slot of every held key that is region
  resident. Removes the dup but keeps the wasted SSD read + the transient
  dup window; the scan may still catch it. NOT preferred.

Do NOT "fix" it by making expert_host return nullptr for resident keys: the
prefill would then zero the row (wrong data, the :1696 WARN path).

### Next steps (the next session starts HERE)

1. Implement fix A: add a d2d copy to the tier runtime (mirror h2d/d2h), then
   in the large-batch fill branch resident keys copy region row -> slab row
   (D2D) and non-resident keys go through expert_host as today. Keep the
   reader-ref / held / release_ref bookkeeping correct for the D2D rows (the
   D2D reads the region row, not a RAM slot, so there is no RAM ref to hold -
   verify the gate still protects the region row for the duration of the copy;
   the layer gate is held until the sync at :1802, so it should).
2. Rebuild llama.dll AND the harness (POST_BUILD hash check, both SHA256 must
   match); the current matching hash is
   C24A30C8B2068C92D05BD58F55D90BC96538B16517905ED799A1E383A64B26C4 (will
   change after the fix). Tier tests (expert-stream/tier, 246 checks) must
   stay green - the test-13 DUP_FIRST stderr line is expected noise.
3. USER on-all rerun. The verdict: `# invariant: dup_tier_max` must drop to
   ~0 (a small residual is acceptable ONLY if explained; the block-fill
   boundary and the prefill are the only dup sources). Watch the dup= series:
   it must not grow during the prefill window any more.
4. Then the ORIGINAL goal resumes: the dup was ~16GB of wasted RAM (6008 x
   ~2.6MB) and the SSD re-reads it implies; removing it frees the RAM and the
   SSD bandwidth. After the invariant holds, revisit the fill-rate / VRAM-
   first ordering (the USER mechanism request) and the reconcile_layer
   liveness gap (section 18).

### Constraints (binding, from the USER)

- Reply in ITALIAN; docs and code comments in English ASCII.
- The USER runs the GPU tests (shared GPUs with the Strata co-tenant); the
  agent must NOT start GPU inference. CPU-only build/test is allowed.
- run_20_6.ps1 is canonical and USER-owned: do NOT modify.
- NO commit without explicit approval. All work UNCOMMITTED on
  feature/expert-list.
- After ANY llama.dll rebuild ALSO rebuild the harness (both SHA256 match).
- The USER delegated the design choices; less analysis, more code; ask only
  when in doubt. An OOM must never surface (SSD = repository, RAM/VRAM =
  limited cache).

## 20. FIX A IMPLEMENTED: the prefill D2D-copies the resident experts (2026-12-06, late night)

The section-19 root cause is FIXED in code, built and tested (CPU-only). The
fix is UNCOMMITTED on feature/expert-list, waiting for the USER on-all rerun.

### What changed (all in src/llama-moe-stream.cpp + the counter in .h)

1. tier_tp (the CUDA driver seam): added `cuMemcpyDtoDAsync_v2` (state member
   `p_memcpydtodasync` :69, resolve :126, mandatory ep_list entry :143) and
   the `d2d(user, dev, dst, src, bytes, stream)` function (:290-303). It takes
   an EXPLICIT stream (the compute stream), not the copy stream: the copy must
   be ordered with the H2D fills and the MMQ of the same stream.
2. The large-batch fill loop (run_layer, :1714-1750): for each touched expert
   it now checks residency FIRST: `tier->vram_ptr(il, key)` != nullptr (the
   region row > 0) -> D2D copy region row -> slab row
   (`pf.base + e * slab_bytes`, `slab_bytes`, on `comp_stream`), NO RAM bind,
   NO SSD read, no `held` entry (there is no RAM ref). Else -> expert_host as
   before (RAM load + H2D + held + release_ref after the sync). A D2D failure
   zeroes the row + WARN (the same policy as a load failure).
3. The evidence counter: `dbg_prefill_d2d` (llama-moe-stream.h:288), the
   number of experts served by the D2D path; printed by dbg_dump as
   `# prefill: resident D2D fills=N (region-row copies: no RAM bind, no SSD
   read)`. NON-ZERO in the dump = the fix is active.

### Why it is safe (the invariants checked before writing it)

- STREAM ORDERING: `comp_stream` = `ctx.stream()` (moe-fill-thin.cu:16) = the
  same stream as `ggml_backend_tensor_set_async` (ggml-cuda.cu:2746) and the
  graph compute. The D2D, the H2D fills, the MMQ and the gate-release
  host_func are all enqueued on it in order: the MMQ sees the copied rows, and
  the gate releases only after the D2D completed.
- GATE: the layer is COMPUTE from activate (:1515) until the host_func
  release (after the sync), so the manager cannot relocate/move the region
  rows during the D2D. `wait_layer` (:1523) drained the copy stream first:
  the row data is complete.
- LAYOUT: the region stride == slab_bytes exactly (the index aligns every
  alloc to 256: llama-moe-index.cpp:59 `align = 256`, :87
  `alloc_bytes = align_up(dest, align) + align`), so the row copy is exact.
  `row_free` clears row_key_ (UINT32_MAX): no false residents.
- NO RAM REF for D2D rows: the copy reads the region row (VRAM), protected by
  the gate; `held`/`release_ref` stay only for the expert_host rows.
- The small-batch path (2 <= T <= 32) and the decode (T == 1) were already
  clean (the missing list is built from row_of == 0 under the gate); only the
  large-batch fill bound resident keys.

### Build state (all green)

- llama.dll rebuilt (no errors; one pre-existing C4244 in a std header from a
  parallel TU, not from this change - the incremental recompile of
  llama-moe-stream.cpp is clean).
- test_tier.exe: 246 checks, 0 failures (the test-13 DUP_FIRST stderr line is
  the expected noise).
- Harness rebuilt; POST_BUILD copy SHA256 MATCH:
  `CB84CABB3514268E9F91A17E7186E79A172524D8958769648C49DE72BBC7BEB2`
  (build/bin/Release/llama.dll == harness build/Release/llama.dll). NOTE: an
  intermediate relink changed the bytes; ALWAYS rebuild the harness after the
  dll and re-check the match.

### The next session starts HERE: the USER on-all rerun, then the verdicts

1. `# invariant: dup_tier_max` must drop to ~0 (the 23:12 run: 6008). A small
   residual is acceptable ONLY if explained: the first 14 dups of that run
   (tick 62, t=7.3, all il=0, in_set=1, pending_refs=0, right at the block
   fill) are STILL statically unexplained - every manager path (block fill,
   promote, demote, swap, reconcile_ram fill) and every decode path audits
   clean, and the prefill fix does not touch that window. If DUP_FIRST shows
   the same early signature, dig there next; the samples will say.
2. The `dup=` DBG_TICK series must NOT grow during the prefill window (t~42-100
   in the 23:12 run) any more.
3. `# prefill: resident D2D fills=N` must be NON-ZERO (the fix is active); N
   should be large (the prefill touches most of the hot set).
4. `ssd_loads` must DROP vs 16686: the prefill no longer re-reads the resident
   experts from the SSD. The RAM bound must drop too (the 6008 dups were
   ~16GB of wasted pool): watch `bound=` and `avail_os` (4.1GB left in the
   23:12 run with Strata).
5. The throughput (host= ms/token, t/s) should IMPROVE: the prefill D2D is
   ~free vs the SSD re-read, and the decode misses drop (the RAM keeps the
   real working set, not the dup ghosts).

### Still open after the invariant holds (the queue)

- The USER mechanism request: the VRAM-first fill ordering (do not fill the
  RAM with experts while the VRAM has room) - the fill-rate / ordering lever
  (reconcile_ram fills by score; the in_set targets are loaded proactively by
  design, tier.cpp:592-602).
- The reconcile_layer liveness gap (section 18): the swap pairs skipped by the
  score guard / cross_ok `continue` are never retried in the same tick (the
  loops start at index n_swap).
- The dup self-healing at the scan point (evict/make_ram_room spare in_set
  keys, tier.cpp:560-562, :731-733): with the fix the dups should not be
  created, but a redundant RAM copy of a resident key could still be dropped
  there as a belt-and-braces (a design choice, ask nothing: it is safe).

### Constraints (binding, from the USER)

- Reply in ITALIAN; docs and code comments in English ASCII.
- The USER runs the GPU tests (shared GPUs with the Strata co-tenant); the
  agent must NOT start GPU inference. CPU-only build/test is allowed.
- run_20_6.ps1 is canonical and USER-owned: do NOT modify.
- NO commit without explicit approval. All work UNCOMMITTED on
  feature/expert-list.
- After ANY llama.dll rebuild ALSO rebuild the harness (both SHA256 match).
- The USER delegated the design choices; less analysis, more code; ask only
  when in doubt. An OOM must never surface (SSD = repository, RAM/VRAM =
  limited cache).

## 21. The 00:01 run VERDICT + the promote-failure analysis + the RAM check fix (2026-12-07)

The 00:01 on-all run VALIDATES FIX A (section 20) and the session moved to the
USER directive: "promote failures non dovrebbero esserci su un sistema
funzionante correttamente" until t/s >= ~5 (base off = 5.04, on-all = 3.85).
Static-analysis only (USER asleep, no GPU tests possible).

### The 00:01 verdict (moe_dbg.txt + console.log, results/on-all)

- dup_tier_max = 0 (was 6008): the one-location invariant HOLDS on the GPU.
- `# prefill: resident D2D fills=6257`, dup series flat at 0: FIX A is active.
- 3.85 t/s (was 2.9), host=207.83 ms/token (was 284.32), RAM committed=14.07GB
  (was ~30GB), avail_os=24.6GB (was 4.1GB), miss_per_layer=1.28 (was 1.60),
  ssd_loads=9539 (was 16686).
- PERFECT accounting: loader loads=11324 = RAM bound 5157 + VRAM used 6167,
  zero dups. The expert inventory closes exactly.
- promote=5634/976340 (0.58%). FAILS: not_in_ram=776000 (one-shot burst,
  saturated at exactly 776000 by t=45.6, warmup window) + region_full=194705
  (continuous ~2500-4000/s). demote=318, swap=1285, compaction ok=215
  blocked=0.
- check_all FAIL (open, USER call): token_chain agree=0.504, first_div row 251
  (kind=output); logits bit-identical 250/506 (all 250 prefill rows identical,
  ALL 256 decode rows diverge). Uninvestigated; acceptance redefinition is
  the USER's decision.

### Root cause of not_in_ram (776000, the burst)

Two stacked facts (code-verified):

1. reconcile() order per tick (tier.cpp:421-463): select_vram_set ->
   hysteresis pend_ -> per-layer reconcile_layer (SWAP then PROMOTE then
   DEMOTE) -> compact_requested -> reconcile_ram FILL -> dup scan. The FILL
   runs AFTER the promotes, and it is rate-capped (ram_fill_per_tick=16,
   ~160 experts/s at the ~100ms tick) while warmup touches ~190 experts/s:
   the fresh in_set targets are NOT in RAM yet when their promote runs.
2. do_promote checked ram_ptr AFTER row_alloc: a not-yet-filled target could
   row_alloc (grow/relocate!), run the full gate, even trigger a make_room
   DEMOTE (VRAM -> RAM) for a key that then fails the RAM check - rolling back
   only the row (a wasted demote + a needless wait_layer drain per failure).
   That is why the burst was so big: every failed attempt churned.

### The region_full=194705 verdict: REAL, not a bug per se

- Each region reserves min_rows=10 zero rows per layer (480 total across 48
  layers): usable capacity = 6675 - 480 = 6195 data rows vs used=6167 -> only
  28 free data rows. The regions are ~99.5% full.
- Grow is gated by RAW free VRAM: need = grow_rows(8) * stride(~2.6MB) +
  vram_headroom(256MB) = ~277MB, but dev0/dev1 both sit at ~280MB free (the
  Strata co-tenant): right at the edge, mostly refusing.
- The failing targets are colder than every resident: make_room correctly
  refuses to demote a hotter expert for a colder target. They keep re-posting
  demands because select_vram_set sizes the target by the per-device BYTE
  budget slice (budget_dev / n_live, tier.cpp:269-338) while the real capacity
  is ROW-based and grow-limited: in_set systematically overshoots the row
  capacity by a few rows. Pend hysteresis=3 ticks, cooldown=30s damp the
  retries but the steady-state churn remains.
- This is background reconcile work, NOT the decode hot path. The decode-time
  cost of the churn shows up as gate-activate waits (act=555us/layer).

### The fix applied (this session, src/llama-moe-tier.cpp do_promote)

RAM residency check MOVED to right after the grow gate, BEFORE row_alloc
(:776-785): a key without a RAM copy defers with no alloc, no grow
(relocate), no copy-stream drain, and above all NO make_room demote for a key
that cannot be copied. The slot is stable: single reconcile thread, and the
key is never a demote victim while non-resident.

- FIRST ATTEMPT (early return BEFORE the gate) BROKE 4 tier tests (920/921/
  924/925, test 20): the compaction test promotes keys 1/2 that are
  deliberately NOT in RAM and relies on the region_full path posting the
  compaction demand (device recovery must not depend on the fill). LESSON:
  the gate/region_full/compaction cascade must run even for non-RAM keys.
- Final shape: gate (grow cap -> make_room -> region_full + compact demand)
  -> ram_ptr check (NEW, cheap defer) -> row_alloc -> h2d -> wait -> drop.
- The reconcile ORDER was NOT changed (fill before layer reconcile would
  reorder the whole tick and risk other regressions; the cheap defer removes
  the churn cost, which is the actual damage).

### Build state (all green, 2026-12-07)

- test_tier.exe: 246 checks, 0 failures (test-13 DUP_FIRST = expected noise).
- llama.dll rebuilt clean; harness rebuilt; POST_BUILD SHA256 MATCH:
  `E4F432380054D76AB297CFBE5FE8772DDF26212CDDB34CA193BFB79266C40CB7`
  (STALE: CB84... = section 20 build, C24A.../5CCF... older).

### The RAM + VRAM accounting (computed, to PRESENT to the USER)

The USER asked: "i valori di RAM + VRAM occupata ancora non mi tornano
pienamente facciamo i conti". The numbers (00:01 run, t=141.1):

| item | dev0 | dev1 | notes |
|---|---|---|---|
| layers | 29 | 19 | 48 total |
| region occupancy (budget-free) | 10.76GB | 6.59GB | tier VRAM budget |
| prefill slab | ~1.3GB | ~1.3GB | 512 * slab_max, allocated at init, invisible in the tier budget |
| raw free VRAM | ~280MB | ~280MB | Strata co-tenant holds the rest |
| RAM: pool committed | 14.07GB total | | bound=5157 experts |
| RAM: pinned staging | ~(512+k_max)*align256(max_expert_bytes) ~1.3GB | | |
| RAM: harness logits | 502MB | | step4_dump only |
| GGUF total | ~87.25GB | | shard2=46.41GB, shard3=40.83GB |
| expert row | ~2.6-2.7MB | | stride, index align 256 |

Key points for the USER: (a) the tier budget counts the region rows but NOT
the prefill slabs (~2.6GB combined) nor the staging (~1.3GB) - Task Manager
shows more than the budget; (b) the 480 reserved zero rows (min_rows=10/layer)
are ~1.25GB of the 6675-row capacity; (c) RAM is NOT the bottleneck (cap ~44GB
= 90% of 49.4GB avail at init, committed only 14.07GB).

### The next session starts HERE

1. HAND OVER to the USER: the build (hash E4F4...) + the accounting table
   above + the request for the on-all rerun. Success = dup=0 HOLD +
   t/s >= ~5 (base 5.04). The not_in_ram burst must vanish (the fill still
   lags, but the churn cost is gone); region_full will remain (structural,
   ~28 free rows + the co-tenant) - it is background, not decode-path.
2. If t/s is still < 5: the per-layer timing hotspots are the next lever
   (00:01 numbers, us/layer): cpu=947.9 (fetch=663.4 + matmul=277.3),
   rdsel=879.0, precomb drain=617.0, gate act=555.3, sync=287.7,
   combine=286.7, total=4329.8. host=207.83ms/token vs actual 259.8ms/token
   (the ~52ms gap = the GPU work the host waits does not account for: the
   router kernels + the MMQ queue).
3. The token_chain FAIL (decode rows diverge, prefill bit-identical) stays
   OPEN until the USER redefines the acceptance (check_20_6.py).

### Constraints (binding, from the USER)

- Reply in ITALIAN; docs and code comments in English ASCII.
- The USER runs the GPU tests (shared GPUs with the Strata co-tenant); the
  agent must NOT start GPU inference. CPU-only build/test is allowed.
- run_20_6.ps1 is canonical and USER-owned: do NOT modify.
- NO commit without explicit approval. All work UNCOMMITTED on
  feature/expert-list.
- After ANY llama.dll rebuild ALSO rebuild the harness (both SHA256 match).
- The USER delegated the design choices; less analysis, more code; ask only
  when in doubt. An OOM must never surface (SSD = repository, RAM/VRAM =
  limited cache).

## 22. The 08:42 run + the budget data-rows fix + the per-layer overhead map (2026-12-07)

The USER ran the on-all rerun (build E4F4..., the section-21 fix). Result and
the next fix; the session pivoted to the USER goal: "superare di molto S2"
(S2 = the [off] base = 5.04 t/s).

### The 08:42 verdict (results/on-all, manifest 08:42:44)

- on-all = 3.76 t/s (ttft 7.98s), off = 5.04, on-mixed = 2.72. The "4.1 tps"
  the USER saw is the CUMULATIVE average at 64/256 decodes; the run DEGRADES:
  chunk rates 4.1 / 3.9 / 4.0 / 3.2 (the last 64 tokens are the slowest).
  Final 3.76 < the 00:01 3.85 (run-to-run variance: rdsel/combine are GPU
  waits, the Strata co-tenant moves them).
- The section-21 fix WORKS: not_in_ram halved (776k -> 369k), promote attempts
  down 31% (976k -> 672k). dup_tier_max=0 HOLDS. D2D fills=6458.
- NO thrashing: loader loads=11989 = the distinct experts touched, each loaded
  from SSD EXACTLY ONCE. bound=5835 experts in the RAM pool (15.8GB). The
  working set fits RAM+VRAM. This is the design intent, confirmed.
- check_all FAIL (same as before, open): token_chain agree=0.528, first_div
  row 264; logits bit-identical 250/506 (prefill identical, decode diverges).

### The region_full root cause, FOUND and FIXED (this session)

region_full=296860 (the churn grew vs 194705). Root cause (code-verified):

- The VRAM budget (stream.cpp run_layer step 3, recomputed every 100ms) is
  `free VRAM + tier occupancy`, and the occupancy counted `region.n_rows() *
  slab_bytes` - ALL rows, INCLUDING the min_rows per-rank zero rows (10/layer,
  480 total) that NEVER carry an expert.
- select_vram_set sizes each layer by `slice = budget/n_live` and targets
  `slice/cost` experts. Counting the zero-row bytes made the budget (and the
  target) overshoot the real DATA capacity by ~min_rows rows/layer. Those extra
  targets are colder than every resident: make_room refuses them, they post the
  region_full + compaction demand, and they retry EVERY tick (~10 attempts per
  layer per tick). That is the churn.
- THE FIX (stream.cpp, the budget recompute in run_layer): count the DATA rows
  only in the occupancy (`(n_rows - min_rows) * slab`, clamped >= 0). The
  target drops by min_rows rows/layer: the structural overshoot is gone. The
  target stays AT OR ABOVE the usable rows (the residents are all still in
  in_set -> NO residency loss, NO new demotions). The residual overshoot is the
  free-VRAM share (~3-4 rows/layer, the growable part), which is correct to
  keep.
- WHY in the budget and NOT in select_vram_set: the tier test 20 calls
  set_vram_budget(600) directly (a "pure data" budget model) and relies on the
  overshoot to exercise the region_full -> compaction path. Changing
  select_vram_set broke it (4 checks); changing the budget computation does not
  (the test bypasses stream.cpp). The tier tests do NOT cover stream.cpp (the
  engine), so this fix is verified by compile + the USER GPU run only.

### Build state (all green, 2026-12-07)

- test_tier.exe: 246 checks, 0 failures.
- llama.dll rebuilt clean (llama-moe-stream.cpp); harness rebuilt; SHA256 MATCH:
  `59FAA1697A4C074A069FB116329B86A4448BA034C2483B13FB0839D915546D9F`
  (STALE: E4F4... = section 21, CB84... = section 20).

### The per-layer overhead map (the path to beating S2) - 08:42 numbers, us/layer

total=4897.5: rdsel=1386.0 | cpu=1329.5 (fetch=1009.7 matmul=311.6) |
precomb=671.9 (drain=586.3) | combine=499.8 | gate=444.6 (act=410.9 wait=33.6) |
hit=233.5 (build=211.6 h2d=209.8 enq=21.9) | sync=194.8 | budget=48.9 |
dispatch=1.6 | rel=7.1. host=235.08ms/token; actual 266ms (1000/3.76).

The diagnosis (the honest picture for the USER):

1. THREE stream syncs per layer: rdsel (the router D2H + ggml_backend_synchronize,
   :1590), the precomb drain probe (a TEMP-DEBUG ggml_backend_synchronize, :2009,
   active whenever T==1), and the combine (ggml_backend_graph_compute SYNC, :2071).
   On WDDM each sync carries latency; the base [off] runs ONE monolithic graph,
   ZERO per-layer syncs. That tax (~118ms/token of sync+wait) is the gap to S2.
2. combine=499.8us for ~10 tiny adds ([n_embd,1] chain, k=10): that is graph
   build + kernel-launch + WDDM-sync overhead, NOT GPU work. Same for the hit
   graph (async-enqueued, overlaps the cpu miss group).
3. cpu=1329.5 (fetch=1009.7): the decode miss path. fetch is dominated by the
   FIRST-TOUCH SSD loads (~0.18 loads/layer * 5.6ms): experts touched for the
   first time during decode, which the proactive fill CANNOT prefetch (no score
   yet). ~20% of the decode. Hard to remove without prediction.
4. gate act=410.9us: the worker wait - the reconcile churn (region_full) shows
   up here. The budget fix should cut it.
5. rdsel=1386us grew vs 00:01 (879): the router D2H + sync absorbing the stream
   backlog; partly the Strata co-tenant (environmental), partly our own queue.

The levers, in order of (impact x safety):

- A (quick, low risk): drop the precomb drain-probe sync (:2007-2011). The
  comment says combine syncs anyway, so the wait only moves - but it is one less
  WDDM sync per layer. It is a debug counter (dbg_t_drain); removing it loses
  that one measurement. Expected: small (~0.05-0.15 t/s).
- B (medium): cut the combine kernel launches - the k-1 sequential adds are
  k-1 kernel launches; a single reduction over the k axis would be one. Needs a
  ggml op that maps to one kernel (check ggml_sum / a custom view). Expected:
  the combine 499.8us is mostly overhead, so the win could be real.
- C (medium): fuse the rdsel readback with the dispatch (the router D2H + the
  ids H2D are two copies + a sync; a pinned ring or a fused read could drop one).
- D (architectural, big, NEEDS USER OK): reduce the per-layer host round-trips
  fundamentally (the streaming tax). This is the only way to "superare di molto
  S2"; it is a refactor of the dispatch/sync path, high risk, must be tested by
  the USER.

### The next session starts HERE

1. The USER reruns the on-all with build 59FA... : expect region_full DOWN
   (~3.5x), gate act down, t/s ~flat-to-slightly-up (the churn fix is worker
   time, not the decode hot path). dup=0 must HOLD.
2. To beat S2 "di molto": pursue lever A (quick) and decide on B/C/D. The
   per-layer overhead (syncs + tiny-graph launches) is the target, NOT the RAM
   tier (which is confirmed healthy: no thrashing, working set fits).
3. The token_chain FAIL stays OPEN (USER redefines the acceptance).

### Constraints (binding, from the USER)

- Reply in ITALIAN; docs and code comments in English ASCII.
- The USER runs the GPU tests (shared GPUs with the Strata co-tenant); the
  agent must NOT start GPU inference. CPU-only build/test is allowed.
- run_20_6.ps1 is canonical and USER-owned: do NOT modify.
- NO commit without explicit approval. All work UNCOMMITTED on
  feature/expert-list.
- After ANY llama.dll rebuild ALSO rebuild the harness (both SHA256 match).
- The USER delegated the design choices; less analysis, more code; ask only
  when in doubt. An OOM must never surface (SSD = repository, RAM/VRAM =
  limited cache).

## 23. The 09:22 run: S2 surpassed + the sync reduction (async combine) (2026-12-07)

### The 09:22 verdict (results/on-all, build 59FA... = the section-22 budget fix)

- on-all = 5.26 t/s (S2 [off] = 5.04: S2 SURPASSED, +4.4%; the "di molto"
  target is NOT yet met, this is parity-plus). ttft 4.65s (was 7.98s).
- NO decay: chunk rates 5.6 / 5.2 / 5.1 / 5.3 (08:42 was 4.1/3.9/4.0/3.2).
  The budget data-rows fix killed the region_full churn that caused the decay.
- region_full 296860 -> 105331 (-65%). miss_per_layer 1.46 -> 1.09. promote
  attempts 672k -> 525k. not_in_ram 369k -> 414k (flat). dup_tier_max=0 HOLDS.
  D2D fills=6518. ssd_loads=10195 (was 11097). loads=11480 (was 11989).
- The RAM pool grew all run: committed 0.7GB (t=2) -> 14.4GB (t=128, still
  growing). bound=5330 experts. The cap is ~42GB (90% of the ~47GB avail at
  init) but the pool stopped at 14.4GB: the fill is SCORE-driven, the scored
  working set is ~5330 experts, the other ~6150 are cold (score 0, never
  selected in the tau window) yet still first-touched during decode (the fetch
  cost, 757us/layer). Irreducible without prediction or more RAM.
- check_all still FAIL (token_chain agree=0.512, first_div row 251; logits
  250/506) - KNOWN, OPEN, awaiting the USER acceptance redefinition. NOT a
  regression (the same as the 08:42 / 00:01 runs).

### Per-layer timing 09:22 (us), vs 08:42

total=3926.1 (was 4897.5, -20%): rdsel=1225.1 (was 1386) | cpu=1012.1
(fetch=756.6 matmul=247.0) | precomb=479.7 (drain=443.6) | gate=478.4
(act=438.0) | combine=357.0 (was 499.8) | hit=113.4 (was 233.5) | sync=114.4
(was 194.8) | budget=46.9 | dispatch=1.7 | rel=8.5.
host=188.45 ms/token; actual=190.1 ms (1000/5.26) - host and actual now nearly
MATCH (08:42 was 235 vs 266): the accounting is complete, every us is seen.

### The sync tax: the diagnosis and the fix (this session)

The per-layer overhead is dominated by FOUR device-stream syncs, each paying
WDDM latency (amplified by the Strata co-tenant GPU time-slicing):

1. rdsel (:1601): the router D2H + ggml_backend_synchronize. 1225us - but the
   router kernels are tiny; this is mostly WDDM sync latency + Strata
   interference (rdsel varies 879-1386 across runs = environmental).
2. sync (:1658): the weights + cur D2H (the CPU miss group) + synchronize. 114us.
3. the drain probe (:2020): a TEMP-DEBUG ggml_backend_synchronize. 444us.
4. combine (:2082): ggml_backend_graph_compute (BLOCKING = async + synchronize).
   357us.

ggml_backend_cuda_synchronize = cudaStreamSynchronize(compute stream): it syncs
ONLY the compute stream (not the device, not the tier copy stream d.stream). The
tier worker promote H2D runs on d.stream (separate), so it does not serialize
with the router; the rdsel sync still pays the WDDM latency regardless.

THE FIX (this session): cut the syncs from 4 to 2.

- Removed the drain probe sync (:2015-2022): pure debug (its own comment said
  "it does not add a wait" - the combine synced anyway). dbg_t_drain_ns stays 0.
- Made the combine ASYNC (:2081 graph_compute -> graph_compute_async): the host
  no longer blocks on the combine. The gate release (:2092, a cuLaunchHostFunc
  on comp_stream) is stream-ordered AFTER the combine, so it fires when the
  combine finishes (the worker correctly waits for the region rows). The next
  layer rdsel sync (:1601) is the barrier that drains the combine + hit graph.
- WHY SAFE: (a) the scratch (scctx) is reset at :1894, AFTER the next rdsel sync
  (:1601) drains the previous async combine; (b) the host buffers (contrib_host,
  weights_host, sel_host) are rewritten only after the next rdsel sync drains the
  previous H2D; (c) the hit graph (:1979) was ALREADY graph_compute_async on the
  same scctx - the combine is the same established pattern; (d) the final output
  is drained by the sampling readback sync. The stream order is UNCHANGED, so the
  results are bit-identical.
- EXPECTED: the 2 removed syncs WDDM latency + the combine GPU work now overlaps
  the next layer host setup. Potential +0.2-0.5 t/s (TO BE MEASURED on the USER
  rerun). dbg_t_combine_ns now measures the ENQUEUE only (drops 357 -> ~50);
  dbg_t_drain stays 0; rdsel absorbs the combine wait (it grows, the total falls).

### Build state (all green, 2026-12-07)

- test_tier.exe: 246 checks, 0 failures (the tier lib is untouched; safety net).
- llama.dll rebuilt clean (llama-moe-stream.cpp); harness rebuilt; SHA256 MATCH:
  `B84D114693B156398A5FF8AB3DAA7FA1296E715D3C8405E5CBF1B57B156DA44F`
  (STALE: 59FA... = section 22 budget fix, E4F4... = section 21, CB84... = 20).
- NOTE: the tier tests do NOT cover stream.cpp (the engine). The sync change is
  verified by compile + the USER GPU run only.

### The next session starts HERE

1. The USER reruns the on-all with build B84D... : expect the timing reshuffled
   (combine -> ~50us enqueue, drain -> 0, rdsel grows absorbing the combine
   wait), t/s up from 5.26 IF the overlap materializes. dup=0 must HOLD. WATCH
   for: no crash, no hang, sane output (token_chain is already FAIL/open, but a
   NEW divergence pattern or garbage would signal the async combine broke a
   buffer lifetime).
2. If the async combine is a win: the next levers are the architectural
   pipelining (lever D: cut the per-layer host round-trips fundamentally - the
   only way to "superare di molto S2"), and the rdsel sync (the last necessary
   barrier; removing it needs a GPU-side dispatch).
3. If the async combine BREAKS something: revert the 2 changes (drain removal +
   combine async) to build 59FA... (section 22), the known-good 5.26 t/s.
4. The token_chain FAIL stays OPEN (the USER redefines the acceptance).

### Constraints (binding, from the USER)

- Reply in ITALIAN; docs and code comments in English ASCII.
- The USER runs the GPU tests (shared GPUs with the Strata co-tenant); the
  agent must NOT start GPU inference. CPU-only build/test is allowed.
- run_20_6.ps1 is canonical and USER-owned: do NOT modify.
- NO commit without explicit approval. All work UNCOMMITTED on
  feature/expert-list.
- After ANY llama.dll rebuild ALSO rebuild the harness (both SHA256 match).
- The USER delegated the design choices; less analysis, more code; ask only
  when in doubt. An OOM must never surface (SSD = repository, RAM/VRAM =
  limited cache).

## 24. The 09:45 regression + the async fill queue (the promote frequency lever) (2026-12-07)

### The 09:45 verdict (results/on-all, build B84D... = the section-23 async combine)

- on-all = 4.73 t/s: WORSE than 5.26 (09:22). The async combine REGRESSED.
- Why (the timing dump): combine=25.8 (enqueue only, as designed) but
  rdsel=2027.4 (+802us, it absorbed the combine wait) AND the real damage: the
  gate release (:2092, a cuLaunchHostFunc on comp_stream) now fires AFTER the
  async combine instead of immediately -> the tier worker is released later ->
  the reconcile lags -> residency degrades: miss_per_layer 1.09 -> 1.23,
  region_full 105331 -> 135964 (+30%), fetch 756.6 -> 934.2us, total 3926 ->
  4076, host 188.45 -> 195.65ms.
- The lesson: the combine async change was NOT neutral - it delayed the gate
  release, which the worker waits on. The design's gate release assumes the
  layer GPU work is DONE when it fires; an async combine moved it later.

### The revert (this session)

- combine back to the blocking ggml_backend_graph_compute (:2077).
- the hit-graph comment back to "the combine (sync) below drains the stream".
- the drain-probe removal is KEPT (it was a pure win: precomb 479.7 -> 49.8,
  drain=0; the combine sync absorbs the same wait, one less WDDM round-trip).
- The revert restores the 5.26 baseline minus the drain probe (the 09:22 build
  59FA... + the probe removal). Build B84D... is SUPERSEDED.

### The diagnosis: the tick is I/O bound (the user's lever, quantified)

The user directive: the speed follows the (VRAM hit)/(RAM hit) ratio, maximal
when VRAM constantly holds the highest-score experts; the promote is the key;
work on the update frequency (100ms is too low); batch the moves; find the
equilibrium. The code facts behind it:

- tick_period_ms = 100 (tier.h), the worker tick does the WHOLE loop: score
  advance, select_vram_set, the per-layer reconcile, the RAM fill, the dup
  check. Everything runs at 10Hz.
- reconcile_ram called loader_.load() SYNCHRONOUSLY on the worker thread:
  16 loads/tick * 5.7ms io/load = 91ms of the 100ms tick. The worker is ~91%
  SSD-IO bound: the tick has no headroom, the hysteresis counts ticks that are
  mostly I/O wait.
- hyst_ticks = 3 -> a newly hot expert (already in RAM) waits 3 ticks = 300ms
  before it can be promoted. At 190ms/token the residency lags ~1.5 tokens.
- not_in_ram = 405496 = 74% of the promote attempts: the expert is in in_set
  but NOT in the RAM pool yet. The SSD -> RAM fill is the true gate for the
  VRAM residency, not the promote H2D (the H2D runs on the copy stream d.stream
  and does NOT block the compute; the claim protocol serializes it per layer).
- The loader mu_ (the serialized file mutex) is shared by the worker fills and
  the decode on-demand loads (stream.cpp :1332): the contention profile is the
  same whatever thread holds it (verified: the fill thread changes nothing for
  the decode path).

### The fix: the async fill queue + the 25ms tick (this session)

- reconcile_ram no longer loads: it ENQUEUES the candidates (score order, the
  same scan/sort, the per-tick cap ram_fill_per_tick=16 now bounds the
  enqueues) into fill_q_ (guarded by fill_mu_, dedup by in_fill_, cap
  ram_fill_queue=512), then notify_one.
- The new fill thread (fill_loop) drains the queue FIFO (the tick keeps it in
  score order: the front is the hottest), loader_.load() off the tick path. A
  failed load retries: the next tick re-offers the key (in_fill_ cleared at the
  pop).
- tick_period_ms 100 -> 25 (tier.h default; the engine does not set it): the
  reconcile (now pure CPU, ~1ms/tick) runs 4x faster. The score folds the hits
  every 25ms, the hysteresis window is 3*25 = 75ms (was 300ms), the fill queue
  is re-scheduled every 25ms. The fill RATE is still the SSD rate (~175/s, the
  single loader mutex) - the queue is the buffer, the cap the throttle.
- The tests (background_thread=false) drain inline (drain_fill_queue at the end
  of reconcile_ram): the tick_once semantics are unchanged for them.

### Why it is safe (verified in the code)

- The RAM pool (llama_moe_ram) is internally mutex-guarded (:116, the critical
  section already spans the worker allocate/bind + the main-thread unbinds):
  the fill thread's load (allocate+read+bind, under the loader mu_) vs the
  worker's drop/allocate is the same topology as today (the decode on-demand
  load already races the worker fills).
- The fill thread never reads score_ (FIFO pop): no race with score_.advance.
- The dup invariant (dup=0) cannot break via the queue: an expert cannot become
  VRAM-resident without being RAM-bound first (do_promote requires ram_ptr), so
  a queued key can only become RAM-bound (the on-demand load) -> the pop finds
  it in_ram and load() returns true (no double bind).
- The block fill (the one-shot prefill boundary) uses loader_.in_ram only (the
  experts already RAM-bound): untouched by the queue.
- stop(): running_=false, notify cv_ + fill_cv_, join both threads (the fill
  thread may be mid-load: the join waits <= one expert read).

### Build state (all green, 2026-12-07)

- test_tier.exe: 246 checks, 0 failures (the inline drain keeps the semantics).
- llama.dll rebuilt (llama-moe-stream.cpp + llama-moe-tier.cpp); harness
  rebuilt; SHA256 MATCH:
  `0790DB5305AAC12E2D0B8730A3F368E31CE0FD59516678681235788E51259930`
  (STALE: B84D... = section 23 async combine, 59FA... = section 22 budget fix).

### The next session starts HERE

1. The USER reruns the on-all with build 0790DB... : EXPECT a t/s gain over
   5.26 IF the residency freshness was the limiter. WATCH in moe_dbg.txt:
   - miss_per_layer (target < 1.09), region_full (target < 105331), fetch
     (target < 756us), not_in_ram (target << 405496: the queue drains
     continuously), promote attempts/success (the success rate should rise).
   - dup_tier_max MUST stay 0 (the invariant).
   - The DBG_TICK series now logs every 20 ticks = every ~500ms (was ~2s):
     the pool growth chart has 4x the points, same scale.
2. The equilibrium knobs (all in tier.h config / cparams, no CLI flags):
   - tick_period_ms (25 now): if the worker CPU contends with the decode host
     (gate act up), go back to 50.
   - hyst_ticks (3 now = 75ms): the next freshness step is 2 (50ms) - one knob
     at a time, the USER measures.
   - ram_fill_queue (512 now): the queue depth; the fill rate is the SSD rate,
     a bigger queue only buffers more.
3. The BIG lever (NEEDS the USER OK, architectural): the direct SSD -> VRAM
   promote (bypass the RAM hop for the experts headed to VRAM). It removes the
   not_in_ram gate entirely and halves the latency chain (the RAM copy is
   re-created at the demote via d2h anyway). NOT done: it touches the loader,
   the promote path and the dup invariant.
4. The token_chain FAIL stays OPEN (the USER redefines the acceptance).

### Constraints (binding, from the USER)

- Reply in ITALIAN; docs and code comments in English ASCII.
- The USER runs the GPU tests (shared GPUs with the Strata co-tenant); the
  agent must NOT start GPU inference. CPU-only build/test is allowed.
- run_20_6.ps1 is canonical and USER-owned: do NOT modify.
- NO commit without explicit approval. All work UNCOMMITTED on
  feature/expert-list.
- After ANY llama.dll rebuild ALSO rebuild the harness (both SHA256 match).
- The USER delegated the design choices; less analysis, more code; ask only
  when in doubt. An OOM must never surface (SSD = repository, RAM/VRAM =
  limited cache).

## 25. The model size truth + the hit-rate analysis + the eviction/fill probes (2026-12-07)

### The GGUF size breakdown (parsed from the 3 shards, CPU-only)

The 87.24 GiB model is NOT all experts:
- MoE experts (48 layers x 512 = 24576 experts, 2.31 MiB each): 55.43 GiB (63.5%)
- per_layer_token_embd.weight (ONE dense tensor, shape [160, 320001536]): 26.82 GiB (30.7%)
  This is the "big table" the USER suspected; it is NOT 50 GB and there is NO
  "ngram" tensor. It is a dense weight, NOT expert-managed (llama.cpp mmaps it).
- attention + SSM + hyper-connect + router + shared experts: ~3.8 GiB
- token_embd + output: ~1.1 GiB

Cache capacity vs experts: RAM pool (bound 5760) + VRAM (6145 rows) = ~11905
experts = 48.5% of 24576. The working set touched in the run = 9926 distinct
(layer,expert) pairs, so the cache CAN hold it in aggregate, but the per-layer
VRAM partition (~128 rows/layer vs ~207 distinct/layer) + churn cause misses.

### The hit rates (10:31 run, build 0790DB, 4.34 t/s)

From the dump (semantics verified in code: dbg_hist counts every selection,
miss_pairs = not-in-VRAM, ssd_loads = also-not-in-RAM):
- total decode selections = 123380
- VRAM hit = 107817 = 87.4%
- RAM hit  = 5932  = 4.8%  (only 38% of the VRAM misses)
- SSD load = 9631  = 7.8%  (62% of the VRAM misses)

The anomaly: RAM hit (4.8%) < SSD load (7.8%). A healthy tier has RAM catching
most VRAM misses. Here the RAM tier underperforms: 62% of VRAM misses fall to SSD.

### The diagnosis (code trace)

- The reconcile_ram EVICT (pool > bound) is DEAD in this config: bound =
  ram_cap_bytes = the pool cap_bytes = ram_cap (90% of available_os at startup).
  committed can never exceed cap, so pool = committed - free_list <= cap = bound.
  EVICT never fires. (The USER hypothesis "EVICT removes just-loaded experts"
  does NOT hold: EVICT is dead, and tau=300s so scores decay ~0.008%/tick.)
- The REAL eviction is make_ram_room (the demote/swap RAM-room fallback): it
  drops the coldest non-in_set RAM expert when the pool is full. THIS is the
  path that matters "when the RAM runs out" (the USER note: keep it).
- The USER observation: RAM grows only during the prefill, NOT during the decode.
  Cause: the pool hits the static cap (90% of startup available) during the
  prefill and freezes; in the decode the FILL can only reuse free-list slots
  (from the promotes), it cannot grow the pool, and the EVICT is dead. So the
  RAM tier stays frozen with the prefill experts and cannot adapt to the decode.
- The thrashing ("the SSD keeps loading, probably the same experts"): experts
  bounce RAM->VRAM (promote) -> demote/drop -> on-demand SSD reload. Each bounce
  = ssd_loads++. The fill thread did only 2274 loads vs 9631 on-demand: the
  proactive fill is NOT keeping up (frozen pool + queue backlog + tau decay).

### The probes added (this session)

4 debug probes (CPU-only, no logic change, EVICT untouched):
- tier: dbg_evict_recon_ (the reconcile_ram EVICT drops; 0 = dead confirmed),
  dbg_evict_room_ (the make_ram_room fallback drops), dbg_fill_enq_ (the fill
  queue enqueues), dbg_fill_blocked_ (the fill candidates skipped, pool+cost>bound)
- stream: dbg_load_hist[n_layer*n_expert] (the per-key on-demand SSD load count,
  written by expert_host) + the dump: the buckets (1 / 2-4 / 5-9 / 10-49 / 50+)
  and the top-16 reload offenders (key -> layer, expert)
- the dump lines: "# evict/fill probes: ..." and "# ssd load hist (on-demand): ..."

### Build state

- tier tests: 246 checks, 0 failures (exit 0)
- llama.dll + harness rebuilt; SHA256 MATCH:
  1A1C5D671134E432589363689333B35B04B1E607B7B8B1B44A3C12C7107DE08A
- the probes are UNCOMMITTED on feature/expert-list (no commit without approval)

### Next steps

1. The USER reruns (on-all). Read the new dump lines:
   - evict_recon: expect 0 (confirms the EVICT is dead).
   - evict_room: the make_ram_room drops (the real eviction; if high, the demote
     churn is evicting RAM experts -> the thrashing source).
   - fill_enq / fill_blocked: if fill_blocked is high and fill_enq ~ 0, the fill
     is frozen (the pool at cap, the FILL cannot grow it).
   - ssd load hist: if a few keys have 50+ loads, the thrashing is confirmed
     (the same experts reload); if most keys have 1 load, the set streams once.
2. Based on the probes, the fix candidates:
   - the RAM cap is static (90% of startup available); the decode had ~20 GB free
     but the pool stayed at 15.57 GB. A dynamic/larger cap would let the RAM tier
     grow during the decode (hold the decode working set, less SSD reload).
   - the make_ram_room eviction drops the coldest RAM expert; if that is the
     thrashing source, the eviction policy / the promote-demote ratchet needs work.
3. The direct SSD->VRAM promote (the big lever) still needs the USER OK.

## 26. The dynamic RAM cap + the EVICT reactivation (2026-12-07)

### The USER clarification (the cap base)

The RAM cap must be 90% of the FREE memory, NOT of the total. Verified: the
base is ALREADY free. available_os() (ram.cpp) returns ullAvailPhys on Windows
("the amount of physical memory currently available") and MemAvailable on
Linux; both are FREE memory. The old cap was available_os() * 90% computed
ONCE at build_tier (static). The fix keeps the free base and makes it dynamic.

### The diagnosis (why the RAM grew to 17 GB)

- The one-location invariant HOLDS: dup_tier_max = 0 in the 11:31 probe run.
  All three VRAM-move paths drop the RAM copy (do_promote tier.cpp:878,
  block_fill_layer tier.cpp:272, do_swap tier.cpp:947). The RAM growth is NOT
  a duplicate-tier violation.
- The real cause: the cap was static (90% of the startup available_os, ~41 GiB).
  The pool reached only 17 GB, so it never hit the cap, so the reconcile_ram
  EVICT (pool > bound) never fired (evict_recon = 0, evict_room = 0). The FILL
  + the on-demand loads absorbed everything into RAM up to 17 GB.

### The fix (this change)

- llama_moe_ram::config: new field cap_pct (the dynamic cap percent, 0 = off).
- llama_moe_ram::effective_cap(): the hard cap when cap_bytes > 0, else
  available_os() * cap_pct / 100 (a live read, so the bound tracks the free
  memory); 0 = unbounded.
- llama_moe_ram::allocate(): bounded by effective_cap() (was cap_bytes only).
- llama_moe_tier::ram_bound_bytes(): the explicit tier cap, else the pool's
  effective_cap() (so the EVICT/FILL bound IS the dynamic cap), else the VRAM
  budget.
- build_tier (stream.cpp): no user flag -> cap_bytes = 0, cap_pct = 90 (the
  dynamic cap: 90% of the free OS memory, recomputed on each call). The user
  flag (--moe-ram-cap) stays a hard static cap.
- The build log now prints the effective cap ("(dynamic, 90% of free)").

### The self-limiting effect (honest note)

available_os() excludes the pool's own committed bytes, so cap = 90% *
available_os() shrinks as the pool grows. The equilibrium is pool ~ 47% of the
free memory not consumed by the pool (C = 0.9*(G-C) gives C ~ 0.47*G). This is
a safety feature (it leaves room for the OS and the co-tenant and reacts to the
co-tenant), but the pool will NOT reach 90% of the "true" free memory. If the
zero-SSD goal needs a bigger pool, raise cap_pct (the equilibrium stays below
the percent because of the feedback).

### Build state

- tier tests: 246 checks, 0 failures (exit 0); the test-13 DUP_FIRST stderr
  line is expected noise (CHECKPOINT sec 13/20).
- llama.dll + harness rebuilt; SHA256 MATCH:
  D6DA6DAF228A7BDCA1E21CE7C1C073E196AB6CA6FE4B6B2C604CC032F1EAE9D8
- UNCOMMITTED on feature/expert-list (no commit without approval).

### Next steps (USER)

1. Rerun on-all. Verify in the dump:
   - evict_recon: now NON-ZERO (the EVICT reactivates; the pool is bounded).
   - ram_committed: stays under the dynamic cap (~47% of free), NOT 17 GB.
   - dup_tier_max: still 0 (the invariant holds).
   - t/s vs the 5.26 known-good (the EVICT churn could cost a little).
2. If the pool is too small (SSD reads up), raise cap_pct or revisit the
   feedback. If the RAM is still too high for the co-tenant, lower cap_pct.
3. token_chain FAIL stays OPEN (the USER redefines the acceptance).

## 27. The first real server run + the dynamic-cap self-block fix (2026-12-07)

### The milestone (USER)

The first real llama-server run (the UI, --moe-stream, the dynamic cap) WORKS:
the generated text is coherent and perfect, so the whole tiered mechanism
(RAM working set + VRAM hot cache + the SSD streaming) functions end to end.
But it is slow and constant, CPU at 100%, the GPUs at 20-30%, the SSD always
active, and the log is flooded with:

    W expert_host: failed to load expert NNNN into the RAM pool

with DBG_TICK showing ram_committed=17.14 GiB, ram_avail(available_os)=16.29
GiB, ram_experts(bound)=3631, ram_pending=0, vram=6168/6668, dup=0.

### The diagnosis (the dynamic cap bites its own tail)

effective_cap() (ram.cpp) was available_os() * cap_pct / 100. But available_os()
(ullAvailPhys) EXCLUDES the pool own committed bytes. So:

- the pool grew to 17.14 GiB while available_os was high (the co-tenant Strata
  not yet full);
- Strata then took memory: available_os fell to 16.29 GiB;
- cap = 90% * 16.29 = 14.66 GiB < committed 17.14 GiB;
- allocate(): committed + bytes > cap is ALWAYS true -> every new expert is
  refused -> the "failed to load expert into the RAM pool" flood.

The pool is STUCK over its own cap: it cannot grow, and the exact-size free list
does not rescue it. The experts not cached go on-demand from the SSD (the SSD
always active) and the CPU path (cpu_group -> expert_host) that cannot load them
leaves their contribution at 0 (the CPU at 100%, the GPUs underused). The
section 26 "self-limiting feedback" note was the warning; here it became a hard
failure because the co-tenant shrank the free base below the committed.

### The fix (the cap on the pool DOMAIN, not on the free alone)

domain = available_os() + committed_bytes() = the total minus the co-tenant
(independent of how much the pool already committed). cap = 90% * domain. It is
stable, it reacts to the co-tenant only through the free part, and it stays above
the committed. With the run numbers: cap = 90% * (16.29 + 17.14) = 30 GiB -> the
pool unblocks and grows toward the working set.

- llama-moe-ram.cpp effective_cap(): the dynamic branch now uses the domain base
  (available_os + committed), not the free alone. The hard cap (cap_bytes) and
  the cap_pct = 0 (unbounded) paths are unchanged.
- llama-moe-ram.h: committed_bytes_ is now std::atomic<int64_t> (effective_cap()
  reads it lock-free: allocate() calls it holding mu_, ram_bound_bytes() calls it
  without mu_; the atomic makes both clean). + <atomic> include.
- llama-moe-stream.cpp: the build_tier comments and the build log line now say
  "90% of the pool domain" (was "90% of free"). The flag semantics are unchanged
  (no --moe-ram-cap -> cap_bytes = 0, cap_pct = 90).

### Build state

- tier tests: 246 checks, 0 failures (exit 0). They use cap_bytes (the hard cap)
  and committed_bytes() (the accessor), not the cap_pct path, so the change does
  not touch them.
- llama.dll + harness (step4_dump) + llama-server rebuilt; the POST_BUILD hash
  check MATCHES: BE4E83F1324226ED5517F88F0BE4E74CB0ABDD13BAF56CF56691E1A65708BE90
  (the previous D6DA... is superseded).
- UNCOMMITTED on feature/expert-list (no commit without approval).

### Next steps (USER)

1. Rerun the llama-server (the same command). Verify in the log:
   - the "failed to load expert into the RAM pool" flood is GONE (or rare);
   - ram_committed grows past 17 GiB toward the working set (the cap unblocked);
   - the SSD activity drops as the pool caches more (the zero-SSD goal);
   - t/s rises vs the slow constant run.
2. The CPU 100% / GPU 20-30% balance is a SEPARATE open item: the VRAM window
   (6168/6668 rows) holds only part of the working set, the rest computes on the
   CPU (expert_host/cpu_group). A bigger VRAM window (or the proactive FILL of
   section 26 next-step 1) would move more work to the GPU. Not addressed here.
3. If the pool now grows too much for the co-tenant (the free RAM too low for
   Strata), lower cap_pct (the domain base leaves 10% of the domain free).
4. token_chain FAIL stays OPEN (the USER redefines the acceptance).

## 28. The numeric analysis + the decode counters in the tick (2026-12-07)

### The request

The USER asked to reason with the numbers: how many experts are in RAM and
VRAM, the hit rate per tier, and whether the RAM contents justify the ~32 GiB
occupancy. The server does not write moe_dbg.txt (dbg_dump is harness only),
so the hit rate was NOT observable in the server log.

### The numbers (the OOM run, DBG_TICK t=244)

- ram_experts(bound)=9714, ram_committed=24.28 GiB -> 2.56 MiB per expert
  (26070802944 / 9714); consistent with the expert size (~2.3-2.5 MiB + the
  slot alignment).
- vram=4888/5443 rows. One row = one expert (row_bytes_cb returns slab_bytes).
- dup=0 -> the tiers are disjoint: 9714 + 4888 = 14602 distinct experts
  resident (59% of the 24576 total). The server run touched a LARGER working
  set than the harness one (~9926): the run went further.
- prom=3993 done / 32.5M attempted: the attempts are dominated by the fails
  (the pF/pR/pN/pH breakdown is already in the tick line).
- dev0: budget 9.14 GiB, free 150 MiB at the OOM; dev1: budget 6.17 GiB,
  free 3.58 GiB. The dev0 free collapsed: the budget has NO reserve for the
  copies that come after the startup free measurement.
- The ~32 GiB question: the pool alone is 24.28 GiB (pinned, cuMemHostAlloc,
  counts as the process private bytes). The remaining ~8 GiB is the process
  overhead (the CUDA context, the host staging, the model pages the loader
  touched, the lazy per_layer_token_embd when it is touched). The USER should
  confirm what the 32 GiB measures: the whole machine or the llama-server
  process. If the machine: 24.28 (pool) + ~30 (Strata+OS) would be ~54, not
  32 -> the figure would then be the process alone, or Strata shrank.

### The change (the decode counters in the DBG_TICK)

The tick now prints dec=pairs=... miss=... ssd=... : the decode (layer, rank)
selections, the VRAM misses, the on-demand SSD loads. The stream writes them
at the dispatch (T==1 only, guarded by !no_vram); the tier owns the block
(llama_moe_tier::dbg_decode(), the struct dbg_decode_stats), the tick reads
it. The per-tier hit rates follow directly:

    vram = pairs - miss    ram = miss - ssd    ssd = ssd

(exact: every miss either finds a RAM slot or triggers one load attempt).
The harness dump is unchanged. Files: llama-moe-tier.h (the struct + the
accessor + the member), llama-moe-tier.cpp (dbg_log_tick), llama-moe-stream.cpp
(the dispatch + expert_host increments).

### Build state

- tier tests: 246 checks, 0 failures (exit 0).
- llama.dll + harness (step4_dump) + llama-server rebuilt; the POST_BUILD hash
  MATCHES: 3B8CDBC73D037670015E8246E31E835E357C73144601991B850B2ABDF55F7C2B
  (the previous BE4E... is superseded).
- UNCOMMITTED on feature/expert-list (no commit without approval).

### Next steps (USER)

1. Rerun the llama-server (the same command). The DBG_TICK lines now carry the
   dec= counters: read the hit rates over time. The zero-SSD goal is visible
   as ssd fading toward 0 while pairs keeps growing; the RAM/VRAM split shows
   how much of the decode the CPU group still serves.
2. The CUDA OOM on dev0 is still open: report the Strata dev0 VRAM at the
   startup; if it reproduces, leave VRAM headroom (--moe-vram-mib) or fix the
   budget in code (a reserve after the startup free measurement).
3. token_chain FAIL stays OPEN (the USER redefines the acceptance).

## 29. The process memory in the tick: the hidden non-pool RAM (2026-12-07)

### The context (the full log of the freeze run)

The USER reran with the dec= counters (build 3B8C...) and the system nearly
froze (disk C at 100%, RAM exhausted, manual stop). The USER reported the real
budget: ~10 GB used at the start (OS + programs), < 1 GB free at the end, so
llama-server held ~53 GB of RAM. The log (docs/log-llamaserver.txt, two runs
concatenated) confirms it. The accounting at the end of the run:

- physical 63.8 GiB = pool 32.7 (ram_committed, pinned) + ~20 NON-POOL +
  ~10 (OS + programs) + ~1.7 free (ram_avail = ullAvailPhys, the true free).
- The pool is 32.7 GiB but the process held ~53 GiB: the ~20 GiB NON-POOL is
  the hidden chunk (the earlier "~8 GiB overhead" estimate was too low).
- The domain cap slid from 46.5 to 34.4 GiB during the run (the non-pool grew
  ~12 GiB), so the cap fell below the committed (32.7 > 30.9): the pool stuck
  over its own cap -> the "failed to load expert" flood in the tail (the
  section 27 failure mode, back because the non-pool grew).

The phase map (run B): warmup t=8.5-77 the pool sat EMPTY (0 experts, pN spun
to 14.5M, no failed loads: the FILL simply did not run); ramp t=77-167 the RAM
grew 2 -> 32.7 and the VRAM 1447 -> 6100; steady t=167-396 the RAM at the cap,
the VRAM at the cap, promote dead (1820 region_full fails/s vs 3 done/s), the
SSD 22/s (1.5% of the pairs), dec miss 33%, tg 3.25 t/s.

The symptom list corrected: the disk C at 100% is the PAGEFILE (the RAM
exhaustion), NOT the tier SSD (the steady-state SSD is only 1.5% of the pairs);
dev1 is now FULL (55-190 MiB free), the old "dev1 free" symptom is gone; the
promote is dead from the region_full + RAM-full deadlock (the CPU computing
from the RAM holds the reader refs, the demote cannot free room, the promote
cannot make room).

The USER note: RAM (53) + VRAM (27) = 80 GiB vs the 87 GiB model. The experts
alone are 24576 x 2.56 MiB = ~61.6 GiB: they COULD fit in the RAM + VRAM (zero
SSD), but the tier holds only ~44 GiB (17k experts): the VRAM budget stops at
15.3 GiB and the RAM pool is squeezed by the hidden non-pool.

### The change (the process memory in the tick)

The DBG_TICK now ends with proc=ws=<working set> priv=<private bytes>:
- the non-pool private = priv - ram_committed (the CUDA + the staging + the
  heap, minus the pool);
- the mmap-ed model pages = ws - priv (the per_layer_token_embd is an mmap
  lazy tensor: its pages count in the working set, NOT in the private bytes);
- the OS + programs = physical - ws - ram_avail.
This decomposes the 63.8 GiB and says WHERE the ~20 GiB non-pool goes. The
per_layer_token_embd (LLM_TENSOR_PER_LAYER_TOKEN_EMBD, llama-arch.cpp) is an
mmap tensor (llama-mmap.cpp lazy ranges), so it shows up in ws - priv.

Files:
- llama-moe-tier.cpp: the proc_mem() helper (GetProcessMemoryInfo, PROCESS_
  MEMORY_COUNTERS_EX: WorkingSetSize + PrivateUsage) + the proc= field in the
  dbg_log_tick. The windows.h / psapi.h include with WIN32_LEAN_AND_MEAN and
  NOMINMAX (the windows min/max macros would break the std::min/max below; the
  file is SKIP_UNITY so the defines stay local). A non-Windows stub returns 0.
- src/CMakeLists.txt + expert-stream/tier/CMakeLists.txt: link psapi on WIN32
  (the tier test compiles the tier .cpp directly, so it needs psapi too).

### Build state

- tier tests: 246 checks, 0 failures (exit 0).
- llama.dll + harness (step4_dump) + llama-server rebuilt; the POST_BUILD hash
  check MATCHES: FBB7C55FD0EF61002C1138AA3CFCA09D773BAFF981A7203E0D514F8FC0DAFAB9
  (the previous 3B8C... is superseded).
- UNCOMMITTED on feature/expert-list (no commit without approval).

### Next steps (USER)

1. Rerun the llama-server (the same command), Strata stopped. To avoid the
   freeze: watch ram_avail in the tick and STOP manually (Ctrl+C) when it falls
   to ~2 GiB (the proc= breakdown is already visible by then; the log to the
   disk BEFORE the stop). Paste the log (or the last ticks + the first ticks).
2. Read proc=: if ws - priv is large (~15-26 GiB) the mmap-ed model pages (the
   embd) are the bulk; if priv - ram_committed is large the CUDA / staging /
   heap is the bulk. Then fix the biggest contributor (keep the embd out of the
   RAM, shrink the staging, or cap the pool with a real reserve).
3. The 33% VRAM miss (the CPU compute, the 3.25 t/s) is the SEPARATE open item:
   the per-layer fair share + the region_full deadlock. Addressed after the RAM.
4. token_chain FAIL stays OPEN (the USER redefines the acceptance).

## 30. The log analysis + the memory census (2026-12-07)

### The Run B log (docs\log-llamaserver.txt, 275 ticks, t=0.5-280)

The proc= breakdown is DEFINITIVE:

- steady state (t=280): priv=73.11 GiB, ws=49.64 GiB, ram_committed=32.47 GiB
  -> non-pool private = 40.64 GiB.
- 73 GiB private commit > 63.8 GiB physical RAM -> the excess lives in the
  pagefile: C: at 100%, RAM exhausted (<1 GiB free), 3.25 t/s = swap thrash.
  The freeze cause is the memory exhaustion, NOT the tier logic (ssd at
  steady state is ~1.5% of the pairs; the 42% VRAM miss is a SEPARATE item).
- non-pool timeline: 14.17 GiB at load -> 19.11 GiB idle FROZEN (t=11-88, no
  requests) -> grows 19->40 GiB during the decode ramp (t=97-190) -> FROZEN at
  steady. A bounded cache that fills, not a leak.
- 726 "failed to load expert" (first at line 614); final dec=pairs=115490
  miss=48764 ssd=15178; tg NOT recorded (the USER stopped at t=280 by hand).
- the USER Task Manager screenshot: Memoria 61.0/63.8 GB (96%), Shared GPU
  memory 31.2/31.9 GB, dedicated GPU 11.6/12.0 GB. Shared GPU 31.2 GiB is
  suspiciously close to the pool size 32.5 GiB (the pinned host memory may be
  what Task Manager counts as shared GPU memory).

Code reading ruled OUT (this session):

- PLE per_layer_tok_embd (26.82 GiB): lazy_read::buft = the CPU dev buft;
  llama-model.cpp:2248 takes the buffer_from_host_ptr path -> the buffer WRAPS
  the mmap regions = file-backed pages, NOT private commit. (Also: if PLE were
  private it would be >=26.8 GiB at idle, before any request; idle non-pool is
  19.11 GiB.)
- staging: (n_expert + k_max) * expert_bytes ~ 1.3 GiB, per-layer formula.
- moe_cache: exists only when moe_cache_size > 0 (not our case) and it is
  fixed at init anyway (cannot grow during the decode).

STILL UNRESOLVED: the attribution of the 40.6 GiB non-pool (the CUDA/WDDM
driver staging? the scheduler compute graph? the host_stage buffers?). The
saved log has ONLY the DBG_TICK lines (no startup INFO: no "model buffer
size", no KV size) -> the ggml breakdown cannot be read from the log -> the
census in the code is needed.

### The memory census (TEMP, removed before the final acceptance)

One DBG_MEM line after every DBG_TICK (every 20 ticks ~ 2 s), built by:

- llama-moe-tier.h/cpp: dbg_set_census_fn(fn) hook; dbg_log_tick prints
  "DBG_MEM t=... <census>" when the hook is set.
- llama-moe-stream.cpp build_mem_census():
  - mb[<buft>]=<bytes>: the model buffers per buffer type
    (model.memory_breakdown(); the PLE lives in the CPU buft, the offloaded
    tensors in the CUDA bufts).
  - stage=<bytes>: the pinned staging.
  - cpu=<bytes>: the cpu_* vector sum (the CPU group scratch).
  - pin=<n> fb=<n>: the transport pinned blocks count + the cuMemHostAlloc
    fallback count (tier_tp::state pinned_ptrs / ram_fb, mutex-guarded).
  - census_extra_() appended (set by the context).
- llama-context.cpp: dbg_set_census_extra with a lazily built CACHED string
  (built on the first census call, the init reserves the buffers after the
  stream exists): cb[<buft>]=<context>/<compute> per buft (the KV + the
  compute graph, memory_breakdown()).

The attribution arithmetic on the new log:

- unexplained = priv - ram_committed(pool) - stage - cpu - the private part
  of mb[CPU].
- if mb[CPU] ~ 27 GiB the PLE is in the CPU buft (as expected); the PLE is
  file-backed, so it must NOT be added to the private side.
- a JUMP of ~26.8 GiB at the first request (t~97) would mean the PLE
  materialized as private; a SMOOTH growth means the driver/other.

### Build state

- tier tests: 246 checks, 0 failures.
- llama.dll + harness (step4_dump) + llama-server rebuilt; the POST_BUILD hash
  check MATCHES: BE72224D965F04CFED676CCAD3274FAD66781FB8546BB843329427E26E88CA2C
  (the previous FBB7C55... is superseded).
- UNCOMMITTED on feature/expert-list (no commit without approval).

### Next steps (USER)

1. Rerun the llama-server (the SAME command), Strata stopped. Let it run as
   long as it can (ideally until the tg completes); if the system starts to
   freeze, Ctrl+C and save the log anyway. Save the FULL log (the DBG_MEM
   lines are the point of this run).
2. Read the DBG_MEM vs the DBG_TICK proc=/ram_committed over time: the
   unexplained = priv - pool - stage - cpu - the private part of mb[CPU].
   The jump-vs-smooth test at t~97 (the first request) decides PLE vs driver.
3. Then fix the biggest contributor (keep the embd out of the RAM, shrink the
   staging, or cap the pool with a real reserve).
4. The 42% VRAM miss / region_full promote deadlock stays a SEPARATE open
   item. token_chain FAIL stays OPEN (the USER redefines the acceptance).

## 31. The census run analysis + the dup cross-check + the census fixes (2026-12-07)

### The census run (docs\log-llamaserver.txt, 246 ticks, t=0.5-267.9)

The DBG_MEM census (the section 30 hook) worked. The time series (the parser
D:\Temp\opencode\parse_census.ps1):

- mb[CPU_Mapped]=27.45 GiB CONSTANT over the whole run: the PLE (the
  per_layer_token_embd) lives in the CPU_Mapped buffer = the mmap-wrapped
  (file-backed) buffer. It is NOT the private commit and it does not grow.
  RULED OUT as the RAM hog (again, now with the measure).
- mb[CUDA0]=2.35 GiB + mb[CUDA1]=2.01 GiB: the offloaded non-expert model, on
  the devices (not the host private commit).
- The RAM pool (ram_committed) grows 0.25 -> 31.85 GiB (the cap); the VRAM
  rows grow 0 -> 6120; the RAM-bound experts (ram_experts) grow 94 -> ~12000.
  BOTH ramps rise together (t=85-200).
- dup=0 MAX over the whole run (one tick t=200.3 shows 3, then back to 0). The
  dup check (tier.cpp:522-534) is a REAL cross-check: it iterates every RAM-
  bound expert (ram_.for_each_bound) and tests whether it ALSO has a VRAM row
  (regions_[il]->row_of(key) > 0). dup=0 max => the promote really unbinds the
  RAM slot; NO expert is ever bound in RAM and present in VRAM at the same
  time. The "the same expert sits in both RAM and VRAM" hypothesis is REFUTED
  by this check (and by the 246 tier tests).
- The pinned budget saturates at t=136.9: pin stops at 7503 blocks (~18.4 GiB)
  and fb (the cuMemHostAlloc fallback to pageable _aligned_malloc) starts to
  grow 0 -> 5449 (~13.3 GiB). pin+fb = 12952 blocks ~ 31.7 GiB = ram_committed
  31.85. So the pool = 7503 pinned + 5449 pageable blocks; the driver refused
  to pin more (the system was already under pressure).
- non-pool (= priv - ram_committed) grows 19 -> 40.78 GiB during the ramp,
  then freezes. priv=72.63 GiB at steady state.

### The attribution arithmetic (what the census CAN and CANNOT say)

Host private commit priv=72.63 GiB attributes as:
- the RAM pool:        31.85 GiB (tracked: ram_committed = pin + fb blocks)
- the staging:          1.75 GiB (tracked, pinned)
- the cpu scratch:      0.016 GiB (tracked)
- = 33.6 GiB accounted.
- UNATTRIBUTED:        ~39 GiB.

The model is either on the devices (4.36 GiB, not host) or file-backed mmap
(the 27.45 GiB PLE, not private). So the ~39 GiB is NOT the model, NOT the PLE,
NOT the pool. It is anonymous (private) commit outside the tracked allocations:
the CUDA/WDDM driver memory (the context, the shared-GPU backing, the staging
for the pageable copies) is the leading candidate - the Task Manager "shared GPU
memory" (31.2 GiB, maxed) closely tracks the pool size (31.85 GiB), which points
at the pinned pool being what the driver counts as shared GPU memory. BUT the
census could NOT prove it: the cb (KV/compute) fragment was captured at t=0.5,
BEFORE the KV was allocated (it shows cb[CUDA_Host]=0/35228992, stale for the
whole run). The KV/compute size is therefore UNKNOWN from this run.

### The answer to the USER question (why the two ramps are contemporaneous)

The RAM pool and the VRAM rows rise together because the tier FILLS the RAM pool
(the working set, SSD -> RAM) WHILE it PROMOTES the hottest experts to VRAM
(RAM -> VRAM) - concurrently, on DIFFERENT experts (dup=0). The pool is kept
full by design (it is the working set that feeds the VRAM cache); it is not
double residency. The Task Manager "shared GPU memory" chart (which the USER
read as "VRAM eating RAM") is (most likely) the pinned RAM pool itself, so it
rises with the pool - the same thing the RAM ramp shows, seen from the driver
side. NOT a second copy of the VRAM.

The REAL memory hole: priv=72.63 GiB > 63.8 GiB physical RAM -> the excess
lives in the pagefile -> the thrash + the freeze + the 3.25 t/s. The pool
(31.85) is intentional; the ~39 GiB unattributed (the driver / the KV / the
compute) is the part that overflowed the RAM. The pool cap (90% of the domain)
did NOT leave room for that ~39 GiB.

### The census fixes (this session)

1. llama-context.cpp: the cb (KV/compute) snapshot was built on the FIRST census
   call (t=0.5, before the KV allocation) and cached stale. Now it is DEFERRED:
   built on the 6th census call (~t=12, the init has settled) and cached. The
   next run will show the real KV/compute per buft.
2. llama-moe-tier.cpp: the sys_mem() helper (GetPerformanceInfo) + the sys=
   field in the tick: the available physical RAM and the commit total/limit
   (the pagefile = the commit over the physical; the direct thrash evidence).

### Build state

- tier tests: 246 checks, 0 failures.
- llama.dll + harness (step4_dump) + llama-server rebuilt; the POST_BUILD hash
  check MATCHES: 5B26DAB3AFEC9225B3F1ED23C65B1301307B2E9401EA330E6CD6614D26C9D279
  (the previous BE72224D... is superseded).
- UNCOMMITTED on feature/expert-list (no commit without approval).

### Next steps (USER)

1. Rerun the llama-server (the SAME command), Strata stopped. The new log will
   carry the real cb (the KV/compute) + the sys= (the pagefile). Save the FULL
   log.
2. Attribute the ~39 GiB: priv - pool - stage - cpu - the KV/compute (the cb) =
   the driver/other. If the cb is small, the ~39 GiB is the driver (the WDDM
   shared-GPU backing + the CUDA context); the fix is then to cap the pool
   lower (leave room for the driver + the KV + the compute + the OS).
3. The 42% VRAM miss / region_full promote deadlock stays a SEPARATE open item.
   token_chain FAIL stays OPEN (the USER redefines the acceptance).

## 32. The pool cost measured: the power-of-2 rounding + the VRAM host backing (2026-12-07)

### The microbenchmark (D:\Temp\opencode\poolcost\poolcost.cpp)

Standalone C++ program, the driver API via nvcuda.dll (like the stream), it
replays the pool allocations (cuMemHostAlloc flags 0x00 + the _aligned_malloc
fb, the expert-size blocks) and measures the process private commit + the
system commit + the physical free per phase. Ran on the shared machine (Strata
up; the 3060 free for the VRAM phase, picked by name).

The private-commit cost of the pinned allocation vs the block size:

| block size | cost ratio | next_pow2 / size |
|------------|-----------|------------------|
| 512 KiB    | 1.005x    | 1.0   |
| 1 MiB      | 1.004x    | 1.0   |
| 1.5 MiB    | 1.339x    | 1.333 |
| 2.5 MiB    | 1.605x    | 1.6   |
| 3 MiB      | 1.337x    | 1.333 |
| 1 GiB      | 1.007x    | 1.0   |

=> cuMemHostAlloc ROUNDS UP to the next power-of-2 size class. The expert
blocks (2.31-2.56 MiB) all fall in (2, 4] MiB -> every pinned pool slot costs
4 MiB instead of ~2.5 MiB = 1.6x. The pageable _aligned_malloc fb blocks cost
exactly 1.0x. The large pinned allocations (1 GiB) cost 1.0x: the waste is the
per-allocation rounding, NOT a per-byte driver tax. Touching adds nothing
(pinned pages are locked at alloc; the pageable ones commit at alloc, reside
on touch).

### The VRAM phase (the 3060): cuMemAlloc costs 1.0x in HOST private commit

6 GiB of cuMemAlloc -> d_priv = 6.013 GiB (the WDDM system-memory backing:
every GiB of VRAM costs 1 GiB of host commit, the Task Manager "shared GPU
memory"); physfree stayed flat (the backing is commit-charged, not immediately
physical-resident); freed correctly. The ctx itself: +0.174 GiB priv.

### The server-run accounting, CLOSED

Ramp t=74.4 -> 194.4: pool +29.45 GiB (the pinned part +16.0, the fb +13.3),
the VRAM +10.5 GiB (1651 -> 6041 experts). Predicted priv growth:
16.0*1.6 + 13.3*1.0 + 10.5*1.0 = 49.4 GiB. Measured: +50.05 GiB. CLOSED.
Steady state: the pinned 18.56*1.6=29.7 + the fb 13.3 + the VRAM ~14.5 + the
stage ~2.0 (1.75 rounds up to 2) + the KV/comp 0.9 + the ctx 0.17 = ~60.6 of
the 72.5 GiB priv; the remaining ~12 GiB is the pre-pool baseline (the CUDA
runtime / the driver host memory, already there at t=0.5 before any pool
block; the model VRAM backing 4.36 GiB is part of it).

### The fix (PROPOSAL, needs the USER confirmation)

The slab pool: the stream ram_alloc/ram_free stop doing one cuMemHostAlloc per
expert; they allocate a few LARGE pinned slabs (power-of-2 sizes, 1.0x) with an
internal sub-allocation + a size-bucketed free list. The tier is UNCHANGED (the
hook contract is the same). Savings: the pinned part 18.56 GiB goes from 29.7
to ~18.6 GiB of commit = ~11 GiB; the system commit 91.5 -> ~80 GB, the
physical free 2.7 -> ~14 GiB, the pagefile thrash gone. Side effect (to
verify): the pin budget may no longer saturate at 7503 blocks (the driver was
locking the rounded-up 4 MiB per block: 7503*4 MiB = 29.3 GiB of locked memory
for 18.4 GiB of data). The open design point: the contract() (the tier frees
the largest free-listed block under the OS pressure) vs the slab granularity -
a slab returns to the OS whole only (the fully-free slabs), or the contract
stops releasing host memory.

## 33. The exact-size pin: VirtualAlloc + cuMemHostRegister (the slab REJECTED) (2026-12-07)

### The USER decision

The USER rejected the slab pool ("gli slab sono sempre stati antipatici") and
asked why the pool cannot just allocate exact-size objects on a dynamic list.
The answer: it ALREADY does (the free-list reuses exact-size blocks, one
alloc per expert). The waste is NOT the list - it is the primitive: cuMemHostAlloc
rounds every block up to the next power-of-2 size class (section 32). The slab
was only a workround around the wrong primitive. The USER approved the real
fix: keep the exact-size dynamic list, swap the primitive.

### The new primitive (measured 1.0x)

VirtualAlloc(exact size) + cuMemHostRegister(ptr, size, 0) page-locks the
EXISTING pages instead of asking the driver to allocate+pin. The microbenchmark
(D:\Temp\opencode\poolcost\poolcost.cpp, phase "reg") measured it at 1.003x for
2.5 MiB blocks, 0 failures, clean free - vs the 1.605x of cuMemHostAlloc on the
same blocks. The registered memory is DMA-able exactly like cuMemHostAlloc
(cuda.h: "added to the same tracking mechanism as cuMemHostAlloc to
automatically accelerate cuMemcpyHtoD"), so the promote H2D and the decode CPU
reads are unchanged.

### The implementation (src/llama-moe-stream.cpp, only ram_alloc/ram_free)

- state: two new exports p_hostregister (cuMemHostRegister_v2, fallback to the
  unversioned name) + p_hostunregister, resolved as OPTIONAL in resolve() (a
  driver without them keeps the old cuMemHostAlloc path); a new reg_ptrs set
  (the same pinned_mu guards it) and alloc_gran (the VirtualAlloc granularity
  from GetNativeSystemInfo, the register size rounds up to it).
- ram_alloc: the pin chain is now VirtualAlloc+cuMemHostRegister (the exact
  size, reg_ptrs) -> cuMemHostAlloc (the old path, pinned_ptrs) -> pageable
  _aligned_malloc (ram_fb). The register size rounds up to alloc_gran (64 KiB),
  so at most ~64 KiB of slack per block instead of the ~1.5 MiB of the pow2
  rounding. Both pinned paths need a current context (set device 0 primary).
- ram_free: matches the three via reg_ptrs (hostunregister + VirtualFree),
  pinned_ptrs (cuMemFreeHost), and the pageable _aligned_free. The contract()
  path is unchanged: a block returns to the OS whole (VirtualFree), so the
  slab-granularity open point of section 32 is MOOT.
- The tier, the free list, the census, the cap: UNCHANGED (the hook contract is
  the same). The census pin= now sums pinned_ptrs + reg_ptrs.

### Expected effect (to verify on the USER GPU run)

- The pinned part 18.56 GiB goes from ~29.7 GiB of commit (1.6x) to ~18.6 GiB
  (1.0x): ~11 GiB of commit recovered. The system commit 91.5 -> ~80 GB, the
  physical free 2.7 -> ~14 GiB, the pagefile thrash gone.
- The pin budget no longer locks the rounded 4 MiB per block: the same locked
  budget pins ~1.6x more blocks, so the fb (pageable) count should DROP and the
  saturation at 7503 pin blocks should move up. Watch the pin=/fb= in the census.

### The VRAM check (the USER asked if VRAM has the same deleterious logic)

NO. moe_vram::region::relocate (llama-moe-vram.cpp:54) allocates ONE contiguous
buffer per layer (be_.alloc(n_rows * stride), line 96); the rows are uniform
(all the same exact size within a layer) and dense, the only alignment is
align256 on the stride (< 256 B per row). There is NO per-expert VRAM alloc and
NO power-of-2 rounding. The region grows/shrinks by whole rows (relocate), and
the peak VRAM is max(old, new) via the RAM staging (never old+new). The cuMemAlloc
host-backing was already measured at 1.0x (section 32, the 3060 dev phase).

### The build status (this session)

- llama.dll + llama-server + the harness (step4_dump) rebuilt; the POST_BUILD
  hash check MATCHES: SHA256 D49E67C52807B09D74B93957F46EEF4008308F69FAB6CBE57709A2A8017F9D45.
- The tier tests: 246 checks, 0 failures, exit 0 (the CPU-only safety net, green;
  they do NOT cover stream.cpp - the CUDA+Windows path is verified by compile +
  the USER GPU run).
- ALL UNCOMMITTED on feature/expert-list.

### The next step

The USER stops Strata, launches llama-server (the canonical run_20_6.ps1 flags),
and pastes the log. Verify: (1) the priv growth per GiB of pool drops from ~1.7x
to ~1.0x on the pinned part, (2) the pin=/fb= census (the fb should drop, the
pin saturation should move up), (3) the decode t/s (the thrash gone should help),
(4) no H2D failures (the registered blocks DMA like the cuMemHostAlloc ones).

## 34. The crash fix: the register flag was not PORTABLE (2026-12-07)

### The crash

The first USER run with the register pin (section 33) crashed at t=24.0,
exactly at the first decode task ("slot launch_slot_: id 0 | task 0 |
processing task"): ggml_cuda_error aborted at ggml-cuda.cu:116 ("CUDA
error"). The census up to the crash was clean: pin=866 fb=0 (the register
path worked, 1.0x commit), promote 599 ok, no H2D failures, dup=0. The
detailed error lines (GGML_LOG_ERROR: msg + function/file:line + stmt,
printed just before the abort) were NOT in the pasted log, so the exact
failing call is unconfirmed.

### The diagnosis (the USER hypothesis: "the memory format the GPU expects")

ram_alloc registered with cuMemHostRegister(ptr, size, 0): flags=0 means
the pages track ONLY the registering context (device 0's primary, set by
ram_alloc). The pool RAM and the staging buffers are shared by BOTH devices
(the layer H2D/D2H set their own device context), and the dev1 copies use
host pointers that are not registered in the dev1 context. The old
cuMemHostAlloc path also used flags=0 but worked: the driver allocation
carries the shared tracking, the registered pages do not. cuda.h:
CU_MEMHOSTREGISTER_PORTABLE (0x01) = "host memory is portable between CUDA
contexts".

### The fix (one line, src/llama-moe-stream.cpp ram_alloc)

st.p_hostregister(ptr, size, 0x01u) // CU_MEMHOSTREGISTER_PORTABLE. The
flag only ADDS visibility (all contexts), it cannot break the same-device
path. The cuMemHostAlloc fallback keeps flags=0 (the proven old path, fb=0
in the crash run - it was never exercised).

### Build status

- llama.dll + llama-server + harness (step4_dump) rebuilt; POST_BUILD hash
  check MATCHES: SHA256
  B6D72822CE25FF120671E3D279B575F69F6230AC16C2C950243AECAA0B77D6FE.
- Tier tests: 246 checks, 0 failures, exit 0.
- ALL UNCOMMITTED on feature/expert-list.

### The next step

The USER reruns the server (Strata stopped). THIS TIME capture the full
output to a file (the crash diagnosis needs the lines around the abort):
llama-server ... 2>&1 | Tee-Object -FilePath D:\Temp\opencode\crash_run.log
If it still crashes, the GGML_LOG_ERROR lines before the abort name the
exact failing call; if it runs, verify the section 33 checklist (priv ~1.0x
on the pinned part, pin=/fb= census, decode t/s, no H2D failures). The 42%
VRAM-miss / region_full promote deadlock (pN growing ~100k/tick) stays a
SEPARATE open item.

## 35. The register path is dead: the WDDM page-lock budget poisons the driver (2026-12-07)

### The USER runs (both captured, logs: docs/log-llamaserver.txt = session A
+ B interleaved, D:\Temp\opencode\crash_run.log = session B only)

Session A (flags=0 register, the section 33 build): prefill t=0.5-24
(pin=866, pool 2.26 GB, prom=599), first decode task at wall 0:45, clean
abort at 0:53. NO MemGetInfo flood, NO tier_tp errors before the abort.

Session B (PORTABLE build, section 34): prefill t=0.5-12.5, idle wait
t=12.5-94.5 (the request arrived at wall 1:56), decode t=95-126.7 (32 s):
the pool grew 2.2 -> 14.4 GB demand-driven (ram_experts 0 -> 5219, cap was
~44 GB = 90% of the ~48.8 GB domain - NOT a cap runaway), priv 21.6 ->
38.8 GB, ALL registered (pin 854 -> 5362, fb=0). At wall 2:30 the driver
entered a persistent OOM state: 727x cudaMemGetInfo failed (out of memory)
+ d2h cuMemcpyDtoHAsync CUDA_ERROR_OUT_OF_MEMORY + cuStreamSynchronize OOM +
the ggml-cuda.cu:116 abort. The VRAM was NOT full (dev0 3.0 GB + dev1 4.9 GB
free) and the system commit was 53.3/86.7 GB. The USER's observation
("the VRAM was not actually exhausted") is confirmed by the log.

### The mechanism (documented, not ours alone)

Windows/WDDM caps the page-locked host memory per process (the shared GPU
memory budget, DXGI NON_LOCAL). When a process pins/registers too much, EVERY
CUDA memory API in the process starts failing with cudaErrorMemoryAllocation
(code 2) on ALL devices - queries included - while nvidia-smi shows free VRAM.
Identical signatures, independently reported:
- Niko1221/Strata #243: single GPU, 63.3 GB RAM (this machine class), after
  ~28 GiB of sliced cudaHostRegister every later device allocation OOMs
  (19 GiB VRAM free, RAM/commit free). Fix: an 8 GiB pin cap.
- Niko1221/Strata #1846 (root cause, minimal repro): cudaHostRegister 1 GiB
  slices until one fails (rc=2), then cudaMemGetInfo reports 0 and even a
  20 KB cudaMalloc fails. Budget ~46.6 GiB on 63.4 GiB RAM. Fix (0.1.31):
  cap the sliced pin below the adapter budget minus headroom.
- jesdga95/basalt #289: two GPUs, after pinning a large RAM tier with
  cudaHostRegister every CUDA API returns code 2 on both devices, VRAM free.
NOTE: Strata is the co-tenant on this very machine - same failure mode,
independently confirmed.

### Why cuMemHostAlloc survived and cuMemHostRegister did not

The old run (cuMemHostAlloc): pin saturated at 7503 blocks = 18.4 GiB of data
= ~29.6 GiB of LOCKED (the pow2 4 MiB class per 2.5 MiB block), then the
driver REFUSED cleanly (rc != 0), the fallback chain went pageable, and the
run completed 250 s at 2.38 t/s. The register path died at 13.3 GiB locked
(5362 registrations) with NO clean refusal - the driver just stopped working.
The two primitives have different budget accounting in the driver; register
(PORTABLE or not) is strictly more fragile on this Windows/driver. Conclusion:
the section 33 exact-size pin is NOT viable here. The 1.0x commit fix is dead
on Windows/WDDM; the 1.6x rounding is the price of the working path.

### The options (the USER decides)

A) FULL REVERT to cuMemHostAlloc primary (the proven 250 s path), the
   register code removed/disabled. Zero risk, gives up the ~11 GiB commit
   saving. RECOMMENDED: stability first, back to the working baseline.
B) CAPPED REGISTER: register the first ~8 GiB (Strata's proven cap on the
   same RAM class, ~3200 blocks), then cuMemHostAlloc for the rest, then
   pageable (the existing chain). Recovers ~3 GiB of commit on the pinned
   part. Medium risk: the capped+PORTABLE register combo is unproven here;
   one GPU run to verify. Follow-up experiment if A is chosen first.

### Build status

Unchanged from section 34 (the PORTABLE build, hash B6D72822...0B77D6FE,
tier 246/0). No code changed this section - the direction is the USER's call.

## 36. The block sub-allocation pool: the pow2 waste recovered on the cuMemHostAlloc path (2026-12-07)

### The USER decision (the THIRD path, supersedes section 35 A/B)

The USER approved ("ok vai") the block sub-allocation pool: keep the proven
`cuMemHostAlloc` primitive (the clean refusal, the 250 s baseline) but stop
paying its pow2 rounding per expert. The register path (section 33-35) is
DEAD on Windows/WDDM (budget poisoning, no clean refusal) and is REMOVED.

### The mechanism

`cuMemHostAlloc` rounds every allocation up to the next pow2 size class
(section 32: a 2.5 MiB block costs 4 MiB, 1.605x; a 16 MiB block costs
16.03 MiB, 1.002x). The rounding is SIZE-dependent, not API-dependent
(hostcmp: cuMemHostAlloc 1.605x vs cudaHostAlloc 1.604x on 2.5 MiB). The old
pool allocated one block per expert (2.2-3.3 MiB), so every expert landed in
the (2,4] MiB pow2 class and paid ~1.6x. The new pool allocates LARGE pow2
blocks (16/64 MiB, ~1.0x) and sub-divides each block into exact-size expert
slots. The pow2 rounding now lands on the block, not on the expert.

The model has 3 expert size classes (scan_expsizes.py over the .gguf.json):
- A: 2,329,856 B (2.2219 MiB), 43 layers, 22016 experts -> block 16 MiB,
  7 slots/block, waste 2.79%
- B: 3,149,056 B (3.0032 MiB), layers 4,30,46,47, 2048 experts -> block
  64 MiB, 21 slots/block, waste 1.46%
- C: 3,481,856 B (3.3206 MiB), layer 2, 512 experts -> block 64 MiB,
  19 slots/block, waste 1.42%

The block size B per class = the smallest pow2 with waste <= 3%, capped at
64 MiB, computed DYNAMICALLY at load from the exact expert size (no hard-code,
no CLI flag; an oversized slot > 64 MiB gets an exact block). The class is
created on first use (class_for).

### The implementation

src/llama-moe-ram.{h,cpp} - the pool:
- Per-size-class block pools: {slot_bytes, block_bytes, slots_per_blk,
  next_idx, blocks[], free_slots[]}. A block is cut into exact-size slots
  (slot j at base + j*slot_bytes). The slot map (ptr -> {class_idx, slot_idx})
  resolves a freed pointer back to its class and slot.
- allocate(bytes): the class free-slot reuse first (the committed bytes do not
  move), else a new dense slot (the cap check on the slot bytes, the block
  created on demand via os_alloc(block_bytes), the OS-pressure contract+retry
  preserved). The cap still bounds the USEFUL slot bytes (committed_bytes_),
  so the tier tests' accounting assertions hold unchanged.
- free_list_put: the slot returns to the class free list (the block stays
  committed). A block returns to the OS only when FULLY empty (all its slots
  free-listed), via contract.
- contract_locked: scans for the largest fully-empty block (no stale empty
  list: a reused slot un-empts its block before the contract can pick it),
  frees it whole (os_free), removes its slots from the free list and the slot
  map. The floor guard (the free cache never drops below floor_bytes) and the
  largest-first order are preserved. The partially-used blocks stay committed
  (the accepted trade-off: 64 MiB = 0.14% of the ~44 GB cap).
- committed_bytes_ keeps the slot-byte semantics (the useful bytes); the NEW
  block_bytes() is the true OS commit (the block bytes = the slot bytes + the
  sub-allocation slack). effective_cap() is UNCHANGED (the domain from
  committed_bytes_, the proven formula).
- unbind_os: no external callers; made sub-allocation-safe (the slot returns
  to the free list, the block owns it; a sub-slot is never returned to the OS
  alone). shutdown frees the blocks whole.

src/llama-moe-stream.cpp - the transport:
- ram_alloc: cuMemHostAlloc ONLY (the pinned_ptrs set), then the pageable
  _aligned_malloc fallback (ram_fb). The clean refusal at the pin budget is
  preserved -> the graceful pageable fallback. The register path
  (p_hostregister/p_hostunregister/reg_ptrs/alloc_gran/VirtualAlloc) is REMOVED
  (section 35: it poisons the driver on Windows/WDDM). The pool sub-allocates
  the expert slots from these blocks, so the hook now receives the LARGE block
  sizes (16/64 MiB), not the small expert sizes.
- ram_free: the pinned_ptrs set (cuMemFreeHost) or the pageable
  _aligned_free. The census pin= now counts the pinned BLOCKS (the staging
  included, as before).
- The staging buffer (one full layer, ~1.7 GiB) is unchanged: a single large
  ram_alloc, direct hook (not through the pool sub-allocation).

src/llama-moe-tier.{h,cpp} - the debug snapshot: the NEW ram_block field (the
pool true commit) in dbg_snapshot, printed in DBG_TICK (ram_block=%lld) and in
the stream dbg_dump (# ram pool: block=%lld). The non-pool attribution comment
now reads priv - ram_block - stage - cpu.

### Expected effect (to verify on the USER GPU run)

- The pinned part: the same ~29.6 GiB locked budget now locks real data
  (1.002x blocks) instead of pow2 padding (1.6x): ~18.4 GiB of data needs
  ~18.9 GiB of commit instead of ~29.6 GiB -> ~10.7 GiB of commit recovered on
  the pinned part. The system commit drops, the physical free rises, the
  pagefile thrash gone.
- The pin saturation moves up ~1.6x (the budget locks 1.6x more real data):
  the fb (pageable) count should DROP. Watch the pin=/fb= census (pin= now
  counts blocks, ~16/64 MiB each, not per-expert).
- priv growth per GiB of pool: ~1.7x -> ~1.0x on the pinned part. ram_block
  (the new field) is the pool true commit for the attribution.

### The build status (this session)

- llama.dll + llama-server + the harness (step4_dump) rebuilt; the POST_BUILD
  hash check MATCHES: SHA256
  2EED5BCEAD511C3701E56BC538FF33F9384F4D7FFEB20F616F1FBF33581C71E9 (replaces
  the section 34 PORTABLE build B6D72822...0B77D6FE).
- The tier tests: 246 checks, 0 failures, exit 0 (the CPU-only safety net,
  green; they do NOT cover stream.cpp - the CUDA+Windows path is verified by
  compile + the USER GPU run).
- COVERAGE GAP (noted, not fixed): contract_locked (the empty-block release)
  and shutdown (the block free) are NOT exercised CPU-only (the tier os_alloc
  never fails, the tests do not call shutdown). Both are simple and reviewed;
  contract runs only under sustained OS pressure in production, shutdown runs
  at the stream teardown (stream.cpp:662). The USER run exercises shutdown.
- ALL UNCOMMITTED on feature/expert-list.

### The next step

The USER stops Strata, launches llama-server (the canonical run_20_6.ps1
flags), captures the full output (2>&1 | Tee-Object -FilePath <log>), and
pastes the log. Verify: (1) the priv growth per GiB of pool drops from ~1.7x
to ~1.0x on the pinned part (ram_block = the pool true commit), (2) the
pin=/fb= census (the fb should drop, the pin saturation should move up; pin=
now counts blocks), (3) the decode t/s (the thrash gone should help; the S2
baseline is 5.04 t/s, beat it "di molto"), (4) no driver OOM state (no
cudaMemGetInfo flood, no d2h OOM, no ggml-cuda.cu:116 abort), (5) no H2D
failures (the cuMemHostAlloc blocks DMA like the proven baseline), (6) dup=0
(the residency invariant). The 42% VRAM-miss / region_full promote deadlock
(pN growing ~100k/tick) stays a SEPARATE open item.

## 37. The sub-allocation run VERDICT: 8.42 t/s, clean, the pow2 waste recovered (2026-12-08)

### The run (docs/log-llamaserver.txt, the new run = lines 2061-16178; the
### lines 1-2060 are the tail of the OLD PORTABLE register run, crashed)

The USER stopped Strata, ran the canonical flags, the server completed a full
session: 2800-token prompt @ 125.15 t/s, then 1656 tokens generated in
196.5 s at **8.42 t/s** (tg_3s peaked 9.50 t/s), run duration 1338.5 s. The
web UI showed 8.43 t/s / 1656 tokens / 3min16s (matches the log).

**8.42 t/s = 1.67x the S2 baseline (5.04 t/s), 3.5x the old cuMemHostAlloc
pool run (2.38 t/s).** The "beat 5.04 di molto" goal is met.

### The memory numbers (the section 36 design goals, all confirmed)

- **ram_block / ram_committed = 43,419,435,008 / 42,409,972,992 = 1.024x.**
  The pool true commit is 2.4% above the useful slot bytes. The pow2 waste is
  recovered (the old per-expert path paid ~1.6x). THIS is the direct proof the
  block sub-allocation works.
- The pool holds **15082 experts (61% of the 24576)**, 42.41 GiB of useful
  data, ram_pending=0. A much larger working set than the pow2 runs (the same
  commit budget now carries ~1.6x more real data).
- **pin=882 (saturated), fb=314** (DBG_MEM): the WDDM page-lock budget locked
  882 pinned blocks, then cuMemHostAlloc refused cleanly and the pool fell
  back to 314 PAGEABLE blocks (the graceful path). The plateau (pin=882 fb=314
  from t=439 to t=1338) is the steady state: the budget is the cap, the rest
  is pageable. The old pow2 run pinned 7503 slots = 18.4 GiB of real data
  (29.6 GiB locked pow2); the new run's 882 blocks (1.002x) lock more real
  data per unit of budget -> the pin saturation moved up, the fb events dropped.
- **dup=0** throughout (the residency invariant holds: no expert in both RAM
  and VRAM).

### The run is CLEAN (the section 35 poisoning is gone)

ZERO errors in the new run: 0x cudaMemGetInfo failed, 0x cuMemcpy failed, 0x
cuStreamSynchronize OOM, 0x ggml-cuda.cu:116 abort, 0x CUDA error. The 727
`cudaMemGetInfo failed (out of memory)` warnings in the file are ALL in lines
1169-1902 = the OLD PORTABLE register run (the crash signature). The new
cuMemHostAlloc-only path (register REMOVED) ran 1338 s without entering the
driver OOM state. The clean refusal -> graceful pageable fallback works.

### The honest observations (not regressions, separate items)

- priv=76.59 GB, ws=51.57 GB, system commit=91.67/95.16 GB (96% of the limit),
  ram_avail=3.77 GiB free. High but STABLE (the run completed, no OOM). The
  non-pool private (~28 GB: the CUDA driver pinned-memory overhead, contexts,
  the ggml host buffers) is the section 29 "hidden non-pool RAM" item, outside
  the pool sub-allocation scope. The pool itself is efficient (1.024x).
- The 42% VRAM-miss / region_full promote deadlock (pN growing) stays a
  SEPARATE open item (the run was usable anyway at 8.42 t/s).

### The build that produced this run

SHA256 2EED5BCEAD511C3701E56BC538FF33F9384F4D7FFEB20F616F1FBF33581C71E9
(llama.dll == harness, POST_BUILD MATCH), tier 246/0 (Release + Debug with
asserts active). ALL UNCOMMITTED on feature/expert-list.

### The next step

The USER decides the acceptance redefinition (the check_all token_chain
agree=0.516 / first_div row 251 kind=output is still open) and whether to
commit this state. The register code stays REMOVED (section 35: dead on
Windows/WDDM; recoverable from the section 33 description if ever needed).
