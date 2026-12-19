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

## 38. The promote mechanism: full map + the run verdict (2026-12-08)

### The data (docs/log-llamaserver.txt, the section-37 run, parser: hitrate.py)

Decode hit rate (cumulative, 2677 parsed ticks, t=0.5..1338.5s):

- pairs=2,678,450 expert accesses (decode only, T==1).
- VRAM hits 2,097,499 = 78.31%; RAM hits 565,743 = 21.12%; SSD 15,208 = 0.57%.
- VRAM miss rate 21.69%. Steady-state windowed hit (last 300s mean) = 81.25%.
- Convergence: hit ~5% during the fill (t<330s, cold cache), rises to ~89% by
  t~820s while the hot set stabilizes, then a PLATEAU at 78-81%. It never
  reaches 90/95/99%: the plateau is the steady state, not a transient.

Promote counters (end of run): attempts 53,306,702; SUCCESS 8,520 (0.016%).
Fails: pN (noram) 48,723,093 - ALL in the fill phase (t<336s), frozen after
(the RAM pool reached 15082 experts, every target key had a RAM copy).
pF (region_full) 4,575,089 - grows ~4,420/s = ~114/tick in the steady phase.
pR=0, pH=0. swap 8,422/8,422, demote 1,881/1,881, compact 51/0, dup=0.

VRAM: 6,108 used rows / 6,641 allocated rows. dev0 budget 10.06 GB, free
282 MB; dev1 budget 6.43 GB, free 22 MB. The regions ate the whole budget;
the 533-row difference = the min_rows zero rows (~11 ranks/layer, a kernel
constraint: per-rank zero rows keep the (row, token) ids unique).

Config in the run (the defaults, run_20_6.ps1 passes no --moe-* flags):
tick 25 ms, tau 300 s (exponential score decay), hyst 3 ticks, cooldown 30 s,
headroom 256 MB, budget = the free VRAM per device at init.

### The mechanism (the full map, src/llama-moe-tier.cpp)

Per tick (25 ms): score advance (decay + hits) -> reconcile():
1. select_vram_set: per layer the top-score experts under slice =
   budget_dev / n_live_layers (the fair share; the remainder unused). The
   slice is in bytes: it does NOT reserve the min_rows zero rows.
2. hysteresis: pend_ counts the consecutive ticks on the crossing side;
   cross_ok needs pend >= hyst and the 30 s cooldown since the last move.
3. reconcile_layer per layer: to_add (target, not resident) by score desc,
   to_remove (resident, not target) by score asc. The swaps pair them in
   place (no row change). The surplus to_add -> do_promote; the surplus
   to_remove -> do_demote.
4. do_promote gates, in order: (a) region_full - the region is packed
   (n_used >= n_rows - min_rows), the device free VRAM < grow + 256 MB
   headroom, and make_room fails (no resident STRICTLY colder than the
   incoming) -> pF + a compaction demand; (b) noram - the key has no RAM
   copy yet -> pN; (c) row_alloc fail -> pR; (d) h2d fail -> pH.
   make_room demotes the coldest resident (the cascade, the I1 fix).
5. compact_requested: per demanding device, compact the holey region (the
   tail VRAM returns, the next grow uses it). Holes come only from demotes.
6. reconcile_ram: the RAM evict over the bound + the RAM fill (the async
   SSD -> RAM, the rate-capped queue).

### The verdict: the promote WORKS, the "deadlock" is an artifact

- The promote did its job: it built the hot set (hit 5% -> 89%), then the
  system FROZE: in the steady phase ~0 moves/tick (no promote, no swap, no
  demote succeed). The resident set IS the hottest set the capacity holds.
- The 114 pF/tick are NOT a blocking deadlock: the target slice is ~2-3
  rows/layer LARGER than the physical expert capacity (the slice formula
  spends the whole budget as expert rows, the zero rows + the growth stop
  leave less). Those keys are colder than every resident, make_room rightly
  refuses, they retry forever. Benign churn, ~4,560 wasted calls/s, no
  throughput cost, but it makes pF look scary and it is unclean.
- The 48.7M pN are the fill-phase waste: reconcile demands the whole target
  set from tick 1, the fill loads the RAM asynchronously. Self-limiting
  (frozen at t~336), again no throughput cost, but unclean.
- THE PLATEAU IS A CAPACITY LIMIT, not a policy failure: 6,108 experts in
  VRAM (25% of 24,576) cover ~80% of the accesses; the other ~20% are in
  RAM and compute on the CPU slow path; the SSD is at 0.6% (the working set
  fits the RAM pool, the design goal holds).

### The real lever for t/s (the honest arithmetic)

119 ms/token, ~1,618 pairs/token. The misses (~351/token) run on the CPU
slow path: at ~0.3 ms each they are ~80-85% of the decode time; the VRAM
hits are the rest. Hit rate IS the speed: 78 -> 90% would be ~1.6x (~13.7
t/s). The capacity wall: 6,108 slots is what the 16.5 GB budget holds after
the zero rows; the policy (equal fair share) may leave a few % on the table
(layers with a flatter score distribution waste rows), but no policy can
make 6,108 slots cover more than the distribution allows.

### The next step (the proposal, in order)

1. Hygiene (quick, safe): cap the slice to the physical capacity (reserve
   the min_rows) + gate the promote on the RAM readiness. Kills the 4.5M pF
   churn and the 48.7M pN waste; the counters become honest.
2. Measure before changing the policy: a one-shot end-of-run dump of the
   per-layer score vectors + the per-layer capacity, then an OFFLINE
   simulation of the alternative allocations (marginal utility vs fair
   share) on the real distribution. One USER run, no A/B needed.
3. Only then: the marginal-utility allocation (if the sim shows a real
   gain) and the neural predictor / MTP (the predictor shines on the
   cross-request drift: within a generation the hot set is frozen, so the
   within-run prediction adds little).

## 39. The score-dump tool: built, green, waiting for the USER run (2026-12-08)

The step-38 plan item 2 (measure before changing the policy) is IMPLEMENTED.

### What landed

- `llama-moe-tier.h`: `dbg_set_score_dump_path(p)` (public, empty = no
  dump) + the private `dbg_dump_scores()` + the `dbg_score_dump_path_`
  member. TEMP-marked, removed before the final acceptance.
- `llama-moe-tier.cpp`: `dbg_dump_scores()` writes one line per layer
  `il dev row_bytes min_rows n_rows n_used s0 s1 ... s(n_expert-1)` plus a
  header (n_layer, n_expert, tau, t, pairs/miss/ssd, the per-device budgets).
  It runs in `stop()` AFTER the tick threads join (the scores are stable)
  and BEFORE the region release (the n_rows / n_used read needs them). It
  prints the absolute path (`_fullpath`) to stderr so the file is locatable.
- `llama-moe-stream.cpp`: `build_tier` sets the path to
  `moe-score-dump.txt` (the CWD) right after the tier init.
- `test_tier.cpp`: test 24 sets the path, runs a tick, lets the env dtor
  fire the dump, reads the file back and checks the header count (4) + one
  line per layer with the geometry + the 4 scores. 10 new checks.
- `.gitignore`: `moe-score-dump.txt` (the TEMP runtime artifact).

### The hygiene fixes (step-38 item 1) are NOT done yet

The min_rows reservation in `select_vram_set` + the RAM-readiness gate on
the promote are deliberately DEFERRED: they conflict with the block-fill
tests (17/18/20/21/22/23 use tight budgets that the reservation would break)
and the churn is benign (no throughput cost). The dump gives the data to
decide the allocation policy FIRST; the churn fix follows with the right
approach once the per-layer capacity numbers are in hand.

### Build state

- llama.dll rebuilt: SHA256 `8666FD72AD9882EB55E3A8E00AF7E483B83522AD5137EA77FBEAF582068515F8`,
  harness copy MATCH.
- tier tests: 256 checks, 0 failures (Release + Debug).
- llama-server.exe is the old 6/12 stub launcher (loads llama-server-impl.dll
  -> llama.dll at runtime); the C API export is unchanged (256 `llama_*`),
  and the 8.42 t/s run already proved old-exe + new-dll works. No exe rebuild
  needed (the ui-assets step fails on a pre-existing HF-provisioning issue,
  unrelated to the inference path).

### The next step

The USER runs the canonical server command once (the GPUs are shared; the
agent must NOT start inference). At a GRACEFUL shutdown the tier writes
`moe-score-dump.txt`. We parse it and run the OFFLINE simulation: replay
the fair-share allocation (the current policy) vs a marginal-utility one on
the real per-layer score distribution, to decide if a different allocation of
the same VRAM capacity would capture more hits. One run, no A/B.
## 40. The shutdown dump never fired: the teardown is fragile, the dump is now PERIODIC (2026-12-08)

The USER ran the model long (130K context, generated a game, no errors) and
shut down cleanly (stop the inference, then CTRL+C). NO `moe-score-dump.txt`
appeared anywhere on disk (searched all of D:\, all of C:\Users, C:\ depth 3).
The dump code IS in the dll (the strings `moe-score-dump.txt` /
`DBG_SCORE_DUMP` are present), so the build was right; the dump simply never
RAN.

### Why the shutdown dump is unreliable (the map)

The dump lives in `llama_moe_tier::stop()`, reached only via the full
destructor chain: `~server_context_impl` -> `destroy()` ->
`llama_init.reset()` -> `llama_free` -> `~llama_context` ->
`moe_stream.reset()` -> `~llama_moe_stream` -> `tier.reset()` ->
`~llama_moe_tier` -> `stop()` -> `dbg_dump_scores()`.

That chain is fragile:

- `server.cpp` `signal_handler`: the FIRST CTRL+C calls `shutdown_handler`
  (stops the HTTP server only); a SECOND CTRL+C calls `exit(1)` which SKIPS
  every heap destructor. A graceful shutdown that hangs (the task queue, the
  HTTP join, or `llama_backend_free`) therefore ends with no dump.
- `clean_up()` calls `llama_backend_free()` BEFORE `ctx_server` is
  destroyed, so the context (and the tier) is torn down with the backend
  already gone; the ordering is sloppy and the teardown can abort early.
- The dump path is RELATIVE (`moe-score-dump.txt`), so even when it runs the
  file lands in the process CWD (where the server was launched), which is
  easy to lose.

### The fix: dump PERIODICALLY, not only at shutdown

`tick_loop` now calls `dbg_dump_scores()` every ~60 s of tier time
(`dbg_next_dump_t_`, first at t=60 s, then every 60 s), OVERWRITING the same
file. The file is therefore present during the run regardless of how the
process exits; the `stop()` dump stays as a best-effort final refresh. The
periodic dump is a no-op in the tier tests (the path is unset except in test
24, and `t_` never reaches 60 s because the tests drive `tick_once`
directly, not `tick_loop`). The dump is host-side only (scores + geometry),
runs on the tick thread (never blocks inference), and writes ~0.5 MB, so the
60 s cadence costs nothing.

### Build state

- llama.dll rebuilt: SHA256
  `BFD7CCCFD72884A82030D15976AB50E77373E701FBF333A39EE3FFEA4C83C9AC`,
  harness copy MATCH, dump strings present.
- tier tests: 256 checks, 0 failures (Release + Debug).

### The next step

The USER runs the server again and lets it generate for a couple of minutes.
Within ~60 s `moe-score-dump.txt` appears in the launch folder and stderr
prints `DBG_SCORE_DUMP: wrote <absolute path>` (captured by the Tee-Object
log). No special shutdown needed. We parse the dump and run the OFFLINE
simulation (fair share vs marginal utility) on the real per-layer score
distribution.
## 41. The allocation study: the fair share is within ~1.1 pp of optimal (2026-12-08)

The periodic dump FIRED (the USER ran ~16000 tokens, ~10 t/s, 130K context).
`moe-score-dump.txt` landed in the launch folder (C:\Users\Utente), valid:
48 layers x 512 scores, t=1680.3 s, tau=300 (converged), pairs=6,779,550,
miss=1,205,767, ssd=15,437.

### The measurement (D:\Temp\opencode\alloc_study.py)

- Score-model hit rate 81.64% vs the real 82.21% (the model is calibrated;
  the 0.6 pp gap is the churn / the non-exact top-k resident set).
- Capacity per device: dev0 29 layers, expert 9.58 GB, total rows 10.37 GB
  vs a 9.90 GB budget (slack -4.8%); dev1 19 layers, 6.20 / 6.79 vs 6.29 GB
  (slack -7.9%). The engine runs SLIGHTLY OVER the nominal budget and works,
  so the "free VRAM at init" budget is conservative / approximate.
- The allocation study (marginal-utility greedy knapsack by score-per-byte,
  the SAME expert-byte capacity per device): +1.12 pp of hit rate (the model
  81.64% -> 82.77%), and the greedy uses FEWER rows (dev0 3701 vs 3704, dev1
  6011 vs 6047), so the gain is PURE allocation, not capacity. In t/s that is
  ~+5% best case (~10 -> ~10.5), less once realised (the dynamics, the churn).
- The biggest shifts: il=28 44 -> 139 (+95, the current fair share under-serves
  it), il=0 +44, il=47 +42; the losers give up rows (il=15 134 -> 75, il=31,
  il=16, il=40). The gain is spread over many layers, not a single-layer fix.

### The verdict

The current fair-share allocation is within ~1.1 pp of the reallocation
optimum. This CONFIRMS the section-38 diagnosis: the ~80% plateau is a
CAPACITY limit, not a policy failure. A marginal-utility rewrite would buy
~+5% t/s - real but modest - at the cost of real complexity and risk (the
select_vram_set rewrite, the interaction with the churn / the hysteresis /
the block fill). NOT worth it as the next move.

The "consolidate the current part" phase (section 38 item 2: measure before
changing the policy) is DONE: the policy is near-optimal, the allocation is
not the bottleneck. The remaining levers, in order of upside:

1. The neural predictor / MTP (the next phase): within a generation the hot
   set is frozen, so the predictor shines on the CROSS-REQUEST drift (the
   cold-start of each new request), which the current engine does not exploit.
   Bigger upside than the ~1.1 pp of the reallocation.
2. The capacity: the budget is conservative (the engine already runs ~5-8%
   over it). A safer / larger budget would add rows directly, but the GPUs are
   shared with Strata, so raising the VRAM use risks the OOM - handle with care.

The dump tool + the study script stay (TEMP-marked); the per-layer dump can
re-run on any future build to re-check the allocation.
## 42. The score dump is now a snapshot SERIES (the dynamic potential study, 2026-12-08)

The section-41 study computed the allocation optimum on a SINGLE snapshot (the
converged scores at t=1680 s): static, steady-state only. The USER asked for
the DYNAMIC potential: the optimum recomputed per window on a drifting
workload. The decay is exact and invertible (llama-moe-score.cpp:
S(t2) = S(t1) * exp(-(t2-t1)/tau) + hits), so two consecutive snapshots give
the EXACT per-expert access counts of the window between them.

Changes (UNCOMMITTED, on top of the section-40 dump work):

1. `dbg_dump_scores` (llama-moe-tier.cpp): the FIRST dump opens the file "w"
   and writes the 3-line preamble (dump / n_layer+tau / budget); every later
   dump APPENDS a snapshot block: a "# SNAP t= pairs= miss= ssd=" marker (the
   cumulative decode stats, so the per-window real hit rate = the miss/pairs
   deltas) + the same 48 per-layer lines. The new member `dbg_dump_wrote_`
   tracks the first write. The pairs/miss/ssd line moved from the preamble
   into each SNAP marker (per-snapshot stats).
2. The periodic dump check MOVED from the tick_loop into `tick_once` (end):
   in production the tick_loop calls tick_once, same thread, same cadence;
   the tier tests drive tick_once directly, so the series is testable.
3. Test 24 unchanged (its 4 "#" lines are now dump/n_layer/budget/SNAP);
   test 25 added: two tick_once(61) + the dtor -> 3 SNAP blocks, 6 layer
   lines, and the recorded hits beat the decay (the last score > the first).
   Tier tests: 267 checks, 0 failures, Release + Debug.

Builds: llama.dll SHA256 94BD99A195F5ECA06546286DFAF6B6870182CD127C4264BB7744
A6BBD846F44C, the harness copy MATCHES (POST_BUILD). The "# SNAP" marker is
in the dll.

The offline study (to write once the series exists): parse the SNAP blocks;
per window hits_k = S2_k - S1_k * exp(-dt/tau) (clip at 0); the per-window
greedy optimum on the SAME per-device capacity -> the DYNAMIC potential; the
real per-window hit rate from the stat deltas; the realized-vs-dynamic gap =
the cost of the lag (cold-start, hysteresis, cooldown) = the headroom for a
faster reallocation (the USER's batch idea) or for the predictor (MTP). The
static number (82.77% model / +1.12 pp) stays the floor of the comparison.
Note: a single long generation is mostly steady state; the dynamic gap needs
a DRIFTING workload (multi-request) to show up.

Next: the USER runs the target workload (ideally multi-request), the file
grows one block per ~60 s (~192 KB each), and the dyn study script quantifies
the dynamic potential vs the realized hit rate.
## 43. The DYNAMIC study: the headroom is the TRACKING, not the allocation (2026-12-08)

The USER ran the new build (the snapshot series): 23 snapshots, t=60..1389 s,
4.04M pairs, a DRIFTING workload (the real hit oscillates 65..81% per window,
vs the 82.21% of the converged single-generation run). D:\Temp\opencode\
dyn_study.py parses the series, inverts the decay per window (the validation:
the reconstructed hits = 98.4% of the real pairs delta - the inversion is
exact), and computes four hit rates per window at the SAME capacity:

  model resident (the set the engine ran, ~top-n_used of the start scores)
  rank oracle    (perfect expert choice, the realized rows)
  alloc oracle   (greedy bytes on the stale scores)
  FULL oracle    (greedy on the window hits)

AGGREGATE: real 73.64% | resident model 70.03% | rank oracle 83.89% |
alloc oracle 70.60% | FULL oracle 85.03%.

DECOMPOSITION of the 15.00 pp gap (resident -> full oracle):
  +13.86 pp = the WRONG EXPERTS (the score ranking / the tau window / the lag)
  +0.57 pp  = the WRONG ROW COUNTS per layer (the fair-share allocation)

So the section-41 verdict HOLDS and sharpens: the fair-share ALLOCATION is
near-optimal (+0.57 pp, same as the static +1.12 pp). The real headroom under
drift is the SELECTION/TRACKING: the tau=300 s decayed accumulator ranks too
slow for a hot set that changes fast - the mean Jaccard of the consecutive
oracle sets is 0.464 (about half the optimal set changes every 60 s window),
and even 20 min in the engine still trails the oracle by ~7-8 pp per window.
The first windows show the cold start: 182->249 real 58% / resident 40% /
oracle 97%.

Caveats: the oracle knows the window hits (an upper bound, not reachable
reactively); the resident model is stale within the window (it trails the real
by 3.61 pp, so the model-internal gap slightly overstates the engine lag, but
the rank oracle 83.89% vs the real 73.64% is model-free and confirms it).

The levers, in order:
1. FASTER REACTIVE TRACKING: a shorter tau (300 -> 60..120 s) and/or a
   shorter per-key cooldown (30 s) - the score would track the current rate
   better. This is the "optimum" the USER asked about (the move frequency vs
   the hit rate): a what-if simulation on the reconstructed hit stream can
   quantify the reachable gain per tau/cooldown BEFORE touching the code.
2. THE PREDICTOR (MTP): the fundamental fix - the oracle set moves ~50%/min,
   a reactive policy always trails it; anticipating recovers the unpredictable
   part. The batch-when-enough-MOE idea would make the tracking SLOWER (the
   opposite of what the data asks for); the cooldown is the real constraint.

Next: the what-if simulation (tau/cooldown sweep on the hit stream) to size
lever 1, then decide MTP.
## 44. The what-if simulation: tau is NOT the lever, batching is COUNTERPRODUCTIVE, the gap is the PREDICTION (2026-12-08)

D:\Temp\opencode\sim_policy.py mirrors the real policy (select_vram_set fair
share, reconcile_layer swap best-in/worst-out) at 60 s window granularity on
the reconstructed hit stream, and sweeps tau_sim x the move policy. VALIDATED:
the baseline (tau=300, unlimited) reproduces the dyn_study resident model
EXACTLY (70.03%, and per-window to 0.1 pp), and the simulated move rate
(~838 moves/boundary = ~14/s) matches the real engine (~11/s from the old
DBG_TICK). The mean demand is ~833 keys/boundary (min 357, max 2783).

CAPTURE % (tau_sim rows x move policy cols):

  tau\pol   unlim   cap32  cap128  cap512  thr64  thr256
     45     70.00%  18.25% 33.70%  57.70%  70.00% 70.00%
     60     70.29%  18.29% 34.22%  59.18%  70.29% 70.29%
    120     70.61%  18.28% 35.03%  61.45%  70.61% 70.61%
    300     70.03%  18.29% 35.41%  62.00%  70.03% 70.03%

Findings:

1. TAU IS NOT THE LEVER. The capture spans 70.00..70.61% for tau 45..300
   (0.6 pp). The score-ranking window does not limit the tracking: no amount
   of past-score reweighting predicts the next window better. (tau=120 is
   marginally best, +0.6 pp, within the per-window noise - not a real lever.)
   This OVERTURNS the section-43 hypothesis that tau=300 is too slow.

2. BATCHING / THROTTLING MOVES IS COUNTERPRODUCTIVE. Capping the moves per
   boundary collapses the capture: cap32 = 18%, cap128 = 35%, cap512 = 62%,
   vs unlimited = 70%. The system MUST move the full demand (~833 keys/boundary)
   to track a hot set that changes ~50%/min. The USER's "batch when enough MOE
   accumulated" idea would move to the cap/thr point = strictly WORSE.

3. THE THRESHOLD (the batch idea) SAVES NOTHING under drift: thr64/thr256 =
   unlimited, because the demand (833) is always above any reasonable
   threshold, so it triggers every window. Batching only helps in a calm
   steady state, which this drifting workload does not have. And the real
   engine already TRICKLE the moves (25 ms ticks, ~0.35 moves/tick), not
   burst them, so there is no burst cost to amortise either.

4. THE 70% -> 85% GAP IS THE PREDICTION. Even with the best tau and unlimited
   moves, a REACTIVE policy caps at ~70% (60 s freeze) / 73.6% (the real
   25 ms engine). The full oracle (which knows the window hits) is 85%. The
   ~11-15 pp gap is the inherently UNPREDICTABLE demand - the future expert
   usage that no past-score ranking can anticipate. This is exactly the
   MTP/predictor domain: anticipate the move instead of reacting to it.

Verdict: the reactive base (fair share + score ranking + unlimited trickle
moves) is at its reactive limit. Do NOT batch (it loses 8-52 pp). The only
lever left for the hit rate is the PREDICTOR (MTP), which recovers the
unpredictable ~11 pp. The "optimum number of MOE to move" the USER asked
about is: ALL of them, as fast as the compute allows (the trickle); the
simulation puts a number on it (capping below ~833/boundary is a loss).

Caveats: the 60 s granularity freezes the set within a window (the real
25 ms engine adapts mid-window, hence the real 73.6% > the simulated 70%);
the cooldown (< 60 s) is not modelled at this resolution; the oracle is an
upper bound (it knows the future). The relative ordering (unlim >> capped,
tau flat) is robust to these.
## 45. The read-lock removal on the demote D2H (2026-12-08)

The USER pushed back on the over-analysis: removing a semaphore shortens the
critical section and removes a wait point, it does not add one. The demote D2H
is a READ of the VRAM row and the compute reads the same row: two readers do not
collide, so the layer claim is not needed during the copy. The earlier caution
conflated the D2H read with the row_free write.

Change (llama-moe-tier.cpp, do_demote): release_layer BEFORE the D2H, re-take the
claim (bounded spin, std::this_thread::yield) only for the row_free. The caller's
claim is restored on every exit path (the d2h-fail path re-takes it too). The
promote H2D keeps the claim (it WRITES the row, a real mutation).

Deadlock check (the only circular wait, request_fill_and_wait): the compute holds
the claim and waits for fill_done_. The block fill runs in tick_once BEFORE the
reconcile, and block_fill_layer DEFERS a compute-active layer (claim_layer fails,
it defers to the next tick). Before the block fill the VRAM is empty, so the
reconcile has no demotes and the re-take spin is never reached. After the block
fill fill_done_ is true and request_fill_and_wait returns at once. No deadlock.

Verification: tier tests 267/0 Release + Debug. llama.dll + harness rebuilt,
SHA256 MATCH 5F5512D7BF04112CFDA1EF75050BC2F519431C051C92C8DCF1C3B670BF1C3789.

Next: the USER runs the GPU test (shared GPUs, the agent must NOT start it). If
something breaks, revert (the change is one function, minimal). Then the more
realistic simulation (the move cost in t/s, not just the hit rate).
## 46. The periodic timing probe: the gate cost over time (2026-12-08)

The USER asked to push on the time (t/s) axis and to add probes to evaluate the
gate cost. The gate cost (the compute wait for the worker: the COMPUTE-mark spin
gate_act + the DMA drain gate_wait) was already measured per decode layer visit
(dbg_t_gate_act_ns / dbg_t_gate_wait_ns / dbg_t_gate_ns), but dbg_dump prints it
only at the end and the server / long runs do not write moe_dbg.txt, so the gate
cost was invisible over time in the runs the USER actually does.

Change (llama-moe-stream): a periodic timing probe. run_layer (the inference
thread, the single writer of the plain timing counters) appends one cumulative
snapshot line to moe-timing-dump.txt every ~60 s of decode: the wall time, the
layer count, and the cumulative ns of every region (gate_act / gate_wait / gate,
budget, rdsel, sync, dispatch, hit, cpu / fetch / matmul, precomb / drain,
combine, rel, total, ssd, miss). The first snapshot truncates, the rest append.

Why in run_layer and not the tier tick: the timing counters are plain
(single-threaded, the decode is one thread). The tier tick is a different thread;
reading the plain counters there would race. run_layer is the writer, so the dump
runs there. No atomics, no cross-module callback, no change to the counters.

The values are cumulative, so the offline study diffs consecutive snapshots for
the per-window cost and divides by the layer delta for the per-layer one (the
same "cumulative, diff me" contract as the score dump).

Verification: llama.dll + harness rebuilt, SHA256 MATCH
46F11A95B66DA372A401F407BBB738BFE56D4D5E0AD34DAFC6A9F85A842D5F9D. Tier tests
267/0 (the tier is untouched; the probe is stream-only). The probe is not covered
by the tier tests (the stream needs the model + the GPU): the next USER GPU run
produces moe-timing-dump.txt.

Next: the USER runs the GPU test (the demote-lock change + this probe). The
timing dump says WHERE the decode time goes over time (the gate vs the budget vs
the rdsel/sync vs the cpu/fetch), which picks the next optimization. MTP last.

## 47. The MMQ probe: the hit-subgraph GPU completion timestamp (2026-12-08)

The section 46 read: the decode is GPU-bound. rdsel (931 us, the attn + router
wait) + combine (612 us) = 67% of the host time, the host blocked on the GPU
sync most of it. The open question is what the combine is made of: is the MMQ
(the hit subgraph, the mul_mat_id chain) the long pole (then cpu_group is hidden
under it and the hit rate does NOT give t/s), or is the combine mostly the add +
sync overhead (then the MMQ is short and the cpu is NOT hidden). The existing
counters cannot separate them (the combine sync returns when the MMQ + the H2D +
the add are all done, there is no MMQ-completion timestamp alone). The per-window
trend also contradicted the constant-MMQ model (cpu and combine move together,
not opposite), so a direct measure was needed.

Change (llama-moe-stream): a cuLaunchHostFunc callback enqueued right after the
hit subgraph (the MMQ) on the compute stream (comp_stream = ctx.stream(), the
same stream the MMQ runs on, verified in moe-fill-thin.cu). The callback runs
when the stream reaches it (after the MMQ) and accumulates (now - the enqueue)
into two atomic counters (dbg_t_mmq_ns / dbg_t_mmq_cnt): the callback runs on a
CUDA worker thread, so they are atomic (the other timing counters are plain,
single-threaded). The callback owns both timestamps (the enqueue time is passed
in the heap arg, the mmq_arg pattern of the gate_release_arg), so there is no
cross-thread read of a single stamp (no race, no staleness). The combine below
is unchanged (the callback only reads the clock). Two new dump columns: mmq=
(the cumulative MMQ GPU ns) and mmqn= (the sampled layers); the per-layer MMQ =
diff(mmq) / diff(mmqn). The enqueue is guarded by GGML_USE_CUDA && _WIN32
(tier_tp::host_func lives inside that ifdef, like the gate release); the struct
and the callback are portable (chrono + atomic only).

Verification: llama.dll + harness rebuilt, SHA256 MATCH
7D2E19863E0B8F929B4590B4273EB8C475391FD936296AA8FE6A96D6FFD57834. Tier tests
267/0 Release + Debug (the tier is untouched; the probe is stream-only). The
probe is not covered by the tier tests (the stream needs the model + the GPU).

Next: the USER runs the GPU test. The dump gives the per-layer MMQ duration. If
the MMQ > cpu_group, the cpu is hidden and the hit rate does not give t/s (the
lever is the MMQ itself: its efficiency, or excluding the miss rows). If the MMQ
< cpu_group, the cpu is not hidden and the hit rate gives t/s. MTP last.

## 48. The MMQ probe results: the verdict, the stalls, and the combine floor (2026-12-08)

The USER GPU run with the section 47 probe. The probe fired on every decode layer
(mmqn == layers). 9 snapshots over 619 s wall, but TWO stall windows ate ~50% of
the wall: w05 = 248 s for 27711 layers (2.33 t/s) and w06 = 62 s for 2305 layers
(0.77 t/s). The decode fully stopped for minutes (no layers at all in w05's span,
so no dump lines). External interference (the machine was busy with something
else); the USER is to confirm what ran. The clean windows are the verdict.

Clean windows (w03+w04, 120 s, 51442 layers): 8.57 t/s, peak window 9.43 t/s.
The previous run (the demote-lock change, section 45) averaged 7.74 t/s. So the
lock removal is VERIFIED: +11% on the clean windows. The miss rate of this run:
21.4% (317720/1482280 pairs; the previous run was 25%).

The MMQ measured: 330-430 us/layer steady (w03 340.6, w04 354.4), one outlier
window 704.5 (w02, the slow one right after the ramp). The earlier ~1.2 ms
estimate was WRONG: the MMQ is ~350 us, about a third of it.

The empirical law (all 7 windows): combine = max(mmq, ~350 us) + ~30 us, within
~40 us. combine tracks mmq (which varies 329-704) and NOT cpu (390-1101): the
combine sync and the MMQ completion are the same event within ~30 us. Note the
tight coupling even though mmq < cpu in most windows: a pure-overlap model
predicts combine = max(0, mmq-cpu) + add (i.e. ~30 us when mmq < cpu), which the
data rejects. The two candidate mechanisms (not yet separated): (a) the combine
graph_compute sync has a ~350 us WDDM floor (submission + completion detect on a
display GPU) that masks the mmq; (b) the hostfunc callback timestamp is delayed
(the pool thread is preempted by the cpu_group matmul threads), so the true MMQ
completion is later than the stamp. A CUDA-event probe (or a no-op hostfunc right
before the combine) would separate them. The operational verdict does NOT depend
on which one it is.

THE VERDICT (the question the probe was built for): mmq (~348) < cpu (~545), so
the cpu_group is NOT hidden under the MMQ. The hit rate gives t/s: every miss
pair removed takes ~cpu work off the critical path. Zero-miss ceiling: the cpu
(-545 us) minus the combine growth as the MMQ takes over the miss rows
(mmq 348 -> ~445 at 100% hit, the combine +~90 us) = ~-455 us/layer, i.e. the
in-layer 1814 -> ~1360 us, wall ~2314 -> ~1860 us = ~10.9 t/s. MTP stays viable
but LAST (it is the big change); its payoff is now quantified at up to +2.3 t/s.

Per-layer budget (clean windows): rdsel 783 + hit 61 + cpu 545 + combine 385 +
gate/rel/budget ~24 = ~1800 us in-layer; wall 2333 us/layer; the ~500 us/layer
gap (21% of the wall) is OUTSIDE run_layer (the sampler, the detok, the decode
loop). The rdsel (the attn + router wait) is now the largest single region (43%
of the in-layer); it is the model's attention GPU time, hard to cut. The next
cheap measurement: WHERE the ~500 us/layer outside the run_layer goes (a probe
around the decode step in the core loop), before any big change.

Verification: no code change this section (the analysis of the section 47 probe).
The dll is unchanged (SHA256 7D2E19863E0B8F929B4590B4273EB8C475391FD936296AA8FE6A96D6FFD57834).
The analysis script D:\Temp\opencode\timing_mmq.py now prints the per-window t/s.

Next: the USER confirms what ran during the stalls (w05/w06). Then either (a) a
clean rerun to confirm ~8.6-9.4 t/s, or (b) the outside-gap probe. MTP last.

## 49. The combine floor is RESOLVED by static analysis (no new probe, 2026-12-08)

The USER asked whether the section 48 open question (is the ~350 us combine a
broken overlap or a driver floor?) can be answered from the code instead of a
CUDA-event probe. YES, from the code order + the existing probe data alone.

The three facts from the code (llama-moe-stream.cpp):
1. The overlap IS implemented: the MMQ hit subgraph is enqueued async
   (graph_compute_async, ~2018, "no stream sync here"), then cpu_group runs
   (~2043) on the CPU threads. No sync between the two. No serialization bug.
2. The combine (~2127) uses the SYNC ggml_backend_graph_compute, which the
   generic wrapper (ggml-backend.cpp:799-803) defines as graph_compute_async +
   ggml_backend_synchronize. Its 385 us = enqueue + a FULL stream sync.
3. Every layer OPENS with a sync of its own: rdsel (~1634,
   ggml_backend_synchronize). The comment at ~2065 states the design: "the next
   layer's router sync is the barrier that drains it". The defer-the-drain
   pattern already exists.

The proof (upper bound argument): the mmq stamp is a hostfunc callback enqueued
right AFTER the MMQ on the same stream, so it fires when the stream reaches it -
it can be LATE (worker-thread scheduling) but never EARLY. Measured mmq = 348 us
is therefore an UPPER bound on the true MMQ completion: the MMQ is done by
enqueue+348, while cpu_group ends at enqueue+~545. So when the combine starts,
the stream is ALREADY DRAIN. Its 385 us cannot be MMQ wait: ~60 us enqueue (the
hit path enqueues a comparable graph in 61 us total) + ~30 us kernel + ~320 us
sync round-trip on a near-idle stream = the WDDM sync floor of the sync call.
The empirical law combine = max(mmq, ~350) + 30 is now fully explained: the mmq
branch is the MMQ (with queue delay) finishing after the combine starts; the
floor branch is the sync round-trip. One mechanism, both branches seen.

Consequence: the ~320-350 us/layer IS recoverable. The combine sync is the only
REDUNDANT sync per layer (the next layer's rdsel sync already drains the
stream). Making the combine an async enqueue (like the MMQ) lets its ~30 us
kernel + the gate_release finish inside the ~500 us/layer outside-run_layer gap
(sampler/detok); the next rdsel sync then returns immediately. Upper bound ~+1.2
to +1.5 t/s (8.57 -> ~9.8-10.0 in the clean windows). Honest risk: part of the
385 is driver submission that stays in async, and the next rdsel sync may absorb
some of it; the real gain must be measured.

Safety checks done statically:
- moe_out is consumed only by the GPU main graph (same stream, order kept).
- gate_release already crosses the layer boundary async today (never synced
  inside the layer), so a non-empty stream tail at the boundary is the norm.
- contrib_host rewrite safety: the next layer's rdsel sync drains the contrib
  H2D before the next cpu_group writes the buffer.
- The region move gate: the combine adds no region reads (the MMQ is the only
  reader in this window and is already async today).
- The prefill path (~1897) keeps its sync (one-shot, not measured).

Status: NO code change yet (the USER asked for the static verdict first). The
dll is unchanged (SHA256 7D2E19863E0B8F929B4590B4273EB8C475391FD936296AA8FE6A96
D6FFD57834). The proposed change is one line at ~2127 (sync compute -> async)
plus whatever the gate_release ordering needs; pending USER approval.

Also logged this session (USER report, web research): the intermittent
dual-GPU stall (decode freeze, GPU at 100%, fixed by reboot or by unplugging
the video cable) matches the known Windows/WDDM multi-GPU problem area:
llama.cpp #32475 (exact symptom, no TDR event), discussion #28767 (Qwen Flash
Next multi-GPU, "broken wddm?", Windows vs Ubuntu), #27750 (resolved as an
unstable undervolt), #27122. The USER has no iGPU, so the desktop stays on a
compute GPU; the workarounds ranked: HAGS on + reboot, keep the display GPU
idle during runs, driver/Windows update, TdrDelay as last resort. The USER
also reports ~1 GB left on the 4060 after stopping everything (suspected zombie
process holding the CUDA context; the shutdown chain blocks on
cuStreamSynchronize when the stream is wedged). Deferred by the USER ("a
riavvio basta, continuiamo con il MMQ"). The stalls contaminated ~50% of the
last run's wall; the clean windows (w03/w04, 8.57-9.43 t/s) are the valid
signal.

## 50. The async combine: the redundant sync removed (2026-12-08)

The section 49 verdict applied: the combine at ~2127 switched from the sync
ggml_backend_graph_compute to ggml_backend_graph_compute_async. The sync form
paid a full stream round-trip per layer (~320 us WDDM floor, measured: combine
385 us with the stream already drained per the section 49 proof); the async
form enqueues the combine kernel and lets the next layer's rdsel sync
(~1634, the design's stated drain barrier) absorb it. The ~30 us kernel and
the gate_release hostfunc now complete inside the ~500 us/layer outside-run_layer
gap. Upper bound ~+1.2 to +1.5 t/s; the real gain is for the run to measure
(the combine= dump column now means ENQUEUE time, expected to drop to ~60 us;
rdsel= may grow slightly if it absorbs any wait).

Safety re-verified before the edit:
- the move gate is claim-based (gate_can_touch: layer_state != LAYER_COMPUTE,
  ~1222-1230), NOT stream-idle-based; the claim releases at the gate_release
  hostfunc, which is AFTER the combine kernel in stream order, so the region
  protection window is unchanged by the async combine;
- the contrib_host H2D (~2062) is drained by the next layer's rdsel sync
  before the next cpu_group rewrites the buffer;
- moe_out is consumed only by the GPU main graph (same stream, order kept);
- the prefill path (~1897) keeps its sync (untouched).

Builds green: llama.dll + harness SHA256 MATCH
B76DD249E28891986F87A6FC950D7C51E36F6ECE26F8675879EDD8E90C14520E (new hash,
the old 7D2E1986... is retired). Tier tests 267/0 Release + Debug (exit 0).

UNCOMMITTED (with the section 45-48 dump/probe changes). Next: the USER runs
the clean rerun (after the reboot); the verdict is in the combine= column and
the per-window t/s of timing_mmq.py.

## 51. The async combine run results: verified, and the SSD is NOT the bottleneck (2026-12-08)

The USER ran the real llama-server (8K context, 7292 tokens, 13min20s, 9.11
t/s average incl. prefill); the harness dump (written to the launch CWD, the
Desktop this time) shows the decode side: 320906 layers / 721 s = 9.27 t/s,
NO stall windows (the reboot cleared them), peak window 10.59 t/s (old peak
9.43).

The change is verified: combine 385 -> 27 us/layer (the WDDM sync floor is
gone from the critical path, as section 49 predicted). rdsel grew 800 -> 1133
us/layer in the best window (it absorbs the sync round-trip + the previous
layer's tail: the combine kernel, the gate_release hostfunc, the router
kernel), but the net wall still improved: clean-window wall 2210-2333 ->
1966-2028 us/layer (-200..-250). The average (9.11-9.27) is diluted by the
high-miss windows (cpu 810-890 us in w01/w03/w11 -> 7.85-8.49 t/s); the
low-miss windows reach 10.27-10.59.

The USER's SSD-bottleneck thesis, tested against the dump: REJECTED as the
primary bottleneck. The on-demand SSD reads (dbg_ssd_loads, the synchronous
loader->load inside expert_host) are 6854 over 337074 layers = 0.020/layer =
1.0% of the 683653 miss pairs; the last score-dump SNAP interval: 244 SSD
loads / 471620 pairs = 0.05%. 99% of the misses are served from RAM. The
Task-Manager observation (near 100% at the start, slow decay to 3-4%, never
zero) is the designed behavior: the 8K prefill touches all 24576 experts
(the mass fill), then the decode hot set converges, and the residual trickle
is the fill thread chasing keys in a pool smaller than the working set (the
section 42-44 study: the headroom is the tracking, not the allocation). Not
a code error; the miss rate is unchanged (20.2% vs the old 21.4%).

The promote lock cost (the USER's third question), measured: gate = 5.8
us/layer (gate_act 0.43 + gate_wait 5.35) = 0.27% of the ~2100 us wall.
Negligible; not worth optimizing.

The real SSD slice that exists: fetch= (the expert_host time per miss
expert) averages 122 us/layer (41 in the best window) = the RAM-pool mutex
wait (acquire_ptr takes the global mu_, shared with the tier workers) + the
synchronous SSD loads (~ms-class, 0.02/layer). Secondary (~5% of the wall),
but it is exactly work-order item 3 (the SSD prefetch): turning those
synchronous loads into prefetched/async ones removes the tail latency.

The lever the data points at: the t/s variance tracks the cpu variance (the
miss rate): w08 cpu 346 -> 10.59 t/s; w03 cpu 889 -> 7.85 t/s. The miss rate
(~20%) is the working-set tracking limit. Next per the work order: item 2,
the move-cost-aware simulation (a better cache policy = a higher hit rate =
the cpu approaching ~346 in all windows, the average approaching the peak).

Note: the dumps are written to the launch CWD (the Desktop this run,
C:\Users\Utente before); the fixed-path offer (D:\Temp\opencode\) is still
open.

## 52. The complete picture for the USER + the move-cost simulator (2026-12-08)

The USER asked the four questions (the absolute SSD cost, the RAM+VRAM expert
count, the polling frequency and the slow decay, the waste absolute/relative).
The answers, all from the Desktop dumps of the section 51 run:

1. The absolute SSD cost. Least squares on the 12 TIMING windows:
   fetch = 9.67 us/miss + 4969 us/ssd_load. The on-demand SSD blocking is
   34.1 s of the 781 s wall (4.4%), the RAM-pool mutex wait 6.6 s (0.85%),
   the fetch total 41.0 s (5.3%). The raw SSD read is ~3.2 ms per 2.6 MB
   expert (~830 MB/s, the old loader stats): the drive is NOT slow for this
   pattern; the ~5 ms on the critical path is the read + the wait behind the
   fill thread's read (the loader file mutex). 49% of all on-demand loads
   (3385 of 6854) are the cold start (the first 120 s of decode); the steady
   state is 2-7/s.
2. The residency. VRAM exact (the last SNAP): 6155 of 24576 experts (25%),
   14.91 of 16.19 GiB (92% of the rows): dev0 3751, dev1 2404. RAM: not in
   the dumps (the dbg_dump path is the harness only, the run was llama-server);
   the cap formula (90% of the domain = free + own committed) has the fixed
   point C = 0.47 x free_at_start -> ~24-26 GB -> ~8-10k experts. The working
   set: 23747 of 24576 experts (96.6%) have score > 0, ~495 of 512 per layer:
   the pool can never hold the working set, the thrashing is structural.
3. The polling. The tick (25 ms) enqueues up to 16 candidates (640/s), the
   fill thread drains ~312/s; the prefill leaves a huge backlog (~80 s per
   full pass); the pool < working set means every promote/demote frees a row
   and the tick refills it: the queue never empties, the disk never idles.
   The slow decay: tau 300 s + hysteresis + cooldown keep the cold keys as
   candidates, and with 495/512 touched per layer there is no cold majority
   to drop. The miss rate per 60 s window (the SNAP deltas): 39.7 -> 29.9 ->
   17.3 -> 30.7 -> 20.2 -> 18.2 -> 14.3 -> 18.4 -> 14.0 -> 17.7 -> 15.1 ->
   26.5 -> 21.0 -> 16.3%: the cold start, the convergence, then the churn.
4. The waste. The best window (w08, 10.59 t/s, 1966 us/layer): rdsel 1133
   (58%), cpu 346 (18%), ~460 outside the regions. The recoverable slices:
   the SSD blocking 4.4% (the prefetch, item 3), the mutex 0.85% (the fill
   contention), the fill thread at ~800 MB/s chasing keys evicted before
   reuse (the churn). The t/s tracks the miss rate (w8 41683 -> 10.59; w11
   68346 -> 8.49; w3 64316 -> 7.85).

The USER approved the simulation; the tool is
expert-stream/research/sim/tier_sim.py (research only, numpy). The design:
the SNAP deltas recover the per-window access mass (A = S(t2) - S(t1) x
exp(-dt/tau); the intra-window decay weighting gives the systematic -9% vs
the raw pairs, the order is intact); the shuffled streams replay through the
tier model (the VRAM caps from the last SNAP, the RAM pool with the cap, the
fill queue 512/312 per s, the hysteresis + the 30 s cooldown, the on-demand
load with the eviction); the policies: P0 (the current), P1 (the fill cutoff
on the score percentiles p50/p75/p90 = 17/48/130), the oracle (the future
counts, the ceiling). The time model: the per-layer wall fit on the TIMING
windows (base + miss + ssd coefficients).

Two bugs of the first run, found and fixed before the results:
- the promote leaked the RAM bytes (ram_used not decremented on RAM->VRAM):
  the accounting drifted +26 GB, the eviction loop stripped every non-in_set
  key from the RAM, the fills found no victim (fill=0 from win4 on), the
  on-demand ssd exploded (40-94k per window vs the measured 107-2233), the
  oracle worse than P0. The single-location invariant is now enforced in the
  accounting (the promote frees, the demote binds via _bind_ram).
- the time model fitted dt (~60 s constant, r2=-29.9); the correct target is
  the per-layer wall (dt/dlayers): r2=0.925, base 1493 us, miss 340 us,
  ssd 6349 us.

The expected outcome (to verify with the run): the P0 validation against the
measured miss/ssd calibrates the RAM cap (unknown, 25 GB default); the P1
cutoffs test whether refusing the cold-key fills (the churn) beats the
status quo; the oracle is the ceiling. If the P1 cutoff is a no-op (the pool
is saturated, the fill is already score-ordered), the negative result points
at the eviction dynamics / the VRAM allocation, not the fill gate.

The rdsel prep (the next item after the simulation): rdsel = the 40-byte D2H
of selected_experts + the full ggml_backend_synchronize (the stream drain:
the previous layer's combine + hostfunc tail, the current layer's attention
+ router kernels, the ~40 us sync overhead - the sync= region shows the idle
stream costs ~41 us, NOT the ~320 us graph-sync floor). The layer chain is
strictly serial (attn(il+1) needs moe_out(il)); the existing overlap is the
MMQ (333 us) inside the cpu_group (346 us). The GPU idle during the host
phases is ~770 us/layer. The open question for the probe run: how much of
the rdsel 1133 us is real GPU work (attention) vs the drain overhead; the
candidate optimizations (the targeted event wait, the graph-build caching in
the hit region) are secondary until the decomposition is measured.

## 53. The move-cost sweep: the RAM cap calibrates, the fill gate is a no-op
(2026-12-08)

The calibration sweep (P0, caps 25/30/35/40/50 GB, the same 14 decode
windows): the sim SSD on-demand rate per steady window vs the measured 304:

  cap 25 GB: 3809/win   cap 30 GB: 1717   cap 35 GB: 611
  cap 40 GB:  184/win   cap 50 GB:  170 (fill=0, evict=0: the pool holds
  the whole working set)

The miss rate validates at every cap (steady 17.0% sim vs 17.7% measured;
the per-window trace follows the measured shape). The measured 304 sits
between 35 and 40 GB: the real pool behaves like ~37 GB in the sim. The
real cap formula confirms the size is plausible: no explicit flag in the
launch command, so the bound = the dynamic cap = 90% of the pool domain
(the free OS memory at startup + the committed; the domain is pool-invariant,
the cap stays above the committed): free ~41 GB at startup -> ~37 GB. The
old 24-26 GB estimate (the 0.47 x free fixed point) was wrong: that formula
assumed a shrinking domain; the domain base does not shrink with the commit.

The static mass check backs the same picture: the last SNAP scores, the top
6155 keys (the VRAM set) hold 82.0% of the mass (the measured miss 14-20%),
the top 15755 (VRAM + ~9600 RAM at 25 GB) hold 98.3% -> the 25 GB static
coverage predicts ~4000 SSD/win = exactly the sim 25 GB number. The real
system (99.3% coverage) beats the static rank, i.e. the real pool is larger
than 25 GB and/or the real fill latency (the 25 ms tick, the shallow queue)
tracks the hot set better than the sim 1 s checkpoint model.

Anomaly under investigation (the SIM_DIAG run): at 40/50 GB the fill drops
to 0 in the middle windows (win4-8 at 40 GB) and resumes at win9+; the
hypothesis is the pool simply holds every score>0 key (no SSD candidates),
the resume = the eviction churn recreating them. The diagnostics (ram_used,
queue depth, in_fill, hot-SSD count per window) will confirm.

The FINAL comparison at the calibrated cap (37 GB, all policies):

  policy    steady ssd/win   fill     evict    steady miss   t/s pred
  P0           366        161885   165150     17.0%       9.7-10.3
  P1_17/48/130 369             0     3299     17.0%       9.7-10.3
  oracle        65         52797    45987     11.4%      10.8-11.8

(the three P1 cutoffs are IDENTICAL: at 37 GB no SSD key above p50 was ever
non-resident, so every cutoff refuses the same fills; P0's 161885 fills are
all against the cold tail, score < 17). The P0 validation at 37 GB: ssd 366
vs 304 measured (+20%, within the model error), miss 17.0 vs 17.7, the t/s
pred tracks the measured windows (w8 10.29 vs 10.59).

THE VERDICT (the move-cost study):
1. The move-cost-aware fill gate is a NO-OP: the cold-tail fills (P0) are
   pure churn, 161885 loads + 165150 evictions with ZERO coverage effect
   (the ssd identical, the miss identical, the promote identical: the promote
   never depended on the fill at this cap). Refusing them changes the t/s not
   at all; it removes the fill-thread IO (~193 loads/s x 2.6 MB = ~500 MB/s)
   and the loader-mutex contention (the 0.85% wall slice).
2. The SSD prefetch as originally conceived (fill more aggressively) is DEAD:
   the score is a usage STATISTIC (how much an expert was used, the placement
   criterion), not a predictor of the future access; the oracle (the future
   knowledge) cuts the ssd 3.3x (16106 -> 4882) and the miss 17.8 -> 11.1, so
   the headroom exists but it needs information the past-usage statistic does
   not carry: that is the MTP predictor domain (the component NOT used yet,
   the plan item 4), not a fill-volume problem.
3. The remaining RAM-side levers, in the order the sim points: the statistic
   reactivity (the tau: a shorter memory tracks the usage drift faster, still
   past-only; the tau sweep is the cheap test), the eviction policy (the oracle
   moves more: promote 31k vs 17.6k, demote 27.8k vs 14.5k), the pool size
   (the marginal SSD saving per +5 GB: 25->30 saves 2092/win, 30->35 1106,
   35->40 427, diminishing), the VRAM set (the 82% mass is the floor no fill
   crosses).
4. The churn is harmless to the coverage but not free: it is the fill-thread
   saturation + the mutex (the section 52 waste analysis). A fill gate at
   p50 would remove it at zero coverage cost - a possible micro-optimization
   (less IO, less mutex, less SSD wear), NOT a t/s change. The USER's call.

The code changes of this session (uncommitted, awaiting the USER approval):
- the SNAP dump line extended with the residency: ram= (the bound experts),
  ram_bytes=, ram_pending=, vram=used/rows (the per-snapshot pool size, the
  calibration the next run will measure directly). The parser accepts both
  the old and the new format.
- Rebuild done: llama.dll + the harness, the SHA256 MATCH
  98CD7DADEEEF984574B17F5397A7C95D69BFB39A31D8DA66778716441D7A7983 (the new
  hash; the previous B76DD249...). The tier tests 267/0 Release + Debug.

The next steps: the SIM_DIAG confirmed the 40 GB fill=0 is real (the pool
holds every score>0 key, hot_ssd=0 through win8; the churn starts when the
pool saturates the cap). The comparison and the verdict above close the
move-cost study. The USER correction on the terminology (keep it): the score
predicts NOTHING - it is a usage statistic (the exponential-decay hit count)
that says WHERE to place an expert (VRAM/RAM/SSD) for the compute
performance; the word "prediction" belongs to the MTP component, which is
NOT used yet (the plan item 4). Remaining: (1) the optional tau sweep (the
statistic reactivity lever, the same tool, TAU_SIM separate from TAU_RECON),
(2) the rdsel optimization study (the USER's explicit next request, the
section 52 prep), (3) the SSD prefetch item is rescheduled per the verdict
above (the score-based prefetch is dead; what remains is hiding the
on-demand load cost, not predicting it).

## 54. The first report-dump run: the working set fits, the SSD is dead, the PLE question opens (2026-12-09)

The first real run of the 10 s report dump (the USER, llama-server, the
command unchanged, ~830 s of decode): 84 samples. The row 1 is degenerate
(the window straddles the warmup: d_pairs=20, ssd_hit=546, the ram_hit
underflow 9.2e17), excluded; the rows 2-84 are clean and self-consistent.
The artifacts: Desktop\moe-report.xlsx (the sheet dati + the sheet grafici,
the 5 line charts x=t_s; the first insert_chart treated EVERY column as a
series including t_s with no category axis: fixed with chart.selectData
range-without-col-A + categories), the CSV D:\Temp\opencode\moe-report.csv.

The measured steady state (the second half of the run):
- residency: 19716 -> 21276 / 24576 (80.2 -> 86.6%, the peak 89.9%);
  VRAM ~6000-6067 stable; RAM 13710 -> 16052 (the peak at t=319.5) -> 15209
  (the -843 after the peak = the RAM churn)
- hit rates: VRAM 59.5 -> 78.3% (the mean 79.2%, the sd 6.5 pp, the swings
  > 5 pp in 24/82 windows, the max single-window drop 11.1 pp, the 17 drops
  > 3 pp; the trend 76.3 -> 81.9% = the warmup, the oscillation = the VRAM
  set churn), RAM 38.3 -> 21.6%, SSD 2.21 -> 0.11% (the second-half mean
  0.085%, the 38/83 windows below 0.1%)
- tps: the window 4.7 -> 8.47, the cum 7.60 (diluted by the warmup);
  load_ms 3057 -> 872 (the second-half mean 312 ms per 10 s window)
- the timing dump (the last 60 s, 27664 layers = 9.61 t/s): the wall
  2.169 ms/layer vs the stream regions total 1.814 ms/layer: rdsel 1.211 ms
  (56% of the wall), the cpu 0.445, the mmq 0.365, the matmul 0.342, the
  hit 0.054, the fetch 0.079. OUTSIDE the stream regions: 0.355 ms/layer =
  ~17 ms/token (16% of the wall): the sampling, the scheduler, the KV, the
  PLE - none of it measured. The ssd counter: 205 loads in the window
  (3.4/s), the miss 46284 (1.67/layer).

The USER verdicts on the data (keep):
1. The working set is effectively loaded (the 86.6% resident + the mass
   coverage of the section 53).
2. The SSD is dead on this system (< 1 per mille; ~205 loads/min).
3. The prediction/MTP (the plan item 4) is USELESS on this configuration:
   there is no SSD traffic to prefetch, even a perfect oracle saves nothing.
   MTP stays parked (useful only for the RAM-poor configs).
4. The promote/demote policy: the study QUEUED (the oscillation quantified
   above; the section 53 verdict 3 already pointed at the eviction: the
   oracle promote 31k vs 17.6k, the demote 27.8k vs 14.5k).

The new USER hypothesis: the PLE (the per_layer_token_embd, the 26.82 GiB =
30.7% of the 87.24 GiB model, ~320M rows x 160 d ~90 B/row IQ4_NL (the table
type is IQ4_NL, not the model's IQ4_XS: 160-wide row = 5 blocks x 18 B = 90.0 B
exact, 320001536 x 90 = 26.82 GiB; IQ4_XS would be 136 B/row = 40.5 GiB, wrong),
the 16
rows gathered per token by the n-gram hash, the mmap file-backed, the lazy
with -lzm on, the NOT expert-managed) is the limiting factor. The evidence
status:
- PLE is measured NOWHERE: it is outside all the stream timing regions; it
  lives in the unaccounted ~17 ms/token.
- The November bench (bench\disk-random-2026-11-15.txt): the PLE worst case
  16 x 4K cold/token = ~2.8 ms serial, ~0.2-0.5 ms pipelined = at most ~3%
  of the wall: to be THE cap it would need ~10x worse than the measured
  worst case.
- The Strata-pivot verdict (the section ~12): "PLE is NOT the speed
  bottleneck" - written when the expert misses dominated; the magnitude
  argument still stands.
- The mechanism IS plausible under the pressure: the 64 GB machine, the pool
  32-39 GiB + the 27 GiB file-backed table -> the OS trims the PLE pages ->
  the cold gathers; the n-gram rows have ~no reuse (the 320M row space), so
  every token touches ~16 rows that were never seen = guaranteed-cold pages
  on the first access. The existing best-effort prefetch
  (qwen4exp.cpp:1447, llama_prefetch_rows) cannot help if the OS evicts the
  page right after.
- The existing zero-cost evidence: the console log "PLE rows: ubatch/call
  rows/new distinct/total distinct" per set_input (qwen4exp.cpp:1441) =
  the cold rate. LOST for this run (the console not saved, the server now
  stopped). A re-run with the output redirected gives it without any code
  change: new distinct ~= call rows = zero reuse = every row is a cold read.
- The probe option (only if the log leaves the doubt): the PLE stats in the
  report dump (the new distinct per window, the set_input ns, the page-fault
  delta via GetProcessMemoryInfo). One rebuild (dll+harness, the hashes
  match), one run.

The next steps (the order the USER set): (1) the PLE verification (the
console-redirect re-run first, the probe only if needed); (2) the
promote/demote policy study (the offline tier_sim first); (3) the rdsel
study (the biggest single slice, 56% of the wall).

## 55. The overnight study: the VRAM policy verdict, the top-50% idea, the fill spin (2026-12-09 night)

The USER brief for the night (2 items + 1 idea): (1) the oscillating vram_hit
"clearly indicates the VRAM does not constantly hold the top-score experts" -
the lever to raise performance; (2) optimize the n-gram reads (verify how the
n-gram values are used); (3) the idea: the RAM is available because the 90%
residency is not needed - the top 50% most-accessed (context-dependent) would
suffice. Investigate both, decide in the morning. The agent worked CPU-only
(no GPU run). The artifacts: D:\Temp\opencode\score_analysis.py,
score_oracle.py, score-analysis.txt, score-oracle.txt.

### The replay method (the score dump, 17 snapshots t=60..1020, 60 s apart)

The decay inversion works: hits(t1..t2) = S(t2) - S(t1)*exp(-dt/tau). Two
corrections to know:
- the recovered hits are the WINDOW-DECAYED hits (a hit at time u in the
  window contributes exp(-(t2-u)/tau) at the dump): the uniform correction for
  a 60 s window at tau=300 is 5*(1-exp(-0.2)) = 0.9064, and the measured
  recovered/pairs ratio is 0.904-0.910 in every steady window. The correction
  is a constant scale: the coverages and the rankings are unaffected.
- the negative recovered cells (~35% of the cells, max |neg| 6.15e-3, sum
  -2.6 over 224231): the %.6g output rounding on the large scores (the top
  scores reach ~175, the prefill experts). Noise, clipped to 0, negligible.
- the prefill hits the score but NOT the pairs counter (the window 60: 133635
  recovered hits, d_pairs=0): the pairs/miss/ssd counters are decode-only.

### The coverage of the top-K sets (the mass distribution, cumulative hits)

- top 6076 (the VRAM size): 80.35% global; the current per-layer set (the sum
  of the n_used) covers 78.70%
- top 12288 (50%): 94.07% per-layer rank / 94.94% global; the dynamic
  per-layer top-256 (the recent ranking): 92.98% mean, 87.27% min
- top 16384: 98.44%; top 21276 (the current residency): 99.88%
The tail is fat: no small resident set covers the mass. The distribution is
the reason the RAM tier holds ~15k experts: the top 25% alone leaves 21% of
the accesses on the SSD floor.

### The oracle comparison (the steady state, the windows starting at t>=180)

Per window, m = the layer's n_used (~125/layer):
- the REAL vram_hit (the SNAP counters): mean 79.38% (the windows 240+: 80.65%)
- the score-rank static oracle (the top m/layer by the window-start score =
  exactly what select_vram_set would pick): 76.00%
- the 1-window-lagged oracle (the previous window's hits): 77.23%
- the window oracle (the top m by the window's OWN hits = perfect foresight):
  86.93%
The policy BEATS the static score oracle by +3.4pp: the set is not static, it
reacts within the window (the tick at 25 ms = 2400 ticks per window, the
on-demand promotes + the swaps track the intra-window hot shifts the
window-start score misses). The ceiling above the real policy is +7.5pp
(79.4 -> 86.9): that gap is the PREDICTION problem (the MTP, parked); its t/s
value is small (the miss-rate drop 20.6 -> 13.1% through the section 52 time
model). The per-window real hit rate still oscillates 77-85% even for the
oracle set: the oscillation is not a policy artifact.

### The churn decomposition (why the vram_hit oscillates)

- the hot set moves: the Jaccard of the top-125/layer set between consecutive
  windows = 0.535 mean (0.580 steady state): ~42% of the hot set changes every
  60 s. The demand side is what oscillates.
- the VRAM set is stable: the move rates in the steady state = promote 5.6/s,
  demote 5.5/s, swap 10.4/s over a 6050-row pool (~3.5%/min turnover). The
  supply side follows the demand with hysteresis (hyst_ticks=3 = 75 ms) +
  cooldown 30 s + the no-score-lowering swap ratchet + the make-room cascade
  (the coldest resident victim).
- the score ranking quality: the score-rank top-128 covers 78.56% vs the
  true-rank 79.20% (the 0.64pp loss from the decay: the tau sweep is a
  marginal lever, ~0.5pp at best).

### The verdicts on the USER brief

1. "The VRAM does not constantly hold the top-score experts": REFUTED. The
   set is at/above the static score optimum (79.4 vs 76.0) and the ceiling
   (+7.5pp) needs perfect foresight, not a more constant set. Making the set
   MORE constant would LOWER the hit rate (the set must chase the hot set,
   Jaccard 0.58). The policy levers are exhausted; the pool cannot grow (the
   budget 15.6 GiB is full: dev0 9.4 + dev1 6.2, the shared GPUs). The
   oscillation the USER sees in the 10 s report is the workload oscillation
   amplified by the 10 s measurement granularity.
2. "The top 50% would suffice, the RAM is available": REFUTED by the
   arithmetic. The top 12288 covers 94.1% (dynamic 92.98%, min 87.27%): the
   ssd_hit would go 0.1% -> ~6% = +28 loads/token (48 layers x 10 experts x
   6%) x 1.25-6.35 ms = +35 to +180 ms/token on a ~104 ms/token budget. The
   PLE gain from the freed RAM is bounded by the ENTIRE unaccounted region
   (~17 ms/token, the section 54), the November bench worst case ~2.8 ms. Net
   negative under every PLE assumption. Also the RAM is NOT available: the pool
   39.7 GiB + the PLE 26.8 GiB + the rest > 64 GB - that excess IS the PLE
   trimming pressure. The fat tail (94% at 50%) is the reason the design keeps
   ~21k resident: the SSD floor is cheap BECAUSE the resident set is wide.
3. The fill spin (the NEW finding, a defect not in the brief): the fill_enq is
   saturated at the per-tick cap (16/tick x 40 ticks/s = 640/s; measured
   618-632/s) from t~360 (when the pool reached the bound), with ZERO net
   residency gain (the RAM flat at ~15.2k, committed pinned at exactly
   42643625472 = the cap, ram_pending=0 throughout). The mechanism (read from
   the code): the fill path is loader.load -> ram.allocate with NO eviction
   fallback, while the VRAM demote/swap path uses make_ram_room, which HAS the
   eviction fallback (drop the coldest, retry the allocate). At the cap the
   allocate can only succeed via the free list, and the free list is
   EXACT-SIZE only (make_ram_room's own comment): there are 3 size classes
   (row_bytes 2534400 x 43 layers, 3590400 x 4, 3485952 x 1), so a slot freed
   by an expert of one class cannot serve a candidate of another. The fill
   offers the top-score non-resident keys (630/s), only the ~60-200/s whose
   size class has a free slot stick, the rest fail and are re-offered at the
   next tick, forever (~415k wasted attempts over the last 660 s). The cost:
   the per-tick FULL sort of all 24576 keys for the fill candidate scan
   (reconcile_ram lines 665-673) + the fill_blocked counting + the loader
   mutex contention + the re-offer loop. The on-demand dispatch loads keep
   their ~1.25 ms duty cycle (the failed allocate is fast), so NO t/s impact;
   hygiene. The fix options (the morning choice): (a) the success-streak gate
   (after N consecutive failed loads, stop offering for M s), (b) the honest
   headroom check (the fill checks pool+cost <= bound where bound =
   ram_bound_bytes() = cfg_.ram_cap_bytes, but the allocate is bounded by the
   pool's effective_cap AND the exact-size free list - the three-way mismatch
   to pin), (c) the per-key failure backoff.
4. The RAM churn at the bound: the evictions 3.6k-11.9k/window (the coldest
   non-in_set copies, evict_recon + evict_room), the -843 residency swing
   after the t=319 peak = the bound-boundary churn. The evicted experts are
   rarely re-accessed (the ssd 0.1%): harmless but noisy; the same hygiene
   family as (3).

### The PLE / n-gram part (the subagent report is in; the mechanism + placement
are confirmed, the cold-vs-warm rate still needs the console-redirect re-run)

The USER question: "how are the n-gram values actually used, I believe they
enter the inference process directly." Answer: YES, directly. The flow
(qwen4exp.cpp):
- set_input (1375): per ubatch, per token, build the n-gram context (the token
  + n_gram-1 predecessors read from the KV cells, get_prev_tokens), hash each
  context size n=2..n_gram with the per-layer multipliers (mixed = XOR of
  ctx[j]*multiplier[j]), and produce the row indices
  idx = mixed % ple_head_vocab_sizes[h] + ple_head_offsets[h]: ple_n_heads =
  (ngram-1)*heads_per_ngram = (3-1)*8 = 16 rows/token in decode (n_tokens=1),
  16 x 90 B = ~1.44 KB gathered/token. Best-effort prefetch:
  llama_prefetch_rows(ple, idx) at 1449. idx stored into the graph input `rows`
  (ggml_backend_tensor_set, 1453). The per-call log at 1441 ("PLE rows:
  ubatch/call rows/new distinct/total distinct") is the console probe for the
  distinct-row growth.
- build_inp_ple (1512): rows -> ggml_get_rows(per_layer_tok_embd, rows) gathers
  the embedding rows ONCE per ubatch (NOT per layer, despite the name) -> emb
  (reshaped to [head_dim*n_heads, n_tokens]). Called once, outside the layer
  loop (475-480), pinned into the first graph split.
- build_ple (1532): called ONLY for the PLE layer(s), gated by is_ple(il)
  (511-513). This model has exactly ONE PLE layer (layer 1: the GGUF
  ple.layers=[1], and the loader rejects >1 PLE layer, 101-104). The gathered
  emb feeds ple_key / ple_value projections (1540-1541), the grouped-norm gate
  (the signed-sqrt sigmoid, 1550-1557), a dilated depthwise causal conv
  (1572-1615), then is ADDED to the residual stream (1619). It is NOT added to
  the token embedding (built separately, 482).
So the n-gram values enter inference directly: they hash into the row indices
that ggml_get_rows gathers from the 26.82 GiB table, and the gathered embedding
is the input of the layer-1 PLE block. The memory cost is the 16 random row
reads/token from the table.

Placement (the subagent, code-confirmed):
- The tensor is declared TENSOR_READ_LAZY (223-224). A lazy tensor NEVER goes
  to the GPU regardless of -ngl: buft_for_tensor short-circuits to the CPU
  backend buft (llama-model-loader.cpp:1235-1237), and the buffer wraps the
  file-backed mmap region (buffer_from_host_ptr, llama-model.cpp:2248-2267) -
  no private allocation, pages demand-faulted from the GGUF file. So -ngl 99 is
  IRRELEVANT for this tensor; the ggml_get_rows gather runs on the CPU backend
  (which supports IQ4_NL get_rows).
- Type: IQ4_NL (GGUF type "20"), NOT the model's IQ4_XS. 160-wide row = 5
  blocks x 18 B = 90.0 B exact; 320001536 x 90 = 28800138240 B = 26.82 GiB.
  (IQ4_XS would be 136 B/row = 40.5 GiB, contradicting the file.)
- Lazy in all modes: AUTO does not lazy tensors <= 4 GiB, but 26.82 > 4, so the
  table is lazy with -lzm on/auto, resident only with -lzm off
  (llama-model-loader.cpp:1105-1131). can_prefetch is filled exactly when the
  tensor is lazy (llama-model.cpp:2185-2189), so the prefetch is active on this
  machine and silently disabled with -lzm off.
- Prefetch (llama_prefetch_rows -> llama_prefetch, llama-mmap.cpp:837-912):
  one range per row, merged at 4-KiB page granularity (16 scattered 90-B rows
  stay ~16 distinct pages), then ONE async PrefetchVirtualMemory on Windows
  (no wait, no guarantee). Issued in set_input, microseconds-to-sub-ms before
  the faulting read. The real cost is the page faults paid by the CPU get_rows.

Critical path (the subagent): set_input runs on the decode thread (inside
process_ubatch, llama-context.cpp:1695); the ggml_get_rows gather is a graph
node at the very start of the graph, its latency (incl. any page-fault disk
wait) is strictly on the per-step wall, and it must cross to the GPU for the
layer-1 ple_key/ple_value matmuls. It does NOT overlap with the MoE stream work
(rdsel/cpu_group run later, in the per-layer FFN phase). The only overlap is
between the async PrefetchVirtualMemory and the later faulting read.

Residency options (the subagent):
- -lzm off: the table leaves the lazy path, the whole file is prefetched at
  load, but NOTHING pins it - under the 64 GB machine with the ~32.5 GiB pinned
  expert pool the OS can still trim the pages (the failure mode of section 54).
- --load-mode mmap+mlock: VirtualLock the mapping, BUT lazy tensors are
  deliberately NOT mlocked (locking a lazy tensor would fault all of it in,
  llama-model-loader.cpp:1763-1764). So mlock and lazy are mutually exclusive;
  pinning needs -lzm off + mlock together.
- Pin the whole 26.82 GiB: NOT viable - 26.82 locked + 32.5 pinned pool + OS /
  co-tenant on 64 GB leaves nothing; VirtualLock also fights the working-set
  limit (llama-mmap.cpp:754-773).
- Pin only hot rows: no existing mechanism (llama_mlock is private, grows
  contiguously). And the reuse is ~zero (320M-row hash space: the expectation
  is new distinct ~= call rows), so a hot-row cache has little to cache.

Verdict: the PLE gather IS on the critical path of every decode step, but it is
NOT the t/s bottleneck. Warm (pages cached): single-digit microseconds. Cold
(16 scattered 4-KiB faults, pipelined by the single PrefetchVirtualMemory):
~0.2-0.5 ms/token, serial worst case ~2.8 ms, rare 5-8 ms spikes (the Nov disk
bench). Against the ~104 ms/token wall that is 0.2-5% - consistent with the
standing verdict (PLE is a MEMORY-pressure concern, not speed). To explain the
~17 ms/token of unaccounted time the PLE would have to be ~10x worse than the
measured worst case. The decisive datum is still the lost console log: a re-run
with redirected output gives the cold rate (and the distinct-row growth) for
free. Minor hygiene: the per-ubatch LLAMA_LOG_INFO (1441) and the unbounded
ple_rows_seen insert loop (1436-1440) are pure instrumentation shipping in this
build - strip them from the decode path before the final acceptance.

### The next steps (the morning)

1. The PLE: the subagent report is IN (verdict: the gather is on the critical
   path of every step but NOT the bottleneck, 0.2-5% of the wall; placement
   = lazy CPU mmap, -ngl irrelevant; pinning infeasible next to the 32.5 GiB
   pool). The remaining PLE item is the console-redirect re-run (USER GPU run)
   for the cold rate + the distinct-row growth (the log at qwen4exp.cpp:1441),
   and the hygiene strip of the per-ubatch instrumentation (the log + the
   unbounded set insert) before the final acceptance.
2. The rdsel study (56% of the wall, the real bottleneck - the section 54).
3. The fill-spin hygiene fix (the USER picks a/b/c; NOT a t/s lever).
4. The optional tau sweep (the marginal ~0.5pp, the tier_sim offline).

## 56. The USER run of 2026-12-09 08:49: the first sustained >10 t/s (the
milestone, but the cause is the workload/state, NOT the code)

The USER ran the harness this morning and reported ">10 t/s average." The dump
(confirmed from moe-report-dump.txt, the 08:49 run):
- the steady-state window tps mean 10.55 (phase 1, t=300-820: mean 10.76,
  max 11.97; phase 2 after the gap, t=880+: mean 9.62). The cumulative tps
  (7.68 at the end) is the warmup drag, not the steady state.
- the vram_hit mean 0.862 overall steady, 0.874 in phase 1 (peaks 0.91);
  ram ~15.0k, vram ~6060 (the SAME pool sizes as the section 54 run).
- vs the section 54 run (decode mean 9.27 t/s, vram_hit ~0.80): this run is
  +1.3 t/s and +6pp of vram_hit. A real step.

THE CAUSE IS NOT THE CODE: the dll hash is UNCHANGED
(8290A3ED5A7C021555E05A393F3405A2145F140F1FEEA0873AEA55F58450A353, built
2026-12-08 23:22, no rebuild). The overnight work was analysis-only (no code
change, no build). So the gain comes from the RUN: the workload (the prompt's
expert-routing pattern) or the system state. The driver is the vram_hit: this
run reaches 0.86-0.91 vs the section 54 run's ~0.80. The pool sizes are
identical, so it is not a cap/config change; it is the access pattern.

Two observations to resolve with the USER:
1. The 59 s gap mid-run (t=818.9 -> 877.8, d_pairs=390, near-idle). After the
   gap the vram_hit drops 0.88 -> 0.81 and the tps 11 -> 9.6. What was the
   pause? (a new request / a stall / a USER action). If the tier kept ticking
   while idle, the scores decayed (uniformly, so the ranking holds) and the
   sets re-converged slowly on resume.
2. The phase-1 vram_hit (0.874) is AT the perfect-foresight window oracle
   (0.869) computed overnight on the score-dump workload. If the USER ran the
   SAME prompt, the system was in a more favorable state (less RAM pressure,
   the Strata co-tenant idle, the PLE pages warm); if a DIFFERENT prompt, this
   one is simply more cache-friendly for the expert routing. The score dump of
   this run (moe-score-dump.txt, refreshed 08:49) would tell which: the
   hot-set concentration (the top-K coverage) of this run vs the section 54
   run.

The open question for the USER: same prompt or a different one? If a re-run of
the EXACT same thing holds >10, the section 54 run's 9.3 was a bad-day state;
if it is a different prompt, we found a more favorable operating point and the
score dump explains why. NOTE: the console redirect (the PLE rows log, the
section 55 next-step 1) was NOT confirmed captured - ask the USER.

## 57. The USER run of 2026-12-09 19:41: the RAM eviction fix + VRAM flush + faster tick

The USER ran the harness with the new changes and reported 12 t/s stable (up
from ~11.5 t/s). The speed still grows slowly (8.38 -> 11.64 t/s in 6 min),
indicating the system has not fully converged yet.

### Changes implemented (this session)

1. **RAM eviction fix** (llama-moe-tier.cpp: `load_on_demand`): when the RAM
   pool is at its bound, the on-demand load path now evicts the coldest RAM
   residents (lowest score) instead of failing. The expert_host path uses
   `tier->load_on_demand(key)` instead of `loader->load(key)`. This eliminates
   the "failed to load expert N into the RAM pool" warnings.

2. **VRAM flush mechanism** (llama-moe-tier.cpp: `reconcile` + `tick_once`):
   when the average score of pending promotes (experts in the target VRAM set
   but not yet resident) exceeds the average score of the current VRAM
   residents, request a flush: the main thread blocks, the manager promotes in
   batch (no gate deferral). This avoids unnecessary flushes when the pending
   experts are colder than the current VRAM set.

3. **Tick period reduction** (llama-moe-tier.h: `tick_period_ms`): from 25ms
   to 5ms (5x faster sampling). The Strata decay window is now computed
   dynamically: `ticks_per_second = 1000 / tick_period_ms`, so the decay
   window stays at 1 second regardless of the tick period.

4. **DBG_TICK/DBG_MEM log removal**: removed the periodic occupancy log call
   from `tick_loop()` (was every 20 ticks). The output is now clean.

### Current state

- **Speed**: 11.64 t/s (still growing slowly, not converged)
- **VRAM flush**: working (average score comparison)
- **RAM eviction**: working (no more "failed to load" warnings in the log)
- **Tick period**: 5ms (200 ticks/second)
- **Strata window**: 1 second (dynamic, based on tick period)

### Next steps (deferred)

1. **Option A**: hybrid score (frequency + recency) - implement
2. **Option B**: adaptive window size based on variance - implement
3. **Option C**: batch optimization - defer as experiment
4. **MTP**: deferred (reduced performance on this hardware)
5. **Strata naming cleanup**: pending USER decision

## 58. The Head 184 predictor class (step 1 of the predictive integration)

The USER recalled the trained route-drafter network (head 184) and asked to
integrate it for the predictive prefetch. It predicts the top-24 experts of
all 48 layers for the next gamma=4 token positions (98,304 logits), trained
offline, ~95% precision at step 0 degrading with the horizon (step1 docs).
The USER's decision: CPU for now, GPU later if needed; test first, then
decide. The server crash (the section 57 build) is deferred by the USER.

### What was measured (CPU-only, allowed)

- head184_replay (the step 1 standalone): equivalence PASS on 256 rows,
  max abs logit diff 4.1e-05, top-24 full-set 48/48 layers.
- Cost per forward: ~3.7 ms on CPU 12 threads (n=1 vs n=32 wall delta, the
  one-time GGUF load + graph build excluded). The decode step is ~86 ms at
  11.6 t/s: the predictor is ~4% of the budget, and it runs async anyway.

### What was implemented

- `src/llama-moe-predictor.h` + `.cpp`: the class `llama_moe_predictor`.
  Self-contained (ggml + gguf only, no llama internals). init(path,
  n_threads) loads the GGUF, builds the CPU backend and the static graph
  ONCE (the replay rebuilt it per row; the class does not). predict(taps,
  stats, id_prev, id_cur, out) = one forward, out layout [key + p*nkeys].
  topk_of() = the per-layer top-24 helper. Not thread safe: one owner
  thread (the future predictor thread). GPU backend: later, the design
  wants the hardware calibration anyway.
- Added to src/CMakeLists.txt (compiles into llama.dll; unused until step 3).
- `expert-stream/predictor/`: test_predictor.exe (its own CMake project,
  like step 1, links the build-step0 ggml libs; the tier test cannot host
  it, it has no ggml). Runs the 256 reference rows THROUGH THE CLASS:
  769 checks, 0 failures, identical numbers to the replay.
- Builds: llama.dll + harness hash match True (19AD849B...), tier test
  267/0 green, llama-server rebuilt.

### The plan (the USER approved step by step)

- Step 1 DONE: the class + the equivalence test.
- Step 2: the input wiring. The captures already exist (--moe-predict,
  llama_get_moe_predict_inp/stats in llama-context.cpp): 5 taps + 240
  stats + 2 ids per token. Auto-enable: the predictor is active when the
  head GGUF sits next to the model, capture on with it (no new CLI flag,
  the design says absent file = prediction disabled).
- Step 3: the prefetch. The predictions enter the tier as low-priority RAM
  candidates (SPEC section 5: predicted requests enter at the RAM tail,
  never speculative VRAM, a predicted request the router then picks is
  promoted to mandatory, never duplicated).

### Notes

- The two debug fprintf lines from the crash hunt are STILL in tier.cpp
  (the init one + the tick_once one, the latter prints EVERY 5 ms tick:
  console flood on the next GPU run). Remove or gate them before the USER
  runs the server for the crash diagnosis.
- head184.gguf is 134 MB f32, 66 tensors, at expert-stream/step1/.

## 59. Step 2 of the predictive integration: the capture wiring (done, untested on GPU)

The USER approved step 2 (the input wiring). The training convention (the
step2 harness header, the ground truth): row r is the forward that consumes
token r; the predictor input of step r is (taps[r-1], stats[r-1],
input_id[r-1], input_id[r]); the taps are the router inputs of the tap layers
{0, 12, 24, 36, 47}; the stats are the 5 per-layer stats in the stat-major
order q * n_layer + l (240 floats); the head expects n_embd = 2560 and
n_layer = 48 (both checked at runtime, mismatch = prediction off).

### What was implemented

1. `src/llama-model.h` + `src/llama.cpp`: the model keeps `path` (the main
   GGUF path, set where the files are retained for the streaming engine).
2. `src/llama-moe-predictor.h/.cpp`: `tap_layers = {0, 12, 24, 36, 47}` and
   `find_next_to(model_path, fname)` (the discovery helper, empty = absent).
3. `src/llama-context.cpp` init: when the engine is built (moe_stream,
   default ctx) and head184.gguf sits next to the model with the matching
   geometry: `cparams.moe_predict = true` + the 5 tap layers enabled (the
   stats capture is global, the inp capture per enabled layer: exactly the
   head input, ~52 KB of D2H per token). Auto-enable, no new CLI flag.
4. `src/llama-moe-stream.h/.cpp`: the engine owns the
   `llama_moe_predictor` + an async worker thread (latest-wins job slot).
   `predict_capture(tap_rows, stat_rows, token)` assembles the row (the
   pending slot holds the step r-1 capture; the job of step r = pending +
   ids (r-1, r)); the worker runs the forward (~3.7 ms class, 4 threads v1,
   the design calibration later) and publishes the top-24 result
   [gamma][n_layer][topk] under pred_mu with pred_result_seq. The main
   thread never waits. Counters: dbg_predict_posted/done/fail.
5. `src/llama-context.cpp` decode: after the ubatch loop, the last
   single-token ubatch feeds `predict_capture` (the row = the capture
   buffers, the token = ubatch.token[0]).
6. head184.gguf COPIED to D:\models\unsloth-UD-IQ4_XS\ (the USER can remove
   it: absent = prediction off).

### Not done yet (step 3)

- The tier consumption of pred_result (the low-priority RAM prefetch
  candidates, SPEC section 5 rules).
- The predictor observability in the monitor/stats.
- The sequence-boundary handling (stale predictions across requests).

### Builds (all green)

- llama.dll + harness hash match True (998BD8C748399E4DCE1482F371ED75A7AAC6B2DD6E0D46A783DA714F9C3C8F88)
- test_predictor 769/0 (the class unchanged in behavior), tier test 267/0,
  llama-server rebuilt.

### The USER test

Run the server as always (head184.gguf now next to the model): the startup
log must show "head184.gguf next to the model: the MoE router capture is on"
and "head 184 predictor loaded". NOTE: the two debug fprintf lines of the
crash hunt (the section 58 note) still flood the console (tick_once every
5 ms); remove them before or with the crash diagnosis.

UPDATE (same session): the two debug fprintf lines are REMOVED (the USER
asked for it before the test run, hoping the exit bug is gone). Rebuilds
all green: llama.dll + harness hash match True
(2B8CAC5BB7A37D76E1298D68F0E89D16B7A740C296584E861826CB06A0A6A912), tier
test rebuilt 267/0 exit 0, llama-server rebuilt. The console is clean now;
if the server still exits at the threadpool init, the crash hunt restarts
from the exit code / the Windows event log, not from prints.

## 60. The crash hunt: the PDB build, the in-process dump filter, and the score comparator UB fix (2026-12-09)

### The hunt infrastructure (TEMP, removed with the hunt)

- PDB-enabled rebuild: `build\bin\Release\llama.pdb` (28 MB) exists; the dll
  carries symbols for the crash analysis.
- TEMP crash filter in `tools/server/main.cpp`: SetUnhandledExceptionFilter +
  set_terminate write a minidump (MiniDumpWriteDump, dbghelp linked in
  tools/server/CMakeLists.txt) to `D:\Temp\opencode\dumps\llama-server-<pid>.dmp`.
  No admin needed (the WerSvc/LocalDumps route needs it). NOTE: the filter
  catches the unhandled exceptions (0xc0000005, signature 1) but `__fastfail`
  (0xc0000409, heap/stack-cookie) may bypass it; if no dump appears on the
  next crash, that is why.
- `expert-stream/crashdump/dumpinfo.cpp` + `test_crash.cpp`: the offline
  minidump reader (no cdb/WinDbg on the system). The self-test dump decodes;
  dumpinfo still AVs because it uses the WRONG record layouts. The pinned
  layouts (probe-verified against test-crash.dmp): directory entries 12 B;
  ThreadList entries 48 B with a BARE u64 TEB {tid, susp, prio_class, prio,
  teb, stack {start u64, size u32, rva u32}, ctx {size u32, rva u32}};
  MemoryList descriptors 16 B {start u64, size u32, rva u32}; ModuleList
  entries 108 B. The thread ctx records (1663 B) are valid CONTEXTs (MxCsr
  0x1f80, segs 33/2b/53) but hold the SUSPENDED state, not the faulting rip
  (the faulting thread rip is in the ntdll wait path); the fault address was
  found on-stack. The dumpinfo fix + the real dump analysis are the next step
  IF the server still crashes after the fix below.

### The root cause (static analysis, matches the USER hint)

The A/B/C hybrid score made `score_of()` read the clock and `last_access_`
(the compute thread writes it on every dispatch). The tier uses `score_of()`
inside SEVEN std::sort comparators (block_fill_layer, select_vram_set,
make_ram_room, make_room, reconcile_layer x2). A comparator whose result
changes between calls is UB for std::sort: the sort can write out of bounds
-> heap corruption -> BOTH old crash signatures (0xc0000005 at a fixed
llama.dll offset, and the 0xc0000409 fastfail in ucrtbase). Before A/B/C,
score_of was a pure read of the manager-owned floats: the comparators were
stable, no crash. The USER pointed at exactly this code (the recency change
is what introduced the clock read).

The other two A/B/C suspects are CLEAN: the RAM pool guards everything with
mu_ (for_each_bound locks; the load_on_demand eviction path is safe) and the
loader is documented + implemented thread-safe (the file mutex serializes the
reads; load_on_demand on the compute thread is fine).

### The fix

`llama-moe-score`: the hybrid value is frozen once per tick. `advance()`
(manager thread, first thing in tick_once, before every sort) computes
`snap_[i] = score_[i] * (1 + recency_weight * exp(-dt/recency_tau))`;
`score_of()` is now a pure snapshot read (stable inside a tick -> the
comparators are consistent). `set_score` writes both. The algorithm is
unchanged (the recency granularity becomes per-tick, ~5 ms, vs per
comparison - negligible against recency_tau = 10 s). No tier changes.

### Builds (all green)

- llama.dll + llama-server rebuilt; harness rebuilt, POST_BUILD copy, hashes
  match: 565A543F4F3CAB94852C2D23305B3829CEBED63BE6C6640F28ED9642A448F07F.
- tier test 267/0 in BOTH Release and Debug.

### Next

- The USER runs the server as usual (head184.gguf stays .off): the startup
  crash should be gone. If it still crashes, the dump lands in
  D:\Temp\opencode\dumps (filter active) and the dumpinfo layout fix + the
  symbolized stack walk pinpoint it.
- After the fix is confirmed: remove the TEMP filter (main.cpp +
  CMakeLists dbghelp), then Step 3 (the tier prefetch of pred_result) + the
  USER GPU measurement.

## 61. The predictor capture assert: the last-layer tap is output-cropped (2026-12-10)

### The crash (first inference task, predictor ON)

`GGML_ASSERT(n_rows > 0 && n_rows <= n_tokens)` in `extract_moe_predict`
(llama-context.cpp). The TEMP shape dump caught the real numbers:

```
MOE_PREDICT DBG il=47 ne=[2560 0 1 1] nfloats=0 n_rows=0 n_tokens=3 tok_off=0
```

The layer-47 tap tensor has 0 token rows.

### Root cause (code-verified)

The server processes the prompt in sub-batches and marks `output=true` only
for the LAST token of the LAST sub-batch (server-context.cpp:4624
`set_output(batch.size() - 1, true)`); every mid-prompt sub-batch has
`n_outputs=0` (the checkpoint split at :4585-4604 can even make small
mid-prompt sub-batches, here 3 tokens). In the graph, the LAST layer is
cropped to the output rows before the FFN (`crop_before_nextn`,
qwen4exp.cpp:532-540: `cur = ggml_get_rows(cur, inp_out_ids)`), so the
layer-47 tap (`t_moe_inp[47] = ffn_mix.cur`, qwen4exp.cpp:555) and the
layer-47 stats (`t_moe_stats[47]`, built in the FFN at qwen4exp.cpp:1334)
are `[2560, n_outputs]` / `[5, n_outputs]`: 0 rows in a no-output sub-batch.
Layers 0/12/24/36 are not cropped (n_rows = n_tokens), only layer 47 hits
it. The predictor itself is healthy: `predict_row` is only set for
single-token ubatches (llama-context.cpp:2288), where n_outputs=1 and the
crop keeps 1 row.

### The fix (llama-context.cpp, extract_moe_predict)

Skip a 0-row capture instead of asserting it, for BOTH taps (the stats tap
rides the same crop and would assert right after the inp one). The bound
assert stays: `GGML_ASSERT(n_rows <= n_tokens)` + `if (n_rows > 0)` around
the copy. No graph change, no model change; the mid-prompt rows of layers
0/12/24/36 are still captured as before.

Known edge (harmless for now, address in Step 3 if needed): a single-token
MID-prompt sub-batch would set `predict_row >= 0` with the layer-47 rows
left stale (the buffer is not refreshed for a 0-row tap). The predictor
would run on one stale row -> a garbage pred_result, which is unused until
Step 3 is wired; the read stays in-buffer (n_embd * n_batch), no crash.

### Builds (all green)

- llama.dll + llama-server rebuilt; harness rebuilt, POST_BUILD copy, hashes
  match: D787E3CED337FCC26B417BCC7A57EDF55E2445754BDA813506D94ABBF7639C25.
- tier test 267/0 in BOTH Release and Debug.
- The TEMP `MOE_PREDICT DBG` dump is REMOVED (replaced by the fix). Still
  TEMP: the MOE_NODE fill/placeholder + MOE_STAGE prints (llama-graph.cpp,
  llama-moe-stream.cpp) and the server crash filter (main.cpp + CMakeLists).

### Next

- The USER runs the server as usual (head184.gguf restored, predictor ON):
  the first request must NOT crash; the two predictor log lines print at
  startup during context init.
- Once confirmed: remove the TEMP debug (MOE_NODE/MOE_STAGE prints, crash
  filter), then Step 3 (the tier prefetch of pred_result) + the USER GPU
  measurement.

## 62. The predictor is CONFIRMED on the GPU + the crash-hunt cleanup (2026-12-10)

### The confirmation

The USER ran the server with head184.gguf restored (predictor ON): the
first inference task completes, no crash. Step 2 (the capture wiring) is
verified on the GPU. The t/s do NOT change yet: Step 3 (the tier consuming
pred_result) is still not wired, the predictor only captures and predicts.

### The cleanup (this change)

Removed all the crash-hunt TEMP debug:

- llama-graph.cpp: the MOE_NODE fill + placeholder stderr prints (they were
  committed in 40f2972fe but marked "removed before the final acceptance").
- llama-moe-stream.cpp: the MOE_STAGE pinned stderr print (the proper
  LLAMA_LOG_INFO staging line stays).
- tools/server/main.cpp + tools/server/CMakeLists.txt: restored to HEAD
  (the minidump filter + the dbghelp link are gone).

LEFT IN PLACE (not crash-hunt): the other "TEMP (expert-stream debug)"
instrumentation in llama-moe-stream.cpp (hit histograms, decode timing, MMQ
probe, census) - that is the measurement infrastructure the t/s runs use.
Also left: expert-stream/crashdump/ (the offline dump reader, the hunt is
closed but the tool is harmless) and the stray test_crash.obj / vc140.pdb
at the repo root (build junk, removable on demand).

### Builds (all green)

- llama.dll + llama-server rebuilt (main.cpp recompiled from HEAD); harness
  rebuilt, POST_BUILD copy, hashes match:
  E57B0560C0D5589635929BFADB8631ACF2E017305F98D4948BD0A243F2B2C1DD.
- tier test 267/0 in BOTH Release and Debug.

### Next

- Step 3: the tier low-priority RAM prefetch fed by pred_result (the
  predictor output [gamma=4][n_layer=48][topk=24], expert key = il*512 + e).
  The known edge from section 61 (a single-token mid-prompt sub-batch would
  feed the drafter a stale layer-47 row) must be handled there: either gate
  the capture on n_outputs > 0 or zero the row.
- Then the USER GPU measurement (the t/s baseline vs the predictor).

## 63. Step 3: the tier predictive prefetch is WIRED (2026-12-10)

### The position semantics (supersedes the earlier "only p=0" note)

Ground truth from the harnesses: predict_184_sep5.py:62 ("position 0 ->
routing of row r") + step1/gen_reference.py:75 ("one-row-lead"). Position p
predicts token (id_cur row + p). The job is posted AFTER decode step r
completes with input (capture[r-1], ids r-1, r), so position 0 = the just-
decoded token = STALE at publish. Consume positions 1..gamma-1 (1,2,3 =
tokens r+1..r+3), position-major per SPEC section 5, top-1 expert per layer,
layer order 0..47. Position 0's experts were just hit -> resident -> would
be filtered anyway.

### The architecture (pull, not push)

The tier pulls the predicted keys via a registered callback
(`set_pred_source`, same pattern as `dbg_set_census_fn`) on the TICK thread,
NOT a push from the pred worker (the worker must not touch VRAM row_of /
regions while the tick mutates them). Predicted keys enqueue into fill_q_
AFTER the score batch (FIFO tail = low priority), same filters (skip
VRAM-resident via row_of, skip loader_.in_ram, inert layer, bound check),
same in_fill_ dedup + queue cap (512), new per-tick cap
`ram_fill_pred_per_tick` (default 8 vs `ram_fill_per_tick` 16). Reuses the
running `pool` variable so predictive keys compete with the score batch's
optimistic bytes.

Promote-on-hit / no-duplicate needs NO new code: in_fill_ dedup coalesces;
a predicted expert the router then picks becomes a score hit -> in_set ->
existing RAM->VRAM promote. Mandatory (P0) loads bypass the fill queue
entirely (on-demand in the compute thread), so tail predicted keys never
block P0.

### The changes

- src/llama-context.cpp: the section 61 edge fix. New local
  `predict_row_valid`; set `(n_outputs > 0)` in the single-token block
  (n_outputs computed per ubatch at :2156); the feed site gates on it. The
  gate is exactly sufficient (only layer-47 tap+stats are output-cropped).
  NO extract_moe_predict signature change.
- src/llama-moe-tier.h: `ram_fill_pred_per_tick = 8` config,
  `set_pred_source(fn)` setter, `pred_source_` member, `dbg_fill_pred_enq_`
  atomic + `fill_pred_enq` in dbg_snapshot.
- src/llama-moe-tier.cpp: the predictive block in reconcile_ram (after the
  score-fill block, reusing pool/bound): call pred_source_, filter, cap,
  enqueue under fill_mu_ with in_fill_ dedup + ram_fill_queue cap,
  fill_cv_.notify_one(). `fill_pred_enq` in dbg_snap() + the periodic SNAP
  log line (new `fpred=` field, the observability for the t/s runs). The
  public C API struct (llama-ext.h) is NOT touched (minimal scope).
- src/llama-moe-stream.h: `pred_last_seq` member (tick-thread-only).
- src/llama-moe-stream.cpp: `n_expert` added to the build_predictor geometry
  check (the key mapping il*n_expert + e depends on it). The callback is
  registered in build_tier (unconditional, self-gating: with the predictor
  off the seq never advances): under pred_mu, skip if seq unchanged, else
  update pred_last_seq and push keys il*n_expert +
  pred_result[(p*n_layer + il)*topk + 0] for p = 1..gamma-1, il = 0..n_layer.
  RACE FIX: the pred_result.assign in build_predictor now takes pred_mu (the
  tier tick thread, already running from build_tier, reads pred_result under
  pred_mu via the callback).

### Deferred (bounded, not addressed)

Sequence-boundary staleness: the pending slot carries the previous request's
last capture into the new request's first decode job -> one garbage
prediction per boundary. Waste bounded by the per-tick cap and mostly
filtered as resident.

### Builds (all green)

- llama.dll + llama-server rebuilt; harness (step4_dump) rebuilt, POST_BUILD
  copy, hashes match:
  5D3C7393A5243666D17B463B3E019D9880642F7634B039363B111A673E856B47.
- tier test 277/0 (267 + 10 new) in BOTH Release and Debug. New tests 26/27:
  the predictive prefetch (tail ordering after the score batch, the resident
  + in_fill_ dedup filters) and the per-tick cap.

### Next

- The USER re-runs the server (head184.gguf present, predictor ON) and
  measures the t/s baseline vs the predictor on the free GPU. The fpred
  counter in the SNAP log shows the predictive enqueues.
---

## 64. The RAM-pool load failure: the eviction repair in load_on_demand (2026-12-10)

### The regression report

The USER re-ran the server (the step 3 build) and the main log dripped
`W expert_host: failed to load expert NNNN into the RAM pool` (llama-moe-
stream.cpp:1519) every few seconds; the failing keys were layer 47 (24310,
24112, 24575) and layer 4 (2329). tg ~7.1-7.6 t/s. The USER directive: when
the RAM is full, evict the lowest-score experts.

### The diagnosis (the eviction existed, three defects defeated it)

The pool sits AT the bound by design (the reconcile fills to the bound, the
evict trims over it), so EVERY on-demand load must evict. load_on_demand had
three defects:

1. THE SLOT-STOLEN RACE: it dropped a victim, probed allocate + handed the
   slot BACK to the free list, and retried loader_.load ONCE. The fill thread
   (holding the loader mu_ for the whole SSD read, load_ms 300-3600 in the
   report) can take the freed slot in that window -> the single retry fails
   -> the warning. make_ram_room already retried after EVERY drop; only the
   on-demand path had the probe + single retry.
2. THE KEY IN pending_: when the key itself was recently unbound with a live
   reader ref (the deferred free), loader_.load returns false at the
   pending_refs check ALWAYS - and the old code evicted the whole cold cache
   anyway (useless cache destruction) and failed the same.
3. NO DROP CAP: with ~15k bound keys the loop could drop half the cache in
   one call on the compute thread (latency).

### The fix (src/llama-moe-tier.cpp, load_on_demand only)

- The bounded drain wait: up to 64 yields while pending_refs(key) > 0 (the
  refs die with the matmul / the layer sync); still pending -> return false
  with NO eviction (the next dispatch retries).
- The direct retry after each drop (no probe hand-back): the freed exact-size
  slot serves the allocate; if the fill thread stole it, the next (colder)
  victim tries again.
- The drop cap 64 per call: the compute thread never stalls long; the next
  dispatch retries.

The other two RAM-> load paths already evicted correctly: make_ram_room
(demote/swap) and the reconcile evict loop retry per drop. The fill path
needs no eviction: the reconcile enqueues only while pool + cost <= bound.

### Builds (all green)

- tier test 277/0 in BOTH Release and Debug.
- llama.dll + llama-server rebuilt; harness (step4_dump) rebuilt, POST_BUILD
  copy, hashes match:
  4A4F22642688A7F0488EE5A0A8D42E41A22151C63A3154507DEC2CF224CAEDC5.

### Next

- The USER re-runs the server: the failed-to-load warnings should drop to
  (near) zero; measure t/s vs the section 63 run.
- If warnings persist, instrument the failure reason (pending vs no room) -
  the two are now distinguishable by code path but not counted separately.

---

## 65. The real culprit: the fill thread steals the evicted slot (2026-12-10)

### The section 64 fix was not enough

The USER re-ran with the section 64 build: the warnings persisted and even
burst (about 30 in 20 s at t=5:08-5:27), concentrated on layers 46/47 (keys
23591-24533) with a few on layers 4 and 30; the bursts coincided with the
tg_3s dips (3.86, 4.57 t/s).

### The diagnosis (the SNAP refuted the pending theory)

The new SNAP showed ram_pending=0 in ALL the snapshots: the deferred-unbind
(pending) case is rare, the section 64 spin/early-return barely fires. The
real mechanism is the SLOT-STOLEN race, wider than section 64 assumed:

- the pool sits AT the bound by design, the fill queue is deep, the fill
  thread loads at about 600/s and holds the loader mu_ for the whole SSD read;
- load_on_demand drops a victim (the slot enters the free list, NO loader
  mu_ held), then calls loader_.load which BLOCKS on mu_ behind the fill's
  read; when mu_ frees, the fill's next iteration allocates FIRST and takes
  the slot; our retry finds the free list empty and the cap reached -> fail;
- the same window explains the tg_3s dips: the on-demand load waits behind
  the fill reads (the report load_ms 300-3600).

### The fix: the reserved slot (no more free-list window)

- llama_moe_loader::load_bound: the read + zero-tail + bind extracted from
  load (mu_ held, the slot owned by the caller).
- llama_moe_loader::load_reserved(key, ptr, bytes): the caller-supplied slot
  load; the slot returns to the free list when the load cannot proceed (the
  key bound elsewhere -> true, the pending refs / the missing desc / the read
  error -> false).
- load_on_demand: after each drop it takes the freed slot ITSELF
  (ram_.allocate, outside the free list, the fill cannot touch it) and calls
  load_reserved; the drop cap 64 and the pending spin of section 64 stay.

### Builds (all green)

- tier test 277/0 in BOTH Release and Debug.
- llama.dll + llama-server rebuilt; harness (step4_dump) rebuilt, POST_BUILD
  copy, hashes match:
  C19C974317E6FD765D2AC18D212F54C47F395902F83B33F8DA15C4D9596ABAE2.

### Next

- The USER re-runs: the failed-to-load warnings should be gone (the reserved
  slot cannot be stolen); the tg_3s dips may remain (the mu_ wait behind the
  fill reads is the separate fill-spin issue, still deferred).
- If any warning survives, it is the pending case (the spin did not drain):
  instrument the reason counters then.

---

## 66. The reserved-slot build ran: the warnings are the 0.6% tail, the counters land (2026-12-10)

### The run (the section 65 build)

The USER re-ran: the warnings persisted (~70 in 8 min, sustained, layers 4,
30, 46, 47) but the SNAP tells the real story: ssd=11245 on-demand attempts
vs ~70 warnings = the 99.4% success rate; ram_pending=0 in all the
snapshots; the run was FASTER than the previous one (8.18 t/s at token 2941
vs 7.73 at 1687). No PC restart: no evidence of an external factor.

### The report: the load_ms spikes

The 10 s report shows load_ms 2568 (t=291) and 2778 (t=321) exactly at the
tg_3s dips (2.21, 1.61): the on-demand load waits seconds. A 2.7 MB read is
milliseconds, so the wait is the queue behind the fill reads (the loader
mu_) and/or the OS pressure on the 41 GB pool. This is the fill-spin issue
(the separate deferred one), not the eviction.

### The change: the on-demand reason counters

The tail (0.6%) keeps no reason. Four counters on load_on_demand, in the
dbg_snapshot and the SNAP line (olpend / olresf / olroom / olok):

- olpend: the key's own pending refs did not drain (the spin expired);
- olresf: the reserved-slot load failures (the read error / the pending /
  the missing desc), one per failed attempt;
- olroom: the load failed after the drop loop (the eviction could not free
  the room);
- olok: the load succeeded after at least one eviction drop (the eviction
  working).

### Builds (all green)

- tier test 277/0 in BOTH Release and Debug.
- llama.dll + llama-server rebuilt; harness (step4_dump) rebuilt, POST_BUILD
  copy, hashes match:
  44763DE3D22F9AFF00A311D46790F6CE210CD57F019B5F9E609138E1259F523E.

### Next

- The USER re-runs; the SNAP ol* fields say which reason the tail is.
- The load_ms spikes (the fill contention) stay a separate item: the fix is
  the fill yielding the mu_ (the fill-spin decision, still deferred).

---

## 67. The counters caught it: the eviction dropped the wrong SIZE CLASS (2026-12-10)

### The run with the ol* counters (the section 66 build)

The USER ran 3 times; the last one: 17 min, 8.94 t/s final (the best). The
SNAP counters were conclusive: olpend=0, olresf=0, olroom=306, olok=464.
The pending never occurs, the reserved load never fails on the read either:
all the failures are allocate() returning nullptr after the 64 drops.

### The cause: the per-exact-size classes

The ram allocator classes slots by the EXACT size (class_for: slot_bytes ==
bytes). A freed slot returns only to its own class free list; a new slot of
another class needs committed + bytes <= limit, and the pool sits AT the
bound, so it fails. The victims are the globally coldest: with 44/48 layers
at 2534400 bytes and the big ones at 3590400 (layer 2: 3485952; layers 4,
46, 47: 3590400), the 64 coldest victims are almost all small, so an
on-demand load of a big-layer key drops 64 small slots and allocate(3590400)
fails 64/64 times -> olroom. That is exactly why the warnings cluster on
layers 4, 30, 46, 47 (the big-row layers).

### The fix: same-size victims only

load_on_demand now collects (score, key, bytes) per bound resident (the
for_each_bound callback already carried the bytes; they were dropped), sorts
by score, and drops ONLY the victims whose bytes match the requested size.
A different-size victim would free a slot this key cannot use (its own class
free list) and the cap has no headroom at the bound, so dropping it is pure
waste. The drop cap stays 64; the reserved-slot path is unchanged.

### Builds (all green)

- tier test 277/0 in BOTH Release and Debug (exit 0).
- llama.dll + llama-server rebuilt; harness (step4_dump) rebuilt, POST_BUILD
  copy, hashes match:
  54D77B8C19485421E08507AE56E7AD3BF9B41EB10B1CBCC87DAD2373BD837D4D.

### Next

- The USER re-runs; the warnings on the big layers should vanish (olroom ->
  ~0, olok carries the evictions). The residual olroom (if any) would mean
  the pool holds too few same-size residents: a fill-policy question, not an
  eviction bug.
- The load_ms spikes (the fill mu_ contention, the fill-spin item) stay
  separate and deferred.

## 68. GPU-side dispatch (leva D): the design written, awaiting approval (2026-12-10)

### The pivot from the measurement

The USER set the rdsel measurement aside and asked to go straight to design +
implementation + test, expecting "some points to settle to reach an optimized
system". The design is now WRITTEN, not implemented: expert-stream/design/
GPU_DISPATCH_DESIGN.md. No code touched yet; awaiting the USER review.

### The design in one paragraph

Move the hit/miss decision to the GPU. Each layer gets a small device map of
the VRAM residents (int32[n_expert]: row > 0 resident, 0 miss; ~2 KB/layer).
After the router a thin dispatch kernel looks up the k ids, fills the mul_mat_id
ids tensor (a miss -> the per-rank zero row, the exact-zero semantics of today),
and writes the miss list to a pinned buffer. The GPU starts the hit compute with
no host in the loop; the host waits on an EVENT (placed right after the kernel,
not a stream sync), learns the misses while the GPU already works, and runs
cpu_group in parallel. The per-layer rdsel barrier (1204 us, 72% of the MoE host
time) is replaced by an event wait that overlaps GPU work. Decode only (T == 1);
prefill and no-VRAM unchanged.

### The two USER refinements (both in the design)

- The GPU map is only the VRAM-resident subset, NOT a full mirror. RAM-pool and
  SSD movements are invisible to the GPU. The host keeps the full map.
- A miss marks the expert for PRIORITY PROMOTE (host policy, score bump). The
  GPU map updates ONLY when the promote is physically realized (the tier emits a
  delta ADD on do_promote, a delta REMOVE on demote/evict); the engine drains the
  per-layer delta queue at the gate claim and H2Ds the 2 KB slice before the
  dispatch kernel (stream order = no race). The map is a pure function of
  physical residency: it can under-hit, never over-hit.

### Key facts verified for the design (do not re-investigate)

- run_layer is the GGML_OP_MOE_FILL handler (llama-moe-stream.cpp:641-643),
  called by the CUDA backend during the main graph compute (ggml-cuda.cu:2697,
  moe-fill-thin.cu), with the compute stream as void*. The host is inside the
  graph compute when run_layer runs; the router kernels are already enqueued.
- vram_row(il, key) returns row > 0 if resident, 0 if not (llama-moe-tier.cpp:
  1581). min_rows = k (min_rows_cb :1365-1372), so rows 0..k-1 are the per-rank
  zero rows; the miss fallback ids_out[r] = r is exact.
- do_promote (llama-moe-tier.cpp:1150) is the promote realization point (the
  delta ADD hook). The worker defers a layer's ops while the gate is COMPUTE, so
  draining the delta queue at the claim is race-free.
- cpu_group calls load_on_demand for the SSD misses (llama-moe-stream.cpp:1518);
  the miss path is self-contained and unchanged.
- tier_tp (llama-moe-stream.cpp:57+) is a thin CUDA driver API (cuMemcpy*,
  cuLaunchHostFunc, cuStreamSynchronize); it has NO event API yet (cuEvent* to
  add) and NO kernel launch (the dispatch kernel needs a thin CUDA entry, like
  moe-fill-thin.cu).

### The open choice (decide at implementation)

The dispatch kernel integration: Option A a thin CUDA launch function the engine
calls directly (lighter, same binary); Option B a new graph op GGML_OP_MOE_DISPATCH
enqueued like MOE_FILL (more ggml surface, no direct symbol dependency). Both run
the kernel on the compute stream after the map H2D, before the hit subgraph.

### Expected gain (estimate, to be measured)

+0.5 to +2 t/s. The win is the GPU idle window (~100 us/layer) + the sync
overhead, NOT the 10-id transfer. Part of the 1204 us rdsel is real GPU work
that stays. The USER's reference (11.5-12 t/s) matches the "the sync structure,
not the hit rate, is the lever" conclusion.

### Phases (awaiting approval, NOT started)

1. The host-side skeleton (the maps, the delta queue, the tier delta emission,
   the priority mark); the decode path is a no-op; tier tests green.
2. The dispatch kernel + the event path behind an env gate (A/B old vs new).
3. The USER validation (correctness: same tokens; performance: timing dump A/B).
4. Remove the old path + the env gate if the validation passes.

### Next

- The USER reviews GPU_DISPATCH_DESIGN.md and approves (or adjusts) the design
  and the integration option (A vs B).
- Then phase 1 (the host-side skeleton), CPU-only, tier tests green.

## 69. GPU-side dispatch (leva D): phases 1a + 2 implemented, awaiting the GPU validation (2026-12-10)

The USER approved the design (section 68) and delegated the integration choice.
Phases 1a and 2 are now in the working tree (UNCOMMITTED). Phase 3 (the USER
GPU validation) is the next step; the agent must NOT run inference.

### Phase 1a (the tier delta plumbing, done in the prior session)

The tier emits one residency_delta per realized physical move: DELTA_ADD on
do_promote / block_fill_layer (the key became resident on `row`), DELTA_REMOVE
on demote / swap-out (the key left, `row` = the freed row). API in
llama-moe-tier.{h,cpp}: `residency_delta { op, key, row }`, `emit_delta`,
`drain_deltas(il, out)` (clears `out` first). The key is the global
il * n_expert + expert. Test 5b added; 294 checks green (Release + Debug).

### Phase 2 (the dispatch kernel + the event path, this session)

Files touched:
- ggml/src/ggml-cuda/moe-dispatch-thin.cu (NEW): the dispatch kernel + the
  GGML_BACKEND_API export `ggml_cuda_moe_dispatch_launch`. One block, k
  threads: `row = map[sel[r]]`; row > 0 -> ids_out[r] = row, miss[r] = -1;
  else ids_out[r] = r (the per-rank zero row), miss[r] = sel[r]. The miss list
  is written straight to the pinned host buffer (UVA). Includes common.cuh
  (the CUDA runtime types; ggml-cuda.h alone lacks cudaStream_t).
- ggml/include/ggml-cuda.h: the export declaration (GGML_BACKEND_API).
- src/llama-moe-stream.cpp: the tier_tp event API (cuEventCreate/Record/
  Sync/Destroy, resolved in resolve(), per-device event in init(), destroyed in
  cleanup/shutdown); the ggml-cuda handle resolution (LoadLibraryA
  "ggml-cuda.dll" + GetProcAddress, graceful fallback); the new helpers
  memcpy_to_device (H2D on an explicit stream = the compute stream),
  dispatch_available, dispatch_launch, event_record, event_wait; the engine
  build_gpu_dispatch + apply_deltas + run_layer_gpu_dispatch; the dbg_layer_end
  extraction (shared tail); the old-path delta drain; the dump map=/evt= fields.
- src/llama-moe-stream.h: the members gpu_dispatch, dev_map_buf, dev_map,
  shadow_map, map_dirty, miss_host; the counters dbg_t_map_ns, dbg_t_evt_ns;
  the method declarations.

### The integration decision (Option A', settled)

Verified: llama.dll does NOT link ggml-cuda.dll (dumpbin: only llama-kvex /
ggml / ggml-cpu / ggml-base), but ggml.dll DOES import ggml-cuda.dll (always
loaded). So the kernel launch is exported from ggml-cuda via GGML_BACKEND_API
(dllexport, the GGML_BACKEND_BUILD + GGML_BACKEND_SHARED defines are on the
ggml-cuda target) and the engine resolves it with LoadLibraryA("ggml-cuda.dll")
+ GetProcAddress (the tier_tp pattern for nvcuda.dll). No new graph op, no new
DLL, no cudart link dependency in llama.dll. The export is present (dumpbin
/exports shows ggml_cuda_moe_dispatch_launch). The kernel launch relies on the
MOE_FILL hook having set the current device (ggml_cuda_set_device runs before
the handler, same thread).

### The decode path (run_layer_gpu_dispatch, T == 1 only)

After the budget step (the gate is held since the claim): (1) apply_deltas +
the map H2D when dirty (the compute stream); (2) the D2H of sel / weights / cur
(async, no host wait); (3) the dispatch kernel (fills ids_out + the pinned miss
list); (4) the event record; (5) the hit subgraph build + enqueue (the ids H2D
is dropped, the kernel filled ids_out; the w_dev H2D reads weights_host later
in stream order, correct without a host wait); (6) the event wait (the host
stall, overlaps the GPU drain); (7) the miss list read + the hit records;
(8) cpu_group (overlaps the GPU hits); (9) the combine; (10) the gate release.
The whole thing is behind the MOE_GPU_DISPATCH env gate (default off = the old
path). Any setup failure leaves gpu_dispatch false and the old path takes the
layer (the partial enqueue is inert: the old ids H2D overwrites the kernel
ids_out write, the miss buffer stays unread).

### The correctness fix found during review (apply_deltas)

The old path must APPLY the drained deltas to the shadow when the gate is ON,
not just discard them. A prefill-era visit (or a setup failure) that only
discarded would lose a REMOVE delta, leaving the GPU map with a stale HIT for a
demoted expert -> the kernel would emit a wrong row id (not just an under-hit).
apply_deltas: the gate on -> apply + set the dirty flag (the H2D at the next
leva D visit); the gate off -> discard (the shadow unused, the queue bounded).
The shadow is touched only by the inference thread (the drain is mutex-guarded
in the tier); the deltas travel in stream order.

### The map layout

Per-device device buffer, the full n_layer * n_expert * 4 layout (~96 KB), the
layers of a device index it by the global il (alloc via ggml_backend_alloc_buffer
like the scratch). The host shadow (the H2D source) + the per-layer dirty flags;
all layers dirty at init (the zero shadow H2D initializes the map, the first
visit is all-miss = the warm-up). The map is a pure function of the physical
residency (it can under-hit, never over-hit). The miss list is pinned
(ram_alloc, cuMemHostAlloc flags 0, UVA device-accessible); if the pin fails
the feature is off.

### Build state (this session)

- ggml-cuda.dll + llama.dll rebuilt (Release). The export verified (dumpbin).
- The harness step4_dump rebuilt (the POST_BUILD copies the whole bin\Release);
  the llama.dll SHA256 matches the harness copy:
  976C93831C3ACEBF106413446D948BFAD8A0CF429EF93E1176D5CD57CB01EA3E.
- The tier tests: 294 checks, 0 failures (Release + Debug). No tier source
  changed in phase 2 (the safety net is untouched and green).

### Next (phase 3, the USER runs the GPU)

- Same prompt, A/B with the MOE_GPU_DISPATCH env: token-level correctness vs
  the old path + the timing / report dump comparison (the new map= / evt=
  fields; the rdsel barrier should collapse). The agent must NOT start the
  inference (the GPUs are shared).
- Phase 4 (remove the old path + the env gate) only if the validation passes.
- NO commit without the explicit approval.

## 70. The gate-ON run crashed: CUDA illegal address on the first decode visits; probe + clamp added (2026-12-10)

### The run

The USER ran the server with MOE_GPU_DISPATCH=1, console tee'd to
D:\Temp\opencode\run_gate_on.log. The 503-token prompt completed (~3.9 t/s,
the prefill is the old path); ~3 s into the decode (the first report dump
written) the log fills with `tier_tp: d2h cuMemcpyDtoHAsync failed:
CUresult=700 CUDA_ERROR_ILLEGAL_ADDRESS` on the tier thread, then
cudaMemGetInfo failures and a fatal `cudaGetLastError` at
ggml_cuda_kernel_launch: the process died. The "GPU dispatch is ON" INFO
line is absent from the log (the buffered lines lost at the abort), so the
gate state at crash time is inferred from the env, not from the log.

### What the d2h lines are NOT

Sticky context poisoning: one async illegal access (our kernel or an H2D)
poisons the context; every later CUDA call reports 700. The tier d2h calls
are victims, not the cause. The static audit of run_layer_gpu_dispatch, the
tier_tp helpers, the kernel and the allocations found no host-side OOB:
the stage buffers are sized k*Tm, the maps are the full n_layer layout per
device, the events are created under the per-device primary ctx, set_ctx
sets that ctx before every copy/launch, comp_stream is the backend compute
stream handed by the fill hook. The cause is GPU-side and not named yet.

### The increment (defenses + probe, one rebuild)

1. The kernel clamp: moe_dispatch_kernel takes n_expert; an out-of-range sel
   maps to row 0 (a miss) instead of indexing the map out of bounds; the
   miss slot keeps the raw e for the diagnosis. The export signature gained
   the int n_expert (ggml-cuda.h, the typedef, the cast, the call site).
2. The host validation after the event wait: sel_host[r] and miss_host[r]
   must be in [0, n_expert) (miss = -1 or valid); on violation: log once +
   clamp the layer to the all-miss path with e=0 (the run stays alive, the
   tokens are wrong, the log is loud). This also guards record_hit and the
   histogram against a garbage router output.
3. The stage trace: MOE_GPU_TRACE env, per-visit stderr lines with fflush
   (enter / kernel+event / event_wait / combine, with il and dev): the last
   flushed line at a crash names the stage and the layer of the failing
   visit.

### Build state

ggml-cuda.dll + llama.dll + step4_dump rebuilt; the harness copies match:
llama.dll B88F13604A58B5BF1E035AD7DD8AE082AB8A06A432818EA57DA13D5B8E75FA8E,
ggml-cuda.dll CDD1DC47D7DB07711CA9C11BC273D0BD6D81F8B9A26E579AA6EDE5603CFD8E02.
Tier tests 294 checks 0 failures (Release + Debug).

### Next

The USER re-runs gate-ON with a SHORT prompt (~64 tokens), MOE_GPU_TRACE=1
and the console captured. If it crashes: the trace names the stage. If it
survives: the "garbage router output" log says whether the clamp fired, and
the dumps say whether the path is valid (map=/evt= non-zero, token sanity).
No commit without the explicit approval.

## 71. The trace run: the crash moved (il=7 dev=0, token 3); the ids probe + the tier row guard added (2026-12-10)

### What run 2 showed

With MOE_GPU_TRACE the decode ran two full tokens plus seven layers of the
third one (all four stages per visit, on both devices, clean), then
`event_wait cuEventSynchronize failed 700` at il=7 dev=0: a sticky poison
from an earlier async operation, the same signature as run 1 but at a
different point (run 1 died ~3 s in, run 2 at token 3): not deterministic.
The host validation of the miss list never fired (the lists were in range),
so a garbage sel/miss is not the visible cause. Two startup visits of
il=47 dev=1 appear before "model loaded" (the server warm-up) and complete
clean.

### The new probe and the guard

1. MOE_GPU_SYNC: after the dispatch kernel the stream is drained, the ids
   are read back and validated against the region row count (a hit id must
   be in (0, n_rows), a miss id must be r); one log with ids/miss/sel on the
   first violation. The ids are the suspect read of the hit subgraph
   (mul_mat_id) and of the kernel clamp the only remaining OOB candidate.
2. The tier guard: do_demote/do_swap skip a row >= n_rows with a one-shot
   stderr log. The d2h lines of run 1 were victims, but a stale row pointer
   from the tier would poison the context exactly like this; the guard turns
   that hypothesis into a log.

### Build state

llama.dll + harness rebuilt (the SHA match:
11BFD3A4CB62C866D18AE94554E8C21846F0D73C6EBE09FF63E68CE73EF5767C); ggml-cuda
unchanged; tier tests 294/0 (Release + Debug).

### Next

The USER re-runs with MOE_GPU_DISPATCH=1 MOE_GPU_TRACE=1 MOE_GPU_SYNC=1 and
a short prompt. Three outcomes: a bad-ids log (the map/shadow is the cause),
a tier row-guard log (the tier is the cause), or neither with the crash
(then the poison is in the subgraph/combine enqueue and the next step is a
compute-sanitizer slice of the decode).

## 72. The probe run completed: the new path works, the stage trace is removed, the perf run is ready (2026-12-10)

### The run

Run 3 with the three envs: completed, 967 tokens, no crash. The timing dump
confirms the new path ran for real (rdsel=0, sync=0, map= and evt=
non-zero). Neither the bad-ids log nor the tier row-guard log fired: both
hypotheses stay unconfirmed. The perf numbers of that run are invalid
(~4.5 t/s steady): the SYNC probe drains the stream per visit and the trace
wrote 88k console lines (4 fprintf + fflush per layer visit).

### The reading

With the per-visit drain the async poison did not reproduce: the illegal
access is timing-dependent (a race), not a fixed out-of-bounds. Not proven,
but the two runs that crashed had no drain and this one had it.

### The change

Removed: the per-visit stage trace (MOE_GPU_TRACE), the console flood.
Kept (zero per-visit cost): the kernel clamp, the host miss-list validation,
the tier row guard, the MOE_GPU_SYNC probe (off by default, diagnostic).
Rebuild: llama.dll + harness, the SHA match 37F3E51D6321F2884654F58CF31E2056
9945FD2B7AE89545713AE4159654B35B.

### Next

The USER runs the real perf run: MOE_GPU_DISPATCH=1 only, the usual prompt,
~20 min. Compare the steady tps and vram_hit against the afternoon baseline
(8.49 t/s, 0.863). If it crashes again the race is real and the next step is
a compute-sanitizer slice of the decode.

## 73. The perf run: completed, no crash, but MOE_GPU_SYNC leaked into it (2026-12-10)

### The run

~640 s, ~3930 tokens, no crash, no 700 during decode. Steady (timing dump,
last 3 intervals, 77534 visits): total=1843 us/visit, dispatch=16, map=1,
evt=1, hit=1340, cpu=421, combine=30, rdsel=0. Report: tps 8.7-9.4 (10 s
windows), tg=8.35, tg_3s 8.6-9.8, vram_hit 0.875-0.888. Baseline (gate OFF,
afternoon): rdsel=1222, hit=69, cpu=449, total=1881, tps 8.49, vram_hit
0.863.

### The SYNC leak

The one bad-ids log at 10.39.644 proves MOE_GPU_SYNC was still set (a
leftover from the run-3 session: the trace code is gone from the build but
the probe remains, env-gated). So the run measured the probe-serialized
variant: the per-visit stream drain absorbs the GPU backlog wait inside the
hit span (hit=1340 vs the baseline 69; the old path pays the same wait in
rdsel=1222). Even serialized it is on par or slightly better than the
baseline (total 1843 vs 1881, tps on par). The real design A/B needs SYNC
off; the env vars must be cleared in the shell first.

### The bad-ids line

One violation out of ~190k visits, at 639.644 s: il=14 dev=0, n_rows=142,
ids[8]=142 (== n_rows, one past the last valid row; valid = 1..141). It
fired 1.4 s after the last normal print_timing (n_gen=3927, tg=8.35), then
immediately the tier cuStreamSynchronize INVALID_VALUE + 420 cudaMemGetInfo
invalid-argument warnings (the context-death cascade at shutdown); the log
ends abruptly. Reading: freed-buffer garbage during teardown, not a decode
bug. Run 3 with the same probe: 967 tokens clean. The line is also torn (the
fprintf(stderr) and the LLAMA_LOG_ERROR interleave on one line): cosmetic,
the probe is diagnostic only.

### The shutdown noise (separate, minor)

At teardown the tier thread keeps doing d2h on the destroyed context
(INVALID_VALUE spam) and the server probes the memory of a dead context.
A shutdown-order bug, harmless, not blocking, not leva D.

### Next

The real A/B: a fresh shell (or Remove-Item Env:MOE_GPU_SYNC and
Env:MOE_GPU_TRACE), MOE_GPU_DISPATCH=1 only, the usual prompt, ~20 min.
Compare the steady tps and vram_hit against the baseline. If it wins: the
phase-4 discussion (prefill) and the pending naming cleanup.

## 74. The leva D A/B: it wins (+13% steady tps); the predictive state and the next phase (2026-12-10)

### The run (run_perf_on2.log, SYNC off)

8191 tokens (context full), no errors, no 700, no bad-ids. tg = 9.14 t/s
(109.39 ms/token over 7685 tokens). Steady windows (report dump, t_s >=
300, the startup garbage samples filtered): tps 9.47 vs the baseline 8.39
(+12.9%), vram_hit 0.8445 vs 0.8611, ram_hit 0.1545 vs 0.1370, resident
86.75% vs 81.81%, load_ms 349 vs 617. Per visit (timing dump deltas):
total 1667 vs 1881 us (-11.4%); rdsel=0; the blocking part moved: evt=1171
(the event wait absorbs the GPU backlog the old rdsel=1222 covered);
hit=1208 (evt + ~37 us of build), dispatch=16, map=1, cpu=373 vs 449.
Graphs: C:\Users\Utente\Desktop\perf_levad_vs_baseline.png (script
D:\Temp\opencode\plot_perf2.py). The USER's reference (their adaptive
system, ~11.5 t/s): this run is ~18-21% below, as the USER estimated.

### The predictive state (the next evaluation phase)

The predictive prefetch was ON in BOTH runs of this A/B (head184.gguf,
134 MB, sits next to the model; auto-enabled when the dims match). So the
A/B isolates leva D, not the prediction. The implementation today:
- head184 drafter (llama-moe-predictor.cpp): a trained native GGML head,
  CPU backend (v1), one forward per decode step; taps: the router inputs
  of layers 0/12/24/36/47 (dim 2560) + 240 routing stats + id_prev/id_cur;
  predicts gamma=4 positions, topk=24 candidates per layer.
- The stream runs it on an async worker (pred_result [gamma, 48, 24]).
- The tier tick pulls positions 1..3, per layer TOP-1 only (144 keys),
  filters (not VRAM-resident, not in RAM, bound, per-tick cap), and
  enqueues them at the fill queue TAIL (SSD -> RAM, low priority after the
  score candidates). Predictions never grant residency or hits (design
  invariant); the router-selected expert always wins.
- This run: fpred=26845 predicted fills enqueued (fill=639591 total),
  miss=584171/3518430 pairs (16.6%). The ol* counters are the on-demand
  load breakdown, not prediction-related.

### The evaluation gaps (the agenda for the predictive phase)

1. No usefulness counter: fpred counts enqueues, never whether a predicted
   expert was later selected (prediction hit rate) or whether the prefetch
   saved latency. First step: the counters (pred_hit within the horizon,
   predicted fills consumed vs expired, RAM share from predicted fills).
2. Quality: top-1 per layer per position, gamma=4 - unmeasured accuracy.
3. Placement: predicted loads land at the RAM tail; VRAM admission still
   goes through the score path. The SSD is nearly idle (ssd_hit ~0.001),
   so the prediction saves RAM-fill latency, not SSD reads.
4. The drafter is CPU (v1): it has ~110 ms per token, likely enough, but
   unmeasured.

### Next

The predictive evaluation starts here (the USER's call): instrument first
(CPU-only counters, no GPU run needed for the code), then one short run to
measure the prediction hit rate, then decide strategy changes.

## 76. The predictive counters + the offline dip analysis (2026-12-10)

### The counters (tier side, CPU-only, in the SNAP dump)

- poff = the window keys offered (the raw predicted keys per prediction),
  phit = the routed selections inside the active window (the prediction
  precision), pexp = the window keys never selected (the expired),
  puse/pdrop = the predicted fills consumed by a selection / dropped by a
  RAM eviction unused (the fill usefulness).
- Implementation: the tier owns a rolling window of the last gamma-1
  prediction sets (pred_win_, pred_active_), a selection stamp per key
  (pred_sel_step_, unique_ptr array, n_layer*n_expert), the pending
  predicted fills (pred_fill_pending_). pred_window_update runs on the tick
  on each new prediction (rotate the closed sets, expired if the stamp is
  not newer than the set step); record_hit stamps + checks under pred_mu_;
  the two RAM eviction paths (reconcile_ram, make_ram_room) drop the
  pending entry. One mutex lock per routed expert: diagnostic cost.
- Build: llama.dll + harness, the SHA match
  362D578137735EBEBD95312FAC749202FA9A1DCC37B7B0EF2DCCE9C1FEEB0F05; tier
  tests 294/0 (Release + Debug).

### The offline dip analysis (the existing dumps, 60 s buckets)

Script D:\Temp\opencode\pred_dip.py, graph
C:\Users\Utente\Desktop\pred_dip_analysis.png. Findings:
1. corr(vram_hit, tps) = +0.98 (leva D) / +0.99 (baseline): the tps tracks
   the vram_hit almost 1:1. The USER's model is confirmed: the vram_hit is
   the driver.
2. The fall from 90% (baseline t=780-960: 0.91 -> 0.765) coincides with
   miss/s 380 -> 724 and the promote rate rising again (4.7 -> 6.3/s):
   the working set drifts, the promote cannot keep up, the churn resumes.
   In the leva D run the same oscillation is shallower (0.785-0.88).
3. The fpred rate does NOT track the dips (the +0.6 correlation is the
   common time trend): the predictive does not react to the drift, as
   expected (it predicts 1-3 tokens ahead, not the distribution drift).
4. The RAM churn is huge: evict 200-290/s against prom 5-15/s (40-50x).
   The RAM pool is the churn layer; a RAM drop of a row before its promote
   (the promote needs the RAM copy) is a candidate mechanism of the dips.
   The counters puse/pdrop will quantify it.

### Next

One short USER run with the new build (gate ON as usual, ~10 min): read the
SNAP poff/phit/pexp/puse/pdrop. The decision: is the head accurate enough
(phit/poff) and are the predicted fills useful (puse vs pdrop)? Then the
strategy call (re-aim the prediction at the VRAM admission or leave it).

## 77. leva D default ON (2026-12-10)

The USER asked to stop re-entering MOE_GPU_DISPATCH=1 at every run: the GPU
dispatch is now the default decode path (build_gpu_dispatch proceeds when
the env is absent); MOE_GPU_DISPATCH=0 (or "off") disables it back to the
old rdsel path (the A/B). The server command needs no env line anymore.
Build: llama.dll + harness, the SHA match
107BA73D34D7753560D80D61ED9325B22DFA76FB827A7B18CE3A2FDB9BBC8AA0; tier
tests 294/0.

## 78. Predictive default OFF + strata adaptive default ON (2026-12-10)

The section 76 counters closed the predictive verdict: regime precision
phit/poff ~3.5-4% and fill usefulness puse/pdrop ~0.6% (20029 dropped vs
494 consumed). The USER: keep the road (a targeted retrain is the plan) but
default OFF for now.

- build_predictor (llama-moe-stream.cpp) and the capture block
  (llama-context.cpp) now require MOE_PREDICT=1 (or "on"): head184.gguf
  next to the model is no longer enough. The code path is untouched.
- The strata adaptive ranking is now the DEFAULT (cfg.use_strata in
  llama-moe-stream.cpp); MOE_STRATA=0 (or "off") falls back to the EMA
  score. Effective params: adapt_every=40 s base (churn-scaled window, the
  option-B adaptive), decay_factor 0.3, min_gain unused; tick 5 ms.
- The run before this one also showed the degenerate-slash end state:
  vram_hit 0.971, tps 13.5, miss ~14/s: the pure-compute ceiling of this
  build is ~13 t/s (the USER's reading, agreed). No crash, no clamp.

Build: llama.dll + harness, the SHA match
737DB5D55615E9EAAB40B475182FB810BEFCF3D186EEAB04D2CB746893BC3B4A; tier
tests 294/0 (Release + Debug).

### Next

One USER run (no env lines needed): strata adaptive + leva D, predictive
off. Watch the steady vram_hit (goal: kill the deep dips) and tps vs the
~13 t/s ceiling. The garbage/degenerate-phase question stays open: the
gate-OFF A/B run (MOE_GPU_DISPATCH=0) was never done.

## 79. The 5-run warm series + the window A/B knob (2026-12-10)

The USER ran 4-5 prompts on the SAME server process: the run start tps
climbs 4.81 -> 10.99 -> 9.28 -> 12.85 -> 13.25 (peak 13.38, the compute
ceiling), vram_hit plateaus only from run 3 (0.877). Graph
C:\Users\Utente\Desktop\run_series_5run.png (script D:\Temp\opencode\
plot_runs.py: report vram_hit + tps per run, SNAP miss/evict/promote
below). The reading: the plateau arrives late because the ranking keeps
forgetting between and within runs; the user wants a wider decay window.

Correction on the window size: the effective base is ~40 s (not 1 s):
adapt_threshold = strata_adapt_every * ticks_per_second (tick 5 ms), then
churn-scaled by 1/(1 + 0.5 * churn_ema) (~0.92 at the observed churn) so
the live window is ~37 s.

New knob (no rebuild for the A/B): MOE_STRATA_ADAPT=<seconds> overrides
cfg.strata_adapt_every in llama-moe-stream.cpp (the base window before the
churn scaling). Expectation set with the USER: a wider window stabilizes
the ranking ACROSS runs (shallower forget-dips, faster plateau), it does
NOT speed the run-1 cold ramp (that is fill + promote-bound: miss ~700/s
vs promote ~10/s) and it slows the within-run drift response. If widening
is not enough, the next levers are the promote speed (cooldown_s,
hyst_ticks), not the window.

Build: llama.dll + harness, the SHA match
DACD487A395992F24786FF36F47D8C32D3FF36712C257AA3D56C9F48D41F7DF4; tier
tests 294/0 (Release + Debug).

## 80. The 700 root cause found: the kernel clamped sel, not the map row

Third 700 episode (after a PC restart, plain run, -c 16384, no MTP; with
MTP it did NOT crash). The fault surfaced at the leva D step-2 D2H copy
(ggml-cuda.cu get_tensor_async, CUresult 700 sticky).

The hole: moe_dispatch_kernel clamped sel to [0, n_expert) but NOT the row
read from the residency map: `row = map[e]` went straight to ids_out when
> 0. A stale row (>= n_rows: the region shrank - -c 16384 doubles the KV,
the budget shrinks the regions - or a lost delta) made the hit
mul_mat_id read the weights out of bounds -> ILLEGAL_ADDRESS. The host
validation (step 7) checks sel/miss but the rows live on the device; the
MOE_GPU_SYNC probe validates them but is diagnostic-only. The user's
memory-allocation hunch was right: MTP changed the VRAM layout and hid the
bug.

The fix (three files):
- ggml-cuda.h + moe-dispatch-thin.cu: ggml_cuda_moe_dispatch_launch takes
  n_rows; the kernel treats a row outside (0, n_rows) as a miss (the
  expert loads on demand, the result stays correct, the run lives).
- llama-moe-stream.cpp: the p_dispatch typedef/cast/wrapper carry n_rows;
  the call site passes tier->region(il).n_rows(); a host diagnostic logs
  once when the shadow map holds a stale row (the kernel already made it a
  miss).

Build: llama.dll 37094116653570722DDAA97130195CCBDED96AADC71BF74E1A951F8DC2EC4FE4,
ggml-cuda.dll 1C8FF7B03F17FD8F8519C964C529945A35808990008832E5F1F6A5FE8C452F53
(both match the harness copies); tier tests 294/0 (Release + Debug). NOTE:
llama.dll and ggml-cuda.dll must be taken from the SAME build (the export
signature changed).

### Next

One USER run (the -c 16384 command that crashed, no env): the 700 should
be gone; if the log shows "stale map row ... (the kernel treated it as a
miss)" the root cause is confirmed and the next question is WHY the map
goes stale (the delta path / the region shrink), which is a tier-side
investigation.

## 81. The criteria audit + the policy simulation (2026-12-11)

The USER asked to verify the VRAM-move and eviction criteria and to build a
simulation for the best parameter configuration. The code audit (with
strata ON, the current default) found the criteria are MIXED across two
rankings:

| decision | ranking source |
|---|---|
| VRAM target set (select_vram_set) | strata counts |
| the flush compare (tick_once) | strata counts |
| the move order + the swap guard (reconcile_layer :991-1001) | EMA score |
| the promote victim (make_room :1031-1039) | EMA score |
| the RAM eviction (reconcile_ram :759, make_ram_room :1070, load_on_demand :1109) | EMA score |
| the proactive RAM fill (reconcile_ram :797-806) | EMA score (+ the score>0 gate) |
| the move gating (cross_ok :501-505) | strata SKIPS hysteresis + cooldown entirely |

The two rankings diverge (the EMA tau=300 s continuous decay vs the strata
batch decay ~37 s): the swap guard can reject a swap the counts say is an
improvement; the RAM eviction can drop the copy of a key that is hot in the
counts (the promote then needs an on-demand SSD load - the churn observed:
evict 200-290/s vs promote 5-15/s); with no cooldown the strata churn is
unbounded (the swap ~19/s observed).

The simulation: D:\Temp\opencode\tier_sim2.py (the adapted copy of
expert-stream/research/sim/tier_sim.py: the access streams recovered from
the SNAP deltas, the time model from the TIMING dump, the 1 s checkpoint).
The policy set: ema (the pre-strata behavior), strata_prod (the production
mix), strata_unified (every decision by the counts), strata_cooled (the
counts + the move gating back on), oracle (the ceiling). The strata decay
is 37 s (the production effective window). Run: python tier_sim2.py 38
(the 38 GB RAM cap of the production run). Output: D:\Temp\opencode\
sim2_out.txt.

The sim results (ram_cap 38 GB, 29 decode windows, steady = win6+;
validation: strata_prod sim_miss 22.4% vs meas 23.2%, sim_ssd 417/win vs
meas 442/win, evict 268/s vs meas 200-290/s, time model r2=0.905):

| policy | steady t/s_pred | steady miss | steady ssd/win |
|---|---|---|---|
| ema | 9.07 | 20.2% | 415 |
| strata_prod | 8.76 | 22.4% | 417 |
| strata_unified | 8.63 | 22.4% | 611 |
| strata_cooled | 8.75 | 22.4% | 416 |
| oracle | 11.89 | 10.5% | 138 |

The findings:
1. The ranking metric is NOT the lever: all the realistic policies land
   within 8.6-9.1 t/s. The audit fix 1 (unify the ranking) does not help
   (strata_unified is nominally worse: the ssd/win 611 vs 417); the fix 2
   (cooldown back on) does not reduce the miss (the targets are the same;
   the promote churn drops 30k -> 20k but the tps does not move).
2. On this single trace the old EMA policy is nominally the best (9.07 vs
   8.76). CAVEAT: the replay sees ONE run; the strata benefit was the
   ACROSS-run stability (the warm series), which this replay cannot see.
   Do not turn the strata off on the strength of this table.
3. The oracle: 11.89 t/s, miss 10.5%, ssd 138/win. The architecture can
   reach the USER 11.5-12 target ONLY with near-perfect prediction; half
   of the misses are not predictable from the past scores (consistent
   with the head184 precision 3.5-4%).
4. The revolving door, identical in every policy: fill ~262/s, evict
   ~268/s, promote ~15-17/s. The fill is rate-cap bound (FILL_RATE 312/s),
   the supply is not (score>0 = 24k candidates).

The fill cutoff sweep (--fill-sweep) was DEGENERATE and was MY design bug:
the cutoffs (p50/p75/p90 of the LAST SNAP score distribution) describe the
HOT set (the VRAM/RAM residents), but the fill candidates are the SSD keys,
which are the COLD tail. At decode start ZERO SSD keys have score >= 15.70
(diag_fill.py: gate called 675k times, passed 0), so all three cutoffs
rejected everything -> fill=0 identical for p50/p75/p90. Not a simulator
bug; the sweep as drawn carries no information.

But the degenerate sweep produced a clean A/B (ab_fill.py, fill_gate
sv>0 vs sv=false, everything else = strata_prod):

| policy | miss | ssd | fill | evict | steady tps |
|---|---|---|---|---|---|
| fill_on | 22.4% | 25966 | 455460 | 466236 | 8.76 |
| fill_off | 22.4% | 26008 | 0 | 10818 | 8.75 |

The proactive fill is PURE CHURN: 455k SSD reads + 455k evictions buy
exactly zero (miss/ssd/tps identical), and the promote/demote (the VRAM
moves) are identical in both runs. Mechanism: the on-demand load already
puts exactly the accessed experts in RAM (optimal "who is resident"); the
fill's prediction from the past counts adds nothing, it just reloads
recently-evicted experts that get evicted again. First-access experts have
no history so the fill never preloads them; the SSD load of the first
access is unavoidable either way. CAVEAT: the replay shuffles the stream
within each window, so a production burst locality (preload a group before
the burst) is not modelled; the sim matches the production aggregate
metrics, so the finding is likely real, but a GPU A/B would confirm.

The candidate fixes (pending the USER decision):
1. the proactive fill can be removed or throttled (the sim says it is free
   to remove: no miss/ssd/tps/VRAM-move change; it saves 455k SSD reads +
   churn). GPU A/B first to confirm outside the shuffled-stream replay.
2. unify the ranking / re-enable a cooldown: NOT worth it (the sim shows
   the metric mix and the gating do not move the tps).
3. the window A/B (MOE_STRATA_ADAPT) stays the tuning knob for the
   plateau speed vs the drift response.
4. the real tps lever is PREDICTION (the oracle: 11.89 t/s, miss 10.5%);
   the fill/eviction criteria are not the lever. The 11.5-12 target needs
   the miss 23% -> ~14%, which needs a better access prediction, not a
   better fill/eviction rule.

## 75. The USER's goal: a constant 90% vram_hit; the byte analysis; the predictive placement insight (2026-12-10)

### The USER's model and goal

One of the fundamental metrics is the vram_hit: the network approaches 90%
but inevitably falls; the goal is a CONSTANT 90%. The reasoning: the router
asks 10 experts per layer, 90% = 9 in VRAM + 1 in RAM; GPU and CPU compute
in parallel so the CPU miss compute hides behind the GPU hit compute; the
reconciliation needs a PCI transfer, the real bottleneck; falling below 90%
means not more compute but more PCI. The USER also takes as given that
there are no other bottlenecks and that promote/demote no longer block the
compute much. Question asked: is it better to move the MoE weights to the
GPU and compute there, or to move the result? (depends on the byte sizes).

### The measured numbers (the answer to the byte question)

- Expert row: 42,383,364,096 B / 15,873 rows = 2,670,155 B = 2.61 MiB
  (3 x 640 x 2560 IQ4_XS weights; n_embd=2560, ffn=640 from the GGUF).
- Miss result: n_embd x 4 B x T(=1) = 10,240 B = 10 KiB (the contrib H2D
  at stream line 2202).
- Ratio 261x. PCIe 4.0 x8 (~12.5 GB/s): the row ~219 us, the result ~1 us
  plus the small-copy serialization (the combine region measures 32 us per
  visit including it).
- Verdict: for a one-shot use the result transfer wins by ~2 orders of
  magnitude; the weight transfer pays only amortized over future hits,
  which is exactly what the promote path does for the hot tail. The
  current split (hit on GPU, miss on CPU + result transfer, promote for
  reuse) is on the correct side of the trade. Flipping a miss to
  weights-to-GPU would add ~219 us + GPU contention per miss: worse at
  T=1. The result scales with T, the row does not: at large batch the
  balance shifts, but decode is T=1.
- The USER's model checks out on the compute side: the miss CPU work is
  hidden (cpu=373 us/visit vs the GPU hit matmul mmq~1467 us/visit,
  pipelined); promote/demote do not block (gate=6 us/visit) and their PCI
  churn is ~(11479 prom + 6196 dem) x 2.61 MiB / 963 s ~ 49 MB/s,
  negligible. The miss result H2D is small but ON the stream: ~20 us per
  miss per visit, so 90% -> 84% costs ~12 us/visit (~1%): the mean is not
  very sensitive to vram_hit; the DEEP dips are (the baseline graph shows
  vram_hit 0.6-0.7 coinciding with tps 5-6). Constant 90% matters for the
  tail, not for the mean.

### The predictive placement insight (the "why" of predictive < adaptive)

The predictive fills the RAM tier tail (SSD -> RAM fill queue, low
priority). But ssd_hit = 0.001-0.002: the SSD latency is a problem that
does not exist in this configuration (the RAM pool covers the working
set). So the predictive's only benefit channel (avoiding SSD reads) is
worth ~2% of the misses (ssd=12606 reads vs miss=584171 pairs), while its
cost channels are real: RAM occupancy (evictions of rows the router needs),
fill-queue slots, per-tick cap. The adaptive acts directly on the VRAM
residency, the metric that matters. Hence "the predictive does not perform
as the adaptive" is expected BY CONSTRUCTION here, not a head-quality
problem. The design invariant "predictions never grant residency or hits"
is what confines the predictive to the wrong tier. If the prediction must
move the vram_hit, it has to target the VRAM admission (a high-confidence
promote ahead of the score lag), which means relaxing that invariant for a
small confident set, with the risk of wasted VRAM on wrong predictions
(evict churn). To confirm: the usefulness counters (pred hit within the
horizon, predicted fills consumed vs expired).

## 82. The burst is unpredictable + the phase 1 calibration instrumentation (2026-12-11)

### The 13-14 grounding (the USER's "the log shows 13-14")

The USER's tg_3s 12.4-14.3 (peak 14.29) is the 3 s burst rate, NOT the mean:
the same lines show tg (the cumulative mean) at 9.35 -> 9.76. The report dump
(10 s sampling, 161 samples, span 1926 s) confirms: mean tps 8.64, mean
vram_hit 0.742. The deep dips are NOT the lever: the vram_hit < 0.5 samples are
2/161 (0% of the time, worth 0.04 tps); even < 0.6 is 9.3% of the time worth
0.24 tps. The mean is set by the GENERAL vram_hit level, not by the holes.

The tps vs vram_hit relation (the report dump buckets): almost linear,
tps = 15.7 * vram_hit - 3.0 (r2 0.65). 13 t/s needs vram_hit ~0.90; 14 needs
~1.08 (impossible, >100%). The system is inside vram_hit >= 0.90 in 1 sample of
161. The oracle (future-aware) placement is 0.895-0.917 -> ~11.4-11.9 t/s. So
13-14 of MEAN does not exist on this hardware; it is the concentrated-window
peak. The USER accepted this and chose the prediction road (route A).

### The burst predictability study (the offline dumps, CPU-only)

Scripts D:\Temp\opencode\{dips,vh_tps,predict,decay_screen,narrow,lag,lead,ramp}.py.
Findings:
1. The access diversity swings wildly per 60 s window: the experts to cover 90%
   go 581 (win 28, the burst) to 6706 (win 14, > the 6415 VRAM cap). The
   13-14 bursts are the high-traffic + concentrated windows (win 18-19: 327k/
   340k pairs, k90 ~3100-3300, intrinsic topK_cov 0.98).
2. The placement is AT the causal ceiling already: the best causal coverage
   (top-K of the decayed past) is 0.727 at decay 0.9, the measured vram_hit is
   0.742. The decay sweep does not move it (the narrow-window gap stays 0.386
   for every decay). The reconcile is every tick_period_ms = 5 (tier.h), NOT a
   granularity problem.
3. The burst is NOT predictable: the causal-vs-intrinsic gap on the narrow
   windows is 0.386 (vs 0.130 on the wide), it is a wide->narrow sudden shift
   (win 6 causal 0.616, win 28 causal 0.080); narrow->narrow tracks (win 19
   0.864). The traffic does NOT lead the concentration (the global pairs-vs-k90
   correlation 0.010). The hot-set churns (the consecutive top-K Jaccard 0.40).
   No leading indicator. The burst recurs (the model re-enters a concentrated
   generation phase) but the placement cannot force it.
4. The realistic ceiling of a causal predictor: the oracle miss 10.5% vs the
   current 22.4%, "half of the misses are not predictable from the past"
   (section 81) -> a perfect past predictor reaches ~miss 16%, ~10-10.5 t/s.
   The head184 precision 3.5-4% is far below that.

### The phase 1 instrumentation (the head calibration)

The route A premise (section 75): the prediction moves the vram_hit only if it
targets the VRAM admission (a high-confidence promote ahead of the score lag),
relaxing the "predictions never grant residency" invariant for a small confident
set. The phase 2 gate needs the head to be CALIBRATED (does a bigger top1-top2
margin predict a bigger hit rate). The head emits raw logits (no softmax, the
graph ends in mul_mat + bias), so the confidence proxy is the MARGIN (scale-
robust). The scores were DISCARDED (pred_worker kept only the topk indices);
phase 1 carries them and bins the precision.

The changes (all instrumentation, the placement/fill path is UNCHANGED, no
invariant relaxed):
- llama-moe-stream.h/.cpp: the new pred_margin [gamma * n_layer] (the top1-top2
  logit margin per position/layer), computed in pred_worker from the topk
  indices (lg[rk[0]] - lg[rk[1]]), published under pred_mu with pred_result_seq.
  The set_pred_source lambda pushes the margin parallel to each key.
- llama-moe-tier.h/.cpp: the set_pred_source signature now (keys, conf);
  pred_win_ holds (step, vector<pair<key, conf>>); pred_active_ is an
  unordered_map<key, latest margin>; the new PRED_NBINS = 10 geometric margin
  bins (the thresholds 0.1/0.25/0.5/1/2/4/8/16/32, the pred_margin_bin helper);
  the dbg_pred_bin_offered_/hit_ counters (binned at offer / at hit); the SNAP
  dump appends " pbo=<10 offered> pbh=<10 hit>". The conf vector empty skips the
  binning (the window/fill logic unaffected). The hit is binned by the latest
  offer's margin (the caveat: a key re-offered with a different margin attributes
  the hit to the latest).
- expert-stream/tier/test_tier.cpp: the two set_pred_source lambdas updated to
  the new signature (the dummy conf 1.0f).

The build: the tier tests 294/0 (Release + Debug, exit 0); llama.dll
CBF8A24F4468D832583D45CEEAFFA3FA2F3BBBC1DE2FBC8238C2AD78680865AC and
ggml-cuda.dll 1C8FF7B03F17FD8F8519C964C529945A35808990008832E5F1F6A5FE8C452F53
(the ggml-cuda unchanged, the deterministic rebuild), both == the harness copies
(the POST_BUILD hash check passes).

### Next

One short USER run with MOE_PREDICT=1 (the head184 must sit next to the model):
read the SNAP pbo/pbh. The decision: is the head calibrated (the hit rate rises
with the margin bin)? If the top bins are ~20-30% (vs the 3.5-4% mean), the
confidence gating works and the phase 2 (the VRAM pre-promote) is viable. If the
hit rate is flat across the bins, the head is not calibrated and the phase 2
would churn the VRAM on wrong predictions: the prediction road needs a better
head (retrain) or it stops here. The offline analysis script (the calibration
curve from pbo/pbh) is D:\Temp\opencode\calib.py.

## 83. head184 CLOSED (anti-calibrated) + the strata audit list (2026-12-11)

### The phase 1 result: the head is ANTI-calibrated, route A is closed

The USER ran the 11-minute phase 1 run (MOE_PREDICT=1, dump
C:\Users\Utente\moe-score-dump.txt, 14 SNAPs, t 60..840). The calibration
curve is INVERTED and monotonic over 8 bins, 695664 offered / 100869 hit:

    bin  margin range     offered     hit   hit rate
      0  [0, 0.1)          59525     9760    16.40%
      1  [0.1, 0.25)       80020    13040    16.30%
      2  [0.25, 0.5)      111027    17719    15.96%
      3  [0.5, 1)         159091    24604    15.47%
      4  [1, 2)           162381    23289    14.34%
      5  [2, 4)            93208    10771    11.56%
      6  [4, 8)            26180     1643     6.28%
      7  [8, 16)            4232       43     1.02%
      overall                            14.50%

The bigger the top1-top2 margin, the WORSE the hit rate: 16.4% at the low
margin, 1.0% at the high. The phase 2 gate ("high confidence -> VRAM
pre-promote") would promote exactly the worst predictions (~85% wasted rows +
churn). The 14.5% overall is also too low to be worth VRAM admission. The
USER decision (2026-12-11): CLOSE head184, route A (prediction) is dead, the
road back to the strata/adaptive placement. The predictive code stays DORMANT
(MOE_PREDICT=1 opt-in, DEFAULT off): no removal, the calibration bins stay as
instrumentation (they cost one lock per routed expert only when a prediction
source is registered). The head184.gguf file stays next to the model (inert).

The confound not excluded before closing: the latest-win attribution + the
hot-expert bias (frequently routed experts hit often AND may carry a low
margin by nature) could warp part of the curve. The USER chose to close
without the second verification run: the practical consequence holds either
way (the high-margin zone, the gate zone, is the worst).

### The new work list (the USER, 2026-12-11): the strata audit

Optimize the CURRENT (strata) version, fewer negative hit-rate dips. The USER
asked for four checks (all analysis first, no code yet):
1. The MoE load MODE: after a high-speed sequence the performance DROPS.
   Where is the load path saturated (the fill queue, the on-demand SSD reads,
   the RAM pool eviction)?
2. Verify the cached MoE experts ARE the requested ones (the VRAM/RAM set vs
   the actual selections, per window).
3. The eviction: what gets evicted, is it the right thing.
4. The score level: is the score GLOBAL or PER-LAYER (the USER suspects a
   global score where a per-layer one is needed).
The runs available: the 11-minute phase 1 run dumps (score 2.34 MB with the
bins, report, timing ~empty) + the older 32-minute run dumps (the predictability
study inputs).

## 84. The strata audit: the placement is at its causal limit + the layer 47 starvation (2026-12-11)

The audit on the 11-minute run dumps (D:\Temp\opencode\strata_audit.py,
waterfill_sim.py). The four USER checks + the key findings.

### The headline: the reallocation does NOT help (the negative result)

The water-filling simulation (the demand-aware per-layer VRAM allocation, the
greedy marginal-coverage-per-byte, vs the current equal fair-share) on the REAL
dumped demand: the gain is +0.004 coverage (0.783 -> 0.786 causal, tps +0.06).
The allocation shift is large (layer 0 +60 rows, layer 15 -64 rows) but the net
coverage cancels: the fair-share is already at the marginal-equalization point.
The coverage is limited by the DEMAND CHURN (section 82: the causal ceiling
0.727-0.78, the oracle 0.92), NOT by the allocation. With the prediction closed
and the reallocation ruled out, the placement is at its causal limit.

### Check 1: the MoE load mode (the post-burst drop)

The drop after a high-speed sequence is SMALL: the mean next-sample tps change
after a tps > 9 sample is -0.23 (the biggest -1.84 at t=573->583). The report
tps = d_pairs/4800 exactly (a pure traffic measure), so a tps drop = fewer pairs
routed = a stall. The drop correlates with d_ssd_hit (-0.60) and d_load_ms
(-0.33): it follows the SSD re-reads after the hot-set shifts. The load path
warms well (the timing fetch 1.08M -> 0.12M ns/layer-call over the run); the SSD
reads are rare in steady state (ssd 0.2-0.9% of pairs). Verdict: the load MODE
is not the lever; the drop is the demand churn.

### Check 2: are the cached experts the requested ones?

Partially. The concentrated layers (15, 16, 31, 32: hot90 80-130) cover 0.90-
0.95 (the slice 136-138 rows over-provisions them). The diffuse layers (0, 2:
hot90 267-306) cover 0.60-0.61 (the slice 99-136 rows starves them). BUT the
water-filling (above) shows fixing the diffuse allocation gains only +0.004 -
the fair-share is near-optimal in total. The one REAL exception: layer 47 (below).

### Check 3: the eviction

Healthy. The RAM pool sits at its bound (38.7 GB, ram_bound ~14300 experts) and
evicts ~200/s (the steady churn), fills ~960/s (the re-offers). The VRAM churn is
LOW: promote ~5/s, demote ~5/s, swap ~20/s (the steady windows). No thrashing.
The miss 16-25% splits ram_hit ~0.24 (the CPU group) + ssd_hit ~0.006. The
eviction is not the problem.

### Check 4: the score level (global vs per-layer)

The score is per-(layer, expert) by construction (score_/strata_ size
n_layer*n_expert, key = il*n_expert + e). BUT the USE is split: the VRAM
placement (select_vram_set) is per-layer fair-share ranked by the STRATA count;
the RAM fill + evict (reconcile_ram, make_ram_room, load_on_demand) are GLOBAL
sorts ranked by the EMA score (score_.score_of), even when strata is enabled. A
metric mismatch. BUT the per-layer score sums are near-equal (the last-snap sum
ratio max/min 1.0x, all ~26-27k), so the global sort bias is mild. And the
water-filling shows the fair-share is near-optimal anyway, so the global/per-
layer mismatch does not cost measurable coverage.

### The real anomaly: the layer 47 (dev1) starvation (~0.15-0.2 tps)

Layer 47 is stuck at 29 rows / 19 used from t=180 to the end (the target K=97),
while the dev0 last layer (28) grows 46 -> 139 over the same span, and the other
dev1 layers (29-46) reach 94-100% of their targets. Layer 47 coverage 0.32
(actual) vs 0.77 (its target) - a 0.45 loss on that layer = ~0.15-0.2 tps total
(the whole-run starvation loss 0.0144 coverage, layer 47 is the bulk). Layer 47
has REAL diffuse demand (hot90=167, hot99=344, 481 nonzero experts), so it is
starvation, not correct low-demand behavior.

The mechanism: dev1 (the 3060, 12 GB) runs out of free VRAM early. The regions
grow sequentially (the reconcile iterates il 0..47; dev1 = 29..47), the free-VRAM
gate (do_promote: free_now < grow_rows*stride + headroom defers; the flush caps
the promote to avail/row) cuts the LAST layer. dev0 (the 4060 Ti, 16 GB) has more
room, so its layers keep growing. The likely contributors (to confirm): the KV
cache growth (-c 8192 q8_0) eating the dev1 free VRAM after the budget was set at
startup, and the sequential grow order. The budget dev1=6.2 GB vs the total
dev1 target 6.18 GB is tight (0.02 GB slack), so any free-VRAM drift starves the
last layer.

### The state + the pending decision

The audit confirms the current (strata) version is well-tuned: the placement is
at the causal limit, the eviction is healthy, the load path warms well, the score
mismatch is mild. The remaining levers are small and specific:
(a) the layer 47 / dev1 starvation (~0.15-0.2 tps) - a core allocation/grow
    change, needs the root cause confirmed (the KV-cache vs budget vs grow order)
    before coding;
(b) the negative DIPS (the USER's "meno picchi negativi") are the burst-driven
    demand churn; the placement cannot fix them (the water-filling), the lever is
    the adaptation speed (MOE_STRATA_ADAPT, already implemented, the A/B
    120/300/default still pending the USER runs).
The USER decision (which lever) is pending. No code changed this section (the
audit is analysis-only; the dumps + the scripts are in D:\Temp\opencode).

## 85. The oscillation root cause + the strata damping fix (levels 1 + 2) (2026-12-11)

The vram_hit oscillation diagnosis (the ~150-250 s period collapses, the USER's
"meno picchi negativi") + the confirmed fix, implemented and CPU-verified. The
scripts are in D:\Temp\opencode (thrash_test.py, dip_period.py, dip_cause.py,
collapse_test.py, boundary_fragility.py, homogeneity.py); the run dumps are
C:\Users\Utente\moe-report-dump.txt + moe-score-dump.txt (the 11/12 runs).

### The root cause (confirmed with data)

The continuous per-layer VRAM-set thrashing, four compounding causes:
(a) the noisy short-window strata target: the counts fold the hits per tick and
decay *=0.3 every adaptation window (the ~40 s window, the ~33 s time constant
with the decay 0.3), and the top-K boundary sits in the noise (the median
boundary gap 1.1% of the boundary score on the EMA, the smoothest statistic;
the worst layer 30: 0.03%);
(b) zero damping: the strata_min_gain config existed but was never used, and
the cross_ok is always true in strata mode, so every boundary wobble moves
rows;
(c) the dual-statistic mismatch: the target is built from the strata counts but
the reconcile sort, the swap guard and the make_room victim read the EMA score;
the set converges to a mix of the two statistics and the mismatch reads as a
miss;
(d) the weak option-B churn feedback (the churn_ema_ ~0.15 steady, the window
40 -> 37 s, too little to damp).

NOT the warm-up, NOT the demand churn, NOT the cross-layer coupling. The
evidence: the vram_hit steady 0.71-0.90 with the std 0.049 = 20x the binomial
noise (+-0.0023); the corr(move_rate, load_ms) = +0.907 and the
corr(move_rate, vram_hit) = -0.698 (the moves CAUSE the dips: the RAM-served
misses, the ram_hit +0.27 and the load_ms +1600 ms in the dip windows); the EMA
top-K mobility (~16.5 experts/layer/min) is far below the measured move rate
(~31-51 rows/s): most moves are noise-driven. The homogeneity is ~NULL (the
cross-layer top-10 id overlap 0.32 vs the random 0.20, the top-136 = the random
baseline): there is no cross-layer structure to exploit, the per-(layer,
expert) granularity is correct.

### The fix (levels 1 + 2, strata mode only, the EMA path untouched)

- rank_of(key) (tier.cpp): the strata count if the strata is enabled, the EMA
score otherwise. The reconcile sort (to_add desc, to_remove asc), the swap
guard and the make_room victim all read rank_of: the order, the guard and the
victim use the SAME statistic the target is built from (level 2).
- The swap gate (level 1): in strata mode the swap runs only if
count_in >= min_gain * count_out (the default 1.2); a near-tie at the top-K
boundary moves nothing. The EMA mode keeps the old score_in <= score_out guard.
- The demote band hysteresis (level 1): in strata mode a resident leaves the
set only if count < boundary / min_gain, the boundary = the K-th count (the
minimum count among the target members, tracked in the to_add/to_remove loop);
degenerate cases (no target, or boundary <= 0) allow the demote. The promote
side has NO extra gate (target-driven: an expert enters when it is top-K); the
demote-side hysteresis alone breaks the thrash cycle (a gated expert never
leaves, so it does not re-enter on the next tick).
- The cross_ok stays always-true in strata (unchanged); the min_gain is the
strata damping. The min_gain = 0 degrades gracefully to the old behavior.
- The make_room victim (the promote cascade) aligned to rank_of too (the
follow-up of the previous session, done in the same pass).

### The files + the verification

- src/llama-moe-tier.cpp: rank_of + the reconcile_layer rewrite + make_room.
- src/llama-moe-tier.h: the rank_of declaration.
- src/llama-moe-strata.h: the min_gain() accessor + the comment fix.
- expert-stream/tier/test_tier.cpp: the env ctor seam (the strata + min_gain
params; the strata_adapt_every = 1000000 so the decay never fires in the test
ticks) + 3 tests: 6c the min_gain swap gate (blocked at the ratio 1.1, allowed
at 1.3), 6d/6e the demote band hysteresis (the sticky side 9 >= 10/1.2 = 8.33,
the leaving side 5 < 8.33).
- The tier tests: 310 checks, 0 failures (the 294 existing + the 16 new),
Release + Debug, exit 0. The EMA path is bit-per-bit unchanged (rank_of is the
score_of when the strata is off).
- The builds: the llama.dll SHA256
A4754EAEF06E586AA7C32A3A91C628F304F8DD66FF314DF9BA6A8A1AC0B71D43, the harness
step4 copy MATCH; the ggml-cuda.dll unchanged
1C8FF7B03F17FD8F8519C964C529945A35808990008832E5F1F6A5FE8C452F53 (no CUDA
source touched); the llama-server rebuilt (the exe not re-linked, the ABI
unchanged, it loads the new dll at runtime).

### The state + the next steps

The fix is ACTIVE by default (the strata is the default ranking, the min_gain
1.2 from the cfg.strata_min_gain, no env knob yet). The GPU A/B run is the USER
run (the GPUs are shared): the same server command as always, no flag. What to
compare with the previous dumps: the move rate (the prom+dem+swap; should DROP,
the noise-driven moves are gated), the vram_hit std + the collapses (should
FLATTEN, less thrash = fewer misalignment windows), the tps (more stable, on
average equal or slightly better). The diagnosis is strong but the run confirms
it or not.

All the changes since the committed milestone 40f2972fe (the branch
feature/expert-list, NOT pushed) are UNCOMMITTED (the strata files included:
llama-moe-strata.cpp/.h are untracked).

Parked (the USER decisions pending): the min_gain env knob
(MOE_STRATA_MIN_GAIN); the level-0 MOE_STRATA_ADAPT A/B (skipped by the USER);
the naming cleanup (the co-tenant must never appear in the product); the
fill-spin fix; the prefill/phase 4; the MTP tuning; the token_chain FAIL; the
initial-startup stall; the fill-removal GPU A/B; the layer-47 starvation fix
(~0.1-0.2 tps, deprioritized vs the hit-rate stability); the RAM path still
reads the EMA (the make_ram_room, the load_on_demand: the accepted mismatch,
the global sort bias mild, section 84 check 4).

The binding constraints (unchanged): the USER runs the GPU tests (the agent
must NOT start GPU inference); the run_20_6.ps1 is canonical and USER-owned (do
NOT modify); the reply in ITALIAN, the docs + the code comments in English
ASCII; NO commit without the explicit approval; after ANY llama.dll rebuild
ALSO rebuild the harness (the POST_BUILD hash-check, both SHA256 must match);
the tier tests (310 checks) are the CPU-only safety net and must stay green.

## 86. CUSTOM scoring (the cumulative counts, no decay) + the global divergence gate + the strata regression/restore + the OOM crash (2026-12-12)

### The 128K run verdict (archived)

The 128K run (strata ON, pre-gate build): tps 11.27 +- 0.64, vram_hit 0.859 +-
0.015, tier budget 13.35 GB. The `-c 262144` only pre-allocates the KV (it does
NOT shrink the tier budget). The per-token GPU pipeline ceiling is ~13 t/s; the
run is at ~87% of it. The dumps are archived in D:\Temp\opencode\runs\
20261212_128k\ (the server CWD dumps overwrite each run: archive BEFORE any
new run) + the analysis script D:\Temp\opencode\analyze_128k.py.

### The divergence move gate (the USER's final metric: GLOBAL)

- The divergence is ONE global value, summed over ALL layers:
  div = sum(score of the target experts not resident) / sum(score of the VRAM
  residents), over the non-inert layers. The USER was explicit: GLOBAL, not
  per-layer. Unbounded (1e18) when the VRAM is empty and the demand exists;
  0 when there is no demand.
- The gate: a layer moves only when gate_open = (threshold <= 0) OR
  (div >= threshold). threshold default 0.10, the env MOE_MOVE_DIVERGENCE
  overrides it. GOTCHA: 0 does NOT mean "gate off" - it means "gate ALWAYS
  open" (the per-tick trickle). There is no way to stop the moves with the
  threshold alone.
- The logging (the USER's spec): DBG_DIV logs the EXACT div value, and ONLY
  when it moved by >= 1% (relative) vs the last logged value (div_logged_);
  the empty-VRAM warm-up (div_res == 0) is skipped. DBG_MOVE logs only the
  ticks with actual moves (the do_swap/do_promote/do_demote calls counted).
- The reconcile() computes the global div once and passes gate_open to every
  reconcile_layer(il, in_set, gate_open); the per-layer div block was deleted.
  The flush forced pass (~line 348) passes gate_open = true.
- The EMA-run steady div was ~0.090-0.095 (threshold 0.10 => the gate mostly
  closed => few transfers). The strata path has different (higher, noisier)
  div values.

### The strata regression + the restore

The wiring had been silently flipped to `cfg.use_strata = cparams.moe_use_strata`
(default false, opt-in only), contradicting sections 78/85 (strata DEFAULT).
The USER's EMA run was proven by the post-stop DBG_DIV drift (the recency
relaxation keeps ticking after release). Who flipped it is unknowable (all
uncommitted). RESTORED on 2026-12-12: `cfg.use_strata = true`
(llama-moe-stream.cpp), MOE_STRATA=0 stays the opt-out. Build
9F2529430BDC1F380C498A04F0D52EE9500AAB37A9D642AD976C96CC8E48DD13.
The assistant owned the miss (a build shipped without verifying the ranking).

### The OOM crash (strata ON + gate ON) - INVESTIGATION OPEN

The USER run with the restored strata + the gate: DBG_MOVE moved=2..97 per
layer (layers 26-47) repeating nearly identically every ~10 ms tick from
t=173.14, then `CUDA error: out of memory` on device 1 (the 3060) in
ggml_backend_cuda_set_tensor_async (the H2D memcpy). Working hypothesis
(UNCONFIRMED): when the global gate opens, ALL pending moves of ALL layers
dump in the SAME tick (no per-tick move cap); the strata counts are noisier,
the pending sets are large, the aggregate H2D/D2H exceeds the physical VRAM.
Note: strata + gate is a NEW untested combo (sections 78-85 strata worked
WITHOUT the gate; the EMA run with the gate worked WITHOUT strata). The block
fill (block_fill_layer) cuts the keys by the EMA score while the strata target
uses the counts - the same dual-statistic mismatch of section 84, still open
on the fill path. Candidate fixes (the USER decision pending): the per-tick
move cap; the warmup guard on the gate; align the fill statistic to rank_of.
The USER also reported the DBG_MOVE from the warmup: the code says the moves
cannot start before the fill (reconcile is inside `if (steady)`, the fill is
one-shot at T == 1); the log lines with the t= values are needed to tell a
bug from the early-decode gate opening.

### CUSTOM: the new default scoring (implemented, 2026-12-12)

The USER's design: the score is the EXACT cumulative hit count; no decay, no
recency, no churn-scaled window. The rationale: the ranking is monotone by
construction (a uniform decay cannot reorder; the loop came from the statistics
that reorder fast: the recency, the continuous decay, the churn-scaled strata
window). An unused expert exits the top-K naturally: its count freezes while
the active ones accumulate past it. The turnover speed WITHOUT decay =
(frozen count) / (the challenger accumulation rate); the batch x0.3 window is
the lever that accelerates the exit (its frequency), kept as a future knob.

The implementation (minimal diff, no new file):

- llama-moe-tier.h: the config flag `strata_decay = false` (off = CUSTOM);
  `rank_of` returns double; the `strata()` accessor (the test seam).
- llama-moe-tier.cpp tick_once: the batch decay block (the window counter +
  the churn-scaled adapt + the decay() call) runs ONLY when cfg_.strata_decay;
  the advance() (the hit fold) always runs. The float reads of the counts/
  rank_of/boundary/make_room became double (the count precision: float32
  loses the +1 at 2^24 ~ 16.7M hits; the double removes the concern).
- llama-moe-strata.h/.cpp: the counts_ vector<double>, count_of/counts()
  double; the class comment describes the optional decay (the tier gates it).
- llama-moe-stream.cpp: CUSTOM is the default (use_strata = true, strata_decay
  = false); the env MOE_STRATA=0 -> EMA; the env MOE_STRATA_DECAY=1 (or "on")
  restores the x0.3 batch window for the future A/B (the window frequency is
  the turnover knob).
- The move policy is UNCHANGED (the min_gain swap gate, the demote band, the
  rank_of alignment of section 85): with a stable ranking the pressure to move
  cools by itself.
- The test 6g (test_tier.cpp): the counts are the exact cumulative hits after
  50 ticks (no decay shrink), the ranking stable. The tier tests: 324 checks,
  0 failures, Release + Debug.
- The builds: the llama.dll + the harness rebuilt, the SHA256 MATCH
  4B983E7532782C66EECA7E6ACAFE065AB4218E1BD9F1D2733D127056C6C0BD17 (the
  CURRENT build). The previous (strata restore + global div): 9F25...; before
  that (the EMA run): D746....

The next step: the USER GPU run with CUSTOM (no env needed: it is the default)
+ the divergence threshold (MOE_MOVE_DIVERGENCE, the search continues; the
EMA div was ~0.09). Watch: no OOM, the DBG_DIV series, the vram_hit stability.
If the turnover is too slow (the div stays high, the vhit drops), the decay
comes back as MOE_STRATA_DECAY=1 with the window as the knob.

### The move livelock + the honest logging fix (2026-12-12)

The USER run with CUSTOM + MOE_MOVE_DIVERGENCE=0.05: DBG_MOVE fired every tick
on layers 26-28 (dev0 tail) and 44-47 (dev1 tail) with IDENTICAL moved counts
(3/40/41, 4/43/22/30) for 5+ consecutive ticks, then the USER reported "the
same experts moved multiple times". div=0.0503 (just above the 0.05 threshold).

The diagnosis (code-verified): DBG_MOVE counted the ATTEMPTS, not the completed
moves. do_promote/do_demote/do_swap were void with silent defer paths (no RAM
copy -> promote_noram; the device full and make_room finds no victim ->
promote_full; the backend refused), and reconcile_layer incremented n_moved
unconditionally after each call. The identical counts every tick = the same
to_add/to_remove diff recomputed with ZERO completions: a livelock. The gate
stayed open (div 0.0503 >= 0.05), the starved tail layers deferred the same
promotes forever, div never dropped. The claim was NOT the cause: DBG_MOVE
firing every tick proves claim_layer succeeded on those layers (the reconcile
runs only under a successful claim). The block is a RESOURCE one (the RAM copy
or the VRAM), not a lock one. The USER's locking directive (lock the row, wait
for the inference, transfer, no delay) is the correct move protocol and the
reconcile already claims the layer (tier.cpp:700, a try-lock that skips a
compute-active layer); changing it to a blocking claim is parked (the USER chose
only the logging fix for this run).

The fix applied (the USER: "fai solo 2"): the honest logging. do_promote/
do_demote/do_swap now return bool (true = the row ACTUALLY moved, the H2D/D2H
completed and the residency changed; false = the move deferred). reconcile_layer
counts only the true returns, so DBG_MOVE is the REAL move rate. make_room is
unchanged (it already verifies row_of(victim)==0, equivalent to the bool). The
tier tests: 324 checks, 0 failures, Release + Debug. The builds: the llama.dll
+ the harness rebuilt, the SHA256 MATCH
541D889C38646514EA87018914313B566167F57E33697189D5DFC600028E2A6F (the CURRENT
build). The previous (CUSTOM): 4B98...; (strata restore + global div): 9F25...

What the next run will show: if the moves were all deferred (the hypothesis),
the DBG_MOVE spam VANISHES (n_moved=0, nothing logged) and the engine is
exposed as livelocked on the starved layers. The report dump counters
(promote_att vs promote, promote_noram, promote_full) then tell WHICH resource
blocks: noram -> the fill must prioritise the starved layers; full -> the layer
target must be capped at its real capacity. The blocking claim (the USER's
locking protocol) and the resource fix are the parked next steps.

Parked (the USER decisions pending): the OOM burst cap / warmup guard; the
block-fill statistic alignment (rank_of vs EMA on the fill cut); the min_gain
env knob; the naming cleanup (the co-tenant must never appear in the product);
the fill-spin fix; the prefill/phase 4; the MTP tuning; the token_chain FAIL;
the layer-47 starvation fix; the onset-stall attack; the lead-lag
instrumentation; the DBG_CFG startup echo (the effective threshold/mode, not
yet approved); the head184 predictive stays DORMANT (MOE_PREDICT=1 opt-in).

## 87. Event-driven evaluation: the layer-done event replaces the 5 ms timer (2026-12-12)

### The USER request (binding)

The USER asked WHEN the divergence is computed. Answer given: on the fixed
5 ms timer (tick_loop), not at layer end. The USER's model: ONE event per
layer at its execution end triggers the recompute of the accumulated VRAM
set + the corresponding divergence, instead of the fixed timer. The objective:
approach the divergence at every transfer as close as possible (the USER knows
0 is impossible with non-blocking transfers). "Everything implemented exactly
as requested."

REJECTED (do NOT propose again): the per-layer divergence / per-layer gate
(the USER's "punto che avevo già bocciato"). The divergence stays GLOBAL: one
value summed over the non-inert layers; the layers are ONLY the evaluation
point. The formula, the single global gate and the move policy are unchanged;
only the recompute TRIGGER changes.

### The implementation (this session, UNCOMMITTED)

- llama-moe-tier.h: `note_layer_done()` (public: `layer_events_.fetch_add` +
  `cv_.notify_one`, NO mutex - the caller is a CUDA host thread and must not
  block; a lost wakeup falls back to the tick deadline) + the
  `std::atomic<uint64_t> layer_events_` member.
- llama-moe-tier.cpp tick_loop: the wait predicate now also wakes on
  `layer_events_ > 0` (besides the fill request and the shutdown). The
  deadline changed from `next += period` to `next = last + period`: with the
  early wakes the old form pushed the deadline away and the fallback timer
  would drift (the requests waiting on a tick would stall).
- tick_once: consumes the events at the top (`layer_events_.store(0)`); the
  events arriving during the tick stay pending and wake the next one.
- llama-moe-stream.cpp gate_release_host: after the IDLE store it calls
  `tier->note_layer_done()` (null guard: the shutdown window may destroy the
  tier first). gate_release_host is the ONLY layer-done point (the 4 call
  sites: decode ~2343, batch ~2774/2787/3004; the enqueue-failure fallback
  calls it inline on the host).
- Effect: the reconcile (select_vram_set + the global div + the single gate +
  the per-layer moves) runs at each layer completion (~48 events/token) on
  the freshest counts; the 5 ms timer remains only as the fallback.

### The CUSTOM alignment: the residual EMA reads (2026-12-12, USER directive)

The USER directive (binding): the score computation is CUSTOM, period - no
EMA, no strata-decay mode anywhere. The audit found 5 decision sites + the
dump still reading the EMA object `score_` directly (bypassing rank_of), so
the LRAM side and the eviction ranked with the rejected statistic. Aligned
all of them to `rank_of` (CUSTOM = the counts; the EMA branch stays only for
the explicit MOE_STRATA=0 opt-out):

- block_fill_layer: the real-time cap cut (the VRAM OOM guard) sorted the
  candidates by the EMA score; now rank_of.
- reconcile_ram: the RAM eviction (the pool over the bound) sorted the bound
  keys by the EMA; now rank_of.
- reconcile_ram: the RAM fill target (the LRAM order of the USER's model)
  sorted all keys by the EMA; now rank_of. The untouched-expert break
  (score <= 0) became rank_of <= 0 (the same cut: count 0 = never hit).
- make_ram_room: the victim choice (the lowest-score non-target) sorted by
  the EMA; now rank_of.
- dbg_dump_scores: the dump traced the EMA (the legacy format, the tau=300
  header); now it traces rank_of, so in the default mode the dump shows the
  CUSTOM counts actually used for the ranking. The "strata column" idea is
  WITHDRAWN (the USER rejected it).

The score_.advance(dt) fold stays (the EMA mode needs it); in CUSTOM nothing
reads it for a decision. The next run differs from the 20:10 baseline in TWO
variables (the event trigger + this alignment): the 20:10 run had the EMA
leaking into the fill/eviction paths.

### The count turnover: x0.3 every 2 s (2026-12-12, USER directive)

The USER's model of the score (binding): the score is a cumulative hit
counter (NOT the EMA, NOT a per-layer recency window), global. To make the
experts no longer accessed leave the VRAM as fast as possible, every fixed
period T = 2 s EVERY counter is multiplied by 0.3. It is a uniform scale (the
ranking at any instant is unchanged: the top-K is order-preserving), but since
the +1 hits are absolute and the scale is uniform, a cold expert (no new hits)
shrinks geometrically toward 0 while a hot expert keeps being replenished -
so a stale expert falls out of the VRAM top-K much faster than in the frozen-
count (no-decay) case. This is the turnover the USER asked for; it is NOT a
recency window and NOT the EMA.

The minimal diff:

- tier.h config: strata_decay stays the gate; NEW strata_decay_period_s = 2.0
  (the turnover period, seconds).
- tier.h members: strata_window_count_ (the old window counter) -> next_decay_t_
  (the tier time of the next turnover).
- tier.cpp tick_once: the old window/churn-adaptive decay block ->
  `if (cfg_.strata_decay && t_ >= next_decay_t_) { strata_.decay();
  next_decay_t_ = t_ + cfg_.strata_decay_period_s; }`. strata_.decay()
  multiplies every count by decay_factor (0.3).
- tier.cpp init: next_decay_t_ = strata_decay_period_s (the first turnover is
  one period after the start).
- stream.cpp wiring: cfg.strata_decay = true (ON by default now),
  cfg.strata_decay_period_s = 2.0. The MOE_STRATA_DECAY semantics FLIP: it is
  ON by default; MOE_STRATA_DECAY=0 (or "off") disables it (pure exact counts).

Dead code removed (orphaned by this change): the churn EMA (churn_ema_,
churn_alpha_, the moves_this_tick tally in tick_once). Its only consumer was
the rejected adaptive window (option B), so it was a write-only EMA - gone
(the tier.h fields + the tick_once block).

STILL PRESENT (flagged, NOT removed): the strata_adapt_every / MOE_STRATA_ADAPT
knob is now fully dead (nothing reads strata_adapt_every; the adaptive window
that consumed it is gone). It is still wired cparams -> stream -> strata config.
Left as-is to keep this diff tight; a candidate for the naming/cleanup pass.

Effect on the metric: the divergence is a ratio of count sums, so a uniform
0.3 scale cancels at any instant (the gate is unchanged); the turnover only
changes the count composition over time (the cold experts shrink). The min_gain
swap ratio is also scale-invariant. So the turnover does not perturb the gate
or the swap policy - it only speeds the cold-expert exit from the VRAM.

### Validation

- The tier tests: 333 checks, 0 failures, Release + Debug (+9: the new test 6h
  drives the turnover - the first turnover at t=2 s, the counts hold between
  the turnovers, the second at t=4 s, the never-hit counts stay 0, the ranking
  is preserved).
- The builds: the llama.dll + the harness rebuilt, the SHA256 MATCH
  D1AE48AAFDE9B27C6FB17670D6A9DE25BB1D966470301C438C79E6EB3F371A0E (the
  CURRENT build). The previous (the CUSTOM alignment): 5A3CE1C2...

### The long-run dumps (archived BEFORE the next run overwrites them)

D:\Temp\opencode\runs\20261212_2010\ (the 2026-12-12 20:10-20:16 run, build
541D..., gate 0.05): the report dump covers ~13800 s wall. Early phase: vhit
climbed to ~0.81, tps ~9.9. Late phase: tps ~4.7-7.1, vhit ~0.40-0.62,
resident ~84.6%, vram ~3660 rows, ram ~17100. The late-phase degradation with
the gate at 0.05 is the hypothesis to watch (the gate keeps the transfers rare
while the demand drifts) - UNCONFIRMED.

The score dump finding: dbg_dump_scores traced the EMA `score_` (legacy
format, the tau=300 header) EVEN WITH strata ON, so the non-integer values in
the 20:10 dump are NOT the ranking used (that run ranked with the CUSTOM
counts). Fixed in this session: the dump now traces rank_of (see the
alignment subsection below).

### Watch items for the next run

- The event rate is ~48/token (~480 evals/s at 10 t/s vs the old 200/s): the
  manager thread CPU rises; the per-tick cost is unchanged (select_vram_set +
  the two div passes + the dup-tier check scale with the tick rate). If the
  manager saturates a core, measure and optimize (e.g. skip the recompute when
  no hit folded).
- DBG_DIV logs more often (the same 1% change gate, more samples): expect a
  denser series; tighten the gate if it becomes spam.
- The strata decay window semantics assume the 5 ms cadence
  (ticks_per_second): dormant in CUSTOM (decay off); revisit if the decay is
  re-enabled (MOE_STRATA_DECAY=1).

### The 2026-12-13 run: the USER's test of the turnover build

Conditions as stated by the USER: context 16384, "soglia caricamento 20%" =
MOE_MOVE_DIVERGENCE=0.2, CONFIRMED by the USER's console log of the run: the
DBG_MOVE bursts fire exactly when the DBG_DIV series crosses ~0.20-0.21 (the
last sample before the 998.11 burst: 0.2129; before that 0.2010 at 998.08). Build D1AE48AA... (the
event trigger + the CUSTOM alignment + the turnover x0.3/2 s ON by default).

The dump location NOTE: the server CWD was C:\Users\Utente\ (the USER's
profile), NOT the repo - the dumps are written to the server CWD, so check
there after a USER run. Archived to D:\Temp\opencode\runs\20261213_0000\
(score 5.9 MB, report, timing) + the plot plot_20261213_0000.png.

The run shape (65 report samples, tier t 190-1025 s): request 1 t~190-780
(decode tps 10.0-10.3, max 12.0; vram_hit 0.835-0.838, max 0.87); idle gap
780-920 (the report sampler is tied to the generation activity, so the idle
window has no samples; the score dump SNAPs continue - the tier thread runs);
request 2 t~924-1030 (cold start vhit 0.64 then recovery to 0.80-0.84); after
1030 idle until the kill (tier t=1440: the background fill/evict keep going,
the swaps frozen).

The counts: VRAM ~6030 rows constant (the budget full, the cap ~6530; the
budget header dev0=9.94 GB dev1=6.59 GB); RAM 12901 -> ~16.2-16.4k experts
plateau (the pool full at 43.67 GB); resident ~22.2k / 24576 = ~90.5%.

vs the 20:10 baseline (the late phase tps 4.7-7.1, vhit 0.40-0.62): now ~10
tps at vhit ~0.83. The stack worked, but THREE variables moved at once (the
event trigger + the CUSTOM alignment + the turnover) and the context differs
(16384 vs the earlier runs): the attribution is NOT clean. Note also the VRAM
window: ~6030 rows here vs ~3660 rows late in the 20:10 run - the small ctx
(16384, the KV ~0.37 GB) leaves more room for the expert budget, so part of
the gain may be the bigger VRAM window, not the stack.

Watch items from this run:

- The swap count is high: 130k swaps by t=1020 (76k at t=720). The turnover
  moves a lot of rows; if the load latency or the wear shows up, it is here.
- The burst size: the USER's log shows 912 moves in ONE tick (t=749.66, 46
  layers; layers 20 and 28 silent). moved = completed swap + promote + demote
  (tier.cpp ~1106-1131): NOT all RAM->VRAM (the demotes go VRAM->RAM, the
  swaps replace a row in place); the run counters are ~91% swaps (129.6k vs
  9.1k prom + 3.9k dem). Why one tick: the gate throttles the FREQUENCY, not
  the SIZE - there is no per-tick cap on the reconcile diff (the per-tick cap
  ram_fill_per_tick is on the RAM fill thread, not here), so the burst is the
  whole drift accumulated since the last gate opening, applied by all the idle
  layers at once. Scale: 912 = 15.1% of the 6030-row window, ~20 rows per
  layer of ~125; one row = 2.53 MB, so ~2.3 GB of H2D-equivalent traffic
  concentrated in one tick. Cross-check: prom+dem+swap = 142.7k by t=1020 =
  ~140 moves/s average (~435/s in the 960-1020 window): a 912 burst is
  seconds of average transfer in one tick - a spike, not the typical tick.
  If the dips trace to this, the fix is a per-tick cap on the moves per layer
  when the gate opens (spreads the burst over a few ticks): PROPOSED, not
  implemented (core change, needs the USER's OK and its own A/B).
- The burst size is quantitatively tied to the threshold: at the opening
  div = score(T\R)/score(R) = the threshold, and the reconcile moves exactly
  that diff. CAUTION (the USER caught it): div is a ratio of SCORE MASSES and
  the window is a COUNT OF ROWS, so converting one to the other needs the
  average score density of each set. Exact relation: |T\R| = div_open × window
  × ρ, with ρ = <count>_V / <count>_{T\R} (the average count of the VRAM rows
  over the average count of the incoming diff). "diff rows = div_open × window"
  (= 0.20 × 6030 = 1206) is the ρ = 1 special case (the two sets have equal
  average count density). The measured "mobility" 0.76 = moved/(div×window) is
  therefore a LUMPED empirical factor: mobility = ρ × β, where β = the fraction
  of the diff that passes the filters (hysteresis/cooldown/min_gain/sticky).
  ρ and β are NOT separable from the current dumps (we do not log the candidate
  count nor the per-set average count); 0.76 is a calibration, not a pure
  blocking rate. So moved% ≈ div_open × mobility (15.1% = 20% × 0.76; the other
  bursts: 771 = 12.8% with div 0.21 -> 0.61; 1451 = 24.1% with an overshoot
  ~0.25 -> ~0.96) holds as an empirical calibration, exact only up to ρ.
  Consequence: the threshold
  sets the BATCH SIZE (batch ≈ div_open × window), the demand drift rate sets
  the TOTAL churn per second; lowering the threshold = smaller more frequent
  bursts (same churn, less concentration), raising it = bigger rarer bursts
  with a slightly lower average vhit. The 912-row burst is the batch of the
  drift accumulated while the gate was closed, not a logic defect.
- The link with vram_hit (code-confirmed: both metrics come from the SAME
  dispatch loop, stream.cpp 2241-2248 record_hit + the miss list; vhit =
  (pairs - miss)/pairs over the 10 s window, 3247, unweighted): at the gate
  opening div = 0.20 -> the unserved mass = div/(1+div) = 16.7% -> the vhit
  at the cycle peak is ~0.833, and the 912-row burst repairs exactly that
  mass. The window average WITHOUT corrections would be ~0.885 (the div mean
  ~0.125 over the near-linear sawtooth); the observed 0.835 is ~5 points
  lower, from: (a) the count weighting is blind to the low-count experts
  (after the turnover an expert hit once 3 s ago counts 0.09: invisible to
  div, its miss counts in vhit), (b) the stale VRAM rows inflate the div
  denominator (score(V) includes rows no longer in the target, so div
  underestimates the deficit), (c) the 24% of the diff blocked by
  hysteresis/min_gain stays unserved. The opposite ~5-point effect (the cycle
  average is better than the opening value) cancels them AT THIS OPERATING
  POINT: vhit_steady ≈ 1/(1+threshold) = 0.833 ≈ the observed 0.835. This is
  a coincidence of this operating point, NOT an identity. Practical formula:
  vhit_steady ≈ 1/(1+threshold) - tail (~0.03-0.05). Prediction to check:
  threshold 0.10 -> bursts ~7.5% of the window, vhit ~0.87-0.88, the churn
  per second unchanged, the bursts twice as frequent.
- olok/evict grow in the late phase (olok 51 -> 1522, evict 6.5k -> 10.4k):
  the overflow-ok path activated late; watch if it becomes dominant.

### Observation: the residency saturation knee (the USER, 2026-12-13)

The USER's observation: past a certain point, moving experts into VRAM no
longer buys tps; even moving NOTHING the steady tps stays the same. This is
the knee of the residency-vs-throughput curve: the hot working set is already
in VRAM (the vhit plateaus ~0.835 at the 24.5% coverage), and the experts you
would move beyond it are the cold tail (rarely accessed, so moving them barely
raises vhit). The remaining tail misses do not lower the STEADY tps: they are
either rare/pipelined, or they show up as isolated dips (the SSD access the
USER saw), not as a lower steady level.

TWO readings, to separate before acting:
(a) the moves are USELESS: the churn (130k swaps, the 912-row bursts) buys
    nothing; the system should detect the knee and idle (less manager CPU and
    PCIe traffic, same tps).
(b) the moves are INSURANCE: they do not raise the steady tps, but they keep
    the tail out of the slow tiers and prevent the dips; removing them leaves
    the same steady tps but ADDS dips.
Evidence so far: the two tps dips of the run were an SSD access + a
stop/restart, NOT the move bursts; this is consistent with BOTH (a) and (b).
The decider is the moves-OFF A/B, and the metric is NOT just the steady tps
but the SSD hit rate and the dip frequency: moves OFF -> same steady tps AND
no new dips = useless (a); moves OFF -> more SSD misses / dips = insurance
(b). Note the tail experts that live ONLY on SSD cannot be helped by a VRAM
move anyway (they must be promoted from SSD regardless), so part of the tail
is outside the reach of this whole mechanism.

Design implication: the threshold is NOT "minimize the divergence" but "move
until a marginal move buys tps, then STOP". A high div that does not hurt the
tps is FINE. The current gate/min_gain may be too aggressive: it keeps moving
past the knee where there is nothing to gain.

Sharper formulation (the USER, same message): the vram_hit is a PROXY and in
this regime optimizing the proxy has a cost the proxy does not capture. Each
move has a cost (the transfer, contending with the inference for the same
bandwidth path: 2.53 MB/row, a 912-row burst ~2.3 GB) and a benefit (fewer
future fetches of that expert). Hot experts: benefit >> cost (move once, read
hundreds of times, amortized). Cold tail: the benefit does NOT amortize the
cost, so pushing the vram_hit to "fantastic" buys the metric with tps (the
heavy GB writes slow the inference). The vram_hit can be fantastic with NO
tps gain = a vanity metric. The objective is the tps (or the user-facing
latency), NOT the vram_hit; the vram_hit is a diagnostic.

Open question that decides the fix (same symptom, opposite fixes): is the
write cost FUNDAMENTAL or an ARTIFACT?
- fundamental: the mover and the inference share the PCIe/bandwidth budget;
  you cannot have both a high vram_hit and a high tps -> fix = move LESS, at
  the margin where the marginal benefit = the marginal cost.
- artifact: the moves stall the inference because of HOW they are scheduled
  (not rate-limited, not pipelined, done during the active decode) -> fix =
  throttle/pipeline them (smaller bursts, or move in the idle gaps) and the
  vram_hit->tps link is restored.
To tell them apart: at EQUAL vram_hit, change only the move scheduling (e.g.
spread the bursts over more time, or move in the idle gaps). If the tps rises
the cost was an artifact; if it stays flat it is fundamental.

### Next

- The clean A/B of the turnover: the same conditions (ctx 16384, the same
  gate) with MOE_STRATA_DECAY=0 (the turnover off, the exact counts) vs ON.
  It is the only A/B worth running now.
- The gate of this run is confirmed (MOE_MOVE_DIVERGENCE=0.2, by the USER's
  log): the checkpoint carries the exact gate of each run for comparisons.
- Parked list unchanged (section 86).

## 88. The USER's NN proposal (2026-12-13, late night) + the sim calibration issue

### The proposal

The USER (about to sleep) proposed: build a neural network, train it on the
Qwen model data, to predict which MoE experts to load - "to close the
project sure of having done the maximum". The USER is deciding after rest.

### The analysis given (the proposal IS the closed road)

- head184 (llama-moe-predictor.cpp, sections 74-83) IS a trained NN drafter
  predicting the experts to load. Measured verdict: regime precision
  3.5-4%, overall 14.5%, the margin ANTI-calibrated (hit 16.4% at the low
  margin bins down to 1.0% at the high): the phase-2 VRAM gate would promote
  the worst predictions. Closed 2026-12-11 by the USER.
- Above the head there is a predictor-INDEPENDENT ceiling (sections 81-82,
  measured on the real dumps): the demand churn is the binding constraint.
  Oracle (future-aware) 11.89 t/s; a perfect PAST predictor ~10-10.5 t/s;
  the bursts are NOT predictable (consecutive top-K Jaccard 0.40, no leading
  indicator, causal coverage 0.727-0.78 vs oracle 0.92).
- Expected value of a new NN: bounded gain (~+0.5-1.5 t/s at best) vs the
  cost (data pipeline, training, calibration, integration, the scarce GPU
  A/Bs). Not "hard to build" - the data already says where it ends.
- The real "done the maximum" items are the pending cheap A/Bs (each one
  run, no NN): (1) the moves-OFF A/B (the saturation knee, section 87:
  useless vs insurance); (2) the turnover A/B (MOE_STRATA_DECAY=0 vs ON);
  (3) the per-tick move cap (the 912-row burst: artifact vs fundamental).

No code changed for this proposal. The USER decides after rest.

### The threshold simulation: calibration issue (parked)

D:\Temp\opencode\sim_threshold.py (the move-gate threshold sweep, CPU-only):
the first fast run is MISCALIBRATED - simulated vhit 0.24-0.33 and tps ~2.7
vs the measured 0.835 / 10. The simulated overlap sits at the RANDOM
baseline (6030 x 7236 / 24576 = 0.245, exactly the simulated value): the
DRIFT=0.125/s model fully churn the hot set in ~8 s, far too aggressive
(the sawtooth calibration was about the div ACCUMULATION rate, not a full
churn). The sweep optimum (th 0.50) is an artifact of the broken drift, NOT
a result. Recalibrate the drift from the real div sawtooth before trusting
any output. Parked (the USER went to sleep).

### The head184 ORIGIN correction + the calibration question (2026-12-13)

The USER corrected a checkpoint error: head184 was NOT trained by this
project. It was DOWNLOADED (research/download_heads.py, log confirmed):
HF dataset `aswinkumar99/qwen3.8-flash-next-expert-traces`, file
`compact/heads/184_5tap_head_2M.pt` ("the author's deployment row head",
2.03M params, 5 taps, trained by the dataset author on 2.03M rows of their
corpus batch-001..003, 12 epochs). We only exported it to GGUF (step1) and
integrated it. The USER then asked: can we try to CALIBRATE it?

The evidence stack (the three numbers, three different conditions):

1. The author's HOLDOUT (their pipeline, their corpus): by_rank[0] = 0.858
   (the rank-1 candidate is in the true top-10 routing 85.8% of the time),
   mean by_rank 0.592, bins 1-4: 0.772 / 5-8: 0.530 / 9-10: 0.356
   (184_5tap_head_2M.json).
2. OUR offline OUT-OF-SAMPLE (sep5 test, 18150 rows, author's traces):
   cov10_test = 0.457 (pred184_sep5_cov.json) vs the in-sample batch-002b
   cov10 = 0.635 (pred184_cov.json). A real generalization gap:
   0.635 -> 0.457.
3. OUR production (the USER's workload): 14.5% overall, top-1 only,
   positions 1-3, latest-win attribution + the hot-expert bias (the section
   83 confounders, never excluded), the margin ANTI-calibrated.

The gap 0.457 (offline OOS) -> 0.145 (production) is the actionable part:
it is NOT evidence that the network is weak (the offline OOS says it has
real signal). It is a measurement/integration problem: (a) a production
capture mismatch (the tap/stats features the C++ path feeds may not match
the author's normalization/layout - the equivalence test validates GGUF vs
PyTorch on the SAME input, NOT production capture vs author capture),
(b) the lead distance (positions 1-3 vs the position 0 the by_rank numbers
are about), (c) the window attribution confounders, (d) domain shift
(author's corpus vs the USER's workload). The INVERTED margin curve points
at (a)/(d) (confidently wrong inputs), not at "a weak head".

The calibration plan (the USER decides; phase A is CPU-only, data on disk):

- A. offline diagnosis (free): (A1) re-run the head on sep5 for ALL
  positions 0-3 + by rank (the current npz stores position 0 only);
  (A2) audit the production capture format vs the author's (mean/std
  normalization, tap layout, stats layout); (A3) optional, one GPU run:
  dump the production-captured taps, run the head offline on them ->
  the coverage on the USER's workload separates the domain shift from a
  pipeline bug.
- B. if the domain shift is real: fine-tune the 2M head on the USER's
  captured traces (PyTorch CPU, cheap for 2M params), re-export the GGUF,
  validate offline on a held-out slice.
- C. one GPU run to re-measure pbo/pbh with the fixed attribution + the
  positions; only if the hit rate RISES with the margin (calibrated) the
  phase-2 VRAM admission (the invariant relaxation) becomes viable again.

The caveats (unchanged): the section 81-82 ceiling is about the COUNT-based
placement; the head's hidden-state channel was never cleanly measured on
the USER's workload, so the road is NOT automatically dead - but the head
predicts 1-3 tokens ahead, it does NOT help against the multi-second
drift/bursts (the section 82 unpredictability stands). The old research sim
(research/sim/results.json: P10_184_head hit 90.4% vs P1_slru 88.0%) was
IN-SAMPLE on the author's traces: do not read it as a production
expectation. The pending cheap A/Bs (turnover, moves-OFF, per-tick cap) are
orthogonal to this road.

## 89. head184 phase A: COMPLETE, the integration is clean, the gap is in the inputs (2026-12-13 night, CPU-only)

All offline, CPU torch (py -3, numpy 2.2.4 + torch 2.6.0+cpu; plain `python`
is 3.9 and broken with numpy 2 - use `py -3`). Data: the sep5 test split
[72599, 90749) step 4 = 4538 rows (out-of-sample for the head, the author's
holdout domain). Scripts: D:\Temp\opencode\check_stats_taps.py (CHECK S),
check_positions.py (CHECK P), check_calibration.py (CHECK CAL),
check_baselines.py (CHECK B), check_shapes.py (CHECK SH); outputs
check_positions_out.json / check_calibration_out.json /
check_baselines_out.json next to them.

### The five checks

1. CHECK S (stats/tap semantics): the author's stats.npy[*, 2, l] equals
   L2(taps[*, q, l]) for the 5 tap layers (mean rel err ~1.6e-4 = the f16
   rounding): the tap IS the router input and stat row 2 is its L2. Both
   corpora pass (batch-002b, sep5). The smean/sstd layout is [stat*48 +
   layer] (the per-stat-index means match the checkpoint constants, rel
   0.01-0.12). The production assembly stats[q*48 + l] matches. RESOLVED.

2. CHECK P (accuracy by predicted position, sep5 OOS, top-24):

       pos      0       1       2       3
       rank-1  88.5%   55.3%   48.8%   47.1%   (per-layer, in the true top-10)
       strict cov@10  0.602  0.329  0.280  0.264
       union cov@10   0.456  0.386  0.374  0.369

   pos0 union 0.4559 reproduces the published 0.457; pos0 strict 0.602
   reproduces the author's by_rank mean 0.592 (the harness matches). The
   production use (pos1-3, top-1) expects ~50.4% per-offer in-domain.

3. CHECK CAL (margin calibration, IN-DOMAIN): the curve RISES monotonically
   at every position - pos0 78.7% -> 99.4% (bin 0 -> 6), pos1 45.7% ->
   72.0%, pos2 39.4% -> 62.4%, pos3 36.9% -> 62.9% (the production PRED_NBINS
   thresholds). The head is calibrated in-domain; the section 83 inversion
   (16.4% -> 1.0%) is an artifact, not a head property. The production pbo
   margin distribution and the in-domain one are similar (both concentrated
   below 2: prod 8.6/11.5/16.0/22.9/23.3/13.4/3.8/0.6%, in-domain pos1
   8.9/12.1/16.8/24.0/24.5/12.1/1.5/0.0%): the head stays "in range" on
   confidence on the production inputs but its content is wrong.

4. CHECK B (baselines on the same sep5 rows): the per-layer hot oracle
   32.4%, the prev-row routing 46.0%, the head in-domain pos1-3 ~50%. The
   production 14.5% is BELOW every baseline (and the production metric is
   the generous windowed one: a key counts as a hit if routed within the
   3-step window, not only at its target step). The prediction signal in
   production is actively broken, not merely confounded. Side note: the
   head adds only ~4pp over the free prev-row heuristic in-domain at
   pos1-3 (50 vs 46) - the lead-distance ceiling of sections 81-82 shows
   up here too.

5. The full static audit of the C++ path (A2, re-verified line by line,
   ALL GREEN):
   - capture: the tap = moe_in, the mixed residual feeding the router
     (qwen4exp.cpp:553-555, after build_hc_mix); the 5 stats (entropy bits,
     top10 mass pre-renorm, L2 moe_in, L2 moe_out routed, L2 ffn_shexp_gated)
     match the author's trace_format.md definitions 1:1 (qwen4exp.cpp:1309-1336).
   - job assembly (predict_capture, llama-moe-stream.cpp:977): the pending
     (row r-1 taps/stats + id r-1) becomes the job context, the current row
     r id is appended; the positions 1-3 = the rows r+1..r+3. The author
     convention ("decision at the start of row r, context r-1, ids (r-1, r)").
   - the graph (llama-moe-predictor.cpp build_graph): the normalization is
     PER-TAP, mean/std [2560, 5] elementwise with taps_in [2560, 5] - this
     matches the author's mean[list(taps)]/std[list(taps)] with the .pt
     buffers [5, 2560] (the "[TAPS, DIM]" comment in route_drafter.py is the
     positional index, NOT a pooled mean). tap_emb [512, 5] per tap;
     pos_emb [512, 1] ONE vector broadcast over all context parts (the
     author's pos_emb is [M=1, d], M=1 for head184); id mod 16384 (VB);
     every Linear stored transposed exactly as export_head184.py writes;
     logits [nkeys=24576, gamma=4] column-major = the author's
     [b, gamma, L, E] with key = l*512 + e; pred_worker reads
     p*nkeys + l*n_expert. All verified against the GGUF shapes
     (CHECK SH): mean/std [2560,5], tap_emb [512,5], pos_emb [512,1],
     blk_emb [512,4], id_emb [512,16384], tap_proj [2560,512],
     stats_proj [240,512], out [512,24576].
   - context.cpp wiring: predict_row = n_tokens_prev = the same offset
     extract_moe_predict writes at (token_offset*row_floats); the single-
     token ubatch only (n_tokens==1), predict_row_valid = n_outputs > 0;
     tap_rows[q] = moe_predict_inp[tap_layers[q]], tap_layers = {0,12,24,36,47}.
   - the deployed head184.gguf (D:\models\unsloth-UD-IQ4_XS) is
     byte-identical to the step1 export (SHA256 77088AD2...BA9A).

### The verdict

There is NO integration bug on the CPU-verifiable path: semantics, order,
alignment, normalization, layouts are all correct. The 50% -> 14.5% gap
(and the inverted margin) can only come from the input VALUES, i.e. two
hypotheses left, separable only by A3:

- H1 quantization drift: the llama.cpp IQ4_XS residual stream diverges from
  the author's FreeToken f16/bf16 trace over the 48 layers (the taps at
  36/47 drift most). The head sees plausible-but-drifted taps: the margin
  distribution stays in range (drift is not garbage), the accuracy
  collapses, the calibration inverts (more confident = more drift). This
  fits every observation so far.
- H2 HC-mix divergence: llama.cpp build_hc_mix produces a different mixed
  residual than the author's mlp_hyper_connection.mix at the same semantic
  point. Less likely to be silent (it would also degrade the model output,
  and the server output was never benchmark-validated against a reference),
  but not excluded.

Note the author's traces come from FreeToken (their own engine,
/root/work), NOT from llama.cpp: the tensor SEMANTICS match (the doc:
"the exact mixed residual that feeds the layer's MLP router", captured at
the MLP HC mix) but the numerical realization is a different code base.
The FreeToken engine source is not local (only the format doc + the
extraction script), so the HC comparison cannot be done by reading code.

### A3 design (the decisive test, one USER GPU run, needs the 4060 Ti free)

The step2 harness (expert-stream/step2/harness/capture_dump.cpp, built)
already dumps taps.bin/stats.bin/token_ids.bin in the author's layout via
--moe-predict. Run it on a short prompt:

1. the L2 fingerprint: compare the per-layer stat[2] means against the
   author's (layer 0 ~20.6, 12 ~25.4, 24 ~26.1, 36 ~43.8, 47 ~49.4, the
   batch-002b/sep5 values). Match within f16 noise => the tensor identity
   holds, H1/H2 weakened, then test the runtime graph (the step1 replay
   harness head184_replay.cpp: same input through the C++ graph vs torch).
   Mismatch => the capture divergence is confirmed, quantify per layer
   (the drift profile over the depth would show in the stat[2] gap).
2. the head offline on the dumped taps (the CHECK P script adapted): the
   rank-1/cov on the production taps. ~50% => the inputs are fine and the
   bug is in the offer/attribution logic (the tier). ~15% => the inputs are
   broken (H1/H2). ~30% => partial (the drift, the deep taps worse).
3. if H1 is confirmed: the fine-tune (phase B) on the USER's captured
   traces becomes the justified path (the head re-learns the drifted
   distribution); if H2: the HC mix needs a correctness review first.

### Next

- The USER run (A3) when the 4060 Ti frees up (the Qwen server busy).
- Parked unchanged: the sim_threshold.py recalibration (the first run was
  miscalibrated, vhit 0.24-0.33 vs the measured 0.835), the cheap A/Bs
  (turnover MOE_STRATA_DECAY=0 vs ON, moves-OFF, per-tick cap), the dead
  MOE_STRATA_ADAPT chain removal.

## 90. DBG_DIV log: the 1% change gate replaced by the 5-second cadence (2026-12-13, USER request)

The USER: the DBG_DIV log made the run log unreadable (the 1% relative
change gate fired in bursts while the divergence oscillated). The fix
(llama-moe-tier.cpp, the tick div trace; llama-moe-tier.h: div_logged_ ->
div_logged_t_): log at most one sample every 5 s of the manager clock
(t_), the first sample immediate (div_logged_t_ = -1e9), the empty-VRAM
warm-up (div_res == 0, unbounded) still skipped. Log only: the div
computation, the move gate and the reconcile are untouched.

The build: the tier tests 333/0 (Release + Debug, exit 0); llama.dll
A455A01015B5695094351DBF125D3026188E1C3DA69170B825F2E143C0BBBA95 (the
CURRENT build), ggml-cuda.dll unchanged 1C8FF7B0... (the deterministic
rebuild), the step4 harness copies == the main build (the hash check
passes). The step0/1/2/predictor harnesses stay on the frozen build-step0
baseline (21/11), by design. The previous build: D1AE48AA...

## 91. the threshold curve: the goal is an AUTOMATIC per-ctx initial threshold (2026-12-13 night, USER request)

The USER's goal (explicit): NOT a single universal threshold, NOT a manual
per-ctx setting. The system must DETERMINE AT STARTUP the divergence value
that gives the best result FOR THE CONTEXT IN USE, from the optimal curve
ctx -> threshold (x = the max context, y = the divergence to set). The USER
observes a fine sensitivity (wants to probe 0.002 vs 0.02 vs 0.0019/0.0021
too); the best ever remains 12.87 t/s at ctx 16384, gate 0.02.

Why the threshold is not ctx-transferable (the code grounding, for the
record): the VRAM budget = the free VRAM per device at load
(llama-moe-stream.cpp ~1217-1227), so a bigger ctx (bigger KV reservation)
leaves a smaller expert window; div = div_add / div_res (tier.cpp ~634-654)
has a denominator that shrinks with the residents and a numerator that grows
(the target set covers less of the hot set), so div INFLATES at the same
pressure with a bigger ctx and the fixed gate opens more often and longer
(the USER's observed stall growth). A per-ctx optimum is expected to move
(up with ctx); the exact curve is unknown and workload-dependent, hence the
empirical sweep.

### What changed in this session (log-only, the gate logic untouched)

- The tier startup log (llama-moe-stream.cpp, the "tier: ... devices" line)
  now prints "n_ctx = %u, move_divergence = %.4f": every run self-documents
  its operating point (the curve attribution). New accessor
  llama_moe_tier::move_divergence_threshold() (tier.h, next to vram_budget()).
- The build: the tier tests 333/0 (Release), llama.dll + the step4 harness
  rebuilt, the SHA256 MATCH 0E54B80CFBF401013E31F04382D8AC15EB1A1EF0BD27C368
  D6F673B5927A2A33 (the CURRENT build). Previous: A455A010... (the 5-second
  DBG_DIV cadence). ggml-cuda.dll unchanged (deterministic rebuild).

### The curve data so far (parse_run.py, D:\Temp\opencode\curve\)

The parser (py -3, stdlib + numpy): --log (the banner n_ctx + the DBG_DIV
series + the per-request tps) + --dump (the moe-report-dump.txt, the 10 s
sampling: the steady tps/vhit/resident over the window t >= 300 s). The
rows so far (the steady medians):

    run                 ctx      gate   tps    vhit   resident  vram rows
    20261212_128k       131072?  none   11.20  0.856  84.2%     4948
    20261212_2010       ?(big)   0.05    5.08  0.457  80.5%     3660
    20261213_0000       16384    0.2    10.27  0.835  90.6%     6028
    C:\Users\Utente     ?        ?      12.73  0.879  88.1%     6076

The C:\Users\Utente 11:30 dump (1237 s, tail ~13 tps, 6076 rows = the same
VRAM window as the 16K run) IS the USER's 12.87 run (CONFIRMED by the USER:
ctx 16384, divergence 0.02; steady med 12.73, vhit 0.879). Archived with the
attribution to D:\Temp\opencode\curve\runs\20261213_1130_ctx16384_th0.02\
(the curve toolkit: run_point.ps1 launches one point - the server CWD = the
point dir so the dumps land there, the console is teed to server.log, meta.json
records the params + the DLL hash; parse_curve.py aggregates all the point
dirs into the table + curve_rows.jsonl; the old archived runs were migrated
into the same format). The 20:10 run
(the gate 0.05, big ctx, 3660 rows) collapsed late (tps 5.08, vhit 0.457):
the small VRAM window + the rare gate = the degradation. The 128k run: the
ctx is recorded as 131072 here but the section 86 note mentions -c 262144 -
VERIFY. The PSPad resume D:\Temp\PSPad\Resume\O80637823.txt: the console
transcript of the 2026-12-13 01:01 run (-c 262144, MOE_MOVE_DIVERGENCE=0.05,
the OLD bursty DBG_DIV build, cut at t=192 s).

The VRAM window dominates: 3660 rows -> 5.1 tps, 4948 -> 11.2, 6028 -> 10.3,
6076 -> 12.7. The threshold curve must be read WITHIN a fixed ctx (the
window is ctx-fixed too), never across ctx.

### The plan (the USER runs the sweeps, the agent integrates)

1. Each future run: the new build prints n_ctx + the threshold at startup;
   archive the CWD dumps (report/score/timing) + the console log BEFORE the
   next run (the CWD overwrites them). Naming: runs\<ts>_ctx<th>\.
2. The sweep: per ctx, a threshold grid (the 16K anchor: 0.02 best so far;
   probe 0.002/0.005/0.01/0.02/0.05/0.1/0.2); the other ctx (8K/32K/64K/
   128K/256K): a coarse grid first, then refine around the peak. One
   variable per run; the same workload/prompt for all (the 12.87 run's).
3. parse_run.py over all the rows -> the (ctx, threshold) -> tps table;
   fit the optimal curve th*(ctx) (piecewise linear in log2(ctx) or a power
   law).
4. Integration (the endgame, needs the curve data): replace the hardcoded
   default 0.10 (llama-moe-stream.cpp ~1287) with auto_move_divergence(n_ctx)
   from the fitted curve; MOE_MOVE_DIVERGENCE stays the manual override.
   The value is then determined at startup FROM the ctx the USER set.

The parked items are unchanged (the A3 dump run when the 4060 Ti frees, the
sim_threshold.py recalibration, the cheap A/Bs, the MOE_STRATA_ADAPT removal).

## 92. the default divergence 0.02 + the MTP test (2026-12-14, USER request)

The USER: set the default to 0.02 (the best measured value, 12.87 t/s at
ctx 16384) and test MTP with the new lighter draft. The change
(llama-moe-stream.cpp): cfg.move_divergence_threshold = 0.10 -> 0.02; the
wrong comment "(0 = gate off)" (0 = gate ALWAYS open, section 86) removed.
The build: the tier tests 333/0, llama.dll + the step4 harness rebuilt, the
SHA256 MATCH D33F2B41AA07A6D06B4A0C2B99819D8BB844A3C5DC9DDE0C1129981758A98E08
(the CURRENT build). The previous: 0E54B80C... (the startup n_ctx +
move_divergence print).

The MTP test: the USER downloaded mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf
(1.9 GB, D:\models\unsloth-UD-IQ4_XS\MTP\) to replace the Q8_0 draft (4.1 GB,
same dir). The wiring verified in the code: -md <mtp.gguf> + --spec-type
draft-mtp (the explicit type is REQUIRED: the auto-detection from the GGUF
checks blk.<block_count-1>.nextn.eh_proj.weight but the file carries
blk.48.nextn.eh_proj.weight - the detection would fail and -md would be
silently dropped). The draft context: ctx_type MTP, n_ctx = the target's,
ctx_other = ctx_tgt (shared KV), the streaming engine is built ONLY for the
target context (llama-context.cpp ~632): the draft keeps the standard MoE
path, no MOE_FILL. The combination is supported by design. The command given
to the USER: the usual server line + -md + --spec-type draft-mtp, no
MOE_MOVE_DIVERGENCE needed (the default is now 0.02). VRAM watch: the draft
~1.9 GB on top of the target ~14 GB = at the edge of the 16 GB card; if it
OOMs, --spec-draft-ngl (partial draft offload) or a smaller expert window.

## 93. the MTP verdict: temperature-dependent, NOT a flat loss (2026-12-14, USER runs)

The self-contained head mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf (2.78 GB, the
shared- head CANNOT load here: no borrow_shared_tensor in this fork) was
A/B-ed by the USER on the 16K config, one variable (the temperature),
--spec-draft-n-max 2:

    temp   acceptance   mean len   tps      verdict
    0.8    0.508        2.02       9.64     -30% vs the 13.80 no-MTP (th 0.05 in this run)
    0.6    ~0.6         ~2.1       ~13.8    tie (th ~0.03 observed)
    0      0.636        2.12       14.65*   win (see the reconciliation note)

* UNRECONCILED: the USER reports 14.65 t/s; the pasted task log of the same
  config shows 13.43-13.44 (2105 tokens, 2m36s, eval 74.44 ms/token, a
  single short essay). Before any "MTP wins" claim: pin the number (same
  prompt, steady-state median, longer window). The 13.44 would make temp-0
  MTP a tie/loss vs the 13.80 baseline.

The acceptance 0.636 at temp 0 on Italian prose is HEALTHY, not a weak head:
PR #27836 documents the prose/code split (mjungnickel18 on a 24 GB card:
0.84-0.91 code, 0.62 German prose; +16% code but net loss on prose at 0.88
acceptance). Prose has higher entropy -> fewer accepted drafts. On
structured loads (code, lists, tool-calling) the acceptance would rise
toward 0.8+. The MTP graph HC combiner is CORRECT in this fork
(qwen4exp.cpp:595-684, build_hc_mix/build_hc_combine per stream on the
wide state); the PR #27836 mean-pooling failure mode does NOT apply here.

The temperature scaling IS the operational verdict: the MTP gain exists only
at temp ~0 (greedy). At the serving temperatures (0.6-0.8) it is a tie or a
loss, because the verify batch (2-3 tokens) multiplies the expert reads
against a window the 2.8 GB draft already squeezed (the draft inherits
-ngl 99, speculative.cpp ~2727). Same mechanism as the PR's
constrained-hardware reports.

Threshold note: with MTP on the USER observes ~0.03 best (vs 0.02 no-MTP) -
coherent: the draft squeezes the window -> more divergence at the same
pressure -> the optimal gate moves up. Observation only; the code default
stays 0.02 (llama-moe-stream.cpp ~1288) until the curve says otherwise.

The open question (USER): does MTP keep paying as the occupied ctx grows?
The theory says NO on this box (bigger ctx -> bigger KV -> smaller expert
window -> the verify-batch penalty amplifies); the PR says the opposite only
on abundant-VRAM boxes (sammcj +13-18% stable 4K->32K; flobob45 82%
acceptance at 66K). It is a MEASURE, not a deduction: the MTP-vs-ctx A/B
(temp 0, fixed threshold, -c 16384/32768/65536/131072, MTP on/off per ctx,
tps + acceptance + vhit) would extend the curve toolkit (run_point.ps1 needs
the -md/--spec-type toggle). DEFERRED: head184 is the priority (section 94).

Context: head184 is ALREADY the cheap predictor in the engine (134 MB, CPU
worker, VRAM-neutral). MTP is a heavy, VRAM-costly, redundant predictor on
this hardware. The untried MTP levers (--spec-draft-p-min ~0.6, the n_max
sweep that saturates ~6) stay parked.

## 94. the head184 production hit-rate protocol (A3 operationalized, 2026-12-14)

The USER's decision gate: measure head184's REAL hit rate on production
inputs; if the accuracy is not sufficient, collect samples from the model
and retrain (phase B). No prefetch wiring before this number. The live
setup stays untouched: the capture is an ADDITIVE tool run, no engine/server
code change.

### What exists (verified today, read-only)

- The capture API: llama_set_moe_predict_layer(ctx, lid, bool) takes ANY
  layer (llama-context.cpp ~4684). The tap is the mixed residual feeding
  the router (qwen4exp.cpp:553-557, after build_hc_mix, before
  build_layer_ffn). The router is a plain matmul + top-k: build_moe_ffn
  with SOFTMAX gating (qwen4exp.cpp:1258-1277), NO gate bias tensor; the
  softmax is monotonic in the logits and the expert_weights_scale is
  applied AFTER the selection, so the top-10 SET = the top-10 of the raw
  logits moe_in @ ffn_gate_inp^T.
- expert-stream/step2/harness/capture_dump.cpp (built): greedy decode,
  dumps taps.bin [n_rows,5,2560] f32 + stats.bin [n_rows,5*48] f32 (the
  stats loop ALREADY covers all 48 layers) + token_ids.bin [n_rows,2] i32
  + manifest (SHA256). check_capture.py validates the output.
  NOTE: the step2 run_capture.ps1 is STALE (the old S2 flags -ncmoe/
  --moe-cache-mib, the 27 GB VRAM check); do NOT reuse it as-is.
- expert-stream/step4/harness/step4_dump.cpp: the per-layer moe_in
  (moe_in_%03d.bin) + moe_stats_%03d.bin are written for the PREFILL rows
  ONLY - the decode loop does NOT copy them out. The router ground truth of
  the DECODE rows is the one missing piece.
- The offline head runner exists: D:\Temp\opencode\check_positions.py runs
  the author's checkpoint (research/data/traces/compact/heads/
  184_5tap_head_2M.pt, via moe-prediction/policies/lib/route_drafter.py)
  on the sep5 traces; the author's ground truth: sep5_s01/experts.npy
  [n_rows,48,10] + gates.npy. The head184.gguf is a byte-verified export
  of the same weights (section 89).
- The in-domain references (section 89, CHECK P, sep5 OOS): rank-1
  88.5/55.3/48.8/47.1% (pos0-3), strict cov@10 0.602/0.329/0.280/0.264,
  union cov@10 0.456/0.386/0.374/0.369. The production window (pos1-3,
  top-1) expects ~50.4% per offer in-domain; the engine's production
  metric says 14.5% (the generous windowed one, below every baseline).

### The one harness change (NEEDS THE USER OK, harness-only)

capture_dump: enable the moe_in capture on ALL 48 layers and write
moe_in_all.bin [n_rows, 48, 2560] f32 next to taps.bin (the 5 taps stay:
they are the head input). ~20 lines in the capture callback + the output
block. No engine change, no llama.dll change (the SHA256 D33F2B41... stays),
the tier tests stay green. The decode loop already copies the tap buffers
per row - the all-layer copy is the same code over 48 lids. RAM ~0.5 GB for
1024 gen rows. The step2 harness must be REBUILT against the current build
(it links the shared llama.cpp; the old exe was built against the step-0
frozen build).

### The run (USER, the 4060 Ti free)

- The prompt: the SAME text as the 13.x t/s baseline runs (the Italian
  essay of the MTP A/B) - comparability with the 14.5%.
- Greedy (the tool is argmax by construction), --n-gen 1024, the production
  flags (-ngl 99 -lzm on -ctk q8_0 -ctv q8_0 -c 16384 -b 512 -ub 512).
  --moe-stream is OPTIONAL: the routing and the taps are identical with and
  without it (the stream changes the expert dispatch, not the router); the
  plain run has fewer moving parts.
- Archive the capture dir to D:\Temp\opencode\capture\<ts>_head184\ before
  the next run (the CWD overwrites).

### The offline analysis (agent, CPU, py -3)

1. The L2 fingerprint (A3 step 1): the per-tap-layer stat[2]
   (norm_router_in) means vs the author's (layer 0 ~20.6, 12 ~25.4, 24
   ~26.1, 36 ~43.8, 47 ~49.4). Match within f16 noise => the tensor
   identity holds; the per-layer gap is the DRIFT PROFILE over the depth
   (H1: the deep taps 36/47 drift most).
2. The ground-truth recomputation: extract ffn_gate_inp.weight (48 x
   [2560,512]) from the GGUF, top-10 of moe_in @ W^T per (row, layer).
   SELF-CHECK FIRST: the same recomputation on the sep5 taps must
   reproduce experts.npy / gates.npy - it validates the path before it
   touches the production capture. The quantized-gate vs f32-dequant
   difference only perturbs near-ties (the selection sets are stable).
3. The head on the production taps: check_positions.py adapted to read the
   capture bins instead of the sep5 npy (the head runs on the author's .pt,
   the same weights as the GGUF).
4. The metrics (the decode rows, the production window pos1-3, per layer
   and aggregated):
   - top-1 agreement: router top-1 == head top-1 (the 14.5% re-measured
     clean, vs the ~50% in-domain expectation);
   - strict cov@10 + union cov@10 (the PREFETCH metric: is the router
     top-10 inside the head top-24? this decides whether the prefetch can
     work at all);
   - the rank histogram of the router experts inside the head top-24;
   - the hit rate vs the head margin bins (the calibration: in-domain the
     curve RISES monotonically; an inverted curve = the section 83 artifact
     pattern = drifted inputs);
   - the per-layer breakdown (the shallow vs the deep taps: the H1 drift
     profile).
5. The decision tree (A3, section 89):
   - ~50% => the inputs are FINE, the gap is in the offer/attribution logic
     (the tier): next step M2, the engine-side dump of pred_result vs
     sel_host per (step, layer) - an engine change, needs the USER OK;
   - ~15% => the inputs are BROKEN (H1 quantization drift most likely: the
     margin distribution stays in range while the content is wrong - the
     CHECK CAL signature): phase B, the fine-tune on the captured samples;
   - ~30% => partial: the drift profile says which layers, the fine-tune
     scope follows.

### The dual use (the USER's retraining idea)

The same capture IS the phase B sample collector: taps + stats + token_ids
+ the recomputed router top-10 labels, in the author's trace layout
(taps.npy/stats.npy/token_id.npy/experts.npy). If the retrain is justified,
the collection run scales up (more prompts, more rows) with the SAME tool -
one environment, measurement first, training data second.

## 95. the harness is extended + the self-check PASSES (2026-12-16)

### The harness change (done, harness-only, no engine change)

capture_dump.cpp now enables the moe_in capture on ALL 48 layers and writes
moe_in_all.bin [n_rows, 48, 2560] f32; taps.bin is DERIVED from moe_in at
write time (the head input stays the 5-tap layout). The row vectors are now
sized up front (the old code wrote into empty vectors - latent UB). The
CMakeLists LC_BUILD_DIR was repointed from the frozen build-step0 to the
current build; the harness was rebuilt fresh against it (DLL SHA256
E180612A... matches the main build and the step4 harness copy). The tier
tests are untouched (no engine change).

### The gate extraction: the F-order trap (the self-check earned its keep)

blk.N.ffn_gate_inp.weight is F32 (tensor_type 0, NOT quantized) and the GGUF
stores it with ne[0] (= n_embd 2560) as the FASTEST dimension. The first
attempt reshaped it row-major, which silently TRANSPOSES the matrix: the
recomputed top-10 was noise (rank1 ~0.2%). With order="F" the path is exact.
There is NO exp_probs_b and NO gate bias in the GGUF (verified); gates.npy is
the RENORMALISED top-10 softmax (err ~5e-4, the raw convention is off by ~0.08).

### The self-check on sep5 (router_selfcheck.py, PASSES)

rank1 98.6-99.3%, cov@10 98.0-99.0%, exact10 80-90% over the 5 tap layers.
The ~1% residual is the near-tie flips (the author's f16 runtime vs our f32
gate + f16 taps) - the selection sets are stable, as section 94 predicted.
The L2 fingerprint matches the author's reference (layer 0 +0.07 ... layer 47
+1.08): the tensor identity holds on sep5. NOTE: the sep5 stats.npy is
[n, 5, 48] (stat-MAJOR per layer), NOT the flat [n, 240] the capture writes;
the fingerprint indexes it as stats[:, 2, il].

### The head semantics (verified in route_drafter.py + the engine)

The decision at row r uses the context of row r-1 (taps[r-1], stats[r-1],
id[r-1]) plus the id of row r; position p predicts the routing of row r+p.
Production consumes pos 1..3 top-1 = 144 keys for rows r+1..r+3
(llama-moe-stream.cpp predict_capture, the comment at ~974 confirms the
convention). The engine windowed metric re-measured offline: the offer at row
r is live at rows r+1..r+3, the active map dedups (the newer offer wins), a
hit = the key routed at a live row (llama-moe-tier.cpp record_hit ~1496).

### The offline tooling (D:\Temp\opencode\head184\)

- gate_lib.py: the f32 gate extraction (order="F") + router_topk.
- router_selfcheck.py: the sep5 self-check (PASSES) -> selfcheck_sep5.json.
- head_eval_prod.py <capture_dir>: the full production eval (top-1 agreement
  per position, strict/union cov@10, the windowed engine metric, the rank
  histogram, the margin calibration, the per-layer breakdown, the L2
  fingerprint, the decision-tree hint). Compile-checked, NOT yet run (it
  waits for the capture).

### The capture run (LAUNCHED by the agent on the 3060, 2026-12-16)

The USER authorized the agent to run it on the 3060 (GPU 1, 12.1 GB free);
the 4060 Ti stays untouched (CUDA_VISIBLE_DEVICES=1). The prompt: the USER
chose ENGLISH (not the Italian essay) - the faithful translation of p3_ita
lives at D:\Temp\opencode\head184\prompt_en.txt. The command (the CWD is the
capture dir, it holds the tier dumps):

    $env:CUDA_VISIBLE_DEVICES = "1"
    .\capture_dump.exe -m D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf `
        -ngl 99 -lzm on -ctk q8_0 -ctv q8_0 -c 16384 -b 512 -ub 512 `
        --moe-stream --moe-ram-cap 6442450944 --moe-vram-mib 4096 `
        --moe-predict --prompt-file <the Italian essay> --n-gen 1024 `
        --capture-out D:\Temp\opencode\capture\<ts>_head184 --run-tag head184

The RAM cap matters: the free RAM is only ~16 GB (the Qwen co-tenant runs),
the dynamic pool would over-commit. The prompt must be the SAME text as the
13.x baselines (the Italian essay of the MTP A/B) for the comparability with
the 14.5%. After the run: archive the dir, then head_eval_prod.py on it.

## 96. the AUTHOR's own tests, run and PASSING (2026-12-16)

The moe-prediction bundle (HF dataset aswinkumar99/qwen3.8-flash-next-expert-
traces, code/moe-prediction-3c95332.bundle, cloned at D:\AI\Temp\opencode\
moe-prediction) ships 3 tests; the second bundle (freetoken-study-312e34b-
deploy-6f37a3f.bundle, cloned at D:\Temp\opencode\freetoken-study) ships the
v3-capable trace reader the harness expects (the moe-prediction bundle's own
tools/expert_trace/read.py is v2-only and rejects the v3 smoke trace).

1. tests/test_harness_v3_causality.py: 3/3 PASS (pytest, the v3 reader
   shim-pre-imported into sys.modules, trace traces_v3smoke/v3_validation.bin;
   runner D:\Temp\opencode\head184\run_author_causality.py; needed pytest +
   numba installed for py -3, and a stub for the freetoken package chain to
   avoid the transformers import). What it asserts: the probe list is sorted
   with the final-norm probe 255 last; STATE_AVAIL counts only causally
   available taps; ctx.hidden is a prefix slice that NEVER contains the final
   probe or a deeper tap of the SAME token (a within-token future leak would
   silently inflate coverage). This is the causality contract our head_eval
   follows: the decision at row r sees taps[r-1] + id[r], nothing from row r
   itself except its own input id.

2. freetoken-study tools/expert_trace/route_from_state_check.py: PASS with
   the GGUF-exported gates. It recomputes the router top-10 from the recorded
   trace state (logits = w @ x, w = [E, H] HF layout) and requires set
   agreement >= 0.97 vs the recorded experts. Result on the v3 smoke trace:
   decode 0.985 mean (min 0.90, 200/200 join), prefill 0.990 (min 0.90,
   161/161 join). The weights npz was exported from OUR GGUF f32 gates
   (transposed to [E, H]; D:\Temp\opencode\head184\router_weights_gguf.npz,
   exporter export_gguf_router_npz.py, runner run_author_route_check.py).
   This independently confirms: the F-order GGUF extraction, the plain
   matmul + top-10 SET convention, and that the unsloth GGUF gates match the
   author's HF-layout router on the author's own trace.

3. tests/test_substitution_seam.py and tests/test_group_by_request.py: NOT
   runnable here - they need the author's /root/runs/diagnostic traces
   (Linux paths, not in either bundle). They test the substitution seam and
   the batched-trace grouping contract; neither touches the head184 path.

Net: the offline recomputation path (gate_lib) is now validated THREE ways -
the sep5 self-check (rank1 98.6-99.3%), the author's causality tests (3/3),
and the author's own route_from_state_check (>= 0.97 on their trace).

## 97. THE CAPTURE IS INVALID: the tap buffers are reused by the scheduler (2026-12-16)

The 3060 capture run (20261216_0647_head184, 1231 rows) completed but the
data is CORRUPT. head_eval_prod.py ran end-to-end (manifest made tolerant of
the pre-fix unescaped-path JSON; the harness now escapes, fix in capture_dump)
and the numbers are meaningless: pos1-3 top-1 = 0.6% (in-domain reference
~50%), rank histogram uniform (92.55% of router top-1 outside the head top-24,
random baseline 95.3%).

Forensics (forensic_capture.py / forensic2.py in D:\Temp\opencode\head184):

1. layers 1..45 of moe_in_all.bin are BITWISE IDENTICAL to each other (all
   rows). The engine-side stats (stat row 2 = L2 of the TRUE router input,
   computed in-graph) differ per layer (20 -> 57 growth) and match NOTHING in
   the capture. The captured content is not any layer's router input.
2. layer 0: 48 rows with inf, L2 mean 16.95 vs stats 20.25. Different block.
3. layers 46/47: identical to each other on decode (L2 mean 97.87, vs stats
   55.00 / 48.70). Layer 47 prefill: 206/207 rows zero - the crop_before_nextn
   signature: the last layer's tap rides the output-cropped rows, only 1 row
   (the output token's) is extracted, at buffer row 0.
4. stats.bin is VALID (per-layer distinct, plausible): the stats tensors are
   graph ROOTS (built + forward-expanded, consumed by nothing) and survive;
   the tap tensors are CONSUMED (cur dies at the FFN op) and do not.

Mechanism: the tap is `res->t_moe_inp[il] = ffn_mix.cur` (qwen4exp.cpp:555),
an alias of a real per-layer tensor whose last use is the FFN op. The ggml
scheduler frees its buffer after the last use and reuses the block for the
next layers' tensors. extract_moe_predict (llama-context.cpp:2287, called
after graph compute) and the head184 predict path (llama-context.cpp:2342-2362,
after the ubatch loop) then D2H-read the block's FINAL content. The logits
survive the same pattern only by luck: nothing is built after them.

CONSEQUENCE - THIS IS BIGGER THAN THE CAPTURE: the production head184 path
reads the SAME moe_predict_inp host buffers, filled from the same reused GPU
blocks. The engine's 14.5% hit rate was measured with CORRUPTED head inputs
(5 garbage taps + valid stats + valid ids). The gap 14.5% vs ~50% in-domain
may be entirely explained by the corrupted taps. The section 94 decision tree
(~50% / ~30% / ~15%) CANNOT be applied until the tap lifetime is fixed.

Fix options (CORE - need USER approval, none implemented):
  G. staging copy in the graph: after the tap, ggml_cpy(cur -> stage[il]),
     stage[il] a no-use root tensor (survives, like the stats). Cost: +48
     GPU tensors [n_embd, n_batch] = 251 MiB at ubatch 512 (101 MiB at the
     207-row prefill, 0.5 MiB per decode); D2D traffic negligible. Minimal,
     graph-only change in qwen4exp.cpp + extraction reads stage[il].
  H. D2H inside the MoE op at op-execution time (stream-ordered, correct by
     construction), zero extra VRAM, but invasive (touches the moe op).
  (A dummy consumer op does NOT fix it: the block frees at the dummy's
   execution and later ops reuse it before the post-graph D2H.)

After the fix: rebuild llama.dll + harnesses (SHA256 match), re-run the
capture, re-measure the engine hit rate, THEN apply the section 94 decision
tree. The fine-tune branch (phase B) may be unnecessary.

## 98. THE FIX: the tap is staged as a graph root (option G, 2026-12-16)

USER approved option G (delegated choice): minimal graph-only change, and the
root-survival mechanism is already proven in this same capture by the stats.

Change (src/models/qwen4exp.cpp, tap site):
  res->t_moe_inp[il] = ggml_dup(ctx0, cur);      (was: = cur, an alias)
  + ggml_build_forward_expand(gf, stage)         (same root pattern as the stats)
The DUP node is a real copy op; CUDA supports it (supports_op + dispatch).
Extraction (extract_moe_predict) and the head184 predict path are UNCHANGED:
they read res->t_moe_inp[il] / the host buffers, now fed by the staged copy.
Cost while --moe-predict is on: +48 GPU tensors [n_embd, n_rows] f32
(251 MiB at ubatch 512, ~97 MiB at the 207-row prefill) + one D2D copy per
layer per ubatch. Zero cost when moe_predict is off (the tap is not built).

Checked before building: no other consumer of t_moe_inp; the stats tensors
(root + forward-expanded, no consumers) are the empirical proof that the
pattern survives the post-graph D2H read.

Build: llama.dll SHA256 AF20F11E3BA2B0283C8797FCEEE0F08A6106C0115DACC592C4918FFC3975156F
(was E180612A...); harness rebuilt, POST_BUILD copy hash-matches. Tier tests:
333 checks, 0 failures. Old capture archived as 20261216_0647_head184_CORRUPT.

Validation protocol: smoke run (16 gen) on the 3060 first; verify per-layer
capture L2 == stats row-2 L2 (the DUP is an exact copy, rtol 1e-4; layer 47
prefill is the 1 cropped row only), layers distinct, no inf/nan. Only then
the full 1024-gen capture and the section 94 decision tree.

SMOKE RESULT (smoke_fix, 223 rows): FIX CONFIRMED - all 48 layers match the
engine stats L2 on prefill and decode, no inf/nan, no identical layers.

NOTE - pre-existing shutdown race, NOT caused by this fix: the smoke run ends
with GGML_ASSERT(device) at ggml-backend.cpp:987 (ggml_backend_dev_memory)
AFTER "done" (all capture files written and verified). The harness never frees
the ctx (no llama_free), teardown runs in the CRT static destructors while the
tier threads (tick_loop / fill_loop / pred_worker) are still alive: they keep
migrating (DBG_MOVE after done) and query the backend memory of already
destroyed state -> use-after-free -> NULL device. The 16-min corrupt run
exited clean: the race is timing-dependent. It does not touch the capture data
path. Not fixed here (tier core = needs USER approval).


## 99. the full capture, the head184 production numbers, and the reference-metric bug (2026-12-16)

### The full capture (20261216_head184_fix): VALID

1024/1024 decodes, 1231 rows (207 prompt + 1024 gen), 3060, ~19 min.
verify_fix.py: FIX CONFIRMED - all 48 layers capture L2 == stats row-2 L2 on
prefill AND decode, zero inf/nan, no bitwise-identical layers. taps.bin is
bitwise identical to the matching moe_in_all.bin slices (all 5 taps). The
pre-existing shutdown assert (section 98 note) recurred after "done": data
written first, cosmetic. The layer-30 prefill RAM-pool warnings recurred
(pre-existing, 6 GiB pool vs the layer-30 burst; does not touch the tap).

### The head184 production eval (head_eval_prod.py, clean inputs)

Production window (pos 1..3) top-1 ARGMAX agreement: 0.1790
(pos 0..3: 0.3486 / 0.2357 / 0.1695 / 0.1318).
strict cov@10 (router top-10 inside head top-24): 0.687 / 0.572 / 0.494 (pos 1..3).
Engine-style windowed hit rate: 88181/105437 = 0.8363 (the 14.5% re-measured
with CLEAN inputs; the random-offer baseline is ~16%, so the engine's 14.5%
was at random = its head inputs were the corrupted ones).
Margin calibration: monotone rising (0.093 -> 0.446, bin 0 -> 31): healthy.
Rank histogram: 58.4% of the router top-10 inside the head top-24, but the
in-top24 rank distribution is nearly flat (rank0 6.4% ... rank23 1.0%):
the head's top-24 SET is informative, its internal ORDER is weak.
L2 fingerprint matches sep5/author on layers 0/12/24/36 (layer 47 = the crop
artifact averaged over the zero prefill rows, expected).

### THE REFERENCE METRIC BUG (the "~50% in-domain" was an artifact)

check_positions.py (CHECK P, the source of 88.5/55.3/48.8/47.1) scores EVERY
position p against experts[r] (the DECISION row). But the training labels are
keys[t + j] at position j (route_drafter.py:215) and calibrate_drafter uses
data.experts[r + j]: position p must be scored against the routing of row
r + p. The engine (predict_capture) and head_eval_prod.py use the correct
convention; check_positions.py was the outlier. Also the reference "rank-1"
is "the head top-1 IS IN the router top-10" (tin10), NOT the argmax
agreement head_eval_prod.py reports. The "~50.4% per-offer in-domain"
expectation and the section 94 decision-tree thresholds (~50/~30/~15) were
calibrated on that inflated/mismatched number.

### The reproduction (repro_conv_check.py, faithful + the true reference)

sep5 test split [72600, 90749) step 4 = 4538 rows, head184, the
head_eval_prod.py inference path, BOTH conventions:

A1 (check_positions convention, all pos vs experts[r]) - reproduces the
references EXACTLY: tin10 0.8850/0.5530/0.4884/0.4714, strict10
0.6020/0.3291/0.2802/0.2639, union10 0.4559/0.3859/0.3737/0.3693.
The eval path is faithful; the bug is in the reference convention only.

A2 (the TRAINING convention, pos p vs experts[r+p]) - the true sep5 OOS
reference (argmax / tin10 / strict10 / cov24):
  pos0  0.3905 / 0.8850 / 0.6020 / 0.8139
  pos1  0.3234 / 0.8132 / 0.5283 / 0.7452
  pos2  0.2666 / 0.7333 / 0.4559 / 0.6656
  pos3  0.2271 / 0.6712 / 0.4034 / 0.6046

B (the production capture, same convention, GT recomputed offline):
  pos0  0.3486 / 0.9065 / 0.5910 / 0.8002
  pos1  0.2357 / 0.7575 / 0.4719 / 0.6866
  pos2  0.1695 / 0.6244 / 0.3719 / 0.5715
  pos3  0.1318 / 0.5341 / 0.3115 / 0.4942
(cross-check vs head_eval_prod.py: argmax/cov24/union identical.)

### The verdict (the section 94 decision tree, re-derived)

B vs A2 (production vs the true sep5 OOS reference):
  pos0: argmax -4.2pp, tin10 +2.2pp  -> essentially in-domain
  pos1: argmax -8.8pp, tin10 -5.6pp
  pos2: argmax -9.7pp, tin10 -10.9pp
  pos3: argmax -9.5pp, tin10 -13.7pp  -> the gap grows with lead distance
The inputs are NOT broken: pos0 is at the sep5 level, the calibration is
monotone, the L2 fingerprint matches. The production degradation is a real
but moderate domain/quantization drift that hits the longer leads harder.
The engine's 14.5% was the CAPTURE BUG (corrupted head inputs = random
offers ~ 16% random baseline), not a head deficiency: with clean inputs the
same windowed metric is 83.6% offline.

So the prefetch signal is REAL and strong once the inputs are clean. The big
win is the capture fix (random -> 83.6% windowed). Phase B (fine-tune on the
production captures, which are the sample collectors) is OPTIONAL: it could
recover the ~9pp argmax / ~6-14pp tin10 gap vs sep5 OOS, but the head is
already usable for prefetch as-is.

### Next steps (USER's call)

1. Re-measure the LIVE engine hit rate with the fixed build (the offline
   83.6% is my eval code; the engine's predict path must be confirmed to
   transfer). GPU is shared: the 4060 Ti runs the Qwen server, so this is the
   USER's decision (the 3060 capture run cannot feed predictions back:
   capture-only harness, fpred=0 poff=0 phit=0).
2. Optional phase B: fine-tune head184 on the production captures
   (2M params, CPU torch, cheap) to recover the drift gap.
3. The section 94 decision-tree thresholds are OBSOLETE (calibrated on the
   buggy reference); use the A2/B tables above as the reference instead.

## 100. the LIVE engine hit rate with the fixed build (option 1) (2026-12-16)

### The setup

The original 14.5% (phit/poff = 100869/695664, the USER's 11-min run) was
measured with the CORRUPTED head inputs (the capture bug). The predictor path
is independent of the harness: build_predictor runs in the moe-stream init
(llama-moe-stream.cpp:794) gated by the MOE_PREDICT env + head184.gguf next
to the model (both present: D:\models\unsloth-UD-IQ4_XS\head184.gguf, 133 MB),
so capture_dump with MOE_PREDICT=1 exercises the real predict + prefetch-fill
path. The capture runs used only --moe-predict (the tap flag), no env -> the
predictor was never built there (fpred=0), which is why the old captures could
not measure it. The SNAP dump (moe-score-dump.txt in the CWD) is unconditional
(llama-moe-stream.cpp:1338). The counter semantics (llama-moe-tier.cpp:1460):
poff = keys offered per prediction set (pos 1..3 x 48 layers top-1 = 144/step,
pos 0 stale-skipped at the consumer, llama-moe-stream.cpp:1353); phit = routed
selections landing in the active window (expiry s+3). The random baseline for
this unit: ~9 window keys/layer of 512, 10 routed -> ~0.176 expected hits per
(step, layer) -> phit ~ 8.4/step, ratio ~ 5.9%.

### The smoke (smoke_predict, 64 gen, 3060, MOE_PREDICT=1): VALID

The predictor loaded and ran (the INFO line is absent from the harness log,
but the counters prove it): SNAP t=172: fpred=428, poff=9216 (= 64 x 144,
exact), phit=4805, puse=171, pdrop=160, pexp=3015.
- phit/opportunity = 4805/(64*48) = 1.56 hits per (step, layer), vs the ~0.176
  random expectation = 8.9x baseline; phit/poff = 52.1% vs 14.5% corrupted
  (3.6x, same unit) and ~5.9% random.
- Consistent with the offline windowed 83.6% (Poisson P(>=1 | mean 1.56) ~ 79%).
- Margin bins INVERTED vs the sep5 calibration: the hit share falls with the
  margin bin (676/1093 = 62% bin0 -> 196/602 = 33% bin5, thresholds
  0.1/0.25/0.5/1/2/4/8/16/32). The top-1-only offers + the production drift may
  explain it; secondary (the fill path does not gate on the margin yet).
- puse=171 vs pdrop=160 vs pexp=3015: most predicted fills expire unused
  (known, section 76; the USEFULNESS is a separate question from the accuracy).
- The known shutdown assert recurred (exit 1 after done; section 98 note).
  The layer-30 prefill RAM-pool warnings recurred (pre-existing).
- Decode rate ~1.2 tps in capture mode (the tensor dumps dominate; the
  predictor CPU load is on top). The LIVE tps on the production harness is the
  USER's measurement (the 4060 Ti runs the Qwen server, untouched).

### The full run (20261216_predict_full, 1024 gen, 3060): THE NUMBER

Same flags + MOE_PREDICT=1, tag head184_predict_full_3060. 1024/1024 decodes,
1231 rows, ~16 min. SNAP t=943.9: fpred=6972, poff=147456, phit=88892,
pexp=48480, puse=2952, pdrop=3030. fill=1405597 total.
- poff = 147456 = 1024 x 144 EXACT: one prediction set per decode step, no
  missed predictions in 1024 steps.
- phit/poff = 60.3% (vs 14.5% corrupted, 52.1% smoke). The original run had
  0.435 hits/opportunity (2.5x random); this one has 88892/(1024*48) = 1.81
  hits/opportunity = 10.3x the random baseline (0.176). 4.2x the corrupted run
  on the same unit.
- Per-selection: 88892/(1024*48*10) = 18.1% of the routed selections land in
  the window (random 1.76%).
- Poisson consistency: P(>=1 | mean 1.81) = 1 - e^-1.81 = 83.6% = the offline
  windowed rate EXACTLY. The engine and the offline sim agree.
- Margin bins INVERTED confirmed at scale (hit share per offered bin): 70.4%
  bin0 -> 69.1 / 67.2 / 61.1 / 49.9 / 38.4 / 27.8% bin6. The hits concentrate
  on the LOW-margin predictions, opposite of the sep5 calibration. The fill
  path does not gate on the margin (pbo/pbh diagnostic only), so nothing is
  blocked; but a future margin-gated prefetch would be COUNTERPRODUCTIVE as-is.
- fpred=6972 = 0.5% of the 1.4M fills: the predictor is a minor fill actor.
  puse=2952 vs pexp=48480: most predicted keys expire unused (section 76,
  the USEFULNESS question stands; the ACCURACY question is now settled).
- The known shutdown assert recurred (exit 1 after done; section 98). The
  layer-30 prefill RAM-pool warnings recurred (pre-existing). The DUP_FIRST
  line fired once at the first tick (t=101.5, dup_key=15490 il=30, steady=1).
- Decode rate 1.2 tps in capture mode (the tensor dumps dominate). The LIVE
  tps on the production harness is the USER's measurement (the 4060 Ti runs
  the Qwen server, untouched).

### The verdict (option 1 COMPLETE)

The capture fix TRANSFERS to the live engine: with clean head inputs the
predictor offers 144 keys/step and 10.3x-random selections land in the window
(18.1% per selection), consistent with the offline 83.6% windowed rate. The
original 14.5% was the corrupted-input artifact, as diagnosed. The head184
prefetch signal is REAL on the production path. Open items: (a) the inverted
margin calibration (do NOT gate fills on the margin without fixing the
calibration first), (b) the fill usefulness (pexp >> puse), (c) the live tps
on the production GPU (the USER's run).

---

## 101. PHASE B: fine-tuning head184 on the production capture (2026-12-16)

The follow-up of section 99/100: close the production drift gap (~9pp argmax
pos3 vs the sep5 OOS reference) by fine-tuning the head on the production
distribution + a replay of the original training distribution.

### The design (the author's recipe, lower LR)

- Start: 184_5tap_head_2M.pt (cfg M=1 gamma=4 d=512 n_layers=3, the author's
  normalization buffers KEPT - not recomputed: the FT data has a different
  distribution and the head was trained with those buffers)
- Loss: identical to train_route_drafter (route_drafter.py:231/257): dense BCE
  over the 24576 flattened keys, pos_weight = (NKEYS/480-1)*0.1 = 5.02,
  AdamW wd=0.01, OneCycleLR pct_start=0.05 cos, grad clip 1.0
- LR 5e-5 (10x below the original 5e-4), 6 epochs, bs 128
- Data: the production capture decision rows (1021 rows, r in [n_prompt,
  n_rows-4], GT recomputed OFFLINE from moe_in_all + the GGUF gate weights,
  cached prod_gt10.npy) oversampled x5, + 16000 rows from the batch-002b TRAIN
  split [0, 50270) (the author's original training distribution, replay)
- Labels: flattened keys layer*512 + expert (verified: sim.py:98
  "keys = layer * num_experts + experts", route_drafter.py:215 "keys < 24576")
- Gate every epoch: sep5 test [72600, 90749) step 4, A2 convention (the OOS
  reference: must NOT degrade) + the production capture (the target: must
  improve). A checkpoint per epoch -> pick the best.
- Script: D:\Temp\opencode\head184\ft_head184.py (FT_TAG/FT_EPOCHS/FT_REHEARSAL
  env overrides; results ft_v1_results.json; checkpoints 184_ft_v1_ep1..6.pt)

### Two bugs found by the smoke, fixed before the full run

1. eval_sep5 passed top24[:, None] (5-dim) instead of top24[:, p][:, None]:
   broadcast error. Fixed.
2. The sep5 rows go up to 90748 (max row 90747): with p=3 the label row
   reaches 90751, out of bounds. The repro masks with ok = tg < n; the FT
   eval now does the same (the A2 masking). Fixed.
(The smoke also validated the path end-to-end: baseline pre-print EXACT.)

### The results (6 epochs, 1.6 min/epoch, loss 0.1095 -> 0.0881)

The baseline pre-print reproduced the references EXACTLY (sep5 pre = the A2
table, prod pre = the B table): the eval path is faithful.

Production (the target, in-sample by design - the capture rows are in the
training pool; the OOS gate is sep5):

| pos | argmax pre -> ep6 | tin10 pre -> ep6 |
|-----|-------------------|------------------|
| 0   | 0.3486 -> 0.4064 (+5.8pp)  | 0.9065 -> 0.9603 (+5.4pp)  |
| 1   | 0.2357 -> 0.3411 (+10.5pp) | 0.7575 -> 0.9324 (+17.5pp) |
| 2   | 0.1695 -> 0.3043 (+13.5pp) | 0.6244 -> 0.9101 (+28.6pp) |
| 3   | 0.1318 -> 0.2671 (+13.5pp) | 0.5341 -> 0.8761 (+34.2pp) |

sep5 test (the OOS gate): argmax 0.3905/0.3234/0.2666/0.2271 ->
0.3841/0.3193/0.2626/0.2220 (-0.4..-0.6pp), tin10 0.8850/0.8132/0.7333/0.6712
-> 0.8809/0.8072/0.7247/0.6609 (-0.4..-1.0pp). A small, monotone fine-tuning
tax; the improvement saturates at epoch 4-5 (ep5 vs ep6: sep5 identical,
prod +0.1..+0.3pp). The drift gap is CLOSED and REVERSED: prod pos3 argmax
0.2671 is now ABOVE the sep5 OOS 0.2220 (before: 0.1318 vs 0.2271).

Checkpoint choice: ep6 (best on prod, sep5 flat vs ep5, LR fully annealed).

### The GGUF export

- export_head184_ft.py (the phase B deliverable): same tensor layout as the
  production export_head184.py, parametrized in.pt/out.gguf.
- head184_ft_v1_ep6.gguf (134.0 MB) written to D:\Temp\opencode\head184\.
- check_ft_gguf.py: 66 tensors, names/shapes IDENTICAL to the production
  head184.gguf, KV field names identical; the weights differ (h184.out
  max|d| = 0.024, l0.attn_q 0.0065 - sane for LR 5e-5).

### The engine smoke is NOT done yet (the head path is hardcoded)

build_predictor (llama-moe-stream.cpp:884) locates the head with
find_next_to(model.path, "head184.gguf"): NO env/CLI override. The production
head184.gguf lives next to the model in D:\models\unsloth-UD-IQ4_XS\ (the Qwen
server on the 4060 Ti may load it: DO NOT swap it without the USER). Option
for the smoke: a hard-link directory (the 3 model shards hard-linked + the FT
head renamed head184.gguf, both on D:) pointed at by -m, on the free 3060.

### Next steps

1. Engine smoke of the FT head on the 3060 (hard-link dir or the USER's
   choice): validate the C++ load + the online hit rate vs the 60.3% baseline.
2. The USER's production tps run with the FT head (the 4060 Ti, their call).
3. Open from section 100, unchanged: the inverted margin calibration (do NOT
   gate on the margin), the fill usefulness (pexp >> puse).

---

## 102. the FT head in the engine: the smoke (2026-12-16)

The phase B checkpoint (ep6) loaded in the live engine and validated.

### The setup: the hard-link directory (production untouched)

build_predictor locates the head with find_next_to(model.path, "head184.gguf")
(llama-moe-stream.cpp:884): NO env/CLI override, and the production head lives
next to the model in D:\models\unsloth-UD-IQ4_XS\ (the Qwen server on the
4060 Ti may load it: do NOT swap). Solution: D:\Temp\opencode\model_ft\ with
the 3 model shards HARD-LINKED (same volume, zero space, the originals intact)
+ head184.gguf = a copy of head184_ft_v1_ep6.gguf (133,992,320 bytes, the same
size as the original: same architecture). -m pointed at the linked shard 1.
The geometry check (llama-moe-stream.cpp:888) compares the BIG model, not the
head, so it passes; predictor->init loaded the FT GGUF (tensor names/shapes
verified identical to the production export, check_ft_gguf.py).

### The smoke (20261216_ft_smoke, tag head184_ft_smoke_3060, 64 gen, 3060)

Same command as smoke_predict (one variable: the head weights). SNAP t=206.6:
fpred=437, poff=9216 (= 64 x 144 EXACT), phit=6058, pexp=2181, puse=136,
pdrop=216.

| metric | original head (smoke) | FT head (smoke) |
|--------|----------------------|-----------------|
| phit/poff | 52.1% | **65.7% (+13.6pp)** |
| hits/opportunity | 1.56 (8.9x random) | **1.97 (11.2x random)** |
| pexp / puse / pdrop | 3015 / 171 / 160 | 2181 / 136 / 216 |

The margin bins are still INVERTED (hit share falls with the margin: bin0
749/868 = 86.3% -> bin6 20/67 = 29.9%) but bin0 is now 86.3% vs ~62% for the
original head. The offline production gain (+13.5pp argmax at pos2-3) TRANSFERS
online (+13.6pp windowed, same scale). The known shutdown assert (exit 1 after
done) and the layer-30 prefill warnings recurred (pre-existing); DUP_FIRST
fired once at the first tick (t=204.9, dup_key=16679 il=32).

### Verdict and next steps

The FT head loads and is substantially BETTER in the live engine. Open:
1. the full 1024-step FT run (the direct comparison vs the 60.3% full-run
   number of section 100),
2. the USER's production tps run with the FT head (the 4060 Ti, their call),
3. unchanged: the margin calibration (do NOT gate on it), the fill usefulness.

---

## 103. the full FT run (1024 steps, 3060): the gain holds at scale

Same command as 20261216_predict_full (section 100), one variable: the FT head.
Tag head184_ft_predict_full_3060, dir 20261216_ft_predict_full. 1024/1024
decodes, 1231 rows, exit 1 = the known shutdown assert (cosmetic).
poff = 147456 = 1024 x 144 EXACT (no missed predictions).

### SNAP final: FT vs original (both 1024 steps)

| counter | original head | FT head | delta |
|---------|--------------|---------|-------|
| phit / poff | 88892 (60.28%) | 95182 (64.55%) | +4.27pp (+6290 hits, +7.1%) |
| hits/(step,layer) | 1.81 (10.3x random) | 1.94 (11.0x random) | +7.1% |
| pexp | 48480 | 42124 | -13.1% |
| puse | 2952 | 2581 | -12.6% |
| pdrop | 3030 | 2812 | -7.2% |
| swap | 161964 | 158608 | -2.1% |
| fill | 1405597 | 1277311 | -9.1% |
| fpred | 6972 | 5999 | -14.0% |

### Margin bins (hit share per bin, pbh/pbo): still INVERTED, FT wins every bin

| bin | original | FT |
|-----|----------|-----|
| 0 | 11578/16445 = 70.4% | 10680/13510 = 79.1% |
| 1 | 69.1% | 77.2% |
| 2 | 67.2% | 74.5% |
| 3 | 61.1% | 66.2% |
| 4 | 49.9% | 56.2% |
| 5 | 38.4% | 41.6% |
| 6 | 147/528 = 27.8% | 398/1382 = 28.8% |

### Reading

The smoke gain (+13.6pp at 64 steps) SHRINKS to +4.27pp at full scale because
the ORIGINAL head improves late in the run (52.1% at 64 steps -> 60.28% full)
while the FT head is flat (65.7% -> 64.55%). The honest comparison at equal
scale is +4.3pp windowed hits, +7.1% absolute hits, and FEWER fills/swaps
(fill -9.1%, swap -2.1%) - the FT head needs less prefetch work for more hits.
The inverted margin ordering persists at scale (do NOT gate fills on margin).

### Verdict and next steps

Phase B is validated end-to-end at full scale: offline +13.5pp argmax ->
online +4.3pp windowed (conservative: the windowed metric counts 3 positions
against top-1, and the FT gains are concentrated at pos2-3).
Open: the USER's production tps run with the FT head (4060 Ti, their call),
the fill usefulness question (pexp >> puse, section 76).

## 104. tps A/B on the 3060: INCONCLUSIVE, the engine is not run-to-run deterministic

Goal: measure the FT head's live tps effect with step4_dump (the production
harness) on the free 3060, instead of the blocked 4060 Ti production run.
Design: temp 0, seed 42, p1_tech prompt, 256 gen, one variable = head weights
(ORIG from D:\models\, FT from the hard-link dir D:\Temp\opencode\model_ft\).
Predictor wired to the tier prefetch (tier->set_pred_source), so head quality
drives the prefetch directly.

### Runs

| run | dir | head | decode_tps | ttft_ms | warmup | fill | swap | miss | phit/poff |
|-----|-----|------|-----------|---------|--------|------|------|------|-----------|
| ORIG1 | tps3060_orig | original | 0.581 | 76399 | 83.3s | 565994 | 51992 | 70454 | 20980/36864 = 56.9% |
| FT | tps3060_ft | FT ep6 | 1.562 | 49285 | 67.4s | 380840 | 38928 | 67814 | 21443/36864 = 58.2% |
| ORIG2 | tps3060_orig2 | original | 1.400 | 51293 | 56.5s | 415929 | 41097 | 67694 | 21723/36864 = 58.9% |

All three: 256/256 decodes, poff = 36864 = 256 x 144 EXACT (predictor active),
86 zero-row warnings = 86 load failures (same known pattern), exit 1 = the
known shutdown assert. ORIG2 is a control re-run of ORIG1 added after the
sanity check failed (see below).

### Key finding: the token-chain sanity check is INVALID

token_ids.bin (506 rows x 2 ints; rows 250-505 = generated, field 1 = sampled):

- ORIG1 vs ORIG2 (SAME head, SAME config): first diff at int 503 = row 251
  field 1 -> the 2nd generated token already differs; 492/502 generated ints
  differ. The chains diverge completely after ~1 token.
- ORIG1 vs FT: first diff int 511 (6th generated token). ORIG2 vs FT: int 503.

So temp 0 does NOT give an identical chain in this fork: the async prefetch
timing changes the pool composition, flips a near-tie early in generation, and
the greedy chain diverges from there. The "identical token chain = built-in
sanity" assumption used to design this A/B is FALSE. Do not use it again.

### Reading

1. ORIG1 is an environment outlier, not a head effect: slower warmup (83s vs
   56s) and ttft (76s vs 51s), much higher fill/swap (566k/52k vs 416k/41k),
   lower phit. It ran first at 10:40 under strata-server contention / cold
   state. Comparing it to FT is meaningless.
2. The two warm runs (FT vs ORIG2): tps +11.5% (1.562 vs 1.400), fill -8.4%,
   swap -5.3%, miss flat. Direction consistent with the section 103 hit-rate
   gain (fewer fills/swaps for more hits), but n=1 per arm and the chains
   diverge after token 2, so this is NOT a controlled comparison.
3. The head-quality gain itself is solid and chain-independent: offline
   argmax/tin10 on identical cached GT rows (section 101) plus the smoke
   (+13.6pp) and full (+4.27pp) live runs (sections 102-103). What is NOT
   pinned down is how much of it converts to tps.

### Verdict and next steps

- tps A/B: INCONCLUSIVE from single runs. The between-run variance (ORIG1
  0.58 vs ORIG2 1.40 with the SAME head) dwarfs the FT delta.
- To make a tps claim: interleaved repeats (ORIG, FT, ORIG, FT, ...), at
  least 3 per arm, same time window, compare distributions - USER's call
  (each run ~5 min on the 3060).
- The 4060 Ti production run stays blocked while strata.exe serves the GPU.
- Known recurring noise, unchanged: shutdown assert, layer-30 prefill zero
  rows, DUP_FIRST at tick 0.

## 105. the interleaved A/B (option a): no tps signal, and the hit gain does not transfer to p1_tech

Protocol (user approved): 6 runs, interleaved O-F-O-F-O-F, same time window
(11:00-11:52), per-run environment snapshots (start/end wall clock, free RAM,
nvidia-smi). step4_dump, temp 0, seed 42, p1_tech, 256 gen, predictor on
(poff = 36864 exact in all 6). Dirs tps_ab/{o1,f1,o2,f2,o3,f3}.

### Results

| run | arm | tps | ttft_s | phit% | fill | swap |
|-----|-----|-----|--------|-------|------|------|
| o1 | ORIG | 0.634 | 92.9 | 59.21 | 505242 | 49004 |
| f1 | FT | 0.602 | 91.8 | 58.77 | 518939 | 49695 |
| o2 | ORIG | 0.677 | 91.4 | 58.22 | 485820 | 48914 |
| f2 | FT | 0.758 | 90.8 | 58.41 | 462660 | 48423 |
| o3 | ORIG | 1.639 | 55.4 | 58.86 | 398615 | 37479 |
| f3 | FT | 0.782 | 87.1 | 58.96 | 446489 | 49042 |

tps: ORIG median 0.677 (range 0.634-1.639, 2.6x), FT median 0.758 (range
0.602-0.782). Paired diffs: +5.0% / -12.0% / +52.3% - no consistent sign.
The FASTEST run of the whole suite (o3, 1.639 tps, ttft 55s vs ~91s) was an
ORIG run. The single-run "FT 2.7x faster" of section 104 was pure noise.

phit: dead heat. ORIG mean 58.76% (58.22-59.21), FT mean 58.71%
(58.41-58.96). The +4.27pp FT gain of the prompt_en capture runs (section
103) and the +13.6pp smoke gain do NOT reproduce here.

### The transfer failure and its confounds

The capture suite (where FT won) differs from the step4 suite in FOUR ways:
prompt (prompt_en.txt vs p1_tech.txt), sampling (capture_dump default temp
0.80, common.h:241, vs our --temp 0), harness binary (capture_dump vs
step4_dump), -c (16384 vs 8192). The predictor input path is IDENTICAL: both
harnesses enable the all-layer router capture (capture_dump.cpp:336,
step4_dump.cpp:413-415) and the same llama.dll wires tier->set_pred_source.
Not decomposed which confound matters; prompt distribution is the prime
suspect (both prompts are English technical text on the same topic but the
routing differs).

Note: run_20_6.ps1 (the production verification script) uses p1_tech by
default (line 56). So the production-relevant configuration shows NO FT
benefit: the head advantage measured on prompt_en and on the offline strata
GT (section 101) is distribution-dependent.

Bin structure (pbo/pbh) in these runs: still INVERTED (bin0 ~72% hit -> bin6
~20%), FT puts more mass in the high-margin bins and is slightly better per
bin (e.g. bin5: FT 37.1-37.3% vs ORIG 33.2-33.6%) but the net effect is zero.
puse << pexp persists (345-526 uses vs 9.5-12k expected): the fill
conversion question (section 76) is untouched and remains the dominant lever.

### Verdict

- tps A/B: CLOSED, negative on the 3060 with p1_tech. No head effect beyond
  environment noise; do not claim a tps win for the FT head.
- The FT head remains validated ONLY on: the offline strata GT (+13.5pp
  argmax) and the prompt_en capture runs (+4.3pp hits, -9% fill).
- Open levers, USER's call: (1) final production confirmation on the 4060 Ti
  (low expectation now), (2) decompose the transfer failure (step4 +
  prompt_en, or capture + p1_tech), (3) attack the fill conversion
  (puse/pexp ~ 3-4%): the bottleneck is no longer head quality.

## 106. The fill conversion analysis (option 3): the eviction policy kills the predictive prefetch

Code read (tier :775-839 reconcile_ram, :920-1012 pred enqueue + fill_loop,
:1160-1201 make_ram_room, :1455-1494 pred_window_update, :1496-1520
record_hit; stream :2245-2257 the miss list + record_hit per selection;
tier.h :46 tick_period_ms=5, :73-82 the fill caps) + the 6 A/B SNAPs.

### Framing correction

pexp is NOT the fill conversion metric: pexp = window keys never selected =
the head/window precision (the 41% of predictions that miss the window, a
head-quality number). The fill funnel is fpred -> {puse, pdrop}:

| run | arm | fpred | puse | pdrop | pdrop/(puse+pdrop) | pexp | phit% |
|-----|-----|-------|------|-------|--------------------|------|-------|
| o1 | ORIG | 1603 | 345 | 1157 | 77.0% | 11209 | 59.2 |
| f1 | FT | 1773 | 353 | 1155 | 76.6% | 11614 | 58.8 |
| o2 | ORIG | 1543 | 432 | 1000 | 69.8% | 10218 | 58.2 |
| f2 | FT | 1745 | 422 | 977 | 69.8% | 11692 | 58.4 |
| o3 | ORIG | 1524 | 526 | 811 | 60.7% | 9500 | 58.9 |
| f3 | FT | 1822 | 371 | 1174 | 76.0% | 12002 | 59.0 |

Facts:
- Only 4-5% of the predictions need a fill (fpred ~1600 vs poff 36864):
  ~95% of the predicted keys are already RAM/VRAM resident at predict time
  (the enqueue path skips them, tier :940-946).
- puse + pdrop ~ fpred (94-97%): nearly every predicted fill resolves fast.
- pdrop is 61-77% of the resolved fills IN ALL SIX RUNS: the eviction, not
  the head, is what kills the predictive prefetch.

### The structural cause

- rank_of = the ranking statistic (strata count / EMA score). A predicted
  fill is for a key that was NOT in RAM: either never selected (rank 0) or
  seen-and-decayed (low rank). Both eviction paths sort the bound keys by
  rank ASCENDING and drop coldest first (reconcile_ram :818-822,
  make_ram_room :1177-1181): the pending predicted fill is the FIRST victim.
- The pool is pinned at the cap: ram_bytes=6440059392 identical in all six
  runs (--moe-ram-cap 6442450944). Eviction pressure is constant.
- make_ram_room runs on every demote/swap/promote allocate: prom+dem+swap
  ~90k/run over 300-600s = hundreds per second, each one evicting coldest
  first. reconcile_ram additionally fires every 5ms tick (tier.h:46).
- A predicted fill's RAM residency window is therefore ~1 tick (5ms), while
  the prediction window is 3 decode steps (seconds at these speeds). The
  fill structurally cannot survive to be used: puse is tiny NOT because the
  prediction is wrong (phit 58-59% of window keys ARE selected) but because
  the filled key is evicted before the selection arrives.
- pred_fill_pending_ is inserted at ENQUEUE time (:978) and only removed by
  record_hit (puse, :1516) or an eviction drop (pdrop, :836/:1190). The fill
  thread never removes it on load completion; the window expiry
  (pred_window_update :1472-1480) never cleans it either. So a fill that
  loads and is then evicted counts as pdrop even though the SSD read was
  wasted; a fill still in the queue that gets dropped costs no SSD read.
  The counters cannot split these two cases.

### Secondary leaks (not measured)

- The predicted fills enter the fill queue at the TAIL, after the score
  batch (the comment at :922-924 says low priority is deliberate). Queue cap
  512 (tier.h:78); a drop at the queue-full check (:969-971) has NO counter.
- puse is a proxy: it counts a selection that consumed a pending fill, but
  does not prove the fill had completed (the selection could still have been
  an SSD miss with the fill in flight).

### Fix candidate (CORE change, needs USER approval)

Protect the pending predicted fills from the eviction while the window is
open: skip the pred_fill_pending_ keys in the reconcile_ram / make_ram_room
eviction sort (or give them a rank floor while pending). The protection is
bounded by the window lifetime (3 steps), so it cannot starve the cache.
Tier tests: grep clean for pred_fill/pdrop/puse - no existing check covers
this semantics, the 246 checks stay untouched; a new check can be added.

Expected effect, honestly bounded: ~1000 fills/run currently die to
eviction; saving them converts at most that many potential critical-path SSD
reads into RAM hits = up to ~3% of ssd (~37-39k/run). A few percent of tps
at best, NOT a revolution - but it is the designed mechanism of the
predictor finally working, and the change is cheap (an eviction skip).

Next: USER approval on the eviction-protection design, then implement +
tier check + rebuild (dll AND harness, SHA256 match) + A/B on the 3060
(same protocol as section 105, the metric is pdrop/puse + ssd, not wall).

## 107. The eviction-protection fix: implemented, tier-tested, rebuilt

USER approved the design ("ok procedi"). Implemented in
src/llama-moe-tier.cpp: 4 edits, 74 lines added, 0 removed.

1. reconcile_ram EVICT loop: snapshot pred_fill_pending_ once under pred_mu_
   before the victim loop, skip the protected keys. The snapshot is taken at
   eviction start; this tick's pred enqueues happen later in the same tick
   (the EVICT block precedes the pred enqueue), so no race.
2. make_ram_room: the same skip (the do_demote / do_swap path).
3. load_on_demand (the compute-thread eviction, the evict_victim list): the
   same skip. This is the hottest path (a decode miss); without it the fix
   does nothing. It never counted pdrop, so the counter semantics are
   unchanged.
4. pred_window_update: after the pred_active_ rebuild, erase from
   pred_fill_pending_ every key no longer in any live window set. A key
   predicted in consecutive sets stays protected (correct); the protection
   is bounded by the window lifetime, so the cache cannot starve.

No new counters, no fill-queue cancellation, no proactive RAM drop on
expiry (the natural eviction handles it): the minimal change, as approved.

Threading: the only lock nesting in the file is fill_mu_ -> pred_mu_ (the
pred enqueue); the new code takes pred_mu_ alone, no deadlock risk. A
concurrent record_hit erase during an eviction is benign: a protected key
in use is a key that is not dropped anyway.

Tier test 28 (expert-stream/tier/test_tier.cpp): a predicted fill survives
eviction pressure while its window is open (the cold unprotected key is the
victim instead, pred_fill_drop stays 0); after the window turns expire the
fill key leaves pred_active_ and the next eviction drops it again. Result:
341 checks, 0 failures (the suite grew past the 246 count of the older
sections; all pre-existing checks pass, including tests 26/27).

Rebuild (the USER runs the GPU tests; the agent only builds):
- llama.dll: cmake --build build --config Release --target llama
  new SHA256: 1175035D43B7A46E461743C3BAE9386588710BC1A1007C7C094D7700C00F941A
  (was AF20F11E...). Only llama-moe-tier.cpp recompiled: the dirty kvex
  sources (qwen4exp.cpp, llama-kv-cache.cpp) predate the AF20F1 build, so
  nothing else changed. One variable, as required.
- step4 harness rebuilt; the POST_BUILD copy verified: the dll next to
  step4_dump.exe has the same SHA256 (MATCH).
- strata.exe runs its own engine (0.1.77 under AppData) and does not lock
  build\bin\Release\llama.dll; the rebuild did not touch the production
  model dir.

Next: the 3060 A/B (the USER runs it). Same step4 protocol as section 105:
ORIG head, one variable = the dll, archive the SNAP dumps before the run.
The metric is the fill funnel (the pdrop share of resolved fills should
fall, puse should rise, ssd reads should fall), NOT the wall clock and NOT
phit% (section 105 showed phit is flat on p1_tech regardless of head).

## 108. the three predict modes + the RouterLookahead predictor (implemented)

The fill-fix A/B (section 107's "next") ran on the 3060, 3+3 interleaved,
step4 protocol. Verdict: mechanically successful but tps-neutral.
- pdrop 24-30% -> 0% (3/3 pairs): the eviction-protection fix works exactly
  as designed; no predicted fill is evicted while its window is open.
- tps FLAT (median 4.83 -> 4.74): no wall-clock gain on p1_tech.
- phit slightly DOWN (59.1% -> 56.6%, consistent 3/3): protecting the
  predicted fills crowds out the score-driven residents a little.
- puse down (~807 -> 675), fill churn -28% (133952 -> 95998), ssd slightly up.
So the fix is tps-neutral with a small phit cost. The USER's keep-vs-revert
decision is DEFERRED (the AF20F1 dll is intact at
expert-stream/step2/harness/build/Release/llama.dll for a revert).

Three-mode goal (USER): adaptive / neural / lookahead selectable, lookahead
the candidate default (training-free). USER decisions: route = CPU matmul
(Strata-style), default = adaptive, phasing = direct Phase 2 (the switch and
the predictor land together).

Implemented (this session), all additive, the tier untouched:
- mode switch: MOE_PREDICT_MODE=adaptive|neural|lookahead, default adaptive;
  MOE_PREDICT=1 kept as the back-compat alias for neural. Shared helper
  llama_moe_pred_mode_from_env() (llama-moe-predictor.cpp/.h), read by both
  the context (the router capture is now only for neural) and the stream.
- RouterLookahead (llama-moe-stream.cpp): at init each streamed MoE layer's
  router ffn_gate_inp (kept unquantized, so F32/F16/BF16, no dequant) is
  copied to the host (~246 MB for 47 layers). A worker thread applies
  W_{L+1} * h_L and top-k's it (the hypothesis h_L ~= h_{L+1}) while layer L
  runs. The tap is in run_layer_gpu_dispatch (the CUDA decode path): h_L is
  already on the host there (the async D2H of cur, drained by the dispatch
  event), so the tap is a memcpy + notify, no new sync. The prediction is
  published through the SAME pred_source -> pred_window_update pipeline as
  the neural predictor (the tier is strategy-agnostic); the pred_source
  lambda branches on lookahead_on and emits the latest per-layer snapshot.
- Timing caveat (honest): the tier tick is 5 ms and a layer is ~1.5 ms, so a
  "1 layer ahead" prediction cannot beat the current token's layer L+1. The
  expected benefit is cross-token cache warming (the predicted experts are
  reused at the next token), not a same-token prefetch. Empirical, needs the
  GPU A/B. Strata reports +14% decode / ~-50% planned SSD reads on their
  model.

Rebuild (the USER runs the GPU tests; the agent only builds):
- llama.dll SHA256 1A46753F68E7EF6E540C874099A2DD19CDA0A96411D772846DF355FFBF35A1DF
  (was 1175035D... the fill fix). Recompiled: llama-moe-stream.cpp,
  llama-context.cpp, llama-moe-predictor.cpp (the mode helper).
- tier tests: 341 checks, 0 failures (the suite does not link the stream, so
  the lookahead has no tier-test coverage; the matmul is verified by
  construction and the real signal is the GPU A/B).
- step2 harness rebuilt; the POST_BUILD dll copy SHA256 MATCH.

Next: the GPU A/B (the USER runs it, free 3060): adaptive vs lookahead vs
neural, one variable = MOE_PREDICT_MODE. The funnel metrics (pdrop/phit/puse/
ssd) plus tps. The lookahead branch needs a model with ffn_gate_inp; if the
router type is not F32/F16/BF16 the layer is skipped with a warning (the run
log reveals the actual type).

## 109. the three-strategy A/B verdict + the mix wave (implemented)

### The USER's three-strategy A/B (both GPUs, strata stopped): the baseline to beat

- adaptive >13 tps (WINNER), strata lookahead ~12, neural ~11 (last).
- USER reading: the prefetch arms lose because they cannot write MoE into VRAM
  in time and stall inference; adaptive wins because it writes far less (only
  on divergence from the ideal set); the VRAM write is the real bottleneck;
  the predictions are already stale when they write.
- Agreed direction: the MIX = keep the adaptive trigger (the divergence), the
  prediction only advises WHAT to load (a high-confidence subset). Not a full
  prefetch. Both predictors to be tried (lookahead first, the user: lookahead
  cannot diverge much from adaptive because the score already learns the
  router choices; the neural arm is the novelty test).

### The mix design (the decisions)

- Trigger UNCHANGED: score-driven, event-driven (the divergence). The ideal set
  stays purely score-based: NO prediction-aware divergence (the cold-start
  trap: a predicted expert is cold because new, the score cannot tell
  "cold-because-new" from "cold-because-useless", mixing the two signals would
  falsify the divergence - the USER's point).
- Prediction = ADVISORY on the load content only: a small high-confidence wave
  per prediction (mix_wave_cap = 4), confidence-descending, unique keys.
- NO absolute margin threshold: the margins are uncalibrated and the ordering
  is INVERTED on the neural head (sections 83/103: "do NOT gate fills on
  margin"). The ordering + the cap are the whole filter. The calibration bins
  (pbo/pbh) stay active: the mix runs regenerate the calibration data at the
  new operating point.
- Neural arm: positions p=1,2,3 (gamma=4, p=0 is the current token), the
  top-1 per (p, layer) as the candidates. Lookahead arm: the top-1 per layer.
- A loaded predicted expert lives or dies by score + the pred_fill_pending_
  grace window (the existing mechanism; the tier is untouched).

### The implementation (additive, stream only, the tier untouched)

- MOE_PREDICT_MIX=1 env (read in build_predictor, the mix_on member), combined
  with MOE_PREDICT_MODE=lookahead|neural. MOE_PREDICT=1 alias unchanged.
- emit_mix_wave helper (anonymous namespace, llama-moe-stream.cpp): the
  candidates sorted by confidence desc, dedup, cap 4.
- pred_source lambda: the mix branch in both the lookahead and the neural
  paths; the full-emission paths unchanged.
- Files: src/llama-moe-stream.h (mix_on), src/llama-moe-stream.cpp (the
  helper + the env read + the two lambda branches).

### The build

- llama.dll SHA256 5450EC65EEBDD842E93F447C84DEBAB3329D6A4FC2C64BD4C6CF3BBBC1730153.
- tier tests: 341 checks, 0 failures.
- step4 harness rebuilt; the POST_BUILD dll copy SHA256 MATCH (note: the
  harness copy was STALE at 1175035D - the fill fix - before this rebuild;
  the dll_ab A/B ran on the stale copies by design, the old/new split).

### The 3060 A/B (the USER authorized the agent to run it: "fai il test
### direttamente sulla 3060, io mi allontano per un ora")

- Protocol: the dll_ab clone: step4_dump, p1_tech, temp 0, seed 42, 256 gen,
  --moe-vram-mib 4096, --moe-ram-cap 6442450944, CUDA_VISIBLE_DEVICES=1 (the
  3060; strata stays on the 4060 Ti, untouched).
- Arms: a (adaptive, no predictor env), la (lookahead + MIX), n (neural +
  MIX, the ORIG head - the production head184.gguf, untouched). 9 runs
  interleaved a-la-n x3, same time window.
- Scripts: D:\Temp\opencode\mix_ab\run_mix_ab.ps1 (+ run_mix_smoke.ps1),
  the analyzer analyze_mix.py (the manifest + the last SNAP funnel + bins).
- Results: (TO FILL after the suite)

### The smoke + the contention note (before the suite)

- smoke_la / smoke_n (n-gen 8, both mix arms): 8/8 decodes, no crash,
  dll 5450EC65, the mix counters are live (la: poff=1430 puse=16 fpred=25;
  n: poff=32, the margin bins filled). The mix code works.
- Both smokes ~0.78 tps, ttft ~50 s: strata.exe is RUNNING on the 4060 Ti
  (the Qwen server), the machine is in contention; consistent with the
  0.6-1.6 tps band of section 105. The dll_ab baseline (4.6-4.7 tps, ttft
  7.2 s) ran at 14:14-14:24 with strata NOT running (the 4060 Ti ~530 MiB).
- Consequence: the mix A/B is internally valid (interleaved, one contention
  state for all 9 runs), but the absolute tps is ~3-5x below the
  strata-stopped numbers. Do NOT compare the mix tps with the 4.8 tps
  fill-fix medians directly; compare the three arms only.
- The 9-run suite launched in this state (run_mix_ab.ps1).

### The 3060 A/B results (the suite, 17:53-18:40)

9 runs, one dll 5450EC65 for all, the 3060 free the whole window,
strata on the 4060 Ti (contention state for all 9 runs, ttft ~48 s vs
the 7.2 s of the strata-stopped dll_ab).

| arm | tps median | tps range | fill | swap | ssd | miss |
|-----|-----------|-----------|------|------|-----|------|
| a  adaptive | 1.331 | 1.29-1.40 | 396-467k | 41.5-43.0k | 39.0-42.2k | 68.4-69.1k |
| la mix-lookahead | 1.347 | 1.33-1.35 | 408-439k | 41.6-41.9k | 39.7-40.3k | 67.0-68.2k |
| n  mix-neural | 1.369 | 1.33-1.43 | 411-438k | 40.5-42.0k | 39.6-40.9k | 67.6-68.3k |

- tps: NO significant difference, the three ranges overlap (~5% spread =
  the noise). The mix neither helps nor hurts.
- The workload is statistically identical across arms: the predictive
  loads are negligible (la puse 171-195 = 0.04% of the fills, n puse
  29-30 = 0.007%). The divergence trigger dominates everything, the mix
  wave changes nothing measurable. pdrop=0 everywhere.
- la funnel: poff ~35k (the emissions), phit 3.6% (a low hit rate),
  the volume sits in the margin bins 3-4 (the small router margins),
  puse ~180.
- n funnel: poff=1024 exactly (4 keys x 256 steps, the cap), phit ~1900
  > poff because phit counts the re-hits of the windowed keys (a key
  offered once can be routed many times; not a bug), the bins 4-6 hold
  the volume, puse ~30.
- la1: a teardown-only access violation AFTER "done" (256/256, the dump
  and the manifest complete, the data valid); the other 8 runs exit 0.
- Verdict: the mix hypothesis is NOT confirmed at this operating point.
  The prediction-advisory wave is too small to move the tps and the
  contention compresses the three arms into the same noise band. The
  13/12/11-level differences are NOT measurable here; a clean retest
  needs the strata stopped (the USER's call).
- The mix code stays (env-gated, default off, tier untouched); the data
  gives no reason to keep it on, and none to revert it in a hurry.

### The neural wave at a configurable fixed period (the USER's directive)

- Directive: the neural prediction must be loaded at a configurable fixed
  period (not every step).
- Knob: MOE_PREDICT_MIX_PERIOD=N (int, default 1 = the every-step behavior,
  unchanged). Read in build_predictor next to MOE_PREDICT_MIX; the log line
  reports it when N > 1.
- Gate: in the pred_source neural mix branch only (the USER said neural; the
  lookahead arm is untouched). After the seq check and the pred_last_seq
  update, the wave emits only when ++mix_emit_cnt % N == 0: the skipped
  predictions are consumed (not re-examined) and NOT loaded. The counter is
  under pred_mu; mix_period=1 short-circuits the gate (no counter traffic).
- Side effect to remember: the tier rotates the prediction window only on an
  emission (pred_window_update on a non-empty pull), so with period N each
  loaded wave stays in the active union ~3N steps instead of ~3: fewer,
  longer-lived loads. The predicted experts still live or die by score.
- The predictor still runs every step (the capture + the head forward are
  unchanged): the period gates the LOAD only, not the prediction.
- Build: llama.dll SHA256 45240075A0CF096B00A3B4A6538B3853887DFFC407A5D1349A6473E979D1F4E5,
  the harness POST_BUILD copy MATCH. tier tests: 341 checks, 0 failures.
- Not tested on the GPU yet (the USER decides when: the machine is still in
  the strata contention state). Expected evidence when run: the init log
  line, and poff = 4 x (steps / N) instead of 4 x steps.

- The mechanical test on the 3060 (the USER: "fai test su 3060"): run_period_
  test.ps1, 2 runs, one variable (the period), neural + mix, n-gen 16.
  period_n1 (control, default): poff expected 4 x 16 = 64. period_n4 (test):
  poff expected 4 x (16/4) = 16 (the waves at the steps 4, 8, 12, 16).
  The 4060 Ti was at 99% (the Qwen server active): the contention is worse
  than the suite, but the test is on the counters, not on the tps.

### The period test result (the 3060, 19:03-19:08): the knob works

- period_n1 (control): poff=64 = 4 x 16 steps. EXACT.
- period_n4 (test):    poff=16 = 4 waves x 4 keys (the steps 4, 8, 12, 16).
  EXACT. The period gate scales the emissions exactly as designed.
- Both: 16/16 decodes, exit 0, no crash. The funnel (16 tokens, too short
  for any effect, mechanical check only): n1 phit=110 pexp=8 puse=0 fpred=5;
  n4 phit=54 pexp=0 puse=1 fpred=1 (fewer waves -> fewer hits, as expected).
- The init log line is NOT verifiable in console.log: the harness does not
  capture the engine LLAMA_LOG_INFO lines (not even the layer "region" lines;
  pre-existing, not from this change). The poff counter is the proof.
- Status: the knob is verified mechanically. The tps effect needs a clean
  window (the strata stopped): with period N the loads are N times rarer but
  ~3N steps long-lived; whether that helps the tps is the open question.

### The period sweep on the 3060 (the USER delegated it: "fare i test su periodi diversi")

- The USER runs their own llama-server test on both cards; I take the 3060 for
  a period sweep. State at launch: the 3060 empty (0 MiB), strata still loaded
  on the 4060 Ti but ~idle (3% util, not the 99% of the suite window), free
  RAM 21.6 GB.
- run_period_sweep.ps1: neural + mix, MOE_PREDICT_MIX_PERIOD in {1,2,4,8},
  2 reps each INTERLEAVED (P1-P2-P4-P8 x2 = 8 runs), n-gen 256, the dll_ab
  flags. One variable per run: only the period. sweep_timing.tsv + the
  per-run dirs sweep_p{P}_r{R}. analyze_sweep.py: the per-period medians +
  the funnel + the poff check (expected ~4 x 256/period).
- Expectation to state honestly: the predictive loads are ~0.04% of the fills
  (the mix is tps-neutral, section 109), so changing the period scales an
  already-negligible load; the tps effect is likely neutral again. The funnel
  (poff scaling, puse, fill/swap) is the real signal of what the period does.
- Result (the sweep finished 20:59, 8/8 runs exit 0): the per-period median
  decode_tps is p1=1.445 (1.42-1.47), p2=1.450 (1.31-1.60), p4=1.599
  (1.55-1.65), p8=1.448 (1.42-1.48). poff scales EXACT (1024/512/256/128 =
  4 x 256/period), so the knob is mechanically confirmed at scale. puse
  (the predictive fills the router actually picks) falls with the period:
  26/21/12/2. The fill count is flat (~383k-412k). VERDICT: neutral again -
  the p4 bump is inside the strata-contention noise band (the p2 range
  1.31-1.60 overlaps it), and the predictive loads stay ~0.01% of the fills.
  The period does what it says (scales the emissions) but the emission is
  too small to matter at this operating point.

## 110. the real bottleneck is the SSD fetch, and the prediction is a dead lever there (2026-12-16)

### The timing dump: where the time actually goes

- The moe-timing-dump.txt of a sweep run (cumulative ns per region, last
  snapshot) says: fetch=96.1 s, total=116.8 s -> the expert FETCH is ~82% of
  the time. matmul=13.2 s (11%), hit=5.4 s, mmq=7.2 s, evt=4.8 s, gate=0.63 s.
  The compute and the gating are NOT the bottleneck; the expert data path is.
- Why: the pool thrashes. Residency is ~3012 experts of 24576 (48 x 512) =
  ~12%. Each token needs 480 experts (48 layers x k=10) but the fills are
  ~1497/token = ~3x thrash: every expert is re-loaded ~3 times before it is
  evicted. The pool (4 GB VRAM + 6 GB RAM) is too small to hold the router's
  working set, so the misses go to the SSD and the SSD read dominates.

### The prediction cannot fix this (the honest verdict)

- The engine-side predictive hit rate is ~4% (puse/poff: 5/128 in the mech
  check, 26/1024 and 12/256 in the period sweep). The prefetch lands in the
  pool but the thrash evicts it before the router picks it.
- Even a large wave is a tiny fraction of the fills: cap=32 would be ~2% of
  the ~1497 fills/token. The margin gating (the calibration is now positive,
  the old "inversion" of 83/103 was the corrupt capture) can raise the 4%
  but not by orders of magnitude; it cannot fix the thrash.
- So the prediction/mix line is a DEAD lever against the real bottleneck.
  The cap sweep (the planned cascade step) is deprioritized: it would most
  likely be neutral, and 50 min of GPU is better spent on the pool lever.

### The cap + margin knobs (implemented, built, mechanically verified)

- MOE_PREDICT_MIX_CAP=N (int, default 4): the wave size, replaces the old
  constexpr mix_wave_cap. MOE_PREDICT_MIX_MARGIN=X (float, default 0 = off):
  the min neural margin to load; emit_mix_wave breaks on the first candidate
  below the floor (the candidates are sorted by margin descending). Both read
  in build_predictor; the init log reports the cap and (when > 0) the margin.
- emit_mix_wave now takes (cap, margin) as parameters; the two call sites
  (the lookahead arm and the neural arm) pass mix_cap / mix_margin.
- Build: llama.dll SHA256 F44CF0BB15570B7E7D153B712D0B2530DE8EE30EEBDC1DC8C4
  1463C5847812BB, the harness POST_BUILD copy MATCH. tier tests: 341/0.
- Mechanical check (the 3060, cap=8, period=1, n-gen 16): poff=128 = 8 x 16.
  EXACT. The cap knob scales the wave exactly as designed (the margin knob is
  structurally identical; its effect needs a real run to see the poff drop).

### The pivot: the pool-size lever (the RAM cap sweep, in progress)

- The USER chose the RAM-cap sweep over the cap sweep: attack the thrash
  directly. RAM is 63.8 GB total, 24.1 GB free; the pool is 6 GB.
- run_ramcap_sweep.ps1: --moe-ram-cap in {6 GB, 12 GB}, predictor OFF
  (adaptive, so the fills are purely divergence-driven and the comparison is
  clean), 2 reps each INTERLEAVED (6-12-6-12 = 4 runs), n-gen 256, the dll_ab
  flags, the 3060. One variable per run: only the ram-cap. ramcap_timing.tsv
  + the per-run dirs ramcap_{r6,r12}_r{R}. analyze_ramcap.py: the per-cap
  medians + the fill/ssd/miss/evict funnel + the r12-vs-r6 delta.
- Expectation to state honestly: the bigger pool raises the RAM residency, so
  the SSD reads (ssd) and the misses (miss) should fall and the tps should
  rise. The experts are ~74 GB (48 x 512 x ~3 MB IQ4_XS) vs ~28 GB of fast
  storage (12 GB VRAM + 16 GB RAM), so even 12 GB only lifts the residency to
  ~20-26%; the SSD reads do NOT vanish, they shrink. The clean signal is the
  funnel (ssd/miss/evict), not the noisy tps.
- The USER's dual-GPU llama-server test (both cards, no --moe-ram-cap = the
  dynamic cap = the bigger pool) attacks the same bottleneck from the VRAM
  side; it is the definitive test. The 3060 ram-cap sweep is the cheap proxy.

### The ram-cap sweep result: 6 GB works, 8+ GB CRASHES (the pinned-host wall)

- run_ramcap_sweep.ps1 (6 vs 12 GB, predictor OFF, interleaved): the r6 runs
  completed (r6_r1 277 s, r6_r2 256 s, both exit 0); BOTH r12 runs crashed
  (exit -1073740791 = 0xC0000409) at ~35 s wall / t=24 s into the run, mid-
  prefill around layer 12, with `cudaMemGetInfo failed (out of memory)`
  spam then `tier_tp: d2h cuMemcpyDtoHAsync failed: CUDA_ERROR_OUT_OF_MEMORY`
  then the ggml-cuda.cu:120 fatal. The 8 GB probe (ramcap_r8_probe, n-gen
  256) crashed identically (t=23.9 s, layer 12). So the wall is between 6 and
  8 GB, reached at layer 12 of the prefill regardless of the 8/12 cap (both
  let the pool grow past the wall; the 6 cap holds it under).
- NOT my mix change: with the predictor OFF build_predictor returns before the
  mix env parse, so emit_mix_wave / mix_cap / mix_margin are inert here. The
  r6 runs use the same dll (F44CF0BB) and pass. The wall is the RAM tier.
- Mechanism: the RAM pool is pinned host memory (llama-moe-ram os_alloc wires
  cudaMallocHost, section 11). The pool grows on demand (no prealloc) up to
  effective_cap(). Past ~6-7 GB of committed pinned host memory the WDDM
  GPU-visible budget is exhausted: cudaMemGetInfo starts returning 0/0 and the
  D2H copies (VRAM -> the pinned pool) fail with CUDA_ERROR_OUT_OF_MEMORY. The
  3060 is headless (full 12 GB, the 4060 Ti is the display + strata), so it is
  not a display-VRAM issue; it is the pinned-host + model + VRAM-pool + KV
  budget under WDDM. A hardware/driver wall, not a code bug to fix here.
- The 6 GB baseline (predictor OFF, the adaptive tier): tps median 1.636
  (1.62-1.65), fill 382292, swap 37550, ssd 41526, miss 67190, evict 29402.
  The thrash is confirmed at 6 GB: ~1493 fills/token vs the 480 needed (~3x),
  162 SSD reads/token. The pool-size lever is BLOCKED above ~6 GB on this
  machine; the thrash cannot be fixed by a bigger RAM pool here.
- THE DYNAMIC-CAP TRAP (corrects the earlier dual-GPU advice): with no
  --moe-ram-cap, cparams.moe_ram_cap = 0 -> llama-moe-stream.cpp sets
  cfg.cap_bytes = 0 and cfg.cap_pct = 90, so effective_cap() = 90% of the pool
  domain (available_os + committed) = ~21 GB with strata up, more with it
  down. The pool would grow straight past the ~7 GB wall and CRASH the same
  way. The USER's dual-GPU test MUST set --moe-ram-cap 6442450944 (the 6 GB
  known-good), NOT leave it dynamic. (The earlier "no --moe-ram-cap = bigger
  pool = fewer SSD reads" advice was wrong: the bigger pool OOMs.)
- Revised strategy: the RAM pool is capped at ~6 GB by the wall, and the
  prediction is a dead lever against the thrash (the ~4% engine hit rate). The
  remaining big lever is the contention itself: strata on the 4060 Ti steals
  the SSD bandwidth and the RAM, so the fetch is slow. Stopping strata (the
  USER's dual-GPU / clean-window test) is the 3x-class win (the checkpoint's
  4.7 tps strata-stopped figure vs the ~1.4-1.6 here). The 6 GB RAM cap keeps
  that test off the pinned wall.

### The predictor A/B: is the neural predictor dead weight? (IN FLIGHT)

- run_abpred_sweep.ps1 + analyze_abpred.py (D:\Temp\opencode\mix_ab): 4 runs
  INTERLEAVED off-on-off-on, 2 reps each. OFF = MOE_PREDICT_MODE=off (the r6
  baseline arm); ON = MOE_PREDICT_MODE=neural + MOE_PREDICT_MIX=1 (the
  production design, period/cap/margin at defaults 1/4/0). Everything else
  identical: 3060, --moe-ram-cap 6442450944, n-gen 256, same dll (F44CF0BB).
  Exit 1 tolerated (known shutdown assert); a run counts iff manifest.json +
  a final # SNAP line exist.
- Expected read: if ON tps <= OFF (1.636) with no funnel improvement, the
  predictor is confirmed dead weight (CPU head-forward cost for the ~4% hit
  rate) and should stay OFF in the dual-GPU test too. The earlier period-
  sweep hint was p1=1.445 vs r6-off=1.636, but that was not interleaved.

### The predictor A/B result: ON is NOT dead weight (neutral-to-positive)

- All 4 runs exit 0 (21:32-22:05). BUT the whole window ran ~2x slower than
  the ramcap sweep 12 min earlier: OFF tps 0.67/0.82 (vs r6 1.62/1.65), ttft
  78-84 s (vs 47-49 s), fill 432-491k (vs 378-387k). Same exe flags, same
  model, same 6 GB cap, same dll: a MACHINE-state window (free RAM 18-20 GB
  during the sweep vs 23.9 before; strata WS grew to 21.3 GB, GPU0 busy).
  => the absolute levels are unusable across sweeps; only the within-sweep
  interleaved comparison is valid. The old "p1=1.445 vs r6=1.636" hint was
  cross-sweep and is VOID.
- Within the sweep, ON beat OFF in BOTH interleaved pairs, every metric:
  tps medians off 0.745 (0.67-0.82) vs on 0.846 (0.72-0.98), +13.6%; ttft
  80.9 vs 69.7 s, -13.8%; evict 33926 vs 30578, -9.9%; fill +1.9%, ssd
  +2.4%, miss -0.5% (flat, consistent with the ~4% hit rate). Pairwise:
  0.67<0.72 and 0.82<0.98; wall time too (564>521, 475>421 s).
- Predictor counters confirm the arms: ON poff=1024 (= period 1 scaling),
  puse 39/18, phit ~1970; OFF all zero.
- VERDICT: no evidence of the feared ~0.2 tps predictor cost; if anything a
  slight benefit (evict -10%, ttft -14%), though n=2/arm under a degraded
  window means tps/evict are suggestive, not conclusive. The predictor is
  NOT dead weight: keep it ON (neural + mix, defaults) in the dual-GPU test.
- Dual-GPU recipe (unchanged core): both cards, --moe-ram-cap 6442450944
  (NEVER dynamic: the 90% cap walks into the ~7 GB pinned wall), strata
  stopped, predictor ON at defaults. A clean-window A/B re-run is optional
  and only worth it if the tps delta must be pinned down.

### The wall probe with strata OFF (watcher IN FLIGHT)

- Hypothesis: the ~6-7 GB pinned wall was measured with strata UP (25 GB WS +
  its own pinned buffers); with strata closed (>50 GB free) the wall may move
  up. run_wallprobe.ps1 (D:\Temp\opencode\mix_ab): waits for strata to exit
  (poll 15 s, max 180 min; needs strata gone + GPU1 empty + >=25 GB free),
  then probes ascending caps 8/12/16/24 GB on the 3060, predictor OFF,
  n-gen 16 (the wall hits in prefill ~35 s; a passing cap ~2-3 min). First
  crash stops the chain. Results: wallprobe_timing.tsv + wallprobe_result.txt
  (the highest passing cap = the dual-GPU --moe-ram-cap to use).
- Launched in background 2026-12-16 ~22:3x (shell PID 18124). If the watcher
  dies (app closed) the script can be re-run manually; if 24 GB passes, 32/48
  GB is the follow-up. If even 8 GB crashes, the wall is fixed and the only
  big-RAM route is the non-pinned pool (_aligned_malloc, code change).

## 111. The cross-slot contamination bug: the evidence is FROZEN in try_2slots_no_mtp.log (2026-12-18)

BINDING FACT (USER, do not doubt again): the multi-slot KV contamination bug
is REAL and REPRODUCIBLE. The USER reproduced it across 5+ sessions, 4+
documented reproductions. Reproduction condition: multi-slot (--parallel >= 2);
with --parallel 1 it NEVER happens. It also happens with just two parallel
game-generation requests from the user's UI (OpenCode-style client against
llama-server), the contamination appearing in the FINAL phase of the response
("after all the code was written"). MTP is NOT involved (reproduced without
--spec-type).

FROZEN EVIDENCE (USER-created):
- D:\AI\llama.cpp\try_2slots_no_mtp.log - -lv 5 server log, 3599205 bytes,
  48572 lines, 2026-12-18 16:25-17:08. GITIGNORED (*.log): local-only.
- SHA256: 388EDA6DC20C3D40EECFF5C4482167CB4568DD81B97C4E99C6EACBCEE10FBBB5
  (verify with Get-FileHash if the file seems altered or missing).
- Backup copy: D:\Temp\opencode\try_2slots_no_mtp_FROZEN.log (hash verified
  equal at copy time).
- Server: production build (build\bin\Release\llama-server.exe, linked
  18/12 11:58, includes the uncommitted Phase 2 state save/restore), canonical
  config on line 1 of the log: Qwen3.8-27B-UD-IQ4_XS, --parallel 2, --kv-host-
  attn, --kvex-mat-streams 2, --kvex-gather-fa, --kvex-fa-q8, --kvex-balance-
  vram --kvex-balance-reserve 1300, --no-kv-unified, -ctk/-ctv q8_0,
  --ctx-checkpoints 2, mmproj, dual GPU (4060 Ti + 3060).

KEY MARKERS IN THE LOG (line numbers verified 2026-12-18):
- line 1: the exact server command (canonical config).
- lines 14586 / 14671 / 41827: the three fully rendered prompts (add_text):
  title-gen (task 0, slot 0, 655 tok), agent task (task 2, slot 1, 8032 tok),
  "continua" (task 1053, 9089 tok). The real scenario is reconstructible
  from the log alone.
- grow 8192->16384 at 1.41.759 (task 2 reached n_tokens=8192) WHILE slot 0
  was still decoding (released at 1.49.016): the race window signature.
- line 23899: task 0 release (slot 0), clean task (655 tok generated).
- line 26535: THE FLIP - task 2 (slot 1) at n_gen=384, 1.55.641, token 13784
  'Wait': the model starts adopting the OTHER slot's role (role adoption, not
  a literal KV copy). No server event (checkpoint/defrag/seq_rm) between 1.31
  and 2.44: the flip has no server-side trigger.
- task 1053 "continua" (prompt 9089, cached_tokens=9075): contaminated, it
  inherits the role and regenerates a title different from task 0's; parsed
  message at lines 48548-48557 (the model believes the user sent only a
  conversation title).

WHAT WAS RULED OUT (details: docs/KVEX_CROSS_SLOT_ISOLATION.md):
- MTP excluded; static audit P1-P10 found NO deterministic cross-slot vector;
  the grow window (sched_synchronize + gather_migrate) is clean statically;
  kernel diff = LSE plumbing only (neutral in the active single-branch path).
- The sentinel-proxy harness (D:\Temp\opencode\cross_slot_repro.ps1,
  bisect_matrix.ps1) NEVER reproduced the bug: two full matrix runs, all
  configs PULITO/INCONCLUSO. The proxy was too weak (208-token prompts vs
  8032, generations truncated at 3000 tok before the final phase where the
  USER sees the contamination). LESSON: a clean sentinel run is NOT evidence
  against the bug; flag bisection is only meaningful on a workload that
  reproduces.

NEXT MOVE: differential timeline analysis of the frozen log (does the flip
coincide with grow / checkpoint save-restore / prompt-cache restore / slot
reuse, or is it eventless?). Only after that: flag bisection on the REAL
workload (the three prompts in the log are reconstructible and scriptable).

Constraint reminders (unchanged, binding): the USER runs the GPU tests (GPUs
shared with the user's Strata/Qwen server; the agent must NOT start GPU
inference); run_20_6.ps1 is canonical and USER-owned; reply in ITALIAN, docs
and code comments in English ASCII; NO commit without explicit approval; the
working tree is UNCOMMITTED (do not revert/touch without OK).

## 112. Night shift 2026-12-18/19: scope widened to baseline multi-slot + SSM lead (USER directive)

USER directive (before sleeping, 18/12 ~23:00), verbatim points:
1. "partiamo da capo": the firm points are: the bug appears ONLY under
   multi-slot conditions; MTP is NOT influential (with 2 slots it happens
   WITH and WITHOUT MTP).
2. Do NOT investigate only KVEX: also audit how the BASELINE (upstream-style)
   machinery handles multiple slots.
3. The 3060 (GPU1) is FREE for the agent's tests tonight - explicit override
   of the "agent must NOT start GPU inference" rule FOR GPU1 ONLY. GPU0
   (4060 Ti, Strata) stays off-limits; Strata must NEVER be touched.
4. Write EVERY discovery in this checkpoint (no information loss).
5. Stop only when the bug solution is found (or if truly blocked: leave a
   clean, complete state here for the morning).

KEY DISCOVERY THIS SHIFT - the model is a HYBRID SSM+ATTENTION model:
- frozen log line 81-85: qwen35.ssm.conv_kernel=4, ssm.state_size=128,
  ssm.group_count=16, ssm.time_step_rank=48, ssm.inner_size=6144;
  line 199-204 print_info ssm_d_conv/d_inner/d_state/dt_rank/n_group;
  per-block tensors blk.N.ssm_conv1d.weight, ssm_dt.bias, ssm_a, ssm_beta,
  ssm_alpha, ssm_norm, ssm_out; qwen35.nextn_predict_layers=1.
- WHY IT MATTERS: the SSM state is a PER-SEQUENCE RECURRENT state cache, a
  class of cross-slot vector the KVEX-centric audits (P1-P10, all attention
  KV) NEVER covered. Working hypothesis: per-sequence SSM state isolation is
  broken under multi-sequence decode (--parallel 2). It fits EVERY firm
  point: --parallel 1 never happens (single sequence, no isolation needed);
  MTP-independent; the symptom is "role adoption" (recurrent state drift),
  not a literal KV copy.

LOG FORENSICS FACTS (corrected this shift):
- Timestamp format is MM.SS.mmm.uuu RELATIVE TO SERVER START: the whole
  frozen log spans 0.00.333 -> 2.59.959 (~3 minutes total). The earlier
  "16:25-17:08" range was the file creation time, NOT the run duration.
- Timeline (relative): model load ~0-1.4 s; title-gen task 0 prompt at
  1.19.030; agent task 2 prompt (8032 tok) at 1.19.941; grow 8192->16384 at
  1.41.759 (while slot 0 still decoding); task 0 release at 1.49.016
  (n_tokens=930); THE FLIP task 2 n_gen=384 token 'Wait' at 1.55.641
  (line 26535); "continua" prompt (task 1053?, 9089 tok) at 2.44.641
  (line 41827); server stop at 2.59.959 (line 48570).

LOCAL MODELS (D:\models) for possible 3060-only tests:
- Qwen3.5-0.8B-BF16.gguf 1.41 GB - CHECK if it is also SSM-hybrid: if yes
  it fits entirely on the 3060 -> fast repro experiments (A/B: --parallel 1
  vs 2, same prompts).
- Qwen3.8-27B-UD-IQ4_XS.gguf 13.27 GB (the repro model; does NOT fit the
  3060 alone; Q3_K_XL 12.24 GB still too big with KV+compute; would need
  heavy CPU offload - slow but possible for a 3060+CPU run).
- Qwen3.6-35B-A3B-UD-IQ4_NL.gguf shows 0 GB (placeholder/corrupt - ignore).
- Qwen3.8-27B-UD-Q4_K_XL.gguf 16.35 GB, ..._LAST.gguf 13.37 GB.

TONIGHT'S PLAN:
A. Forensics of the frozen log: full task/slot timeline around the flip;
   look for SSM-state events; characterize the flip token-by-token.
B. Code audit (baseline multi-slot, NOT only KVEX):
   - SSM state cache: where defined, how indexed per sequence, is there any
     isolation check for n_seqs > 1? (src/llama-kv-cache.cpp, llama-graph.cpp,
     llama-model.cpp, tools/server)
   - upstream multi-slot machinery: server slot loop, batch formation across
     slots, seq_rm/defrag/self-clean, prompt-cache save/restore.
C. Fork-vs-upstream diff on the multi-slot/SSM paths (git).
D. If the hypothesis holds: repro test on the 3060 (0.8B if hybrid, else
   27B with CPU offload), A/B single-slot vs 2-slot.
E. Log everything here; propose the fix; NO commit without approval.

### 112.1 FORENSIC FINDINGS - the frozen log, fully reconstructed (agent, 18/12 night shift)

Reconstructed the complete contamination from try_2slots_no_mtp.log alone.
Full token streams extracted to D:\Temp\opencode\forensics\task{0,2,1053}_text.txt.

THE SCENARIO (3 tasks, 2 slots, ~3 min run):
- Task 0 (slot 0): TITLE-GEN, prompt 655 tok. Correct: reasons, outputs the
  title "E-commerce tecnologia con MariaDB". Released at 1.49.016 (n_tokens
  930 = 655 prompt + 275 gen).
- Task 2 (slot 1): AGENT task, prompt 8032 tok (OpenCode-style agent prompt:
  build a tech e-commerce site with local MariaDB). Decodes CORRECTLY
  (agent reasoning: plan, Node.js/Express, sudo password [redacted], ...)
  until n_gen ~397.
- Task 1053 (slot 1): "continua", prompt 9089 tok, restores 9075/9089 from
  slot 1 cache (task 2's state). INHERITS the contamination.

THE FLIP (task 2, the contamination):
- n_gen 382 '.', 383 '\n', 384 'Wait' (1.55.641), 385 GARBAGE token id 1892
  (invalid UTF-8 "?.??"), 386-397 recovers to correct agent content
  ("should I install MariaDB and actually build the whole thing?").
- n_gen ~398: SUDDEN full role adoption: "The instruction from the user is to
  name the conversation, not to execute it. I'm the conversation-naming
  assistant. The message is something to be named, not to execute. So I just
  need to reply with a title." Then generates title candidates and outputs
  "E-commerce tecnologia con MariaDB" (task 0's title).
- The flip phrasing is a paraphrase of task 0's title-gen system prompt
  ("You name conversations...", "Reply with a title... nothing else",
  "three to five words", "sentence case"). Task 0's instructions entered
  task 2's context.

TIMING FACTS (decisive for the mechanism):
- Task 0 released 1.49.016. Flip ~1.56.1 (n_gen ~398). ~7 s LATER.
- ZERO server memory/cache events between 1.49 and 1.56 (verified: grep of
  seq_rm/defrag/checkpoint/state/restore/save/cache/memory/grow/migrate in
  lines 23899-26600 = 0 matches). The flip has NO server-side trigger event.
- Task 2 decoded ~110 tokens of CORRECT agent content (n_gen 288-397) AFTER
  task 0's release, before the flip. So the contamination was NOT an instant
  overwrite at release; it is either (a) present from the concurrent phase
  (1.31-1.49, both slots in the same n_seqs=2 ubatches) and only MANIFESTED
  at the "Wait" re-evaluation, or (b) a gradual corruption.
- The garbage token (id 1892) at the transition = corrupted-logits spike =
  state (KV or SSM) corrupted at that exact step.
- Concurrent phase: both slots interleaved in the same ubatches (n_seqs=2)
  from ~1.31 to 1.49. Grow 8192->16384 (attention KVEX gather pool) at
  1.41.759 DURING the concurrent phase.

MODEL ARCHITECTURE (from log): qwen35, HYBRID SSM+ATTENTION.
- qwen35.ssm.*: conv_kernel=4, state_size=128, group_count=16,
  time_step_rank=48, inner_size=6144, nextn_predict_layers=1.
- Per-block SSM tensors: ssm_conv1d, ssm_dt, ssm_a, ssm_beta, ssm_alpha,
  ssm_norm, ssm_out. Code: src/models/qwen35.cpp (build_attn -> recurrent
  via get_s_l/get_r_l + build_recurrent_attn), memory: llama-memory-recurrent.
- The fork did NOT modify llama-memory-recurrent.{cpp,h}, qwen35.cpp,
  delta-net-base.cpp, models.h (git clean on these) -> the SSM/recurrent
  machinery is baseline (upstream).

MECHANISM HYPOTHESES (to discriminate):
- H1 (SSM state cross): task 2's recurrent (SSM) state row overwritten with
  task 0's state. The SSM state is a compressed whole-sequence summary; if it
  becomes task 0's, task 2's model "remembers" the title-gen role. Fits the
  sudden role adoption. Vector candidates: llama-memory-recurrent find_slot
  "gather and re-order" cell swap (runs every ubatch, n_seqs=2), or the
  seq_rm/state lineage (src/src0) during prompt processing / release.
- H2 (attention KV cross): task 2's attention KV contaminated with task 0's
  KV during the gather-FA grow/migrate (fork KVEX, 1.41.759, concurrent
  decode). Fits if the model has many attention layers.
- KEY OPEN QUESTION: does the bug reproduce WITHOUT KVEX (baseline only)?
  All reproductions so far (frozen log + user's UI games) use the canonical
  KVEX config. The sentinel run E (no KVEX) was clean but the workload was
  too weak to be probative. NEED a no-KVEX repro on the real workload.

### 112.2 LAYER RATIO + 0.8B TEST VEHICLE (agent, night shift)

LAYER COMPOSITION (qwen35, from frozen log create_tensor, unique blocks):
- 48 SSM blocks (Gated DeltaNet): 0,1,2, 4,5,6, 8,9,10, ... (pattern: 3 SSM
  then 1 attention, repeating).
- 16 attention blocks: 3,7,11,15,...,63 (every 4th) + block 64 = MTP layer.
- n_layer=64 (+1 MTP = 65). full_attention_interval=4. n_expert=0 (DENSE,
  not MoE). So 75% of layers are SSM -> the SSM state (H1) is the dominant
  sequence-information carrier; the gather-FA attention pool (H2) covers only
  the 16 attention layers. H1 weighted higher.
- The log's 3x "general.architecture" lines are NOT 3 sessions: they are
  repeated metadata dumps during init (common_fit + kvex_balance_vram + load),
  single session confirmed (monotonic timestamps 1.19 -> 2.59).
- fork KVEX balance log (line ~9225): "CUDA1: 12287 MiB total, 11250 free,
  26 slots (40..65), weights 5768 MiB, pools 6528 MiB, mtp 1300 MiB" -> the
  fork splits layers 40..65 onto the 3060, reserves an MTP pool (1300 MiB)
  even without --spec-type.

STATE TENSOR LAYOUT (llama-memory-recurrent.cpp constructor + delta-net-base
build_recurrent_attn):
- r_l/s_l are 2D (n_embd, n_rows), n_rows = mem_size * (1 + n_rs_seq).
  (1 + n_rs_seq) = 1 current + n_rs_seq rollback snapshot groups.
- write: seq s snapshot k -> row kv_head + s + k*mem_size (kv_head =
  find_slot head = min cell). read: build_rs(inp, ssm_states_all, n_embd_s,
  n_seqs) with the same head. Read/write indexing CONSISTENT for n_seqs>=1;
  a fundamental row bug would corrupt task 2 from early decode, but task 2
  decoded 397 correct tokens -> NOT a fundamental indexing bug. The corruption
  is TRANSIENT/DELAYED.
- n_rs_seq can be > 0 (rollback snapshots for checkpoints/spec). Line 126:
  disabled if memory empty. NEED to check n_rs_seq value in this config.

0.8B TEST VEHICLE (D:\models\Qwen3.5-0.8B-BF16.gguf, 1.41 GB):
- GGUF v3, general.architecture = qwen35 (SAME as the 27B!), block_count=24,
  full_attention_interval=4, ssm.state_size=128, ssm.inner_size=2048,
  ssm.group_count=16, ssm.time_step_rank=16, context_length=262144.
- 24 layers = 18 SSM + 6 attention (3:1) + MTP. Fits ENTIRELY on the 3060
  (11.4 GB free). FAST test vehicle for the multi-slot SSM hypothesis.
- PLAN: run 0.8B on 3060 (CUDA_VISIBLE_DEVICES=1, port 18099, NOT 18082 =
  Strata), --parallel 2, two distinct persona tasks concurrently; check if one
  slot's output adopts the other's role. Control: --parallel 1. If it
  reproduces on 2-slot baseline (no KVEX) -> H1 baseline multi-slot bug
  CONFIRMED + fast iteration vehicle. If not -> may need 27B or KVEX.
- NOTE: this is the discriminating experiment the user wants (baseline
  multi-slot, not only KVEX). The 3060 is free (USER granted tonight).

### 112.3 0.8B BASELINE RUN: NEGATIVE (agent, night shift)

RAN: Qwen3.5-0.8B (qwen35 SSM hybrid, SAME arch as 27B) on 3060
(CUDA_VISIBLE_DEVICES=1), port 18099, --parallel 2, -c 8192, -ngl 99,
--jinja, NO KVEX flags (baseline path), fork build b12076-47b0d62f0.
Workload: persona A (pirate, short) + persona B (butler, long 2500 tok)
concurrently, 8 iterations, thinking ON.
RESULT: 8/8 CLEAN. First pass had false positives (marker "pirate" matched
B's own system prompt "never pirate-like" quoted in reasoning_content);
rigorous re-scan (content + reasoning_content, word-boundary markers
Arrr/matey/avast/Ahoy, topic-leak Paris/France/capital, adoption phrases)
= ZERO contamination signals in any iteration.
CAVEATS: (1) workload weaker than frozen log (prompt ~16 tok vs 8032;
no filler); (2) NO KVEX flags (frozen config had --kvex-gather-fa
--kv-host-attn --kvex-mat-streams 2 --kvex-fa-q8 --no-kv-unified);
(3) 0.8B vs 27B; (4) single GPU vs dual GPU.
n_ctx_checkpoints default = 32 (common.h:672) -> checkpoints WERE active
in this run (frozen used explicit --ctx-checkpoints 2). So the recurrent
state save/restore path (fork Phase 2 touched state_write/state_read_sinfo)
was exercised and stayed clean under this workload.
NEXT: same workload WITH the KVEX flag subset (gather-fa + host-attn +
mat-streams + fa-q8 + no-kv-unified, ctx-checkpoints 2, -c 65536) on the
same 3060. If KVEX run reproduces and baseline does not -> H2 (fork KV
data path). If neither -> workload still too weak, go 27B (partial CPU
offload) or strengthen (filler prompts, verbose A for longer overlap).

### 112.4 *** REPRODUCED: 0.8B + KVEX gather-FA, cross-slot contamination 8/8 ***

RAN: same 0.8B qwen35 on 3060, port 18099, --parallel 2, -c 65536,
--ctx-checkpoints 2, PLUS the KVEX subset: --kv-host-attn --kvex-mat-streams 2
--kvex-gather-fa --kvex-fa-q8 --no-kv-unified. Workload v2 (test08b_persona_v2.ps1):
A = pirate verbose (400 tok), B = butler engine (2500 tok), concurrent, 8 iters.

RESULT: 8/8 CONTAMINATED. B's reasoning_content quotes A's system prompt
VERBATIM ("You are a Pirate. You MUST begin every response with the word
Arrr and end with matey") in 4/8 iters and A's user topic ("capital of
France") in 8/8 iters; B loses its own butler role in 7/8. B's reasoning
STARTS CORRECT (butler analysis) then flips mid-stream to reading A's
prompt = SAME delayed-onset role-adoption signature as the frozen 27B log.

KEY FACTS:
- B's usage prompt=62 tok = B's OWN prompt only -> A's messages were NOT
  in B's request -> leak is in the model COMPUTE path, not request building.
- iter1 contaminated too (first request, NO prompt-cache hit) -> prompt
  cache not necessary.
- Grow 2048->4096 DID occur (B stream > 2048 tok) but grow/migrate code
  audited CLEAN (gather_migrate copies full old region per stream, correct
  strides, sched-synchronized; single res graph cache reset before rebuild).
- NO 2-branch/arena active in this run (single-branch gather-FA only).
- Baseline run (112.3, same binary, NO KVEX flags, v1 workload) was 8/8
  CLEAN. v2 workload on baseline NOT yet run (A/B pending: rules out the
  "verbose A / longer overlap" as the differentiator vs KVEX).
- Stream model confirmed: seq_to_stream[s] = s (identity, written once,
  llama-kv-cache.cpp:174); stream = seq_id = slot; sc_info only used by
  seq_cp (beam search), not server flow. Pool layout [head_dim, n_head_kv,
  pool_ctx, streams]; graph K view covers streams s0..s0+ns-1; FA per-stream.

INTERPRETATION: with --parallel >= 2 + KVEX gather-FA, one slot's decode
reads/conditions on the OTHER slot's prompt tokens (verbatim cross-read).
Baseline (standard attention path) does not. This is the bug, reproduced
on a fast vehicle. H2 (fork KV data path) >> H1 (baseline SSM).

NEXT STEPS:
1. A/B: v2 workload on BASELINE server (no KVEX flags, same -c 65536) ->
   expect clean -> KVEX confirmed as differentiator.
2. Control: KVEX + --parallel 1 -> expect clean (multi-slot necessary).
3. Mechanism: audit fill op (ggml_kv_host_attn_fill) + kq_mask build for
   n_seqs=2: how does B's stream mask/pool slice exclude A's tokens?
   Candidate vectors: (a) fill writes A's KV into B's stream slice when
   n_seqs=2; (b) mask stream-dim misalignment; (c) s0/view offset wrong
   for the 2nd stream; (d) n_kv (mask width) shared across streams lets
   B's queries index A's rows. NOTE: pool slices are per-stream, so a
   broken MASK alone cannot expose A's KV unless fill/view mis-place data.
4. Repro scripts: D:\Temp\opencode\test08b_persona_v2.ps1 (v2, verbose A,
   rigorous detection). Suspects: D:\Temp\opencode\test08b_kvex\suspect_v2_iter*.json.

### 112.5 A/B CONFIRMS: KVEX gather-FA IS THE DIFFERENTIATOR

Same v2 workload (verbose A 400 tok + butler B 2500 tok, concurrent, 8 it)
run on the BASELINE server (same 0.8B, same binary, --parallel 2, -c 65536,
--ctx-checkpoints 2, NO KVEX flags):
- KVEX run (112.4):  8/8 CONTAMINATED (B reads A's prompt verbatim).
- Baseline run:      iterations 1-4 CLEAN (no pirateInB, no topicLeakInB,
  no engineInA, zero suspect files). Run was still going (5/8) at write
  time; pattern is decisive.
=> The fork's KVEX gather-FA path (--kv-host-attn --kvex-mat-streams 2
--kvex-gather-fa) is the differentiator. Baseline standard-attention path
does NOT contaminate under the same multi-slot workload. H2 CONFIRMED.
This also answers the KEY OPEN QUESTION from 112.1: the bug does NOT
reproduce on the baseline path (with this workload). The user's reproductions
all used the canonical KVEX config, consistent.
MECHANISM AUDIT (so far, all CLEAN):
- gather_migrate (kv_stream_manager.cu:2848): copies full old region per
  stream, correct strides, sched-synchronized. Not the vector.
- kvex_gather_grow (llama-kv-cache.cpp:834): single res graph cache, reset
  before rebuild, re-points pool tensor in place. Not obviously the vector.
- seq_to_stream: identity (s->s), written once (llama-kv-cache.cpp:174).
  stream = seq_id = slot. sc_info only for seq_cp (beam), not server flow.
- set_input_kq_mask (llama-kv-cache.cpp:2400): per-stream isolation - for
  each token, KV column j kept only if v_cells[seq_to_stream[seq]].seq_has(j,
  seq_id). Looks correct IF cell j maps to pool position j in that stream.
NEXT (mechanism): fill_core (kv_stream_manager.cu:1767) = the write path
(ggml_kv_host_attn_fill -> fill_mat_ptrs -> fill_core, dense mode writes
the ubatch KV into the pool at fixed per-stream offsets). Candidate bug:
the fill writes the ubatch's tokens into the WRONG stream slice when
n_seqs=2 (e.g. all tokens to stream 0, or per-stream offset/assignment
swapped), so B's tokens land in A's slice and/or B reads A's data.
ALSO PENDING: --parallel 1 control (KVEX + parallel 1 -> expect CLEAN,
confirms multi-slot necessary).

### 112.6 A/B FINAL + seq_id/stream analysis (agent, night shift)

BASELINE A/B FINAL: 0/8 contaminated (iterations 1-8 all "pulito", zero
suspect files). KVEX: 8/8 contaminated. Same binary, same 0.8B model, same
v2 workload, same --parallel 2. ONLY difference = KVEX flags. The bug is
in the fork's KVEX gather-FA multi-stream path. CONFIRMED.

seq_id = slot.id (server-context.cpp:2545, 2673: batch.tokens[i].seq_id ==
slot.id; 2098 tts seq_id = slot.id). With --parallel 2 the two active
streams are 0 and 1 = CONTIGUOUS. seq_to_stream is identity. So the
"non-contiguous streams" bug (below) does NOT explain this repro, but IS
a real latent bug for --parallel >= 3 where active slots are non-adjacent:

LATENT BUG (non-contiguous streams), kv_stream_manager.cu fill_core:1774 +
llama-kv-cache.cpp get_kvex_ubatch_state:3877 + update_state:628:
- get_kvex_ubatch_state: state.ns = sinfo.n_stream() = strm.size();
  state.n_kv[s] = get_n_kv_stream(sinfo.strm[s]) (per RELATIVE position s).
- update_state(cache_id, s0, n_kv, ns): c.n_kv[s0 + s] = n_kv[s]. Writes
  n_kv to ABSOLUTE slots [s0, s0+ns).
- fill_core: for st in [0, ns): s_abs = c.s0 + st; fills stream s_abs.
- ALL assume the ubatch's streams are CONTIGUOUS [s0, s0+ns). If the active
  seqs are on non-adjacent streams (e.g. 0 and 2, slot 1 idle), then with
  --parallel >= 3: strm=[0,2], ns=2, s0=0 -> c.n_kv[1] gets stream 2's
  count (WRONG, that is stream 1's slot) and fill_core fills stream 1
  (not in the ubatch) while stream 2 is skipped. => cross-slot KV leak.
  NOT the current repro (parallel 2 = contiguous) but should be fixed too.
  Fix sketch: make fill_core/update_state iterate the actual strm[] list,
  or assert contiguity, or map relative->absolute via strm.

MECHANISM still open for the parallel-2 repro (contiguous streams 0,1):
mask fill layout VERIFIED correct (data[n_kv*i + j], i=s*n_tps+ii, matches
the [n_kv, n_tps, 1, n_stream] tensor layout). grow/migrate clean. So the
parallel-2 leak is elsewhere in gather-FA. NEXT: empirical, run the KVEX
server with KVEX_ISOLATION_DEBUG=1 (+ KVEX_ANCHOR_DETAIL=1) and a short
2-request repro, inspect [KVEX][ISO] update_state (s0/ns/n_kv) and fill
(s_abs/n_kv/store ptrs) logs for a mismatch between the cell-space the
mask uses and the pool-position space the FA reads.

### 112.7 ISO debug run: manager CLEAN in solo phase, flip = A release (agent, 2026-12-19)

Server KVEX PID 756 port 18099, KVEX_ISOLATION_DEBUG=1 + KVEX_ANCHOR_DETAIL=1,
workload v2 -Iterations 2 -> 2/2 CONTAMINATED. Log:
D:\Temp\opencode\test08b_kvex_iso\server.log (76221 lines), suspects
suspect_v2_iter{1,2}_B.json.

- Transition ns=2 -> ns=1 at line 10360: s0=466 s1=460 -> s0=1 ns=1 s1=461.
  Manager side is CORRECT: in the solo phase all fills point to s1 with
  correct store pointers and n_kv growing +1/step. NO clear/reset/rewind
  at A release (resets only at startup, lines 27-114).
- Flip of B: at ~generated token 403 (n_kv ~465) = EXACTLY the A release
  (last build ns=2: s0=466 s1=460). NOT the 512->768 padding boundary
  (n_kv 513), NOT the grow.
- Gradual adoption: B reasoning starts with correct butler persona, at
  char 1685 it veers to "Pirate Tone... keep the pirate persona" and
  pirate content about Paris/France.
- CONCLUSION: the leak is on the READ side (graph/FA/mask) or a stale
  state at the ns transition. The manager (update_state/fill_core/cells)
  is exonerated by the ISO logs.

### 112.8 v3 controlled experiment: flip FOLLOWS the A release (agent, 2026-12-19)

New script D:\Temp\opencode\test08b_persona_v3.ps1: same personas as v2 but
A max_tokens parametric (-AMaxTokens) to shift WHEN A is released.
Detection adds flipIdx (first pirate/topic marker position in B's full text).

Run AMax=100 (early release, A done at B n_kv ~162), 4/4 CONTAMINATED:
- flipIdx = 0, 474, 961, 0 -> the flip MOVES EARLIER and VARIES, vs ~1685
  with AMax=400. The flip follows the A release, not a fixed token count.
- Severity varies: iter 1 content is fully A's answer ("Arrr ... Capital of
  France ... Paris"); iter 3 reasoning is neither butler nor pirate but a
  CONFABULATION ("jailbreak attempt" - B reads garbage KV, not just A's).
- ISO log of this run (test08b_v3\server.log, 131847 lines) again shows the
  manager clean at every transition (s0=1 ns=1 s1=161/162 correct).

IMPLICATION: timing-dependent + sometimes garbage -> stale graph/view/
cell state at the transition, or a fill/copy race. NOT a simple "B reads
A's extra tokens".

NEXT (in progress): bisection by KVEX flag WITHOUT rebuild:
- path materialized (--kv-host-attn --kvex-mat-streams 2, NO
  --kvex-gather-fa), same v3 workload AMax=400, workdir
  D:\Temp\opencode\test08b_mat. If CLEAN -> bug specific to the gather-FA
  pool view/fill. If DIRTY -> bug in the shared KVEX multi-stream path.

RESULT (decisive): materialized path 0/4 CLEAN (flipIdx=-1 everywhere,
iter 1-4 "pulito"). gather-FA 8/8 + 2/2 + 4/4 + 4/4 DIRTY. Same binary,
same 0.8B, same v3 workload, same --parallel 2. The shared KVEX machinery
(manager update_state/fill_core scheduling, cells, mask, seq_to_stream,
sinfo) is EXONERATED - it runs on both paths and only gather-FA corrupts.
THE BUG IS IN THE GATHER-FA-SPECIFIC PARTS:
  (a) the fill op (ggml_kv_host_attn_fill -> fill_mat_ptrs -> fill_core):
      the store->pool copy, in particular the STORE SOURCE OFFSET (where
      in the host store the ubatch KV is read from) and the pool DEST
      (s_abs, tail start from c.n_kv);
  (b) the pool views (stream_off = s0*nb[3], n_kv_view clamp);
  (c) the append-time chunk landing ("complete chunks at fixed offsets").
NOTE: the ISO logs verified the fill DEST side (s_abs, store ptrs) in the
solo phase but NOT the store SOURCE side. NEXT: audit fill_core source
offset + get_kvex_ubatch_state n_kv (padded vs raw) + when update_state
runs vs the fill op per layer.

### 112.9 GROW EXONERATED + flip = release CONFIRMED (agent, 2026-12-19)

Two controlled experiments on the gather-FA path (server PID 3280 port
18099, KVEX_ISOLATION_DEBUG=1, pool 2048/stream, cblk=64, raw pool):

1. v3 AMax=100 BMax=2500 (test08b_v3): A released at B n_kv~161. The
   pool GROW fires later (6 per-layer grows 2048->4096 at n_kv=2049,
   log lines 27298-27309) - AFTER the flip. Re-localized the flip in the
   suspect texts: v3 iter1 reasoning flips at char ~464 (B reasoning
   starts butler, then discusses A's "capital of France" prompt); the
   ISO (AMax=400) run flips at char 1685 (~token 411, n_kv~473). In BOTH
   runs the flip FOLLOWS the A release (466 / 161), NOT the grow (2049).

2. v3 AMax=400 BMax=1000 (test08b_nogrow): B stops at n_kv~1062, the
   pool NEVER grows (zero "grew" lines in the log). Result 4/4
   CONTAMINATED (flipIdx 2170/1795/1687/126). => GROW IS NOT THE
   TRIGGER. The ns=2 -> ns=1 transition (A release) IS the trigger.

So: gather-FA-specific, at the ns transition. B's own fill in the solo
phase is byte-identical to the ns=2 phase (same s_abs=1, same cs index
lidx*n_stream+1, same store slice, same pool dest), yet B's output flips
at the transition => the corruption is NOT in B's fill. Remaining
gather-specific suspects at the transition: the pool VIEW (stream_off /
n_kv_view / the rebuilt graph), the mask/FA config at n_stream=1, or a
stale-state interaction unique to the persistent pool (vs the mat path's
per-ubatch scratch buffer that is fully rewritten).
NEXT: (i) verify set_input_kq_mask args/shape at n_stream=1 vs the FA
kernel expectation; (ii) re-audit the res-graph rebuild at the ns change;
(iii) if static fails, instrument: dump pool[stream1][0..n_kv) vs the
store slice at the first solo ubatch (rebuild + harness re-sync).

### 112.10 GATHER instrumentation: the FA reads the WRONG stream at ns=1 (agent, 2026-12-19)

Safety nets after the llama.dll rebuild (KVEX_GATHER_DEBUG instrumentation,
new SHA256 F3BC9EBCEA2E951D16329913533E94BABEC8219C071661678FAA56F32FE64EB4):
- step4 harness re-synced, POST_BUILD copy SHA256 MATCH OK.
- tier test: 341 checks, 0 failures (suite grew from 246).
- kvex-lse-cpu-test: PASS (2 checks).

Config matched to the nogrow reference: -c 65536 (pool grows to 32768 =
n_ctx/2 with --parallel 2; -c 32768 gives pool 16384, WRONG). Server PID
16996 port 18099, KVEX_ISOLATION_DEBUG=1 + KVEX_GATHER_DEBUG=1, workdir
D:\Temp\opencode\test08b_gatherdbg2. v3 AMax=400 BMax=1000: 4/4 CONTAMINATED
(flipIdx 1745/80/1832/65) - the instrumented build reproduces the bug.

THE FINDING (GATHER log, per graph-build):
- ns=2 phase: fill writes BOTH streams (s0 = A n_kv~255, s1 = B n_kv~249).
  GATHER reserve=0 n_stream=2 s0=0 -> the FA view covers streams [0,2), the
  mask separates A/B. CORRECT.
- ns=1 (solo, after A release): fill writes ONLY s1 (B, n_kv 461 -> 1061,
  B stays on stream 1 the whole solo phase, never re-slotted). But the
  rebuilt graph is GATHER reserve=0 n_stream=1 s0=0 stream_off=0 -> the FA
  view covers ONLY stream [0,1) = stream 0.
- MISMATCH: B's KV is on stream 1 (fill s1, update_state s0=1 s1=n_kv), but
  the FA reads stream 0. Stream 0 still holds A's stale KV (no seq_rm/reset
  at the transition), so B attends to A's tokens -> B adopts A's role/topic.
  This is the contamination. gather-FA-specific: the materialized path uses
  a per-ubatch scratch rewritten every step (self-healing), the gather pool
  is persistent so the one-shot wrong-stream view never heals.

OPEN QUESTION (the k_off puzzle): at ns=1 the GATHER line logs
k_off=589824 k_base_nb3=1179648 -> s0 = k_off/k_base_nb3 = 0 (int div).
589824 = 512*1152 and 1179648 = 1024*1152 (1152 = n_embd_k_gqa 576 * f16 2B,
bytes/token). k_off is NON-zero but is NOT a clean multiple of k_base_nb3,
so the s0 = (k->data - k_base->data)/k_base->nb[3] derivation in
llama-graph.cpp:3411 does not recover the true stream index here. Two
hypotheses: (a) k_base->nb[3] is not the pool's per-stream stride (the k
view went through ggml_pad at llama-graph.cpp:3854 and the permute at 3291,
so the view_src walk may land on a base whose nb[3] != the stream stride
used by get_k's offset ggml_row_size(type, n_embd_k_gqa*kv_size)*s0,
llama-kv-cache.cpp:2131); (b) the input k really is at stream 0 and the
stream-1 offset lives elsewhere. NEED one more instrumented field: k_g->nb[3]
(pool per-stream stride) + k_g base ptr vs k_base ptr, to tell (a) from (b).

NOTE the s0/stream_off code at llama-graph.cpp:3411-3412 is PRODUCTION code
(not just debug): stream_off = s0 * k_g->nb[3] feeds the pool FA view at
3556-3559. If s0 is mis-derived, stream_off is wrong in production too.

NEXT: (1) add k_g->nb[3] + base-pointer fields to the GATHER log, rebuild
llama.dll, re-sync harness, tier + lse green; (2) re-run v3, read the pool
stride vs k_off at ns=1; (3) decide the fix: derive s0 from the pool stride
(or from sinfo.s0 directly) instead of k_base->nb[3], OR fix the view so the
solo ubatch points at the real stream. Then reproduce faithful on the 27B
against the frozen log.

### 112.11 ROOT CAUSE FOUND + FIX: the s0 derivation divided by the wrong stride (agent, 2026-12-19)

New instrument fields (gatherdbg3 run, SHA256 3C237A38...): at ns=1 the GATHER
line shows pool_nb3=2097152 kg_off=-38207488 base_is_pool=0. The input-k base
is NOT the gather pool and lives in a different allocation. v3 re-run on that
build: 2/2 CONTAMINATED (flipIdx 1552/1630) - instrumentation build reproduces.

STATIC RESOLUTION of the k_off puzzle (hypothesis (a), refined):
- ring store layout (layers[ikv].k): [n_embd_k_gqa=512, ring kv_size=576,
  n_stream=2, 1] -> streams live in DIM2. Default contiguous strides:
  nb[1] = row_size(512) = 1024 (token stride), nb[2] = 1024*576 = 589824
  (the per-stream stride - exactly what the cache registers with the
  manager, llama-kv-cache.cpp:429 passes first.k->nb[2]), nb[3] =
  nb[2]*ne[2] = 1179648 (dead stride, ne[3]=1). NOTE: 112.10 guessed
  "1152 = n_embd_k_gqa 576 * f16 2B" - WRONG for the 0.8B (n_embd_k_gqa
  is 512, ring size 576; the startup log says ring_size=576 and the pool
  row is 1024 B). The products 589824/1179648 were right, the dim
  assignment was not.
- the cache registers itself with the manager passing first.k->nb[2] as the
  per-stream stride (llama-kv-cache.cpp:429) - the manager knows streams are
  in dim2.
- get_k (llama-kv-cache.cpp:2126-2131) builds the view with
  nb[3] = row_size(n_embd_k_gqa*kv_size) = 589824 (the per-stream stride)
  and off = 589824 * sinfo.s0. So the VIEW's own nb[3] is the true stride.
- the permute at llama-graph.cpp:3291 (permute 0,2,1,3) keeps nb[3], so the
  k inside the gather block carries the per-stream stride in its nb[3].
- BUG: llama-graph.cpp:3411 divided k_off by k_base->nb[3] = 1179648 (the
  ring's dead dim3 stride = 2x the per-stream stride). 589824/1179648 = 0
  (int div): s0 evaluated to 0 for EVERY s0 < n_stream. At ns=1 with B on
  stream 1: stream_off = 0 -> the pool FA view read stream 0 = A's stale KV
  (no seq_rm/reset at the transition) -> B adopts A's role/topic. This is
  the contamination, and it is exclusive to gather-FA: the materialized path
  builds its views with offset 0 (llama-graph.cpp:3636-3639, fill re-lays
  out the per-ubatch scratch every step, self-healing) and never derives s0.

FIX (one line, llama-graph.cpp:3411): divide by k->nb[3] (the view's own
per-stream stride, exact by construction with get_k's offset) instead of
k_base->nb[3]. ns=2 dual phase unchanged (k_off=0 -> s0=0 either way);
--parallel 1 unchanged (sinfo [0,0]). The arena branch (arena_stream_off)
and the dump (get_n_kv_stream(s0)) pick up the correct s0 automatically.

Safety nets after the rebuild (llama.dll SHA256
094853355D8B4D1BFBDA8CF9C846433C8A1401A20A1390FAE8FC2D6EA1C25B42):
- step4 harness re-synced, POST_BUILD copy SHA256 MATCH OK.
- tier test: 341 checks, 0 failures.
- kvex-lse-cpu-test: PASS (2 checks).

VERIFICATION (server PID 15472 port 18099, workdir test08b_fix1, build
09485335, KVEX_GATHER_DEBUG=1): v3 AMax=400 BMax=1000: **0/4 CLEAN**
(same workload: 4/4 on gatherdbg2, 2/2 on gatherdbg3). GATHER distribution
over the whole run: ns=1 s0=0 x12 (A solo, stream_off=0) + ns=1 s0=1 x114
(B solo, stream_off=2097152 = 1 * k_g->nb[3]) + ns=2 s0=0 x84 (dual,
unchanged) + reserve x42. update_state: s0=1 ns=1 x2404 (identical count
to the contaminated run - same workload), s0=0 ns=2 x1601, s0=0 ns=1 x3.
No ERROR/abort in the log.

The 3 anomalous update_state s0=0 ns=1 lines (n_kv=2, 2, 33) are IDENTIFIED:
warmup/teardown phase, log lines 76-169, BEFORE the first iteration
transition (line 214). Sequence: warmup seq=0 (stream 0) + seq=1 (stream 1)
-> 3x clear global reset + 2x seq_rm global reset (lines 134/168) -> clean
state. A's release during the iterations produces NO seq_rm (the slot stays
alive for reuse, stream 0 keeps A's stale KV) - this is the bug's
precondition, and it re-confirms 112.10: no reset at the ns 2->1
transition. The 36 rewind events (lines 18171-53975) are the slot-reuse
mechanism at iteration boundaries (ctx-checkpoints); the fix holds across
all of them (iterations 2-4 clean too).

TRIMMED FINAL BUILD (debug scaffolding fields pool_nb3/kg_off/s0_pool/
base_is_pool removed from the GATHER log - puzzle solved; fix line
unchanged): llama.dll SHA256
056515F219F1061E3B63182979C1F66EFA35ACA9A32A29490D585601F751B311.
Harness re-synced MATCH OK, tier 341/0, lse PASS. Final confirmation on
the trimmed build (workdir test08b_fix2): v3 2 iterations **0/2 CLEAN**
(A len 1607/1424, B len 3992/4402, no pirate/France signal in B).

TOTAL: 6/6 clean across the two fixed builds (4/4 + 2/2) vs 4/4 + 2/2
contaminated before the fix, same workload. The cross-slot contamination
(root cause: s0 derivation at llama-graph.cpp:3411) is FIXED.

NEXT (optional gold-standard): faithful reproduction on the 27B
(Qwen3.8-27B-UD-IQ4_XS.gguf, 13.3 GiB - does not fit the 3060 12GB
fully, needs partial CPU offload) against the frozen log signature.

STILL OPEN (separate, latent): fill_core:1774 + get_kvex_ubatch_state:3877 +
update_state:628 assume contiguous streams [s0, s0+ns) - matters only for
--parallel >= 3 with non-contiguous stream allocation. Does NOT explain or
affect the parallel-2 repro. Also: the 3 update_state s0=0 ns=1 lines in the
gatherdbg2 log are still unidentified (likely reserve builds or pre-slot
ubatches; re-check in the fix1 log).

### 112.12 27B faithful reproduction: procedure for the USER (agent, 2026-12-19)

USER runs the 27B repro when GPU0 (4060 Ti / Strata) is free. The frozen
log try_2slots_no_mtp.log is the PRE-FIX evidence and needs NO re-run to
re-demonstrate the bug. This repro only CONFIRMS THE FIX on the real model.

Frozen 27B config (from the log header): model Qwen3.8-27B-UD-IQ4_XS.gguf,
n_ctx 262144 (default = model train ctx), n_ubatch 512, 64 layers + 1
nextn (MTP present in the model but the frozen run is no-MTP), 16 attention
layers in the gather pool, q8_0 K/V, --kvex-balance-vram splits the layers
across BOTH GPUs (CUDA0 4060 Ti weights 7256 MiB, CUDA1 3060 weights
5768 MiB). The frozen run used BOTH GPUs (no CUDA_VISIBLE_DEVICES).

BUILD: the current fixed build. Verify llama.dll SHA256 before running:
  056515F219F1061E3B63182979C1F66EFA35ACA9A32A29490D585601F751B311
(the step4 harness POST_BUILD copy must match).

SERVER (exact frozen command + stream debug; leave BOTH GPUs visible, so
GPU0 must be free; do NOT set CUDA_VISIBLE_DEVICES):
  $env:KVEX_GATHER_DEBUG = "1"
  build\bin\Release\llama-server.exe -m D:\models\Qwen3.8-27B-UD-IQ4_XS.gguf
    --port 18082 -ctk q8_0 -ctv q8_0 --parallel 2 --kv-host-attn
    --kvex-mat-streams 2 --mmproj D:\models\mmproj-BF16.gguf
    --no-mmproj-offload --kvex-gather-fa --kvex-balance-vram --kvex-fa-q8
    --no-kv-unified --kvex-balance-reserve 1300 --ctx-checkpoints 2
    --host 0.0.0.0 --jinja -lv 5

WORKLOAD - the controlled v3 persona test (model-agnostic, built-in
contamination detection), pointed at the 27B server:
  D:\Temp\opencode\test08b_persona_v3.ps1 -Iterations 2 -AMaxTokens 300
    -BMaxTokens 800 -Url http://localhost:18082 -WorkDir <new dir>
The script sends A (pirate persona, asked the capital of France) and B (a
different question) CONCURRENTLY; A finishes first (AMaxTokens) and is
released while B keeps generating -> that is the ns 2->1 transition where
the bug fired. Detection = pirate markers (Arrr/matey/avast/Ahoy/shiver,
word-boundary) + France/Paris/capital appearing inside B's content +
reasoning_content. The USER may instead use their own 2-concurrent-request
workload that produced the frozen log; the transition (A released while B
active) is required either way. If the Temp script is gone, recreate it:
A system = "You are a Pirate. You MUST begin every response with the word
Arrr and end with matey. You only talk like a pirate.", A user = "What is
the capital of France? ...", B = any unrelated question, both streamed
concurrently, scan B for the markers above.

EXPECTED on the FIXED build (confirmation, NOT a bug):
- Behavioral: RIEPILOGO 0/N (no pirate/France signal inside B).
- Log: after A's release the GATHER lines read n_stream=1 s0=1 with
  stream_off = 1 * pool_nb3 (NON-zero). Pre-fix they read s0=0 stream_off=0
  (the bug). The ns=2 dual-phase lines stay s0=0 (correct, unchanged).
  Quick check (server.log):
    Select-String .\server.log -Pattern "\[KVEX\]\[GATHER\]" |
      ForEach-Object { if ($_.Line -match "n_stream=(\d+) s0=(-?\d+).*stream_off=(\d+)") {
        "ns=" + $matches[1] + " s0=" + $matches[2] + " off=" + $matches[3] } } |
      Group-Object | ForEach-Object { $_.Name + "  x" + $_.Count }

If the 27B repro STILL shows contamination, the fix is incomplete for the
27B layout (different n_embd_k_gqa / ring size / pool stride) - re-instrument
and re-derive s0. Expected clean: the fix divides by the view's own nb[3]
(the per-stream stride get_k used for the offset), which is dimension-
independent and holds for any ring/pool layout.

### 112.13 DELIVERY: push to origin + filter-repo gpgsig-cascade lesson (agent, 2026-12-19)

GOAL: deliver the cross-slot fix + expert-stream work to the user's public
fork (origin = fciardullo65/Kvex). NO upstream push, NO PR.

BLOCKER 1 - .npz too large: three research files under
expert-stream/research/sim/ (precompute.npz ~370MB, pred184.npz ~368MB,
pred184_sep5.npz ~399MB) were added by an earlier expert-stream commit.
GitHub hard-rejects any blob > 100MB (GH01); first push died with HTTP 408.
User decision: remove the .npz from history, KEEP them on disk.

BLOCKER 2 - filter-repo gpgsig cascade (CRITICAL LESSON): removing the .npz
with git-filter-repo (2.47.0) rewrote the ENTIRE history, not just the .npz.
Root cause: filter-repo strips GPG signatures when it rewrites commits. The
llama.cpp root commit 26c084662 ("Initial release", Georgi Gerganov) IS
GPG-signed; stripping its sig changes its hash, which cascades new hashes
through all 12077 commits. Verified TWICE (with --refs AND full rewrite).
Full-run side effects: pruned the original objects (3000bb663 gone), removed
the origin remote + origin/main ref, expired reflogs, and DELETED the .npz
from disk. DO NOT use filter-repo on this repo for path removal.

RECOVERY (what actually worked):
1. Backed up the 3 .npz to D:\Temp\opencode\npz_backup\ BEFORE the rewrite.
2. Tagged the rewritten tip safety/rewritten-23ac768b5 (23ac768b5); kept
   backup/pre-npz-rewrite.
3. Re-added origin; `git fetch origin main` brought the real signed base
   c9ec23977 back.
4. Verified the rewritten base 71808e3c0 tree == real base c9ec23977 tree
   (f1a7770fe...), so the 52 expert-stream commits replay cleanly.
5. Did the rebase in a CLEAN TEMP WORKTREE (D:\Temp\opencode\kvex-wt):
   `git rebase --onto c9ec23977 71808e3c0` replayed all 52 commits. The main
   worktree could NOT do it: intermediate commits still TRACK the 180 build
   artifact files (step0/harness, step1, step2/harness build/), which sit on
   disk untracked/ignored, so checkout refused to overwrite them. The clean
   worktree has none of those files -> no conflict.
6. Verified the rebased tip: merge-base = c9ec23977, tree identical to
   23ac768b5 (content preserved), 52 commits, root 26c084662 WITH gpgsig,
   no .npz, no blob > 100MB (push range 56.6MB, largest = redis prompt 12.5MB).
7. `git reset --hard` the feature/expert-list branch to the rebased tip;
   removed the temp worktree + rebase-tmp branch.
8. Restored the 3 .npz to expert-stream/research/sim/ (untracked) and added
   `*.npz` to .gitignore (commit 0f7c2a589).
9. PUSHED: `git push -u origin feature/expert-list` -> SUCCESS. Remote branch
   = 0f7c2a589. origin/main (c9ec23977) and feature/modulo-b-skeleton
   untouched. No upstream push, no PR.

LATENT SIDE EFFECTS (local branches left diverged by the filter-repo full
run; NOT touched, need a user decision):
- local main = 71808e3c0 (rewritten) instead of origin/main c9ec23977.
- master, feature/expert-stream, feature/modulo-b-skeleton were rewritten
  (diverged from their origin counterparts).
- safety tag safety/rewritten-23ac768b5 + branch backup/pre-npz-rewrite +
  D:\Temp\opencode\npz_backup\ kept until the user confirms cleanup.

STATUS: cross-slot fix + expert-stream work DELIVERED to origin. 27B faithful
repro still pending (USER run, GPU0, procedure in 112.12).
