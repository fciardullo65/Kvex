# KVEX Expert-Streaming: Architectural Decisions (UERM)

Status: authoritative decision record. Written so that any future session,
context compaction, or implementation step can recover the revised
architecture from the repository without the conversation history.

Scope: the revised architecture of the expert-streaming (KVEX) system for
Qwen3.8-Flash-Next, here called UERM (unified expert residency management).

Supersedes: the obsolete caching and eviction architecture in
`expert-stream/design/DUAL_ASYNC_STREAMING_SPEC.md` and
`expert-stream/design/DUAL_ASYNC_STREAMING_DESIGN.md` (see section 1). Until
the Phase C rewrite of those documents is complete, this document wins any
conflict. After Phase C, this document remains the decision record
(what was decided and why); SPEC/DESIGN hold the normative design.

## 1. Superseded architecture (explicit)

The following previously designed mechanisms are OBSOLETE. They must not be
implemented and must not be referenced as current design:

1. RAM-tier LFU caching with a separate speculative RAM buffer and
   speculative TTL (the previously planned "RAM doc update"). Fully
   superseded by the unified ranking and the adjacent windows.
2. SPEC section 8, "Immediate RAM-buffer reuse after DMA completion".
   Conflicts with the RAM window retention semantics (window B); superseded
   (open item N2 is closed by this supersession; the section is rewritten in
   Phase C).
3. Any independent VRAM eviction-selection policy (LRU, SLRU victim
   selection, frequency-weighted eviction inside the VRAM tier). Replaced by
   demotion = boundary crossing in the unified ranking (D6).
4. The "one re-admission per epoch" anti-oscillation rule. Replaced by
   admission budgets + hysteresis (N5).
5. Benchmark-gate sequencing: treating heterogeneous CPU/GPU microbenchmarks
   as a mandatory gate before implementation. Replaced by "implement first,
   measure and optimize afterward" (D17, section 7).

The existing SLRU MoE cache (`src/llama-moe-cache.cpp`) remains the
execution baseline and the reference for the flag-off path. It is not the
target architecture.

## 2. Core architecture: UERM (D1-D9, D14, D15)

UERM is ONE unified controller. It owns: scoring, ordering, logical
residency. No other component makes residency decisions.

- D1. ONE unified expert ranking. A single dynamically ordered ranking over
  all experts (48 MoE layers x 512 experts), managed exclusively by UERM.
- D2. Dynamic frequency-based score.
  `score(e) = actual_router_hits(e, W) / eligible_routing_cycles(e, W)`
  over a rolling window of length W. W is configurable (CLI parameter); no
  hardcoded window length. The ranking is ordered by score, descending.
- D3. Exact logical ordering after every relevant score change. After every
  routing observation that changes a score, the ranking is re-established
  exactly. No deferred, batched, or approximate re-ranking.
- D4. TWO adjacent residency windows:
  - VRAM window: the highest-ranked experts; executed on the GPU.
  - RAM window: the next-ranked experts, immediately below the VRAM window;
    CPU-executable.
  The windows are adjacent slices of the single ranking: no gap, no overlap.
- D5. VRAM residency is earned through actual observed routing activity
  only (hits inside the rolling window). Predictions, score rewards, or any
  other mechanism never grant VRAM residency.
- D6. No independent VRAM eviction-selection policy. An expert leaves the
  VRAM window only by boundary crossing (its rank falls below the VRAM
  window size). There is no victim selection inside the VRAM tier.
- D7. No separate speculative RAM buffer, no speculative TTL. The RAM window
  is not a staging area; it is the next-ranked slice of the ranking.
- D8. SSD-loaded experts enter directly at the RAM tail. There is no
  intermediate speculative tier between the SSD and the RAM window.
- D9. RAM-tail release under memory pressure: when the RAM window exceeds
  its budget, release happens at the tail (lowest-ranked end) of the RAM
  window, as an ordinary removal. A released expert returns to the
  SSD-backed state.
- D14. Prefer the minimum necessary physical weight transfers. No physical
  transfer when scores are equal or when window membership does not change;
  a transfer happens only when an expert crosses a window boundary.
- D15. Frequency-based scoring initially assumes equal intrinsic expert
  computational cost. The score uses exclusively observed routing frequency:
  no compute-cost multipliers, no expert-size weights, no latency weights.
  Expert latency on the reference platform is benchmarked for reference
  only. Any scoring extension requires evidence and explicit approval.

Tie-breaking: deterministic. The ranking must be fully reproducible. The
exact tie-break rule (a fixed total order over experts, e.g. by
(layer, expert) index) is fixed in Phase C.

## 3. Head 184 (D10)

- D10. Head 184 predictions affect prefetch priorities only:
  - SSD read priority,
  - RAM-tail admission at the minimum score.
  Predictions NEVER increment actual hit counters, NEVER grant VRAM
  residency, and never enter the score. The admission budgets and the I/O
  throttling are preserved. The step 2 capture infrastructure
  (`--moe-predict`, flag-off zero-overhead verified) that feeds the head is
  preserved by the revision.

## 4. Concurrent execution and asynchronous repositioning (D11-D13)

- D11. Concurrent per-layer CPU/GPU execution (core addendum requirement).
  Within the same MoE layer, the VRAM experts (GPU) and the RAM experts
  (CPU) start concurrently.
  Target: `T_layer = max(T_CPU, T_GPU) + sync overhead`, not the serial sum.
  Serial execution exists only as a correctness-testing mode. The actual
  overlap must be validated in the mandatory performance tests.
  QSA/FlashAttention speed is a separate concern from the MoE expert FFN
  concurrency. If the concurrency is constrained by GGML or backend limits,
  identify the exact obstacle and benchmark the alternatives. Per-GPU layer
  ownership on the two-GPU hardware is also examined.
- D12. RAM/VRAM repositioning is asynchronous. Physical transfers are
  scheduled asynchronously and overlapped with independent inference; the
  transferred weights are re-validated before execution. Active expert
  weights are never invalidated mid-operation; an expert is never reported
  VRAM-resident before its transfer completes.
- D13. Logical ranking updates and physical transfers are separate
  operations. The logical ranking is updated immediately on every score
  change; the physical movement is scheduled and may lag behind the logical
  state.

Single residency copy (approved clarification): there is no permanent
RAM/VRAM duplication in steady state. Temporary duplication occurs only as
required for a safe asynchronous transfer (the source copy stays valid until
the destination copy is complete and validated). Optional RAM mirroring of
VRAM experts is evaluated separately, only when capacity and measured
performance justify it.

## 5. Approved clarifications (record)

1. Asynchronous repositioning: see D12/D13. Must appear explicitly in
   SPEC, DESIGN and roadmap.
2. Single residency copy: see section 4.
3. SSD remains critical: the USB SSD is ~470 MB/s; one 3.5 MB expert read is
   ~7.4 ms. Several misses per token can saturate the bandwidth. Preserve
   async prefetch, Head 184 priorities, admission budgets, and SSD I/O
   measurement. Do not assume that CPU execution removes the need to
   optimize SSD access.
4. Global ranking to per-GPU mapping: the mapping from the single global
   ranking to the per-GPU VRAM (layer ownership, expert sizes, per-device
   limits) must be precisely defined BEFORE the UERM implementation. No
   pooled-VRAM assumption: the RTX 4060 Ti (16 GB) and the RTX 3060 (12 GB)
   are separate budgets.
5. Hardware corrections: the i5-12400F is 6 performance cores + 12 threads
   (NOT 6P+4E). Do not hardcode the PCIe link width or speed: measure the
   negotiated links and use the measured transfer bandwidth.
6. Sequencing revision: implement first, measure and optimize afterward
   (section 7).

## 6. Invariants (10, preserved)

1. Ranking after every score change (D3).
2. Adjacent windows (D4).
3. No speculation reward (D5, D10).
4. No independent VRAM eviction (D6).
5. RAM-tail release = ordinary removal (D9).
6. Safe execution: execution only uses validated physical state; active
   weights are never invalidated; no silent surrogate for missing weights.
7. Physical correctness: the reported residency always matches the
   physical placement (no VRAM-resident before the transfer completes, D12).
8. Performance accountability: transfers, SSD I/O, synchronization, and
   CPU/GPU overlap are measured; no silent fallbacks.
9. Feature isolation and fallback: all new functionality is flag-gated;
   without the flags, the original execution path is unchanged (D18).
10. Minimal complexity: prefer reusing existing infrastructure; no new
    subsystems without justification.

## 7. Implementation sequencing (D16, D17, D18)

- D17. Implement first, measure and optimize afterward. Microbenchmarks may
  guide development decisions but must NOT block implementation of the
  heterogeneous execution path. Do not abandon or prematurely reject the
  architecture based only on isolated microbenchmarks: the full architecture
  is the experiment. Build it, measure it, then optimize it.
- D16. CPU/GPU execution performance is validated on the integrated
  implementation (full-system measurements), not on isolated microbenchmarks
  as a gate.
- D18. Preserve feature flags, fallback behavior, and numerical
  correctness. Every new mechanism is flag-gated; with all flags off, the
  execution path is the unmodified baseline, so individual optimizations can
  be enabled, disabled, and compared.

Order (authoritative):

1. Complete step 2 (capture + equivalence report, gate) and update
   SPEC/DESIGN (Phase C: done).
2. Implement the unified ranking and the adjacent VRAM/RAM residency
   windows (UERM core: score, ranking, states, admission, tail release;
   unit tests; no GPU).
3. Implement asynchronous SSD loading and RAM/VRAM repositioning.
4. Establish a numerically correct streaming inference baseline.
5. Implement true per-layer concurrent CPU/GPU expert execution.
6. Integrate Head 184 predictive prefetch.
7. Benchmark the complete system and iteratively optimize the bottlenecks
   discovered.

Once the integrated system is working, collect detailed measurements: CPU
execution, GPU execution, PCIe transfers, SSD I/O, synchronization,
residency movements, prediction effectiveness, and end-to-end tokens/s. If
measured results contradict expectations, use that evidence to refine the
scheduler, the scoring window, the transfer policies, or the execution
strategy.

## 8. Open design questions (N1-N7)

| # | Question | Status |
|---|---|---|
| N1 | Global ranking -> per-GPU VRAM mapping (layer ownership, expert sizes, per-device limits) | Resolved (user-approved): per-GPU filtered windows adopted; the strict global-prefix alternative rejected (unused VRAM under score skew). Full mapping: SPEC section 2; DESIGN section 8. |
| N2 | SPEC section 8 "Immediate RAM-buffer reuse after DMA completion" vs window retention | Closed: superseded by the revision (section 1, item 2); the section is rewritten in Phase C. |
| N3 | MTP commit-on-accept: how MTP speculative acceptance interacts with routing cycles and hit statistics (do rejected MTP tokens count as cycles or as hits) | Closed: out of scope - speculative decoding (MTP acceptance) is excluded from this design (SPEC section 11); cycles count actual router selections only (SPEC section 1). |
| N4 | Shared RAM budget between the expert RAM window and src/kvex (host-KV streaming attention) | Resolved by scope: the first implementation is independent of the previous experimental KVEX memory-management infrastructure (DESIGN section 11); the KV cache stays static and is an existing commitment in the available-memory calculation; integration is evaluated separately later. |
| N5 | Anti-oscillation for window membership | Resolved: admission budgets + hysteresis replace "one re-admission per epoch"; the parameters are fixed in DESIGN section 7.7. |
| N6 | Routing-cycle definition for prefill and multi-sequence (the score denominator) | Resolved (first-implementation semantics): decode and prefill cycles are treated alike; multiple sequences pool their cycles into the same per-layer window (SPEC section 1; DESIGN section 7.1). |
| N7 | PCIe link of the RTX 3060 (and the 4060 Ti) | Open, pending measurement: measure the negotiated links (clarification 5) and use the measured transfer bandwidth. |

## 9. Reference platform (hardware facts)

- Model: Qwen3.8-Flash-Next UD-IQ4_XS, 93.67 GB GGUF (3 shards), arch
  qwen4exp, 48 blocks, 512 experts per MoE layer, top-10, 59.5 GB of expert
  weights, largest expert 3,481,600 B.
- OS: Windows 10.
- CPU: i5-12400F, 6 performance cores + 12 threads (NOT 6P+4E), AVX2, DDR4.
- RAM: 64 GB.
- GPUs: RTX 4060 Ti 16 GB + RTX 3060 12 GB. NOT pooled: separate per-GPU
  VRAM budgets (clarification 4).
- Disk: USB SSD (Initio 3639S), measured ~470 MB/s sequential read.
- PCIe: link width/speed are NOT hardcoded; measure the negotiated links
  (N7).
- Order-of-magnitude estimates (guidance only, to be measured; NOT gates):
  per decode token ~48 layers x top-10 x ~3.48 MB = ~1.4-1.6 GB of expert
  data; CPU at ~40 GB/s gives a ~25 t/s ceiling estimate; one 3.5 MB expert
  read from the SSD is ~7.4 ms.

## 10. Current work state (step tracking)

- Step 0 (baselines/harness/feasibility): complete (CPU part); the GPU
  baseline runs are user-run (`expert-stream/step0/run_baselines.bat`).
- Step 1 (head 184 export/replay/equivalence): complete, user-approved
  (CPU max_abs 4.1e-5; GPU TF32 5.66e-2 < 0.1).
- Step 2 (capture + equivalence report): in progress. The production code
  (`--moe-predict`, flag-off zero-overhead verified), the capture tool
  (`expert-stream/step2/harness/capture_dump.cpp`), the validator
  (`check_capture.py`), and the replay pipeline (validated bit-for-bit
  against the step 1 reference) are done. The actual capture run is
  user-run (`expert-stream/step2/run_capture.ps1`, needs free VRAM/RAM).
  The step 2 gate = user approval of the capture-equivalence report; it
  blocks implementation step 6 (Head 184 integration) only (DESIGN section
  19, step 1).
- Phase C (SPEC/DESIGN rewrite to UERM, incorporating this document):
  complete. SPEC and DESIGN are rewritten to the UERM design; DESIGN
  section 21 is the risk register (DL/SD/NC/PF); open questions N1-N6 are
  resolved above, N7 is pending measurement.
- Implementation: per section 7.

Key files:

- This document: `docs/expert-stream/ARCHITECTURE_DECISIONS.md`
- SPEC/DESIGN (UERM):
  `expert-stream/design/DUAL_ASYNC_STREAMING_SPEC.md`,
  `expert-stream/design/DUAL_ASYNC_STREAMING_DESIGN.md`
- Step 2 tools: `expert-stream/step2/run_capture.ps1`,
  `expert-stream/step2/check_capture.py`,
  `expert-stream/step2/gen_replay_ref.py`,
  `expert-stream/step2/make_test_capture.py`,
  `expert-stream/step2/harness/capture_dump.cpp`
- Step 1 head/replay: `expert-stream/step1/head184.gguf`,
  `expert-stream/step1/head184_replay.cpp`,
  `expert-stream/step1/build/Release/head184_replay.exe`
- Reference trace:
  `expert-stream/research/data/traces/compact/batch-002b/`

## 11. Requirements audit (the 18 items)

| # | Requirement | Where satisfied |
|---|---|---|
| 1 | One unified expert ranking managed by UERM | D1 (sec 2) |
| 2 | Dynamic frequency-based score (actual_hits / eligible_cycles), configurable rolling window | D2 (sec 2) |
| 3 | Exact logical ordering after every relevant score change | D3 (sec 2) |
| 4 | Two adjacent residency windows: VRAM/GPU and RAM/CPU | D4 (sec 2) |
| 5 | VRAM residency earned through actual observed routing activity | D5 (sec 2) |
| 6 | No independent VRAM eviction-selection policy | D6 (sec 2) |
| 7 | No separate speculative RAM buffer or speculative TTL | D7 (sec 2) |
| 8 | SSD-loaded experts enter directly at the RAM tail | D8 (sec 2) |
| 9 | RAM-tail release under memory pressure | D9 (sec 2) |
| 10 | Head 184 predictions affect prefetch priorities, never actual hit statistics | D10 (sec 3) |
| 11 | CPU and GPU execute their respective experts concurrently within each MoE layer | D11 (sec 4) |
| 12 | RAM/VRAM repositioning is asynchronous and must not invalidate active expert weights | D12 (sec 4) |
| 13 | Logical ranking updates and physical transfers are separate operations | D13 (sec 4) |
| 14 | Prefer minimum necessary physical weight transfers | D14 (sec 2) |
| 15 | Frequency-based scoring initially assumes equal intrinsic expert computational cost | D15 (sec 2) |
| 16 | CPU/GPU execution performance must be validated on the integrated implementation | D16 (sec 7) |
| 17 | Implement first, measure and optimize afterward; microbenchmarks are not preliminary blocking gates | D17 (sec 7) |
| 18 | Preserve feature flags, fallback behavior and numerical correctness | D18 (sec 7) |

Additional preserved requirements from the revision and the approved
clarifications: the 10 invariants (section 6), single residency copy
(section 4), SSD remains critical (clarification 3), the ranking-to-per-GPU
mapping before UERM (clarification 4), hardware corrections (clarification
5), and the implementation order (section 7).
