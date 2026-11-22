# KVEX - UERM Expert Streaming - Authoritative Specification

Status: AUTHORITATIVE (Phase C, UERM revision). This document supersedes the
previous dual-async predictive specification it replaced (backup:
`D:\Temp\opencode\uerm\SPEC_v1_backup.md`). The decision source is
`docs/expert-stream/ARCHITECTURE_DECISIONS.md` (D1-D18, the 10 invariants,
the approved clarifications, N1-N7): it records what was decided and why,
and wins any conflict until the implementation is complete. The
implementation design is in `DUAL_ASYNC_STREAMING_DESIGN.md` (same
directory). No production code is modified until the design report is
reviewed and approved.

## 1. Unified expert residency management (UERM)

UERM is ONE controller. It owns the scoring, the ordering and the logical
residency of every expert (every MoE layer x every expert of the layer).
No other component makes residency decisions.

- ONE unified expert ranking, dynamically ordered, managed exclusively by
  UERM.
- Score: `score(e) = actual_router_hits(e, W) / eligible_routing_cycles(e,
  W)` over a rolling window of W tokens. W is a CLI configuration value; no
  hardcoded window length. The ranking is ordered by score, descending.
- Exact logical ordering after every routing observation that changes a
  score. No deferred, batched, or approximate re-ranking.
- Tie-breaking: a deterministic fixed total order over experts by
  (layer, expert) index; the ranking is fully reproducible.
- Scoring assumes equal intrinsic expert computational cost (D15): no
  compute-cost multipliers, no expert-size weights, no latency weights.
  Expert latency on the reference platform is benchmarked for reference
  only. Any scoring extension requires evidence and explicit approval.

Routing-cycle definition (first implementation; N6): one routing of one MoE
layer for one token is one eligible cycle for all experts of that layer. A
hit counts when the router actually selects the expert in that layer for
that token (decode and prefill alike). The rolling window is per layer over
the observed routing cycles of the layer; multiple sequences pool their
cycles into the same per-layer window. Count actual router selections
regardless of where the expert is resident (VRAM, RAM or SSD-backed); do
not count only VRAM cache hits; do not use total lifetime frequency.

TWO adjacent residency windows on the single ranking (D4):

- VRAM window: the highest-ranked experts; executed on the GPU.
- RAM window: the next-ranked experts, immediately below the VRAM window;
  CPU-executable.

The windows are adjacent slices of the single ranking: no gap, no overlap.

- VRAM residency is earned through actual observed routing activity only
  (hits inside the rolling window, D5). Predictions, score rewards, or any
  other mechanism never grant VRAM residency.
- No independent VRAM eviction-selection policy (D6): an expert leaves the
  VRAM window only by boundary crossing (its rank falls below the VRAM
  window boundary of its owning GPU). There is no victim selection inside
  the VRAM tier.
- No separate speculative RAM buffer, no speculative TTL (D7). The RAM
  window is not a staging area; it is the next-ranked slice of the ranking.
- SSD-loaded experts enter directly at the RAM tail (D8): the lowest-ranked
  end of the RAM window. There is no intermediate speculative tier between
  the SSD and the RAM window.
- RAM-tail release under memory pressure (D9): when the RAM window exceeds
  its budget, release happens at the tail, as an ordinary removal. A
  released expert returns to the SSD-backed state.
- Minimum necessary physical weight transfers (D14): no physical transfer
  when scores are equal or when window membership does not change; a
  transfer happens only when an expert crosses a window boundary.
- Logical ranking updates and physical transfers are separate operations
  (D13): the logical ranking and window membership update immediately on
  every score change; the physical movement is scheduled and may lag behind
  the logical state.
- RAM/VRAM repositioning is asynchronous (D12): physical transfers are
  scheduled and overlapped with independent inference; the transferred
  weights are re-validated before execution; active expert weights are
  never invalidated mid-operation; an expert is never reported
  VRAM-resident before its transfer completes.
- Single residency copy in steady state: no permanent RAM/VRAM
  duplication; temporary duplication occurs only as required for a safe
  asynchronous transfer (the source copy stays valid until the destination
  copy is complete and validated).

## 2. Global ranking to per-GPU mapping (N1, resolved)

Resolved per the approved user clarification; evaluated in DESIGN section
8:

- ONE authoritative global expert ranking and ONE UERM controller.
- Each GPU's VRAM residency window is derived by filtering the global
  ranking by each expert's owning GPU: a GPU's expert-cache budget is
  filled with the highest-ranked eligible experts for that device
  (eligible = the expert's layer/tensor placement assigns it to that
  device), in global rank order.
- Experts not selected into any GPU's VRAM window form ONE globally ordered
  RAM residency population: the next-ranked slice, immediately below the
  union of the per-GPU VRAM windows, in global rank order, bounded by the
  RAM budget.
- Promotions and demotions are governed by UERM boundary crossings only
  (the per-GPU VRAM window boundaries and the RAM window tail). No
  independent eviction-selection policy exists in any tier.
- Asynchronous transfers and correct physical residency tracking are
  preserved.
- Rationale (full evaluation in DESIGN section 8): a strict global top-K
  VRAM prefix would leave VRAM unused when the top-ranked experts skew to
  one GPU, because a VRAM copy of an expert is useful only on the GPU that
  executes its layer (no peer-to-peer assumed); per-GPU filtered windows
  fill every device's budget with its own highest-ranked experts while
  keeping one ranking, one controller and boundary-crossing governance.

## 3. Head 184 (D10)

- Head 184 predictions affect prefetch priorities only:
  - SSD read priority,
  - RAM-tail admission at the minimum score.
- Predictions NEVER increment actual hit counters, NEVER grant VRAM
  residency, and never enter the score.
- Confirmed actual verified prediction horizon (validated, unchanged):
  position 0 = current token t (all MoE layers); positions 1-3 = tokens
  t+1, t+2, t+3 (gamma = 4). Do not modify or retrain Head 184. The
  prediction horizon remains configurable and architecture-independent.
- Progressive expiry: current-token predictions expire as their
  corresponding layers are executed.
- The admission budgets and the I/O throttling are preserved.
- The step 2 capture infrastructure (`--moe-predict`, flag-off
  zero-overhead verified) that feeds the head is preserved by the revision.
- Runtime integration is gated on the step 2 capture-equivalence report
  (user approval); the gate does not block the documentation (Phase C) nor
  the UERM core (implementation step 2).

## 4. Concurrent per-layer CPU/GPU execution (D11)

- Within the same MoE layer, the VRAM-window experts (GPU) and the
  RAM-window experts (CPU) start concurrently.
- Target: `T_layer = max(T_CPU, T_GPU) + sync overhead`, not the serial
  sum. Serial execution exists only as a correctness-testing mode.
- The actual overlap is validated in the mandatory performance tests
  (D16) on the integrated implementation (full-system measurements), not
  on isolated microbenchmarks as a gate (D17).
- QSA/FlashAttention speed is a separate concern from the MoE expert FFN
  concurrency.
- If the concurrency is constrained by GGML or backend limits, identify the
  exact obstacle and benchmark the alternatives. Per-GPU layer ownership on
  the two-GPU hardware is also examined.
- The synchronization barrier moves from before the entire expert
  computation to the actual dependency point before the final combination
  of the expert outputs. The original reduction order is preserved
  wherever necessary for numerical equivalence.
- This does not authorize speculative VRAM loading: all RAM-to-VRAM
  transfers are driven exclusively by the UERM logical window membership,
  which in turn is driven exclusively by actual router selections.

## 5. FLOW 2 - SSD-to-RAM loading

Two request classes:

- Mandatory (P0): the actual router selected an expert that is not present
  in the RAM window; it is required for the current token.
- Predicted (P1-P4): the Head 184 prefetch for positions 0-3.

Priority (highest to lowest):

1. Mandatory requests from the actual router.
2. Predicted missing experts for position 0 (remaining layers of the
   current token), ordered by upcoming layer execution.
3. Predicted missing experts for position 1 (token t+1).
4. Predicted missing experts for position 2 (token t+2).
5. Predicted missing experts for position 3 (token t+3).

- Within each position, prioritize upcoming layer execution order.
- Exclude experts already present in the RAM window or already in their
  required VRAM placement; coalesce duplicate requests; a predicted request
  for an expert the router then selects is promoted to mandatory, never
  duplicated.
- SSD-loaded experts enter directly at the RAM tail (UERM rule, section
  1): a freshly loaded expert takes its rank position in the RAM
  population; a freshly loaded expert with no recent hits is at the low-
  score end, i.e. at the tail.
- RAM capacity exhaustion triggers RAM-tail release, not termination of the
  loading process. Mandatory requests are always admitted, releasing the
  tail as needed. Predicted requests are admitted at the minimum score:
  they release from the tail only experts with a score not greater than
  the admitted expert's score; if no such release suffices, the predicted
  request is deferred or dropped per the admission budgets.
- Preemption of predicted reads: a mandatory request has absolute priority
  over predicted loading; the predicted operation is interrupted or
  suspended at the earliest technically safe I/O boundary, and resumes (its
  completed ranges are preserved) or is dropped per the admission budgets.
- The SSD worker operates continuously and asynchronously whenever eligible
  requests and reusable buffers are available.
- Admission budgets and hysteresis replace the obsolete "one re-admission
  per epoch" rule (N5, resolved in DESIGN section 7): a bounded
  transfer-cooldown prevents oscillation at the window boundaries.
- The SSD remains critical (clarification 3): the reference value is
  ~470 MB/s and one 3.5 MB expert read is ~7.4 ms; several misses per
  token can saturate the bandwidth. CPU execution does not remove the need
  to optimize SSD access. Preserve async prefetch, Head 184 priorities,
  admission budgets and SSD I/O measurement.

## 6. FLOW 1 - RAM-to-VRAM transfer

- FLOW 1 executes the physical promotion of an expert into the VRAM window
  of its owning GPU: it is scheduled when the logical window membership
  says the expert is inside that GPU's VRAM window while its physical state
  is RAM (or SSD-backed, in which case FLOW 2 loads it first and FLOW 1
  promotes the completed load).
- The transfer is asynchronous on the per-device copy stream. The source
  RAM copy stays valid until the destination copy is complete and
  validated (single residency copy rule, section 1).
- No speculative VRAM admission: FLOW 1 transfers only experts whose
  logical window membership is VRAM.
- VRAM destination space is obtained by UERM demotion (boundary crossing)
  of lower-ranked experts of the same GPU, never by an independent victim
  selection. If no demotion can free space (every candidate is protected
  by an in-flight or active computation), the promotion is deferred: the
  expert executes from RAM on the CPU until space becomes available.
- Re-validation: the expert's load-time checksum is re-verified on the
  destination after the transfer (DESIGN section 2); an expert is published
  VRAM-resident only after the check passes.
- A demoted expert's VRAM allocation is released when the expert crosses
  the boundary out and no in-flight operation references it; the release is
  stream-ordered and never blocks compute.

## 7. Non-negotiable architectural requirements

- One unified expert ranking; one UERM controller; no other component
  makes residency decisions.
- Exact logical ordering after every relevant score change.
- Two adjacent residency windows (VRAM/GPU, RAM/CPU): no gap, no overlap.
- VRAM residency earned through actual observed routing activity only; no
  speculative VRAM admission.
- No independent VRAM eviction-selection policy; demotion is boundary
  crossing.
- No separate speculative RAM buffer; no speculative TTL.
- SSD-loaded experts enter directly at the RAM tail; RAM-tail release under
  memory pressure is an ordinary removal.
- Minimum necessary physical weight transfers; logical ranking updates and
  physical transfers are separate operations.
- Asynchronous repositioning: no invalidation of active expert weights;
  re-validation before execution; no VRAM-resident report before the
  transfer completes.
- Single residency copy in steady state.
- Concurrent per-layer CPU/GPU expert execution (D11); the barrier moves to
  the combine point.
- Head 184 predictions affect prefetch priorities only, never actual hit
  statistics.
- Progressive expert delivery; no full expert-weight allocation in RAM as a
  consequence of disabling mmap; no mmap-based residency management for
  streamed experts.
- Fine-grained synchronization instead of unnecessary global backend
  synchronization.
- Original uncompressed expert weights; unmodified model router and
  intended numerical computation.
- Hardware-independent configuration; feature flags with the unmodified
  baseline when off.

## 8. RAM management requirements

- The RAM window budget is dynamic and the default operating mode: it
  exploits all safely available physical RAM, accounting for system memory
  pressure (the available-os minus safe-reserve calculation, DESIGN
  section 11). No arbitrary fixed RAM-cache limit; no fixed percentage of
  physical RAM.
- An optional `--moe-ram-cap <bytes>` command-line parameter may impose a
  maximum expert-cache capacity; it defaults to unset.
- The cache expands per expert on demand and contracts only by actual
  release (free-list reuse first, physical release to the OS under
  pressure or cap).
- Contraction and admission use the UERM window rules (RAM-tail release,
  mandatory precedence, admission budgets and hysteresis), never the
  obsolete four-category predictive eviction.
- The static floor is the largest individual expert size plus alignment and
  metadata overhead (3,481,600 bytes on the reference model, excluding
  overhead); at the floor the engine must support sequential expert
  loading, delivery and computation without deadlock.
- Do not allocate a separate intermediate staging buffer as part of the
  normal transfer path: transfer experts directly from their existing
  RAM-cache allocation to their final VRAM destination.
- Use CUDA host-memory registration (pinned memory) where supported and
  practical, without duplicating expert data; pinned-memory limitations
  never impose an artificial limit on total expert-cache capacity; the
  pageable-memory fallback is supported and its costs documented.
- Protect active SSD and DMA buffers until their operations complete.
- The shared RAM budget between the expert RAM window and the src/kvex
  host-KV streaming attention is open (N4): the first implementation keeps
  the expert RAM window budget independent of any kvex host-KV allocation;
  integration is evaluated separately.

## 9. Reference platform and model (reference values, not constraints)

The design must contain no hardcoded MoE parameters, memory limits, tensor
dimensions, expert/layer counts or GPU placements. The following values are
the reference operating point used to size the design (hardware facts per
the decision record section 9):

- Model: Qwen3.8-Flash-Next UD-IQ4_XS, 93.67 GB GGUF (3 shards), arch
  qwen4exp, 48 blocks, 512 routed experts per MoE layer, top-10 selection,
  59.5 GB streamed expert weights, largest expert 3,481,600 bytes.
- Minimum RAM data-buffer capacity: largest expert size
  (3,481,600 bytes on the reference model); the system must operate with a
  single expert buffer via sequential streaming.
- Platform: Windows 10, i5-12400F (6 performance cores, 12 threads; not
  6P+4E), 64 GB RAM, RTX 4060 Ti 16 GB + RTX 3060 12 GB (multi-GPU; VRAM is
  not one pooled memory; separate per-GPU budgets), USB SSD with ~470 MB/s
  sustained cold reads.
- PCIe link width/speed are NOT hardcoded: the negotiated links are
  measured (N7) and the measured transfer bandwidth is used.
- Order-of-magnitude estimates (guidance only, to be measured; NOT gates):
  per decode token ~48 layers x top-10 x ~3.48 MB = ~1.4-1.6 GB of expert
  data; CPU at ~40 GB/s gives a ~25 t/s ceiling estimate; one 3.5 MB expert
  read from the SSD is ~7.4 ms.

## 10. Implementation order (authoritative)

Per the decision record section 7 (D16-D18):

1. Update SPEC/DESIGN to UERM (Phase C - this document and the design
   report). The Phase C documentation does not wait for the step 2 capture
   gate.
2. Complete step 2 (capture + equivalence report). The gate applies to the
   Head 184 runtime integration (step 6 below); it does not block the
   documentation or the UERM core.
3. Implement the unified ranking and the adjacent VRAM/RAM residency
   windows (UERM core: score, ranking, states, admission, tail release;
   unit tests; no GPU).
4. Implement asynchronous SSD loading and RAM/VRAM repositioning.
5. Establish a numerically correct streaming inference baseline.
6. Implement true per-layer concurrent CPU/GPU expert execution.
7. Integrate Head 184 predictive prefetch.
8. Benchmark the complete system and iteratively optimize the bottlenecks
   discovered.

Implement first, measure and optimize afterward (D17): microbenchmarks may
guide development decisions but must NOT block implementation of the
heterogeneous execution path; the full architecture is the experiment.
Build it, measure it, then optimize it. CPU/GPU execution performance is
validated on the integrated implementation (D16).

Every new mechanism is flag-gated (D18): with all flags off, the execution
path is the unmodified baseline (the existing SLRU MoE cache path), so
individual optimizations can be enabled, disabled, and compared. Feature
isolation, fallback behavior and numerical correctness are preserved.

## 11. Execution directive

No subagents. No mathematical research. No optimizers. No alternative
eviction policies. No speculative VRAM admission. No simulations or
benchmarking campaigns as gates. No investigation of compression,
predictor retraining, longer prediction horizons or speculative decoding.

Reuse the source findings of the current session. Finish the engineering
design report directly. Minimize time, token consumption and implementation
complexity.

Do not modify production code until the design report has been reviewed and
approved.
