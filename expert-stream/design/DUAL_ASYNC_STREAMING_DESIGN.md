# KVEX - UERM Expert Streaming - Implementation Design

Status: DESIGN ONLY (Phase C, UERM revision). No production code is modified
until this report is approved. Companion specification:
`DUAL_ASYNC_STREAMING_SPEC.md` (same directory, authoritative). Decision
source: `docs/expert-stream/ARCHITECTURE_DECISIONS.md` (D1-D18, invariants,
clarifications, N1-N7). Backups of the previous revision:
`D:\Temp\opencode\uerm\DESIGN_v1_backup.md`, `SPEC_v1_backup.md`. All source
references are verified on the working tree of branch
`feature/expert-stream` (HEAD 90efe9052), which includes the uncommitted S2
work (explicit `GGML_OP_MOE_FILL`, `moe-fill-thin.cu`, `--moe-fill-op`) and
the uncommitted step 2 capture work (`--moe-predict`, flag-off zero
overhead verified).

The design contains no hardcoded MoE parameters, memory limits, tensor
dimensions, expert/layer counts or GPU placements. Reference values (93.67 GB
model, 48 MoE layers, 512 experts, top-10, 59.5 GB expert weights, largest
expert 3,481,600 bytes, 64 GB RAM, 16 GB + 12 GB VRAM, ~470 MB/s USB SSD)
are the sizing point only.

------------------------------------------------------------------------
## 1. Concise architectural overview

Objective. KVEX maximizes inference throughput on the available physical
hardware, preserving the original model quality and computation. The
fundamental architectural decision of this revision (Phase C, UERM): expert
weight residency is managed by ONE unified controller (UERM) over ONE
dynamic ranking of all experts, with TWO adjacent residency windows (VRAM /
GPU, RAM / CPU) carved out of that ranking. Every residency decision - which
experts are where, when they move, when they are released - derives from the
ranking and its window boundaries. There is no independent eviction policy,
no speculative buffer and no separate staging tier anywhere in the system.

Superseded architecture. The previously designed mechanisms - the RAM-tier
LFU caching with a separate speculative RAM buffer and speculative TTL, the
four-category RAM eviction, the adaptive LFU VRAM eviction with victim
selection, the "one re-admission per epoch" anti-oscillation rule, and the
benchmark-gate sequencing - are OBSOLETE and must not be implemented. The
explicit list is in section 1 of the decision record. The existing SLRU MoE
cache (`src/llama-moe-cache.cpp`) remains the execution baseline and the
flag-off reference path (invariant 9).

Components:

- UERM controller (D1): owns the scores, the exact global ranking, the
  per-GPU VRAM windows, the globally ordered RAM population, the logical
  residency and the physical transfer schedule. One instance; no other
  component makes residency decisions.
- FLOW 2 (SSD -> RAM): the SSD worker thread. Reads expert weights from the
  GGUF files on the USB SSD into the RAM window (section 3, section 6).
  Driven by UERM admissions: mandatory P0 requests from the actual router,
  predicted P1-P4 requests from Head 184. Loads enter at the RAM tail
  (D8).
- FLOW 1 (RAM -> VRAM): the per-device copy streams. Promotes experts whose
  logical window membership is VRAM into the VRAM window of their owning
  GPU (section 2). Asynchronous, re-validated, single residency copy.
- Per-layer expert execution: the router-selected units of each MoE layer
  are partitioned by physical residency: VRAM-window units execute on the
  GPU, RAM-window units execute on the CPU, CONCURRENTLY within the same
  layer (D11, section 14); missing units trigger mandatory FLOW 2 loads and
  execute from RAM on the CPU. The barrier is at the actual dependency
  point, before the final combination of the expert outputs.
  `T_layer = max(T_CPU, T_GPU) + sync overhead`, not the serial sum.
- Head 184 (D10, section 10): the native GGML predictive head. Predictions
  affect prefetch priorities only (SSD read priority, RAM-tail admission at
  the minimum score). They never affect the score, the ranking or the
  residency.
- Capture / instrumentation: the step 2 capture infrastructure
  (`--moe-predict`, the in-graph taps and stats) feeds the head. Flag-off
  zero overhead is verified. The runtime integration is gated on the step 2
  capture-equivalence report (user approval); the gate does not block the
  UERM core.

Data flow per decode token:

    router (per layer) -> UERM observe_routing:
        hit/cycle updates, exact re-rank (D3), window recompute,
        transfer schedule (D13)
    execution planner (per layer):
        partition the 10 selected units into GPU / CPU / MISSING
        GPU units on the compute stream; CPU units on the CPU thread pool
        (concurrent, D11); MISSING -> mandatory FLOW 2 load -> CPU
    combine at the dependency point -> next layer
    background (asynchronous): FLOW 2 SSD reads, FLOW 1 H2D promotions
        with re-validation, RAM-tail releases, demotion releases

Invariants (decision record section 6; normative in this design):

1. Exact ranking after every score change (D3).
2. Adjacent windows: no gap, no overlap (D4).
3. No speculation reward: predictions never grant residency or hits
   (D5, D10).
4. No independent VRAM eviction (D6).
5. RAM-tail release = ordinary removal (D9).
6. Safe execution: execution uses only validated physical state; active
   weights are never invalidated; no silent surrogate for missing weights.
7. Physical correctness: the reported residency always matches the
   physical placement (D12).
8. Performance accountability: transfers, SSD I/O, synchronization and
   CPU/GPU overlap are measured; no silent fallbacks.
9. Feature isolation and fallback: all new functionality is flag-gated;
   with the flags off the original execution path is unchanged (D18).
10. Minimal complexity: reuse existing infrastructure; no new subsystems
    without justification.

What the UERM controller does not do: it does not compute the model, does
not read weights and does not schedule kernels. It observes routing,
maintains the ranking and the windows, and schedules physical transfers
through the FLOW 1 / FLOW 2 executors. The inference loop never waits on a
UERM policy decision, except for the unavoidable router-result wait
(section 14) and the missing-expert wait (bounded by the load, overlapped
with the concurrent execution of the other units, section 14).

------------------------------------------------------------------------
## 2. FLOW 1 implementation design (RAM -> VRAM)

Role. FLOW 1 is the physical executor of UERM promotions. It owns the
per-device copy streams, the destination reservations in the per-GPU VRAM
expert pools, the DMA submission and completion, and the destination
re-validation. It makes no residency decisions: it transfers exactly the
experts UERM has logically placed in a device's VRAM window, and no others
(no speculative VRAM admission, spec section 6).

Trigger. A promotion is scheduled by UERM (section 7.5) when all of:

- the expert's logical window membership on its owning GPU is VRAM (the
  expert is inside that GPU's VRAM window after the last exact re-rank);
- its physical state on that device is not VRAM;
- the transfer budget allows it (cooldown, section 7.7).

If the physical state is SSD (absent from RAM), UERM issues a mandatory
FLOW 2 load for the expert first; FLOW 1 promotes the load on completion
(notify_loaded) if the expert is still inside the window.

Per-GPU destination pools. The per-GPU VRAM expert-cache budget is dynamic
(section 11): what can safely be allocated on the device after accounting
for the static KV-cache commitment, permanent tensors, computation buffers
and the predictor allocations (section 10). Allocations are exact-size
(the per-expert byte size from the model metadata, section 12), 16-byte
aligned, with per-entry used/cap tracking. The on-device residency map
(expert -> slot, -1 when absent) is a device buffer updated by H2D on the
copy stream only when a residency change occurs; when the map changed, a
compute-stream event wait is enqueued before the graph launch (section 14).
This is the S2 slot-map pattern (llama-graph.cpp:2585-2603) extended from a
fixed pool to a dynamic one.

Space is obtained by demotion only. If the destination pool cannot
accommodate the promoted expert, UERM demotes (boundary crossing) the
lowest-ranked experts of the same GPU until the space exists. FLOW 1 never
performs a victim selection (D6). If every demotion candidate is protected
(in-flight transfer or an active compute reference), the promotion is
deferred: the expert keeps executing from RAM on the CPU (section 14) and
the promotion is retried at the next release event. The deferral is defined
behavior, not a failure; it is measured (invariant 8).

Transfer protocol (per promotion, stream-ordered):

1. Reserve the destination slot (RESERVED_DESTINATION). The slot is
   protected from release until the transfer completes or is cancelled.
2. On the copy stream: H2D the residency-map entry (expert -> slot), then
   H2D the expert weights from the RAM allocation into the slot. The source
   RAM allocation holds a transfer reference for the whole DMA, so it is
   never released or reused mid-transfer (single residency copy: the source
   stays valid until the destination is complete and validated).
3. Record a CUDA event after the weights DMA (evt_dma) and enqueue a host
   callback after it (cudaLaunchHostFunc).
4. On the compute stream, before the first unit that uses the expert:
   cudaStreamWaitEvent(evt_dma) - the units start the moment the DMA
   finishes, without CPU involvement.
5. Host callback (short, atomic, on the CUDA host thread): re-validate,
   then publish.
6. Re-validation: recompute the expert's checksum on the destination (a D2H
   readback of the slot, stream-ordered on the copy stream, overlapped with
   compute) and compare it with the load-time checksum carried by the
   expert record (computed by FLOW 2 at load completion, section 6).
   Match: the VRAM state is published (notify_transferred, section 4),
   the RAM transfer reference is released, FLOW 2 is notified that the
   RAM buffer is reusable, and the RAM allocation is released to the
   free list (steady state holds exactly one valid copy, section 5). Mismatch: the expert is marked
   TRANSFER_FAILED - the slot is freed, the physical state stays RAM,
   the RAM copy is re-validated by recomputing its checksum
   (if the RAM copy is also corrupt the expert is released to the
   SSD-backed state and re-loaded), and the failure is logged
   (invariant 8: explicit, never silent). The expert executes from RAM on
   the CPU for the current token if it is selected.
7. No polling and no busy-waiting: completion is learned only by the host
   callback (the backend event API has no non-blocking query, section 14).

Demotion release. When UERM demotes an expert (boundary crossing out of a
VRAM window), the VRAM allocation is released only when: no compute
reference (the last unit using the weights has completed, per-unit
completion event), no in-flight DMA on the slot, and the residency-map
entry is invalidated (-1) on the copy stream. The release is stream-ordered
(cudaFreeAsync on the copy stream), never blocks compute, and never waits
on FLOW 2 (no circular wait: a VRAM release touches only VRAM references;
the RAM allocations are reference-counted, section 5). After a demotion the
expert's physical state is SSD-backed: a later selection triggers a
mandatory FLOW 2 load (section 3), and the expert re-enters the RAM
population at the RAM tail.

Numerics. FLOW 1 moves the exact original quantized bytes (section 12): no
dequantization, no requantization, no conversion. The VRAM execution
kernels consume the same bytes as the standard path.

First-implementation scope. Per the section 11 decision: the standard
llama.cpp / GGML infrastructure (standard backend buffer allocation for the
destination pools, raw CUDA streams and events on the device context for
the engine's own copy path). No dependency on the previous experimental
KVEX CUDA memory pool.

------------------------------------------------------------------------
## 3. FLOW 2 implementation design (SSD -> RAM)

Role. FLOW 2 is the physical executor of UERM RAM admissions: it reads
expert weights from the GGUF files on the SSD into the final RAM allocation
(the RAM window) and delivers them to UERM (notify_loaded). It owns the SSD
queue, the worker thread, the RAM admission reservations and the partial-
read management. It makes no residency decisions beyond the admissions
UERM grants (section 7.6): every read corresponds to a UERM admission
(mandatory P0 or predicted P1-P4).

Request classes and priority (spec section 5): mandatory P0 (the router
selected an expert not present in the RAM window; required for the current
token) has top priority and is always admitted; predicted P1-P4 (Head 184
positions 0-3, ordered by upcoming layer execution within a position) are
admitted at the minimum score (section 7.6). Coalescing: a duplicate
request for an expert already queued, reading, or already present in the
RAM window is merged; a predicted request for an expert the router then
selects is promoted to mandatory, never duplicated.

Queue. A single priority queue keyed by (class, position, layer order),
bounded (configurable, default 256 entries); on overflow the lowest-
priority predicted request is dropped (never a mandatory one). The worker
loop (one dedicated thread) takes the highest-priority eligible request:
the expert is not in the RAM window (not RAM, not RAM_READING, not RAM_PARTIAL
a pending resume) and the RAM admission test passes (section 11).

    1. admission: UERM admits the load - exact-size reservation from the
       free list (reuse) or new committed physical memory (section 11); if
       insufficient, UERM tail release: mandatory releases unconditionally,
       predicted releases only experts with a score not greater than the
       admitted expert's score; if still insufficient the predicted request
       is deferred or dropped (section 7.6);
    2. read the expert's GGUF regions directly into the final allocation
       (section 12: seek + read; buffered path on Windows; O_DIRECT with
       the bounded transient staging on Linux; no mmap; no permanent
       staging buffer);
    3. on all ranges complete: verify (all regions present, total bytes
       match the descriptor), compute the load-time checksum, state ->
       RAM, notify UERM (notify_loaded) with the delivery timestamp;
    4. UERM places the expert in the RAM population at its rank position
       (section 7.6): if the population exceeds the RAM budget, tail
       release removes the lowest-ranked non-protected experts until it is
       within budget. A freshly loaded expert with no recent hits is at
       the low-score end of the ranking, i.e. at the RAM tail (D8).

Preemption of predicted reads. A mandatory request has absolute priority
over predicted loading. When a mandatory request requires SSD access while
an unrelated predicted read is in progress, the predicted operation is
interrupted at the earliest technically safe I/O boundary (between region
ranges): it stops issuing new ranges, waits for the in-flight range to
complete (safe termination), and the state becomes RAM_PARTIAL with the
completed ranges recorded. The allocation is kept (it is never released or
reused while an outstanding I/O operation may still modify it - the I/O
must be safely terminated first, section 12). On resume, only the missing
ranges are read, never the already completed ones. If the predicted expert
is still requested (its prediction is still installed and it is still
outside the RAM window), the RAM_PARTIAL load resumes at its queue
position; if
its prediction has expired, the load is dropped and the allocation is
released (the data is useless). A mandatory read is never preempted.

RAM_PARTIAL and errors. A RAM_PARTIAL expert is never published as RAM. A
mandatory read failure (storage error, short read) is retried a bounded
number of times (configurable, default 3); if it persists, it is
propagated as an explicit error for the affected expert - the engine reports
the failure and does not continue with a silent surrogate for the missing
weights (invariant 6). A predicted read failure is retried per the admission
budgets or dropped; inference is unaffected (the expert stays SSD-backed
and is loaded if the router selects it). The worker never blocks the
inference thread: all interaction goes through the UERM interface
(section 4) with short atomic state transitions, and no lock is held across
storage operations or delivery.

Admission budgets and hysteresis (N5, resolved in section 7.7): a bounded
transfer-cooldown interval T_c (configurable in tokens, default 16) limits
re-admission oscillation: an expert demoted or tail-released within T_c
tokens is not re-admitted by a PREDICTED request until the cooldown
expires; a MANDATORY request is never subject to the cooldown (mandatory
precedence). This replaces the obsolete "one re-admission per epoch" rule.

------------------------------------------------------------------------
## 4. Shared asynchronous interface (UERM controller API)

The two flows interact only through the UERM controller and a small set of
asynchronous operations. There is no cross-flow locking and no shared
mutable policy state: UERM is the single owner of the policy state (scores,
ranking, windows, logical residency); the flows own only their physical
resources (RAM allocations, VRAM slots, streams).

UERM operations:

    observe_routing(layer, token_pos, seq, selected[10])
        Main inference thread. One per MoE layer per routed token.
        Updates the per-layer hit counters (new cycle: expire the oldest
        cycle's selections, add the new ones), recomputes the affected
        experts' scores, performs the exact re-rank (D3), recomputes the
        window boundaries (the per-GPU VRAM windows, the RAM population,
        section 7.3), drains the pending promotion/demotion requests
        (section 2, section 7.5) and schedules the resulting physical
        transfers (D13: logical immediate, physical scheduled).
        Returns the per-layer execution partition for the planner: for
        each selected unit, GPU (VRAM on the owning device), CPU
        (RAM-resident) or MISSING (not in RAM: a mandatory FLOW 2 request
        is enqueued as a side effect, and the unit is executed from RAM on
        the CPU when the load completes).
    residency(key) -> physical state per device (SSD / RAM_READING /
        RAM_PARTIAL / RAM / TRANSFERRING / VRAM). Read-only; used by the
        planner and the transfer scheduler; never triggers a transfer.
    notify_loaded(key)          [FLOW 2 worker thread]
        The expert is RAM: place it in the RAM population at its
        rank position, apply the tail release if the population exceeds
        the RAM budget, and - if the expert is inside a VRAM window -
        enqueue a FLOW 1 promotion request. Short critical section only.
    notify_transferred(key, dev, ok)   [FLOW 1 host callback]
        Publish or roll back the VRAM residency (section 2, step 6);
        release the RAM transfer reference; notify FLOW 2 that the buffer
        is reusable. Short critical section only.
    release_computation(key, dev)   [per-unit completion callback]
        Release the compute reference; the allocation becomes eligible for
        release (demotion or tail release). Never triggers an immediate
        removal.
    request_load(key, class)      [internal: observe_routing / planner]
        Enqueue a FLOW 2 request (mandatory or predicted).
    update_predictions(positions, layers, top24 lists)   [Head 184 publish]
        Install the predicted expert sets for the SSD queue priorities and
        the RAM-tail admission (P1-P4). NEVER touches the hit counters,
        the scores or the window membership (D10).

Execution model. The policy state (scores, ranking, window boundaries) is
single-writer: the main inference thread, inside observe_routing. The
completion callbacks (notify_loaded, notify_transferred,
release_computation) perform only short atomic state transitions on the
physical sets (the RAM population presence set, the per-device VRAM
resident sets, the reference counts) and enqueue pending transfer
requests; they never re-rank. The main thread drains the pending transfer
requests at the start of every observe_routing, before that layer's
planning, so a promotion or demotion is scheduled within one layer
interval. The first implementation has no dedicated UERM thread
(minimal complexity, invariant 10); the ranking work per layer (a bounded
number of local re-insertions plus the boundary walk, section 7.2) is
negligible and is measured at step 7. This model keeps the exact-ordering
invariant (D3) single-writer and makes the UERM core deterministic and
unit-testable without a GPU (implementation step 2).

The 7-operation interface of the previous revision (request_experts /
notify_expert_ready / query_ram_residency / update_vram_residency /
notify_buffer_reusable / notify_eviction / notify_capacity) is replaced by
this controller API: the flows no longer query each other's policies - they
query UERM.

------------------------------------------------------------------------
## 5. Expert residency and buffer ownership structures

Residency states (per expert, physical truth; invariant 7: the reported
residency always matches the physical placement):

    SSD            absent from RAM and VRAM; only the GGUF regions exist.
    RAM_READING    a FLOW 2 read is in flight (reserved allocation).
    RAM_PARTIAL    a read was interrupted; completed ranges are recorded.
    RAM            valid in its RAM allocation, a member of the RAM
                   population.
    TRANSFERRING   H2D in flight to a device slot (source RAM valid).
    VRAM(dev)      valid in the slot of device dev (checksum-validated).

Logical state (per expert, UERM-owned): the rank in the global ranking;
the window membership (a GPU's VRAM window, the RAM population slice, or
SSD-backed); the per-layer hit counters and window statistics. Logical and
physical state are separate (D13): the logical state updates immediately on
every score change (observe_routing); the physical state changes only on
load completion (notify_loaded) or transfer completion
(notify_transferred).

Single residency copy. In steady state an expert has exactly ONE valid
copy, in RAM or in VRAM, never both. The transfer is the only source of
temporary duplication: during a promotion the source RAM copy stays valid
and reference-protected until the destination copy is complete and
checksum-validated, at which point the RAM allocation is released to the
free list (section 2, step 6). Consequences, all normative:

- A promoted expert's RAM copy does not survive the promotion. If the
  expert is later demoted (boundary crossing), its physical state is
  SSD-backed: a later selection triggers a mandatory FLOW 2 load and the
  expert re-enters the RAM population at the RAM tail.
- A demoted expert's VRAM allocation is released when the demotion
  completes and no reference remains (section 2).
- Optional RAM mirroring of VRAM experts (retaining the RAM copy after a
  promotion) is NOT part of this design; it is evaluated separately, only
  when capacity and measured performance justify it (decision record,
  section 4).

The RAM population. The globally ordered RAM residency population (N1,
section 8.3) is the set of experts whose rank lies in the RAM slice
(immediately below the union of the per-GPU VRAM windows) AND that have a
valid RAM allocation. Experts in the RAM slice without a valid RAM
allocation are logically in the population but physically SSD-backed: they
are loaded on mandatory selection (or by predicted admission) and enter at
the RAM tail. The population is ordered by the global rank; tail release
(D9) removes from the lowest-ranked end.

Buffer ownership:

- RAM allocations are owned by the RAM substrate (the committed pool plus
  the free list, section 11). References on a RAM allocation: a reservation
  (the FLOW 2 read in flight), a transfer reference (the H2D in flight),
  compute references (CPU units executing from the allocation). The
  allocation returns to the free list when UERM removes the expert (tail
  release, promotion completion, demotion with no re-entry) and the last
  reference has dropped. Free-list allocations are exact-size, no padding,
  and are reused by the next admitted load (section 11).
- VRAM slots are owned by the per-device pool (section 2). References: a
  transfer reference (H2D in flight), compute references (GPU units). The
  slot is released on demotion completion (no references) or on
  TRANSFER_FAILED rollback (section 2, step 6).
- The on-device residency map (expert -> slot) is updated by H2D on the
  copy stream when a mapping changes (section 2); the compute stream waits
  on a copy-stream event before a graph launch when the map changed
  (section 14).
- Protection rules: an in-flight read (RAM_READING / RAM_PARTIAL) protects
  the allocation from release until the I/O is safely terminated; an
  in-flight DMA protects both source and destination; an active compute
  protects the weight copy in use; compute references are released at the
  per-unit completion event (host callback), never deferred to a later
  layer or token. No allocation is ever reused while an outstanding
  operation may still write it (section 12).

------------------------------------------------------------------------
## 6. SSD loading queue implementation

Queue structure:

- Request queue: priority-ordered by (class: mandatory before predicted;
  position: 0..3; layer order), bounded (configurable, default 256
  entries); on overflow the lowest-priority predicted request is dropped
  (never a mandatory one).
- In-flight set: at most one read in flight per expert (coalescing); the
  worker reads one expert at a time - the USB SSD is a single device and
  one sequential stream is the throughput-optimal pattern (measured at
  step 7; concurrent reads only fragment the I/O).
- Admission per request (section 11): reusable free-list bytes plus
  additional_allocatable >= the expert's alloc_bytes; otherwise UERM tail
  release (mandatory: unconditional; predicted: minimum-score rule,
  section 7.6); if still insufficient: a mandatory request waits on the
  resource-release event (event-driven, no busy-waiting) - a mandatory
  request is always eventually admitted (tail release makes room down to
  the floor, where the single-expert sequential sequence works, section
  11); a predicted request is deferred (kept in the queue, re-evaluated at
  the next release event) or dropped (its prediction expired, or the
  admission budget says no).

Worker loop:

    worker:
        while running:
            req = queue.take_highest_priority()
            if req is none:
                wait on the request-arrival event        # no polling
                continue
            if req.expert is no longer requested:
                # prediction expired, or the expert entered the RAM
                # window (or its VRAM window) by other means
                drop req
                continue
            admit = uerm.admit_ram(req)
                # section 11 admission + tail release; a mandatory
                # request blocks on the release event (bounded); a
                # predicted request returns deferred
            if admit is deferred:
                queue.requeue(req)
                continue
            reserve the exact-size allocation (free-list reuse or new
                commit, section 11)
            state -> RAM_READING
            for range in desc.ranges (missing ranges first on a resume):
                read the range into the allocation
                if preempted by a mandatory request:
                    finish the in-flight range (safe termination)
                    state -> RAM_PARTIAL; keep the allocation and the
                        completed ranges
                    queue.requeue(req at its position)
                    break
            if all ranges complete:
                verify all regions present, total bytes == descriptor
                compute the load-time checksum
                state -> RAM
                uerm.notify_loaded(key)
                    # RAM population placement, tail release if over
                    # budget, promotion check (section 4)
            else:  # read error
                if req is mandatory:
                    bounded retries (default 3); on persistent failure:
                        explicit error, no silent surrogate (invariant 6)
                else:
                    state -> RAM_PARTIAL or drop + release the allocation

Preemption safety: preemption happens only between ranges (the earliest
safe I/O boundary); the in-flight range always completes before the state
transition; no lock is held across the reads.

I/O path: section 12 (llama_file seek + read; the buffered path is the
default on Windows; the O_DIRECT path on Linux with the bounded transient
staging; alignment queried from the file metadata). No mmap for streamed
experts (section 12: the TENSOR_NOT_REQUIRED semantics retain the file
offsets for the location index).

Measurement (invariant 8): per-read latency, bytes, queue wait, preemption
count, admission-defer count, retry count - recorded in the engine
statistics and reported at step 7. The SSD read bandwidth and the per-
expert read latency are measured, not assumed (the reference value is
~470 MB/s, one 3.5 MB expert read ~7.4 ms, decision record section 9).

------------------------------------------------------------------------
## 7. UERM core: score, ranking, windows, admission, tail release

This section is the normative core of the architecture. It is pure logic:
no I/O, no GPU, no allocation - a state machine over routing events and
transfer completions. It is implemented and unit-tested first
(implementation step 3) with no GPU involved.

### 7.1 Score and rolling window (D2)

Per MoE layer l (L layers) and per expert e of the layer (E experts):

- hits[l][e]: an integer counter, the number of times e was router-selected
  within the last W routing cycles of layer l. Range [0, W].
- ring[l]: a circular buffer of the last W cycles of layer l; one cycle is
  the actual router selection of the layer (the top-k expert ids, k from
  the model metadata).
- score(l, e) = hits[l][e] / W.

W is a CLI configuration value (`--moe-window`, default 256); no hardcoded
window length. Because the denominator W is constant, the score ordering
is exactly the ordering of the integer hit counters: no floating point,
no rounding, exact.

Cycle processing (per layer, per routed token, inside
observe_routing):

1. Expire the oldest cycle of ring[l]: for each of its k experts x,
   hits[l][x] -= 1.
2. Record the new cycle: ring[l][ring_pos] = selected[k]; for each x,
   hits[l][x] += 1; advance ring_pos.

A hit is counted when the router actually selects the expert in that layer
for that token, regardless of where the expert is physically resident
(VRAM, RAM or SSD-backed): not only VRAM cache hits, not total lifetime
frequency (spec section 1). Decode and prefill cycles are treated alike;
multiple sequences pool their cycles into the same per-layer window
(N6, first-implementation semantics).

Memory (reference values, guidance only): L x E counters (48 x 512 x
4 B = 96 KiB) plus L x W x k ring entries (48 x 256 x 10 x 2 B = 240 KiB)
on the reference model.

### 7.2 Exact global ranking (D1, D3)

The global ranking is a total order over all L x E experts, keyed by
(hits descending, (layer, expert) index ascending). The (layer, expert)
index is the deterministic tie-break (decision record section 2): the
ranking is fully reproducible.

Structure and update. The ranking is a sorted array of (expert, hits)
entries. A routing cycle of layer l changes the hits of at most 2k experts
(k expired + k new, with overlap). The update is exact and local:

1. For each affected expert (l, x): remove it from the sorted array,
   update hits[l][x], re-insert it at its exact position (binary search on
   the (hits, index) key).
2. After the affected re-insertions, the array is exactly sorted - this is
   the D3 invariant, asserted in the unit tests after every update.
3. The ranks (positions) of all experts are recorded by one walk of the
   array (L x E entries; negligible at step 7, measured).

No deferred, batched, or approximate re-ranking exists anywhere: every
observe_routing ends with the exactly ordered ranking and the recomputed
window boundaries (7.3).

### 7.3 Window derivation (D4, N1)

After every exact re-rank, the windows are recomputed:

Per-GPU VRAM windows (section 8.2): for each device d, walk the global
ranking in order; consider only the experts owned by d (8.1); add an
expert to window[d] while its alloc_bytes fit in the remaining budget[d];
stop at the first expert that does not fit (strict rank order, no
lookahead - the first-implementation rule, an optimization point for step
7). window[d] is the set of experts, and window_bytes[d] their total size
(<= budget[d]).

RAM population (section 8.3): ram_slice = the experts of the global
ranking not in any window[d], in global rank order. The physical RAM
population is the subset of ram_slice with a valid RAM allocation, ordered
by the global rank. It is bounded by the RAM budget B_ram (section 11);
when it exceeds B_ram, tail release (7.6) applies.

Adjacency (D4): the windows and the RAM slice are complementary slices of
the one ranking - no gap (every expert is either in a VRAM window, in the
RAM slice, or SSD-backed if unranked-low) and no overlap (an expert is in
at most one window and not also in the RAM slice).

Window sizes are byte-based, not count-based: expert sizes differ (derived
from the model metadata, section 12), and the budgets are byte budgets
(section 11).

### 7.4 Promotion and demotion (D5, D6)

The logical reconciliation (main thread, inside observe_routing, after
the re-rank and the window recompute) compares the logical windows with
the physical state and acts only on the difference:

- Promotion: an expert inside window[d] whose physical state on d is not
  VRAM, and not already pending. If the physical state is SSD:
  enqueue a mandatory FLOW 2 load (section 3), and the promotion is
  scheduled for the load completion (notify_loaded re-checks the window
  membership). If the physical state is RAM: enqueue a FLOW 1 promotion
  request (section 2). VRAM membership is earned only by the observed
  routing (D5): the only path into a window is the score, and the only
  score input is the actual router selection.
- Demotion: an expert with a VRAM physical state on d that is no
  longer in window[d]. Enqueue a demotion: the VRAM slot is released when
  it is safe (no compute reference, no in-flight DMA, residency map
  invalidated, section 2). There is no victim selection (D6): the expert
  leaves because its rank fell below the window boundary, and no other
  expert is removed on its behalf.
- No action: an expert whose window membership did not change and whose
  physical state already matches the logical one. This is D14 (minimum
  necessary transfers) enforced structurally: a transfer is scheduled only
  on a membership change (a boundary crossing); equal scores and stable
  membership produce zero transfers.

Promotions and demotions of the same layer batch are ordered: demotions
first (they free the space the promotions need), then promotions. A
promotion whose destination pool cannot fit the expert even after the
demotions (every candidate protected by an in-flight or active reference)
is deferred: it stays in the pending queue, the expert executes from RAM
on the CPU (section 14), and the promotion is retried at the next release
event (section 4: release_computation / notify_transferred set the
reconcile flag). The deferral is measured (invariant 8).

### 7.5 Physical transfer scheduling (D12, D13, D14)

The logical state (ranking, windows, membership) is updated immediately
and atomically inside observe_routing (D13: logical and physical are
separate operations). The physical transfers are scheduled, not executed,
by the reconciliation:

- FLOW 1 promotions: the per-device copy stream protocol of section 2
  (reserve, H2D, re-validate, publish or roll back, release the source).
- FLOW 2 loads: the worker of section 3 / section 6 (mandatory and
  predicted classes).
- FLOW 1 demotions: the stream-ordered release of section 2.

All transfers are asynchronous and overlap with the independent inference
(D12): the scheduler never blocks the inference loop; the only waits are
the planner's missing-expert wait (bounded by the load, overlapped with
the concurrent units, section 14) and the mandatory admission wait on the
release event (section 7.6), both measured. Transferred weights are
re-validated before execution (section 2, step 6); an expert is never
reported VRAM-resident before its transfer completes and the checksum
passes (invariant 7); active weights are never invalidated mid-operation
(invariant 6).

### 7.6 RAM tail release and admission (D8, D9)

Admission (per request, section 3 / section 6):

- If population_bytes + alloc_bytes <= B_ram: admit without any release.
- Otherwise, mandatory (P0): release from the tail - the lowest-ranked
  non-protected experts of the physical population, one at a time, until
  the request fits. Every mandatory request is eventually admitted:
  release proceeds down to the floor (section 11), where the sequential
  single-expert sequence works without deadlock. A protected expert
  (in-flight read, in-flight transfer, active compute) is skipped, never
  forced; if all remaining candidates are protected, the admission waits
  on the resource-release event (event-driven, no busy-waiting).
- Otherwise, predicted (P1-P4): release from the tail only experts with a
  score not greater than the admitted expert's score (the minimum-score
  rule, spec section 5); if no such release suffices, the request is
  deferred (kept in the queue, re-evaluated at the next release event) or
  dropped (prediction expired, or the admission budget, section 7.7).

Tail release under memory pressure (D9): when the physical population
exceeds B_ram (a budget contraction, section 11), the release happens at
the tail - the lowest-ranked end - as an ordinary removal: the expert's
allocation returns to the free list, its physical state becomes SSD, its
logical rank is unchanged, and its hit counters are unchanged (a release
erases no history; the score is a window statistic, not a residency
attribute). A released expert is re-admitted on the next mandatory
selection (or predicted admission), entering at the RAM tail again (D8).

### 7.7 Admission budgets and hysteresis (N5, resolved)

The obsolete "one re-admission per epoch" rule is replaced by:

- Transfer cooldown T_c (configurable in tokens, default 16): an expert
  that was demoted or tail-released at token t0 is not re-admitted or
  re-promoted by a PREDICTED request before token t0 + T_c; a MANDATORY
  request (P0) is never subject to the cooldown. The cooldown is counted
  in routed tokens, not wall time.
- Coalescing: at most one in-flight transfer per expert (a pending
  promotion and a pending load for the same expert are merged into one
  action).

Effect: an expert whose score oscillates around a window boundary is
transferred at most once per T_c tokens per direction, instead of every
token. The logical windows stay exact (D3/D4 are unaffected - the
hysteresis applies to the physical scheduling, not to the logical
membership), and the D14 minimum-transfer rule holds in steady state:
only boundary crossings move weights. T_c = 0 disables the cooldown
(configurable; used in the unit tests to exercise the pure boundary
semantics).

### 7.8 Edge cases

- A new expert without history: hits = 0, score 0; it ranks at the low
  end (the (layer, expert) tie-break decides among all zero-score
  experts); it is in the RAM slice, SSD-backed until loaded; it is
  protected while in active use (compute reference).
- A cold cache (fewer than W observed cycles): the denominator stays W;
  the early ordering is the hit counts plus the deterministic tie-break;
  no special cold-start policy exists.
- Equal scores: the (layer, expert) index order; fully reproducible.
- A change in the routing distribution: the rolling window tracks the
  current distribution as the old cycles expire (section 7.1).
- All VRAM candidates of a device protected: the promotion is deferred
  (CPU execution, section 7.4); a protected entry is never released to
  make room (invariant 6).
- A device budget that fits exactly one expert: the window holds the
  single highest-ranked expert that fits; the rest of the device's experts
  execute on the CPU.
- A device budget that fits no expert: the window is empty; every expert
  of the device executes from RAM on the CPU (or waits on its mandatory
  load); FLOW 1 is idle for that device.
- The RAM population at the floor (section 11): tail release stops at the
  floor; the sequential single-expert load/compute/release sequence is
  deadlock-free (section 11).
- Multi-sequence: the cycles of all sequences pool into the per-layer
  window (N6, first-implementation semantics); the window is per layer,
  not per sequence.

### 7.9 Determinism and unit-testability

Given the same sequence of routing events (and the same W, budgets and
T_c), the UERM state - counters, ranking, windows, pending transfers -
is fully reproducible: there is no randomness, no wall time, and no
platform dependency in the core. The core is a pure state machine:

    input:  routing events (layer, selection), load completions
            (key, ok), transfer completions (key, dev, ok),
            release events (key, dev)
    state:  counters, ranking, windows, population, physical states,
            pending transfers, cooldown stamps
    output: the execution partition per layer (GPU / CPU / MISSING per
            unit), the transfer schedule, the release schedule

The unit tests (implementation step 2, section 20.3) drive the state
machine with scripted routing sequences and assert: the exact ordering
after every event (D3), the window adjacency (D4), the boundary-crossing
governance (D5, D6), the tail-release semantics (D9), the admission rules
(7.6), the cooldown (7.7), and the determinism (two runs, same input,
identical state traces).

------------------------------------------------------------------------
## 8. Global ranking to per-GPU mapping (N1, resolved)

### 8.1 Expert-to-GPU ownership

Standard device placement is preserved: the engine receives the
layer-to-device map from the existing inference framework (the standard
llama.cpp layer and tensor distribution across the available GPUs; section
13). No new layer-distribution algorithm, no GPU load-balancing algorithm
and no automatic expert migration policy: an expert's owning GPU is the
device on which the tensors of its layer are placed (the expert tensors
are layer tensors). The router does not place experts and its numerics are
unmodified. The ownership is fixed at model init and is the filter of
section 8.2.

### 8.2 Per-GPU VRAM window derivation

For each device d:

- eligible[d] = the experts owned by d (8.1).
- window[d] = walk the global ranking in order; add the experts of
  eligible[d] while their alloc_bytes fit in the remaining budget[d]; stop
  at the first that does not fit (strict rank order, no lookahead, 7.3).
- budget[d] = the per-GPU VRAM expert-cache budget (dynamic, section 11),
  independent per device (the devices are NOT pooled: the RTX 4060 Ti
  16 GB and the RTX 3060 12 GB are separate budgets, clarification 4).

window[d] is recomputed after every exact re-rank (7.3). A VRAM copy of an
expert is useful only on the device that executes its layer: the weights
of a unit execute where the layer's other tensors live, and no peer-to-
peer transfer is assumed (section 13). A copy placed on another device
would be dead weight (or would require a full weight transfer per use,
never beneficial). This is the property the per-GPU derivation exploits.

### 8.3 Global RAM population

ram_slice = the experts not in any window[d], in global rank order (the
next slice immediately below the union of the windows, adjacency D4). The
physical RAM population is the subset with a valid RAM allocation (5),
bounded by B_ram, tail-released at the lowest rank (7.6). There is ONE
such population, shared by all devices: an expert demoted from any device
enters it at its rank; a mandatory selection of any of its experts loads
it there. The shared RAM population is the exchange point between the
devices (section 13).

### 8.4 N1 evaluation: strict global prefix vs per-GPU filtered windows

The original N1 candidate (decision record section 8, before the user
revision) was a strict global top-K prefix: the VRAM window is the first K
experts of the global ranking regardless of device ownership. The
approved user revision (this section) is the per-GPU filtered window of
8.2. The evaluation required before finalizing N1:

Strict global prefix - why it fails.

- A VRAM copy is useful only on the owning device (8.2). Under the strict
  prefix, the "window" of a device d is the first K experts of the global
  ranking filtered to d's ownership only if every one of the top K experts
  happens to be owned by d. In general, the top K contain experts of
  several devices: the prefix assigned to d would hold copies of experts
  d never executes, while d's own high-ranked experts beyond position K
  get no copy.
- The failure mode is worst exactly when the top-ranked experts skew to
  one GPU - the common case, because the routing activity of a generated
  sequence concentrates on the layers (and hence the device) that process
  the active content. Then the other device's budget is filled with
  non-local experts: its VRAM is unused for what it computes, and its
  own experts all run on the CPU despite free budget.
- The strict prefix also couples the devices: the K of one device is
  determined by the scores of the experts of the other, so a score change
  in one device's experts reshuffles the other device's window even when
  the relative order of its own experts is unchanged - more boundary
  crossings, more transfers, violating the spirit of D14.

Per-GPU filtered windows (adopted) - what it buys and what it costs.

- What it buys: every VRAM byte of every device holds the highest-ranked
  expert that device executes. No device wastes budget on non-local
  experts; no device's window is reshuffled by another device's scores
  (a score change reshuffles window[d] only when it changes the relative
  order of d's own eligible experts). The unused-VRAM failure mode of the
  skew case is eliminated by construction.
- What it costs (the relaxation, explicit): the union of the windows is no
  longer a contiguous prefix of the global ranking. An expert in the RAM
  slice can have a higher global rank than an expert in another device's
  window (the windows are per-device filtered prefixes, not one global
  slice). This is a property of the mapping, not a second policy: the
  ranking is still ONE (D1), the controller is still ONE, the promotion
  and demotion are still boundary crossings only (D6), and the RAM
  population is still the single globally ordered complement (8.3). The
  per-device "boundary" is the device's greedy-fill cutoff in the global
  order - a derived quantity, recomputed with the ranking, not an
  independent state.
- Governance check (all invariants preserved): D1 one ranking - yes
  (per-device filtering is a read of the one ranking). D4 adjacency - the
  windows and the RAM slice are complementary slices of the one ranking,
  no gap, no overlap (7.3). D5 - VRAM membership is still earned only by
  the observed routing (the filter changes which experts are eligible,
  not how membership is earned). D6 - demotion is still "the rank fell
  below this device's window boundary", still no victim selection. D14 -
  transfers still only on membership changes.

Conclusion: the per-GPU filtered windows are adopted (user-approved
revision); the strict global prefix is rejected on the grounds of the
unused VRAM under score skew, which is precisely the condition the
reference workload exhibits.

### 8.5 Per-device boundary semantics

- Promotion into window[d]: the expert's rank enters the device's greedy-
  fill set (7.4). Requires a RAM source (load first if SSD-backed,
  section 2 trigger).
- Demotion out of window[d]: the expert's rank leaves the device's greedy-
  fill set (7.4). The VRAM slot is released when safe (section 2); the
  expert enters the RAM population at its rank (logical) and is
  SSD-backed (physical, the single-copy rule, section 5).
- A device budget change (section 11, dynamic) recomputes window[d]: the
  experts that fall out are demoted per the rule above; the experts that
  enter are promoted per the rule above. Budget changes are reconciled
  with the same mechanism as score changes (no separate policy).
- A memory limitation of one GPU never suspends the others (section 13):
  the reconciliation is per device, per expert, at schedule time.

### 8.6 Edge cases

- A device owns no MoE layers (a pure non-MoE split): eligible[d] is
  empty, window[d] is empty, FLOW 1 is idle for that device.
- All of a device's experts unranked (zero history): the window is filled
  by the deterministic tie-break order within the zero-score experts of
  that device (7.8); the first actual routing reshuffles it exactly (D3).
- Budget fits zero experts (8.1 device with tiny budget): all CPU
  execution for that device (7.8); the window is empty, not an error.

------------------------------------------------------------------------
## 9. Head 184 lifecycle as prefetch priority (D10)

Head 184 is integrated as specified in section 10 (the head itself:
architecture, GGUF export, native GGML graph, asynchronous execution,
equivalence validation - unchanged by the UERM revision). This section
defines the UERM-side lifecycle: what the predictions are used for, and
what they are provably NOT used for.

### 9.1 Prediction install

Each head execution produces the top-24 lists for [position 0..3] x [all
MoE layers], associated with the sequence identity, the absolute token
positions (base_pos + j) and a monotonic generation id. Install rules:

- A prediction for (position, layer) replaces an older installed
  prediction of the same (position, layer) only if its generation id is
  newer.
- Progressive expiry: the position-0 (current-token) prediction of a layer
  expires when that layer is executed for that token (the
  observe_routing of the layer); the positions 1-3 predictions of a token
  expire when the token's own position-0 install supersedes them (the
  token becomes current) or when the horizon advances past them.
- A late prediction never reactivates an expired layer and never
  overwrites a newer valid prediction for the same position.
- Gaps: a token whose capture was skipped (section 10) stays
  unpredicted for its horizon positions; the system operates with the
  remaining valid predictions (or with P0 only).

### 9.2 Use (exactly, D10)

The installed predictions feed exactly two mechanisms:

1. SSD read priority (FLOW 2, section 3 / section 6): a predicted expert
   that is outside the RAM window generates a predicted request at the
   level of its position (P1 = position 0 remaining layers of the current
   token, P2 = t+1, P3 = t+2, P4 = t+3), ordered within a position by the
   upcoming layer execution order. These are the only predicted requests
   in the system.
2. RAM-tail admission at the minimum score (section 7.6): a predicted
   admission releases from the tail only experts with a score not greater
   than the admitted expert's score; if that is insufficient, the request
   is deferred or dropped.

Nothing else. The predictions never increment the hit counters, never
enter the score, never grant VRAM residency and never change the window
membership (D10, invariant 3). A predicted load that completes does not
count as a hit; the expert's score changes only when the router actually
selects it (section 7.1). A predicted expert that the router then selects
follows the mandatory path as usual: its selection is a hit, its
mandatory load (if it is outside the RAM window) is P0, and its score -
not the prediction - decides its future windows.

### 9.3 Failure and absence

Prediction failure modes - disabled (no GGUF file), unavailable backend,
insufficient predictor memory, delayed, dropped or completely expired
predictions - never compromise inference correctness (section 10): the
P1-P4 levels are simply empty and the system operates with P0 only
(fully functional). The main model's router selection, expert weights and
computation are never altered based on prediction results.

### 9.4 Step 2 gate

The runtime integration - feeding the head from the live in-graph capture
(taps, stats, ids) - is gated on the step 2 capture-equivalence report
(user approval). The gate does not block: the UERM core (step 2), the
asynchronous loading and repositioning (step 3), the numerical baseline
(step 4) or the per-layer concurrency (step 5). The capture infrastructure
(`--moe-predict`, flag-off zero overhead verified, the in-graph tap and
stats of qwen4exp.cpp and llama-graph.cpp) is preserved by the revision
and is the step 6 entry point.

------------------------------------------------------------------------
## 10. Head 184 integration

Port, not training. Head 184 is an integral component of KVEX: a native
GGML computational graph executed on the existing GGML backends,
scheduling and memory paths. There is no separate inference engine, no
second llama.cpp instance and no runtime Python, PyTorch or Transformers
dependency; Python and PyTorch are used exclusively for the one-time
offline GGUF export and for reference validation (section 20.2). The head
is not modified or retrained (spec section 3): the exported architecture,
weights, horizon (gamma = 4, positions t..t+3) and top-K (24) come from
the GGUF file, not from model code.

Verified architecture (resolved by checkpoint inspection). The earlier
draft's "~1M parameters, two draft layers" was wrong. Inspection of the
original checkpoint `184_5tap_head_2M.pt` (134,159,397 B), its stored cfg
and the training source gives: d = 512, n_layers = 3, n_heads = 8,
d_ff = 2048, M = 1, gamma = 4, use_id, use_stats, use_ctx_ids, taps
(0, 12, 24, 36, 47), route_groups = 0, joint = 0. Constants: VB = 16384
(token ID modulo), DIM = 2560 (model hidden size), TAPS = 5, L = 48 MoE
layers, E = 512 experts, NSTATS = 240 (5 quantities x 48 layers),
NKEYS = 24,576.

Parameter tensors and counts (every tensor accounted):

    id_emb 16384 x 512                    8,388,608
    head 512 x 24576 + bias 24576        12,607,488
    3 DraftLayers x 3,677,696            11,033,088
    tap_proj 2560 x 512 + bias 512       1,311,232
    stats_proj 240 x 512 + bias 512       123,392
    tap_emb 48 x 512                       24,576
    blk_emb 4 x 512                         2,048
    pos_emb 1 x 512                            512
    stats_emb 512                                512
    ctx_id_emb 512                               512
    ln_f 512 + 512                                1,024
    TOTAL                                33,492,992

Per DraftLayer (x3): ln1 and ln2 (2 x 1,024), q 512x512 + bias,
kv_blk 512x1024 + bias, kv_ctx 512x1024 + bias, o 512x512 + bias,
ff0 512x2048 + bias, ff2 2048x512 + bias = 3,677,696.

Weight memory: 133,971,968 B f32 (127.8 MiB) plus the normalization
buffers mean/std [5, 2560] and stats_mean/stats_std [240] (f32:
104,320 B); the .pt file total is 134,159,397 B including container
overhead.

I/O per execution (context = the single previous token t-1, M = 1):

- taps: block input of token t-1 at the tap layers (0, 12, 24, 36, 47):
  5 x 2,560 f32 raw values; the head applies its own mean/std
  normalization internally, so the capture stores raw values exactly as
  training did.
- stats: 240 f32 raw values = 5 quantities x 48 layers: routing entropy
  of the 512 router logits, top-10 mass of the same logits, block-input
  norm, routed-expert output norm, shared-expert output norm.
- ids: token ID of t-1 (context) and token ID of t, each reduced modulo
  16,384 inside the head.

Output: logits [4 positions, 48 layers, 512 experts] f32 = 98,304 values
(384 KiB); position j is the predicted routing of token t+j. The engine
publishes the per-(position, layer) top-24 (int16 expert id + f16 score)
per section 9. Intermediate buffers (bidirectional block attention over
11 tokens = 7 context + 4 block, d = 512, 8 heads of 64, FFN width
2,048, 3 layers) are a few KiB at most and live in the backend compute
buffer.

Reference latency, not a verified runtime number. The offline batch-1
PyTorch CPU forward measured 8.14 ms mean / 9.29 ms p95 on 6 CPU threads
(14.46 ms on 1 thread) on recorded trace features (head_latency.py).
That is a research reference only, not a verified single-token latency
under KVEX inference conditions; the actual predictor latency depends on
the calibrated backend (below) and is re-measured at calibration.

GGUF export (one-time, offline). The checkpoint is exported to
`head184.gguf` containing all parameter tensors above plus the four
normalization buffers, in the original precision (f32). Metadata is
derived from the checkpoint cfg, not hardcoded: d, n_layers, n_heads,
d_ff, M, gamma, tap layer list, use_id / use_stats / use_ctx_ids,
route_groups, joint, VB (token ID modulo), DIM, TAPS, L, E, NSTATS and
the five statistic kinds, NKEYS, prediction horizon (gamma) and output
ranking configuration (top-24). The engine loads the file if it is
present next to the model; absent = prediction disabled (P1-P4 stay
empty, only P0 exists, and the system remains fully functional). Reduced
weight precision is considered only after the equivalence validation of
section 20.2 has been established.

Native GGML graph. The head is one static ggml graph, built once at
engine init from existing ops only: mul_mat, add, layer_norm, gelu,
concat, get_rows, soft_max, log, sum, arg_max, sub, reshape/view. The
structure follows the source forward: the tap rows are normalized and
projected to 5 context tokens of d; the 240 stats are normalized and
projected to 1 context token; the context ID embedding plus the learned
ctx_id vector form the 7th context token; each context token adds the
shared position vector. The 4 block tokens start from blk_emb; position
0 adds the current-token ID embedding. Each of the 3 DraftLayers:
layer_norm, q / kv_blk / kv_ctx projections, attention of 4 queries over
the 11 context + block keys (masked dot product: mul_mat, attention
mask, soft_max, mul_mat; context keys masked when there is no valid
previous token, e.g. at sequence start), o projection and residual,
layer_norm, GELU FFN and residual. Finally ln_f, the [d, 24576] head
projection and a reshape to [4, 48, 512]. The graph has a few dozen ops
and needs no custom kernel in v1. It runs on the standard GGML backend
path of the selected device (backend buffer, direct graph compute) and
is owned by the engine in the same process; the head's weights are
tensors loaded from the GGUF file alongside the main model's tensors.

Hardware-adaptive backend selection. The predictor can execute on the
CPU or on any compatible available GPU, through the existing GGML
backends. At startup, a calibration phase runs short predictor forwards
on each candidate (CPU thread configurations and each GPU) and measures:
predictor execution latency; memory occupied by the predictor (127.8 MiB
f32 weights plus a few MiB of computation buffers); input staging and
384 KiB output transfer overhead; and the effect on main-model
throughput with the predictor co-running on that candidate - including
the reduced expert-cache capacity caused by the predictor VRAM
allocations (section 5) and the competition with the main model for GPU
computation and memory bandwidth. For CPU candidates the calibration
accounts for CPU resource contention with the main model. The selection
criterion is overall KVEX inference throughput (tokens/s under the
workload), not isolated predictor execution speed; the fastest available
GPU is not assumed to be the best predictor device. GPU allocations
(weights and buffers) come from the standard backend buffer allocation
(section 11), so the per-device capacity accounting stays exact (the
dynamic budget of section 2); no duplicate tensor sets are kept and
computation buffers are not held beyond what the selected device needs,
minimizing unnecessary VRAM consumption. For multi-GPU execution the actual device topology and
transfer capabilities are used; peer-to-peer transfer is not assumed.
The choice is stored in engine configuration and overridable by CLI flag
(section 17).

Efficient predictor input capture. The capture preserves the exact
training semantics (verified against the original training pipeline):
raw values, because the head applies its own mean/std normalization and
ID modulo internally. The 240 routing/activation statistics are computed
directly inside the main model's GGML graph, on the main model's compute
device, from tensors that already exist there: per MoE layer, the router
logit tensor yields the routing entropy (soft_max, log, negated sum) and
the top-10 mass (10 rounds of arg_max and zero-out over the 512 values);
the block-input, routed-output and shared-output norms are sum-of-squares
of the corresponding MoE tensors. No full 512-logit vector is transferred
to the host. The tap activations reuse the existing `t_layer_inp` capture
mechanism (qwen4exp.cpp:506, llama-context.cpp:2323-2460). When the
predictor executes on the same GPU as the input tensors, the in-graph
captures are device-to-device copies into the predictor input slot with
zero host traffic, and the predictor reads the slot directly (no H2D);
where the captured tensor's lifetime safely covers the predictor
execution, the graph can consume it directly instead of the slot copy.
For multi-GPU execution without P2P, a slot on a different device is
staged through host pinned memory (one ~51 KiB transfer per token). The
two token IDs are written by the sampler at the sampling of token t. The
whole capture is one contiguous slot - 5 x 2,560 + 240 f32 plus 2 token
IDs (~51 KiB) - written in-graph at layer compute time plus the IDs at
sampling, with no extra allocations and no backend-wide synchronization.
At sequence start the context token is absent: the slot carries the
invalid flag and the graph masks the 7 context tokens (attention over
the block only), exactly as in training.

Fully asynchronous predictor execution. The predictor thread owns its
own ggml_context, the static graph (one instance per input slot) and a
bounded job queue (capacity 2: one executing, one queued). The main
inference process never waits for predictor completion: it only performs
the in-graph capture writes, and the publish path is event-driven.
Normally the predictor executes once per generated token, when the
previous token's input slot is complete. If execution falls behind:
still-valid previous predictions remain installed (section 9); the
newest useful prediction input is prioritized; a full queue drops the
oldest pending job (its covered positions are the least useful); a job
whose positions are all already processed is discarded without execution;
no unbounded queue of obsolete jobs accumulates, and main-model
inference continues without waiting.

Input buffer ownership. The predictor input is a ring of 2-4 slots, each
owned by exactly one party at a time: FREE (engine), FILLING (main model
graph writing the capture, until the step's graph completes), IN_USE
(predictor graph executing, from submission until the completion event
and the publish step), then FREE again. The main model writes a slot only
while it is the FILLING slot; the predictor submits a slot only when its
capture is complete and marks it IN_USE at submission; the slot is
released only after the completion event and the publish step. A slot is
never overwritten or recycled while the predictor still references it.
If no slot is free when a capture is due (predictor lagging), that
token's capture is skipped: the token stays unpredicted for its horizon
position (section 9 handles the gap) and the next captures proceed.

Prediction output and publication. Each execution produces the
[4, 48, 512] logits (position j = routing of token base_pos + j). On the
completion event the publish path selects the per-layer top-24 and calls
`update_predictions` (section 4), associating the prediction with its
sequence identity, absolute token positions (base_pos + j) and generation
identifier (monotonic job id). The section 9 install rules apply: a late
prediction never reactivates expired layers or overwrites a newer valid
prediction for the same position. Position 0 feeds P1 (remaining layers
of the current token); positions 1-3 feed P2-P4 (section 6). The complete
predicted expert set remains independent of RAM and VRAM residency. The
installed predictions feed exactly the SSD read priorities (FLOW 2,
P1-P4) and the RAM-tail admission at the minimum score (section 7.6):
they never touch the hit counters, the score, the ranking, the window
membership or the VRAM residency (D10, section 9). FLOW 1 uses no
predictions. Neither flow may modify the trained predictor: its weights
are read-only after load.

Native GGML equivalence validation. Before the GGML predictor is enabled
for normal operation, it is validated against the original PyTorch
implementation using identical recorded inputs (replayed trace features
from the research corpus; offline, Python-side): input capture semantics
(raw values identical to the training features), output tensor
dimensions ([4, 48, 512]), numerical output values within appropriate
tolerances (f32: logit max absolute difference and per-(position, layer)
cosine similarity), per-layer expert rankings, top-24 prediction overlap
between the GGML graph and the reference, and actual routing prediction
accuracy against the recorded router selections (top-24 coverage
compared with the reference head's published numbers). The original
predictor precision is preserved during this validation. Head 184 is not
retrained and its architecture is not modified; any subsequent precision
reduction must preserve acceptable prediction quality and demonstrate an
overall performance benefit. This validation is the section 20.2 gate
for enabling prediction.

Predictor-independent inference correctness. Head 184 is exclusively a
performance optimization. Prediction failure modes - disabled (no GGUF
file), unavailable backend, insufficient predictor memory (the standard
allocation fails), delayed, dropped or completely expired predictions -
must never compromise inference correctness: every actually selected
expert is still loaded, transferred and computed through the mandatory
P0 router path (section 6). The main model's router selection, expert
weights and computation are never altered based on prediction results.
If the predictor backend cannot be provisioned at startup, prediction is
simply disabled and the engine starts with P0-only operation.

Integration pseudocode:

    # 1) GGUF loading (engine init)

    load_predictor(model_dir):
        gguf = find model_dir/head184.gguf
        if gguf is none:
            prediction_enabled = false       # P1-P4 stay empty, P0 only
            return
        cfg = gguf metadata                  # d, n_layers, n_heads,
                                             # d_ff, M, gamma, taps,
                                             # use_id, use_stats,
                                             # use_ctx_ids, VB, DIM,
                                             # TAPS, L, E, NSTATS, top_k
        tensors = load all head tensors (f32, original precision)
                  into the KVEX pools of the selected device
        prediction_enabled = true

    # 2) native GGML graph construction (engine init, once)

    build_graphs():
        for slot in input_slots:             # 2-4 slots
            g = static graph(slot)
            ctx = concat((tap_norm * tap_proj + tap_emb + pos)[5 x d],
                         (stats_norm * stats_proj + stats_emb + pos)[d],
                         (id_emb(ctx_id % VB) + ctx_id_emb + pos)[d])
            h = blk_emb; h[0] += id_emb(token_id % VB)        # 4 x d
            for i in 0..n_layers-1:
                h = draft_layer(h, ctx, mask)     # ln1; q/kv; masked
                                                  # attention 4 x 11;
                                                  # o + residual; ln2;
                                                  # gelu FFN + residual
            logits = head(layer_norm(h))            # [4, 48, 512]
            graphs[slot] = g

    # 3) hardware-adaptive backend selection (calibration, engine init)

    calibrate():
        for c in cpu configurations + available GPUs:
            place head tensors (KVEX pool of c)
            measure: predictor latency, memory footprint, transfer
                     overhead, KVEX tokens/s with the predictor
                     co-running (expert-cache capacity reduced by the
                     footprint; compute and bandwidth contention;
                     CPU contention for cpu candidates)
        pick the candidate with the best overall KVEX tokens/s
        # the fastest GPU is not assumed to win
        release the pools of the non-selected candidates

    # 4) efficient input capture (inside the main model graph)

    at decode step graph build for token t-1:
        slot = first FREE slot; if none: skip this step's capture
        mark slot FILLING
    in the main graph, per MoE layer l of token t-1:
        slot.stats[l] = in-graph (entropy, top10_mass, 3 norms)
    in the main graph, at the tap layers:
        slot.taps[l] = copy(t_layer_inp)        # D2D when on-GPU
    at sampling of token t:
        slot.ctx_id, slot.id = token id of t-1, token id of t
        slot capture complete (graph done + ids written)

    # 5) fully asynchronous prediction execution

    main thread, per sampled token (never blocks on the predictor):
        if slot capture complete:
            enqueue job(slot, base_pos = position of t, seq,
                        epoch = next generation id)
    predictor thread:
        job = dequeue()
        if job.base_pos + 3 <= current_pos:
            discard job                        # 8) fully obsolete
        mark job.slot IN_USE
        submit graphs[job.slot] on the predictor device, waiting only
        on the slot's capture-complete event (fine-grained; no
        backend-wide sync)
        on completion event:
            publish(job)                       # 7)
            job.slot -> FREE                   # 6) ownership released

    # 7) prediction publication

    publish(job):
        logits = read output buffer [4, 48, 512]     # 384 KiB D2H if
                                                     # predictor on GPU
        lists[j][l] = top-24 of logits[j][l]         # int16 id + f16
        update_predictions(job.epoch, job.seq, job.base_pos, lists)
        # section 9 install rules: completed tokens / processed
        # layers discarded; no overwrite by older generations;
        # no reactivation of expired entries

    # 8) obsolete prediction handling

    on enqueue with full queue:
        drop the oldest pending job            # newest input wins
    on capture due with no FREE slot:
        skip the capture                       # bounded; no unbounded
                                               # accumulation of jobs

    # 9) reactive fallback

    on backend unavailable or pool allocation failure:
        prediction_enabled = false             # P1-P4 empty, P0 only;
                                               # inference unaffected
    on repeated predictor failures at runtime:
        keep installed valid predictions (section 9); stop the
        predictor thread; continue with mandatory router loading

------------------------------------------------------------------------
## 11. Static and dynamic RAM capacity management

Architectural decision: first implementation scope (supersedes earlier
requirements). The new MoE streaming engine is implemented and validated
independently of the previous experimental KVEX memory-management
infrastructure. For the first implementation:

- the existing standard llama.cpp/GGML memory-management mechanisms are
  used: the host buffer types (the CUDA backend host buffer type, pinned
  allocation via cudaMallocHost with CPU buffer fallback, and the CPU
  buffer type) for RAM, the standard backend buffer allocation for VRAM,
  and the standard context/KV-cache allocation path;
- no dependency is introduced on the previous experimental KVEX CUDA
  memory pool;
- no dependency on KVEX dynamic KV-cache allocation, compression,
  persistence or host-attention mechanisms;
- the KV cache physical allocation stays static, according to the
  existing llama.cpp context configuration; the existing KV-cache
  quantization options (q8_0, q4_0) are preserved wherever supported;
- the allocated KV cache is treated as an existing memory commitment
  when determining available RAM and VRAM capacity.

Integration with the previous KVEX infrastructure will be evaluated
separately, after the new MoE streaming engine is completed and
validated. This decision supersedes the earlier requirements of mandatory
reuse of the experimental KVEX memory pool and of dynamic KV-cache
allocation; the pool-based revision it replaced is superseded by this
revision. The dual asynchronous streaming architecture (two flows, the
UERM controller interface, section 4, the UERM window governance,
section 7), the Head 184 integration (section 10) and all approved
policies are unchanged by this decision.

Dynamic expert-cache capacity. Both the RAM and the per-GPU VRAM
expert-cache capacities remain dynamic. The RAM expert cache exploits
all safely available physical RAM, without arbitrary fixed percentages or
capacity restrictions; the default behavior is dynamic, with no
mandatory user-defined capacity limit. The optional `--moe-ram-cap
<bytes>` parameter is preserved: when set, the RAM cache never grows
past it; it defaults to unset. The per-GPU VRAM expert-cache capacity is
likewise dynamic: what can safely be allocated on the device after
accounting for the static KV-cache commitment, permanent tensors,
computation buffers and the predictor allocations (sections 8, 10).

Available memory calculation (corrected). The old budget expression
`available - pool_size` is removed: the OS-reported available physical
RAM already reflects all existing committed memory, including the
expert cache's own committed bytes, so subtracting the pool size again
double-counts the cache. The calculation distinguishes:

- available_os: physical memory reported as available by the operating
  system (dwAvailPhys/ullAvailPhys via GlobalMemoryStatusEx on Windows,
  MemAvailable in /proc/meminfo on Linux). It already accounts for
  system memory pressure and for all existing committed memory: the
  static KV-cache allocation, permanent model tensors, PLE and embedding
  allocations, Head 184 weights and computation buffers, main-model
  computation buffers, active I/O and DMA allocations, the expert
  cache's committed bytes, and other processes.
- reusable: bytes on the expert cache's internal free list (logically
  evicted, still committed). Reusing them needs no new OS memory.
- safe_reserve: a technically justified reserve for other necessary
  allocations - allocation alignment and metadata overhead, transient
  buffers of active SSD I/O and DMA operations, and OS allocator
  overhead for operations in flight. It is derived from actual operating-
  system and allocation requirements, not from a percentage of RAM or a
  multiple of the expert size.
- additional_allocatable: available_os - safe_reserve, clamped to zero.

The admission test for a new allocation of size s: first reuse a suitable
free-list allocation (exact-size allocations, no padding); otherwise
admit when reusable + additional_allocatable >= s; otherwise evict
(below). The committed cache size is never subtracted from available_os.

No arbitrary growth or contraction thresholds. The proposed fixed
thresholds are removed: GROW_MARGIN = 16 x expert size, SHRINK_MARGIN =
4 x expert size, and mandatory 64 MiB allocation chunks. Expert size
alone does not determine the system's memory-safety requirements; chunk
commits add padding and reduce usable RAM without any memory-safety
benefit. The memory-safety margin is the technically justified amount
from the available-memory calculation (alignment, metadata, transient
I/O and DMA buffers). No arbitrary restriction unnecessarily reduces
usable RAM: growth happens per expert, on demand; contraction is actual
release, only when needed (below).

Allocate on demand (per incoming expert). The cache grows naturally as
FLOW 2 loads experts; the entire available RAM capacity is never
preallocated. For each incoming expert (mandatory P0 or predicted
P1-P4, section 6):

1. determine its actual memory requirement: exact tensor size
   (quantization-dependent, 16-byte aligned) plus the per-expert
   metadata overhead (section 5);
2. reuse a suitable available allocation from the free list where
   possible;
3. otherwise expand the cache: commit new physical memory if the
   admission test passes;
4. otherwise apply the approved RAM tail release (section 7.6:
   release from the tail, mandatory precedence, the predicted
   minimum-score rule, RAM_PARTIAL handling, the cooldown of 7.7);
5. continue tail release until sufficient allocatable memory is available;
6. reserve the required capacity (the FLOW 2 private reservation,
   sections 4 and 6) and initiate the SSD read directly into the final
   allocation (section 6).

All section 7.6 admission rules are preserved: mandatory requests are
always admitted, releasing the RAM tail as needed; predicted requests
remain subject to the admission budgets (section 7.7). Reads go directly
into the final allocation; no unnecessary padding, fragmentation or
intermediate buffers are introduced (section 6, verified direct I/O).

Logical removal vs physical release. Returning an allocation to the
internal free list is logical removal (a UERM removal: tail release,
promotion completion, demotion with no re-entry, section 5): the expert
data is discarded and the bytes become reusable, but the physical pages
stay committed to the process and are not returned to the operating
system. Physical release is
a distinct, rarer action, taken when the expert-cache budget must
contract: when OS memory pressure requires it, when other necessary
allocations require additional memory, or when the user cap requires
it. Contraction releases actual memory capacity: free-listed
allocations first (free / cudaFreeHost), then, if insufficient, UERM
tail release (section 7.6) with release of the freed allocations.
Release respects active SSD operations, DMA operations, CPU expert
computation
and outstanding consumer references (section 5 lifetimes); protected
allocations (reserved, in-flight, referenced, in computation) are never
released. Pinned allocations release their host registration before being
returned to the OS (below).

Accounting for all necessary allocations. The expert-cache capacity is
determined while accounting for: operating-system requirements; the
existing static KV-cache allocation (a fixed commitment from the context
configuration, including the selected KV quantization q8_0/q4_0);
permanent model tensors; PLE and embedding allocations; Head 184 weights
and computation buffers (section 10); main-model computation buffers;
active I/O and DMA allocations; and other processes and system memory
pressure. The expert cache is an elastic memory consumer: it expands
when useful memory becomes available and contracts when necessary. It
introduces no dependency on future dynamic KV-cache functionality: if
the KV-cache configuration changes, the commitment is simply re-derived
from the actually allocated KV cache.

Minimum RAM-cache capacity. The static floor is preserved: the largest
individual expert size plus technically necessary alignment and metadata
overhead (3,481,600 bytes for the largest expert on the reference model,
excluding overhead, spec section 8). No mandatory allocation chunk or
internal allocation policy may impose a larger artificial minimum:
allocations are exact-size, the free list has no minimum, and the floor
contains no chunk padding. The cache never physically releases below the
amount needed for active operations (in-flight reads, in-flight DMA,
active computation, outstanding references) plus the floor. At the floor
the engine must support sequential expert loading, delivery, computation
and release without deadlock (spec section 8; sections 6, 7). CPU
execution of RAM-resident units when VRAM is insufficient is preserved
(section 14).

Pinned and pageable memory. Direct RAM-cache-to-VRAM transfer is
preserved wherever technically supported: FLOW 1 DMA sources are pinned
host allocations (section 2). CUDA host-registration limitations must
not restrict total RAM-cache capacity: pinning of very large allocations
can fail on some platforms (the standard CUDA backend itself falls back
to the CPU buffer in that case); the cache may exceed any pinned
limit, and unregistered/pageable experts are used exactly like
registered ones for residency. Pinned memory is a transport
optimization, not a mandatory requirement for expert residency. The
pageable-memory fallback is supported, with its potential costs
accurately documented: the driver performs internal staging and may add
synchronization and transfer latency (per hardware, section 21). Before
returning a pinned allocation to the operating system, outstanding DMA on
it is completed and its host registration is released (cudaFreeHost
releases the registration inherently).

Event-driven memory management. Pending expert loading (suspended on
insufficient memory, section 7 event wait) resumes immediately when
sufficient memory becomes available. The triggers are internal
resource-release notifications (free-list additions from logical
eviction, reservation releases, DMA completions, consumer-reference
releases) and OS memory-pressure mechanisms (an allocation failure
triggers contraction; a pressure release is detected at the next
admission attempt or by OS notification). There is no busy-waiting and
no unnecessary periodic delay: admission is evaluated on every incoming
request, and resumption is event-driven. The approved predictive
tail-release policies (sections 7.6, 7.7) and the mandatory request
precedence (P0) are preserved.

Implementation pseudocode:

    # 1) actual available-memory calculation

    refresh_capacity():
        available_os = os_available_physical_ram()
            # Windows: dwAvailPhys/ullAvailPhys via GlobalMemoryStatusEx
            # Linux: MemAvailable in /proc/meminfo
            # already reflects the static KV cache, permanent tensors,
            # PLE and embeddings, predictor weights/buffers, computation
            # buffers, active I/O and DMA, committed cache bytes, other
            # processes
        safe_reserve = alignment and metadata overhead
                     + transient buffers of active SSD I/O and DMA
        additional_allocatable = max(0, available_os - safe_reserve)
        reusable = free_list_bytes()
        # committed cache size is never subtracted from available_os
        # (the old "available - pool_size" expression double-counts)

    # 2) on-demand cache growth, per incoming expert (FLOW 2)

    admit_expert(key, size):
        # size = exact tensor size (16-byte aligned) + metadata
        if free_list_fit(size):
            alloc = free_list_take(size)         # reuse, no new OS memory
        else:
            refresh_capacity()
            if reusable + additional_allocatable >= size:
                alloc = os_alloc(size, pinned where supported)
            else:
                tail_release_until(size, class)  # 4) UERM tail release
                alloc = os_alloc(size, pinned where supported)
            if alloc fails:                      # OS pressure
                contract()                       # 5) physical release
                refresh_capacity()
                tail_release_until(size, class)
                alloc = os_alloc(size)
        reserve_read(key, alloc)                 # 3) FLOW 2 read reservation
        start SSD read directly into alloc       # section 6, direct I/O

    # 3) read reservation (approved sections 4, 6, 7)

    # reserve_read marks the allocation reserved for the key before the
    # read starts; the read goes directly into the final allocation;
    # RAM is published only after all ranges are loaded (section 6)

    # 4) predictive tail release (logical)

    tail_release_until(size_needed, class):
        # section 7.6: release from the tail, mandatory precedence,
        # the minimum-score rule, RAM_PARTIAL handling; the release is
        # logical (free list)
        while allocatable(size_needed) is insufficient:
            candidate = next releasable expert per section 7.6
            if candidate is none and all protected:
                wait for a resource-release event   # no busy-wait
                continue
            mark expert tail-released (rank and counters unchanged)
            free_list_put(candidate.alloc)
        # mandatory P0 requests always force admission by release;
        # predicted P1-P4 are released only below the admitted score

    # 5) physical memory release (budget contraction)

    contract():
        # trigger: OS memory pressure, allocation failure, or the user
        # cap; releases actual memory to the operating system
        release free-listed allocations (free / cudaFreeHost)
        while still over budget:
            tail-release in section 7.6 order
            release the freed allocation
            # never released: active SSD operations, in-flight DMA,
            # active CPU computation, outstanding consumer references,
            # protected states (section 5)
        # pinned allocations: complete outstanding DMA, release the host
        # registration, then return the memory to the OS

    # 6) memory-pressure handling (event-driven)

    on_allocation_failure():
        contract()                         # then retry the admission
    on_resource_released(alloc or reservation):
        free_list_put(alloc)
        resume waiting pending loads       # immediately, no delay
    on_os_pressure_released():
        # detected at the next admission attempt or by OS notification;
        # the cache expands naturally with the next admitted expert
        # (no preallocation, no periodic budget tick)

    # 7) optional capacity limit

    if --moe-ram-cap is set:
        growth_max = cap                   # the cap only bounds growth;
                                           # default: unset, dynamic
    else:
        growth_max = all safely available RAM

    # 8) minimum-capacity operation

    floor = largest expert size + alignment + metadata overhead
    # no chunk or internal policy may raise the artificial minimum
    # above the floor (exact-size allocations, no free-list minimum)
    the cache never physically releases below:
        active operations (in-flight reads, in-flight DMA, active
        computation, outstanding references) + floor
    at the floor: sequential loading, delivery, computation and eviction
    without deadlock (spec section 8; sections 6, 7)
    # CPU execution of RAM-resident units: section 14

------------------------------------------------------------------------
## 12. Explicit GGUF expert-loading mechanism

Generic expert tensor identification. The set of tensors required to
execute one individual expert is identified from the actual model
architecture and the GGUF metadata, not from reference-model assumptions.
The model implementation declares, for each MoE layer, which tensors
constitute the routed experts and which tensor axis is the expert axis;
the loading mechanism then derives everything else from the GGUF dims and
types. Both fused and split layouts are supported, detected with the
existing logic (`create_tensor_gate_up_exps`, llama-model.cpp:4241-4256:
the fused `ffn_gate_up_exps` {n_embd, 2 x n_ff_exp, n_expert} is tried
first, and the split pair `ffn_gate_exps` / `ffn_up_exps`
{n_embd, n_ff_exp, n_expert} is used when the fused tensor is absent),
plus `ffn_down_exps` {n_ff_exp, n_embd, n_expert}
(qwen4exp.cpp:302-309). Nothing assumes a fixed number of expert tensors
(2 on the fused reference layout, 3 on the split layout), fixed expert
dimensions, fixed quantization formats, fixed layer counts or fixed expert
counts; the complete expert layout and its memory requirement are derived
from the actual model for every (layer, expert).

Correct quantized tensor offset calculations. The old formula
`range(e) = [offs + e * s * bs, offs + (e + 1) * s * bs)` (s = element
count of the expert, bs = quantization block byte size) is invalid: it
multiplies the element count by the block byte size without accounting for
the number of elements per block, so it is only accidentally correct for
f32 (block size 1). No independent quantized size arithmetic is
implemented; the existing GGML functionality is reused: `ggml_blck_size()`
(elements per block), `ggml_type_size()` (bytes per block),
`ggml_row_size(type, ne0)` (bytes for a full row of ne0 elements), the
tensor dimensions and the GGML strides. The GGUF file stores tensor data
in exactly the GGML layout (row-major, dim 0 fastest; a row of ne0
elements occupies ggml_row_size bytes, with each row made up of complete
quantization blocks), and the loader already computes the strides that
way (nb[0] = ggml_type_size, nb[1] = ggml_row_size(type, ne0),
nb[d] = nb[d-1] x ne[d-1]; llama-model-loader.cpp:1330-1336). For an
expert axis at dimension a of a tensor with GGML strides nb[], the
file region of expert e is:

    offset(e) = tensor_file_offs + e * nb[a]
    length(e) = nb[a]

which is one contiguous range whenever the expert axis is the slowest
dimension (the common case); for other axis positions the descriptor
simply lists the corresponding set of ranges. The tensor file offset is
the loader's `llama_tensor_weight {idx, offs}` per tensor
(llama-model-loader.h:32-48: file index plus data offset, already
accounting for the GGUF tensor padding - tensor data offsets are padded
to the file's `general.alignment` metadata value, a power of two,
GGUF_DEFAULT_ALIGNMENT when absent; gguf.cpp:781, 811). The on-disk
correspondence is verified at index build time: for every expert tensor,
n_expert x length(e) plus the inter-tensor padding must equal
`ggml_nbytes(tensor)` = `gguf_get_tensor_size`, and each region must lie
inside its file (the loader's existing bounds check,
llama-model-loader.cpp:45-47). The original quantization formats are
supported without any quantization-specific hardcoded assumption.

Expert location descriptors. During model initialization the engine builds
an expert location index from the GGUF metadata, without reading any
expert weight data. One descriptor per (layer, expert) provides: the
complete expert identity (layer id, expert id); the actual total byte
requirement (sum of the region lengths plus the per-expert metadata
overhead, section 5); the required tensor layout (list of constituent
tensors with dims and types, fused or split); and the GGUF file regions
containing its weights. Each file-region descriptor identifies: the GGUF
file or shard (the weight's file index), the absolute file offset, the
exact byte length, and the destination offset within the RAM allocation
(regions are packed in a fixed order into the one exact-size allocation
of the expert, section 11). The index reuses the existing loader metadata
(`llama_tensor_weight`, tensor dims/types from the GGUF context); it adds
no redundant metadata structures and no extra weight reads. The SSD
worker retrieves the complete descriptor for a key by a single index
lookup and never recalculates tensor offsets per load.

No complete expert-weight materialization. Streamed expert weights remain
on the SSD until FLOW 2 requires them. No complete MoE expert tensor is
allocated or loaded in RAM or VRAM during model initialization. mmap is
not the residency-management mechanism for streamed experts: their RAM
residency exists only as engine cache allocations (section 5). Disabling
mmap for the streamed tensors must not cause their complete allocation or
loading through the standard non-mmap loader path (which would read the
whole tensor, llama-model-loader.cpp:1696-1761). Mechanism: the engine
registers the streamed expert tensor names before tensor creation, and
the loader applies the `TENSOR_NOT_REQUIRED` allocation semantics to them
(the existing flag, llama-model-loader.h:65, whose no-allocation path is
llama-model-loader.cpp:1169-1171) even though the tensors are present in
the file, while retaining their `llama_tensor_weight` offsets for the
location index; this requires the small loader extension listed in
section 17. Ordinary llama.cpp loading mechanisms, including mmap where
appropriate, are preserved unchanged for all non-streamed tensors. The
streamed expert descriptors remain compatible with the main model's
computational graph: the graph's expert computation uses per-expert views
consistent with the descriptors (dims, type, layout; the MOE_FILL /
slot-map path, section 14), not the materialized full tensors, so a
streamed expert executes exactly as a normally loaded one.

Direct loading into the final RAM allocation. FLOW 2 reads expert weights
directly into their final RAM-cache allocation wherever technically
supported, through the existing `llama_file` seek + read path
(llama-mmap.h:20-45). The four alignment requirements are distinct and
are not assumed identical:

- quantization-block alignment: a read must not split a quantization
  block; expert regions start and end on block boundaries because the
  expert axis is outer and rows are complete;
- GGUF tensor alignment: each tensor's data offset is padded to the
  file's `general.alignment` (metadata, power of two; 32 by default,
  typically 4096 in real files);
- host-memory alignment: the alignment of the destination buffer pointer
  (the RAM allocation);
- OS/storage direct-I/O alignment: on Linux, O_DIRECT requires the file
  offset, the transfer length and the buffer to be aligned to the block
  size (st_blksize, llama-mmap.cpp:200-207); on Windows there is no
  O_DIRECT path in `llama_file` - buffered I/O with alignment 1.

The existing 64 MiB staging buffer (`LLAMA_DIRECT_IO_BUFFER_SIZE`,
llama-mmap.h:9-10) is a bounded per-read transient allocation used only on
the Linux O_DIRECT path by `read_aligned_chunk`
(llama-mmap.cpp:320-355): it is aligned to the storage alignment, reused
in chunks of at most 64 MiB for one read, and freed when the read
completes. It is the one unavoidable extra copy, and only on Linux with
direct I/O active; it is not a permanent staging allocation, and no
mandatory permanent staging allocation is introduced. On the buffered
paths (Windows; Linux fallback after an O_DIRECT open or read failure,
llama-mmap.cpp:191-193, 292-301) reads go directly into the final
allocation with no staging at all. Where the final RAM allocation is
aligned to the direct-I/O alignment and the range is aligned, a
direct-into-destination read is possible; otherwise the bounded staging
path handles the unaligned head and tail. Standard buffered file I/O is
used whenever it provides the more appropriate loading path (it always
does on Windows).

Interrupted and partial reads. The loading mechanism integrates with the
RAM_PARTIAL state established in section 6. For each expert in flight,
the worker tracks the successfully completed byte ranges, per region,
within the final RAM allocation. When a predicted read is interrupted
(preemption at the earliest safe boundary, section 6), the expert is
marked RAM_PARTIAL with its completed ranges recorded; the partially
loaded data is preserved while sufficient RAM is available (the
allocation is never released or reused while an outstanding I/O
operation may still modify it - the I/O must be safely terminated
first, section 5). When the
load restarts, only the missing byte ranges are read, never the ranges
already completed. An expert is published as RAM only after all
ranges of all its regions are loaded (and the validation below passes); a
RAM_PARTIAL expert is never published, and is releasable only after safe
I/O termination (section 6). Safe cancellation stops issuing new range
reads and waits for the in-flight read of the current range to complete
before
the state transitions; error propagation follows section 6 (mandatory
read failures are propagated; predicted failures are retried or
dropped). No locks are held during storage operations or delivery; state
transitions are the short atomic transitions of section 4.

Original expert weights preserved. The RAM allocation holds the exact
original quantized weight bytes stored in the GGUF files. No
dequantization during loading, no requantization, no additional
compression and no unnecessary weight-format conversion are introduced;
the original tensor semantics and quantization formats are preserved.
The loaded expert supports GPU execution, or the CPU execution of
RAM-resident units (section 14) where VRAM is insufficient, wherever
the corresponding GGML kernels support its format (GPU mul_mat_id
decode kernels for the supported quantizations; CPU kernel
compatibility verified per quantization format, section 21). Any
backend-required representation change is accounted for explicitly in
this design and in section 21 - it is never a silent modification of
the model quality.

Hardware-independent loading. The mechanism supports different GGUF model
architectures, expert counts and dimensions, quantization formats,
expert tensor layouts (fused, split, or other declared layouts), GGUF
shard configurations (the file index per region), storage devices (the
direct-I/O capability and alignment are queried from the file,
`has_direct_io` / `read_alignment`) and operating systems (the platform
I/O path is selected by `llama_file`). All loading parameters are
derived from the actual model metadata and platform capabilities; no
reference-model dimensions, expert sizes or SSD performance assumptions
are hardcoded.

First-implementation scope. Per the architectural decision of section 11:
the loading uses the standard llama.cpp and GGML infrastructure
(`llama_model_loader`, `llama_file`, the GGML layout functions); no
dependency on the previous experimental KVEX memory-management
infrastructure is introduced (the RAM allocations come from the standard
host allocation path, section 11); the KV cache stays statically
allocated with the existing supported quantization options; integration
with the earlier experimental KVEX components is evaluated separately.

Implementation pseudocode:

    # 1) expert descriptor initialization (model init, no weight reads)

    build_expert_index(model, gguf):
        for each MoE layer l:
            tensors = model-declared expert tensors of l
                # fused: ffn_gate_up_exps {n_embd, 2*n_ff, n_expert}
                # split: ffn_gate_exps + ffn_up_exps {n_embd, n_ff,
                #        n_expert}; plus ffn_down_exps
                # {n_ff, n_embd, n_expert}; detection as in
                # create_tensor_gate_up_exps
            n_expert = expert axis dim (from GGUF dims)
            for e in 0..n_expert-1:
                desc = descriptor(layer = l, expert = e)
                desc.total_bytes = 0
                for t in tensors:
                    w = loader weight metadata of t   # {idx, offs},
                                                       # no data read
                    for r in regions(t, e):           # 2)
                        desc.regions += r
                        desc.total_bytes += r.length
                desc.alloc_bytes = exact size for desc.total_bytes
                                   + metadata overhead (section 5)
                index[(l, e)] = desc

    # 2) exact GGUF file-range identification

    regions(tensor t, expert e):
        # GGML strides of the GGUF tensor (as computed by the loader):
        # nb[0] = ggml_type_size(type), nb[1] = ggml_row_size(type, ne0),
        # nb[d] = nb[d-1] x ne[d-1]
        a = expert axis of t
        base = weight(t).offs                        # file offset,
                                                    # GGUF-padded
        yield region(file = weight(t).idx,
                     offset = base + e * nb[a],
                     length = nb[a],
                     dest_offset = running dest offset)
        # verified once at index build:
        #   n_expert x nb[a] (+ padding) == ggml_nbytes(t)
        #                       == gguf_get_tensor_size
        #   region inside file bounds (loader check)

    # 3) RAM destination reservation (per admitted expert, section 11)

    on_admit(desc):
        alloc = exact-size RAM allocation for desc.alloc_bytes
            # standard host path (section 11), aligned to the
            # direct-I/O alignment when direct I/O is active, so that
            # direct-into-destination reads are possible
        mark allocation reserved for (desc.layer, desc.expert)
            # FLOW 2 read reservation (sections 3, 6, 11)

    # 4) direct expert loading (SSD worker)

    load(desc, alloc):
        for r in desc.regions missing (all for a fresh load):
            file = files[r.file]
            file.seek(r.offset, SEEK_SET)
            file.read_raw(alloc + r.dest_offset, r.length)
                # buffered path (Windows, Linux fallback): straight into
                # the final allocation, no staging
                # O_DIRECT path: bounded per-read staging (<= 64 MiB,
                # transient, freed per read), the one extra copy, Linux
            record completed range r for the expert

    # 5) partial-read interruption and resumption (section 6, RAM_PARTIAL)

    on_preempt_or_error(desc, alloc, at_range):
        stop issuing new range reads
        wait for the in-flight read to complete (safe termination)
        state -> RAM_PARTIAL, completed ranges kept, data kept
            # allocation not released or reused while any I/O may
            # still modify it; evictable only after safe I/O termination
    on_resume(desc, alloc):
        state -> RAM_READING
        load(desc, alloc)         # reads only the missing ranges

    # 6) complete-read validation

    on_all_ranges_complete(desc, alloc):
        verify: all regions present, total bytes == desc.total_bytes
        (optional: row-data sanity via the existing loader validator)
        if ok:
            state -> RAM
            notify_loaded (section 4), with the delivery timestamp
        else:
            propagate failure (mandatory: section 6; predicted:
            retry or drop, section 6)
        # a RAM_PARTIAL expert is never published as RAM

    # 7) asynchronous expert delivery

    # the SSD worker runs continuously (section 6): on every completed
    # or resumed expert it performs the validation above and the ready
    # notification; FLOW 1 observes RAM through the shared
    # interface only (section 4); no locks are held across storage ops
    # or delivery

    # 8) safe I/O error and cancellation handling

    on_read_error(desc, alloc):
        if desc is mandatory (P0):
            propagate the failure (section 6)
        else:
            state -> RAM_PARTIAL or drop + release (section 6)
    on_cancel(desc):
        safe termination as in on_preempt_or_error
    # all state transitions are the short atomic transitions of
    # section 4; the worker re-checks the state between ranges so a
    # preempted or cancelled load stops at the next range boundary

------------------------------------------------------------------------
## 13. Multi-GPU integration

Standard device placement is preserved. For the first implementation, the
standard llama.cpp layer and tensor distribution across the available
GPUs is preserved. No new layer-distribution algorithm, no GPU load-
balancing algorithm and no automatic expert migration policy are
introduced; the MoE streaming engine remains independent of model
placement decisions. The engine receives the layer-to-device map from the
existing inference framework at model init, and derives the per-device
expert ownership from it (section 8.1): an expert's owning GPU is the
device that hosts the tensors of its layer. The router does not place
experts and its numerics are unmodified (spec section 7).

Per-GPU VRAM windows. The per-GPU VRAM expert-cache budgets are separate
and are never pooled (clarification 4): the RTX 4060 Ti (16 GB) and the
RTX 3060 (12 GB) on the reference platform are distinct budgets, each
sized dynamically (section 11) from the actual device capacity after the
static KV-cache commitment, permanent tensors, computation buffers and
the predictor allocations. The per-GPU VRAM window of a device is derived
from the ONE global ranking by filtering it with the device's ownership
(section 8.2): the device's budget is filled with the highest-ranked
experts the device executes, in global rank order. The mapping from the
global ranking to the per-GPU windows is precisely defined BEFORE the
UERM implementation (clarification 4): it is sections 8.1-8.3, with the
N1 evaluation of section 8.4.

No peer-to-peer. GPU peer-to-peer transfer is not assumed. An expert
weight lives on exactly one device: its owning device. There is no
cross-device movement of expert weights in this design; the shared RAM
population (section 8.3) is the exchange point between the devices. A
memory limitation of one GPU never suspends the others (section 8.5):
the reconciliation is per device, per expert, at schedule time.

Per-layer concurrency on multi-GPU (D11). Within a layer, the VRAM-window
experts execute on the owning GPU while the RAM-window experts execute on
the CPU (section 14): the CPU is not partitioned by device ownership - it
executes the RAM-window units of every layer, on every device. On the
two-GPU reference hardware, GPU A executes the VRAM-window units of the
layers assigned to A, and GPU B does the same for its layers; the CPU
group of each layer overlaps with the GPU group of the same layer
(`T_layer = max(T_CPU, T_GPU) + sync`). Per-GPU layer ownership is
examined as part of the step 5 concurrency work (D11): the layer-to-device
assignment is the standard one, and the engine measures whether the
overlap is bandwidth-bound on the shared PCIe/host-memory links (section
14, hardware-supported concurrency).

Future KVEX integration must remain transparent. The previous
experimental KVEX infrastructure includes an alternative layer-
distribution mechanism oriented toward balancing KV-cache occupancy
across multiple GPUs. The first implementation neither integrates nor
depends on that mechanism, nor on the previous experimental KVEX memory
pool, dynamic KV-cache or host-attention components (section 11); the
integration is evaluated separately, after the new engine is completed and
validated.

------------------------------------------------------------------------
## 14. Per-layer concurrent execution, CUDA stream and event
## synchronization, progressive computation, overlap with transfers

Independent execution paths. Four independent execution paths are
maintained, each on its own resources:

- FLOW 2 (SSD -> RAM): the SSD worker thread (section 6); no GPU stream;
  storage I/O and RAM delivery only;
- FLOW 1 (RAM -> VRAM): the engine's copy stream per device (a raw CUDA
  stream on the device context, low priority); H2D transfers only;
- main-model GPU computation: the existing backend compute stream
  (graph execution, the standard llama.cpp path);
- Head 184 prediction: its own stream per device, as established in
  section 10 (bounded async job queue, independent of the decode loop).

No fixed number of streams is imposed beyond these actual functions: a
stream transports one kind of work, and the count scales with the device
count (section 13), not with a design constant. An operation waits
exclusively for its actual computational or data dependencies, expressed
as CUDA stream events; no operation waits for a subsequent graph node,
layer or token to observe its completion. All concurrency the hardware
supports is exploited (independent streams, independent devices, section
9); no unnecessary synchronization is introduced.

DMA submission and completion. DMA submission and completion handling
are not tied to any graph hook. UERM schedules a promotion when the
expert's window membership on its device is VRAM and its physical state
is not (section 7.5); FLOW 1 then runs the transfer protocol of section
2: it reserves the destination slot (RESERVED_DESTINATION, section 5),
enqueues the H2D of the residency-map entry and of the expert weights
on the copy stream, and records a CUDA event on the copy stream right
after it (cudaEventRecord). Completion handling is event-driven, not
poll-driven and not graph-driven: a host callback (cudaLaunchHostFunc on
the copy stream, after the event) runs when the DMA completes and
performs, through the UERM controller API (section 4), the destination
re-validation and the publication: a checksum readback of the slot, then
notify_transferred - on match the VRAM state is published, the RAM
transfer reference is released and the RAM allocation returns to the
free list (steady state holds exactly one valid copy, section 5); on
mismatch the TRANSFER_FAILED rollback runs (section 2, step 6). None of
these depends on reaching a subsequent graph node, layer or token. The
callback runs on the CUDA host thread pool, performs only the short
atomic state transitions of section 4 and defers any heavy work to the
scheduler thread. No busy-waiting and no CPU polling: the backend event
API has no non-blocking query (ggml-backend.h:129-133 exposes record /
synchronize / wait only; the CUDA implementation is cudaEventRecord /
cudaEventSynchronize / cudaStreamWaitEvent, ggml-cuda.cu:5090-5101,
6307-6310), so completion is learned by the host callback (no CPU
involvement until it fires) and stream-to-stream dependencies by
cudaStreamWaitEvent (no CPU involvement at all). The ggml backend API is
not modified: the engine's own streams and events are raw CUDA resources
on the device context of the backend buffer (standard CUDA
infrastructure, section 11 scope).

Fine-grained router synchronization. Waiting for the actual router
selection is a mandatory computational dependency: the MoE region of a
layer cannot be planned without the selection. Synchronizing the entire
GPU backend is not mandatory. The fine-grained mechanism, using the
standard backend event API:

    1. the router runs in-graph as today (unmodified, spec section 7);
    2. at the fill point of the layer (the S2 fill op,
       llama-graph.cpp:2585-2603), the selection tensor is read
       asynchronously: ggml_backend_tensor_get_async(backend, sel, ids)
    3. a backend event is recorded on the compute backend right after
       the D2H (ggml_backend_event_record, ggml-backend.h:131);
    4. the CPU waits exclusively for that event
       (ggml_backend_event_synchronize, ggml-backend.h:132): it blocks
       only until the selection copy completes, not until every piece of
       work on the backend completes;
    5. independent operations continue in the meantime: transfers on the
       copy stream, predictor work on its stream, and work on other
       devices are not waited on by this synchronization.

This replaces the existing S2 pattern (async D2H followed by a full
ggml_backend_synchronize, llama-moe-cache.cpp:649-650). Backend-wide
synchronization is retained only where a concrete implementation
constraint makes it unavoidable: a backend whose device does not
advertise event support (the events flag of the device interface,
ggml-backend.h:160-161, absent for example on the CPU backend) falls
back to the full backend sync for the sel read. That constraint is
documented here and in section 21, not treated as an architectural
requirement. The CPU wait for the router result itself is unavoidable
(the host must know the selection to plan residency); the fine-grained
event wait is the narrowest form of that wait the backend API allows.

Per-layer concurrent execution and the A/B unit mechanism. The planner
(section 18.3) starts from the execution partition returned by
observe_routing (section 4): each selected unit is GPU (its expert is
VRAM-resident on the owning device), CPU (its expert is RAM-resident)
or MISSING (its expert is not in RAM: a mandatory FLOW 2 load was
enqueued and the unit waits for the load). The two resident groups start
concurrently (D11): the GPU group, the units whose experts are
VRAM-resident, on the compute stream; and the CPU group, the units
whose experts are RAM-resident, on the CPU thread pool. The MISSING
units join the CPU group as their loads complete (the planner event of
section 18.3). The A group is the set of units ready at the
layer start (the GPU group plus the CPU group); the B groups are the
arriving MISSING units, batched per arrival cluster. There is no fixed
round count and no bound on the number of groups: a group is launched
only when at least one of its units is ready, and the layer completes
when its last required unit has been computed. The synchronization
barrier is at the actual dependency point - before the combine, not
before the expert computation (spec section 4).

The implementation mechanism, compatible with GGML's graph construction
and execution model:

- the MoE region of each layer is decomposed at graph construction into
  per-unit subgraphs and one combine subgraph. A unit is a (rank, token)
  pair of the router selection (for decode, one token: one unit per
  rank, n_expert_used units per layer). The unit subgraph contains the
  complete expert FFN of the expert selected for that unit: gate/up
  matmul, activation, the intermediate elementwise operations (down bias
  add, per-expert norm, routing weight scale - the full tail of
  llama-graph.cpp:2501-2520, whatever the architecture applies) and the
  down matmul, with the routing coefficients applied. It reads the expert
  weights through the on-device residency lookup (the S2 pattern:
  get_rows over the per-layer VRAM slot pool with the device residency
  map, llama-graph.cpp:2585-2603) and writes the complete result into
  the unit's slice of the layer's result buffer - the same tensor and
  shape as the standard graph's experts tensor ([n_embd, n_expert_used,
  n_tokens], llama-graph.cpp:2492), so no extra result buffer is
  introduced;
- the combine subgraph is the original per-slot views plus the sequential
  add chain in rank order (llama-graph.cpp:2533-2546), reading the result
  buffer; it is static and runs once, after the last unit;
- the unit subgraphs are static per layer: built once at graph
  construction and reused on every step. The dynamic part (which expert
  each unit needs, where its weights live) is resolved on-device through
  the router output and the residency map; no graph is rebuilt per step
  or per arrival, and the complete graph is never rebuilt. The
  per-expert kernel-launch overhead is the op count of the FFN chain per
  unit (a handful of kernels) and is amortized by grouping: ready units
  are batched into one cgraph per launch (the A group at layer start,
  each B group as arrivals cluster). There are no empty launches: a
  group is launched only when at least one of its units is ready.

When every selected expert is already VRAM-resident on its owning
device, the partition is all GPU: the A group is the entire unit set
and the B phase is empty - the original efficient grouped computation
path is preserved without any B operations (the units are computed as
one group on the compute stream, the combine runs, done - numerically
and structurally the standard graph's MoE region). The mixed case (spec
section 4) is the concurrent one: the GPU group and the CPU group start
together and are joined only at the combine barrier.

Why the numerics are unchanged. Each expert's output depends only on its
weights and the layer input; the matmul kernels are per-expert
independent (no cross-expert reduction inside the kernel - the reduction
is the graph-level add chain, llama-graph.cpp:2533-2546). A unit's slice
is produced by exactly one subgraph with the same weights, the same
input and the same op sequence as the standard graph, and the add chain
order is the rank order in both. Per-layer concurrent execution changes
only when each unit is computed, never what is computed in what order (spec
section 4: preserve the original reduction order). Each expert produces
its complete result in its original router-order output position (its
unit's slice); no intermediate or final result belonging to another
expert is ever overwritten (each unit writes only its own slice; a unit
whose expert was already computed for an earlier unit of the same layer
copies the existing slice instead of recomputing). Bit-identical GPU
equivalence with the standard graph is the validation objective of
section 20.1, not an assumed result; where the CPU execution of
RAM-resident units participates, backend arithmetic differs and
section 20's tolerances apply.

Independent buffer protection and immediate release. The RAM and VRAM
allocation lifetimes are independent, and each allocation is protected
by the reference counts of section 5 (reservation, transfer, compute,
execution). The reservation reference holds the allocation during a
FLOW 2 read (section 6). For a promotion: the source RAM allocation
holds the transfer reference for the whole DMA (section 5) and it is
released immediately at the transfer completion (G5, section 2 step 6)
- the protection never extends past the transfer, and no host reference
is kept after the DMA. The VRAM slot is protected by the compute
reference from the moment the unit is planned (G2) until the last
operation using its weights completes (G8), and the reference is
released immediately. For CPU execution: the RAM allocation is
protected by the compute reference until the complete CPU unit
computation finishes (and the result transfer is enqueued), then
released immediately (G9). A MISSING unit holds the execution reference
from observe_routing until its load completes (G2). Releasing a
reference makes an allocation eligible for release (tail release or
demotion); it does not remove the expert from the population or the
window (sections 5, 7.4). No reference release is deferred to the next
layer or token: every release happens at the completion point of the
operation that held it.

Deferred promotion. The mechanism does not require all selected experts
to coexist in VRAM. When the device budget cannot accommodate a window
member even after the demotions of section 7.4 (every demotion
candidate is protected by an in-flight transfer or an active compute
reference), the promotion is deferred (G7, section 18.5): the expert
keeps executing from RAM on the CPU (G9), the promotion stays in the
pending queue, and it is retried at the next release event
(release_computation / notify_transferred, section 4). The deferral is
defined
behavior, not a failure; it is measured (invariant 8, section 2). The
per-unit completion events (G8) release each expert's compute reference
as soon as its own last op finishes, so a later promotion or demotion of
the same expert can proceed without waiting for the whole layer. When
the budget accommodates only one expert, plus the necessary computation
buffers, the same sequence runs sequentially, one unit at a time. No
circular waits: FLOW 2 never waits for VRAM (a load proceeds into RAM
independently of the VRAM state), VRAM release never waits for FLOW 2 (a
demotion release touches only VRAM references, section 2), and the RAM
allocations are reference-counted (section 5) so a pending load, a
pending DMA and a pending compute can coexist on the same expert without
deadlock, including at the capacity floor (section 11).

CPU execution of RAM-resident units. CPU execution is a normal path of
the mechanism, not an emergency fallback: whenever the partition of a
unit is CPU (its expert is RAM-resident, outside the VRAM window of its
device) or its expert has just finished a mandatory load (the MISSING
units of section 18.3), the unit runs on the CPU from the RAM allocation
(G9). The standard GGML CPU backend computes the complete unit subgraph
directly from the RAM allocation (the original quantized bytes,
section 12), reusing the compatible quantized kernels (per-format
compatibility, section 21). The required transfers are the small layer
input (D2H) and the unit result (H2D into the GPU result buffer,
consumed by the combine); both are stream-ordered with events as in G9.
The CPU units run concurrently with the GPU group (D11): the partition
is fixed at the layer start (observe_routing), so a promotion of a
selected expert that completes mid-layer takes effect from the next
token (the current token runs on the CPU - trace I, section 18.12), and
the two groups are joined only at the combine barrier (spec section 4).
Mixed CPU and GPU execution within one layer is the intended behavior
where the routing spans both windows (the unit is the decision unit; a
memory limitation of one GPU does not suspend the others, section 13).
The router selection, the original weights, the routing coefficients and
the final reduction order are preserved (the unit's slice and the combine
are unchanged). Genuine backend or quantization incompatibilities (a
quantization without a supported CPU kernel path, an op without a CPU
implementation) are documented (section 21) rather than silently routed.

Hardware-supported concurrency. The independent operations below execute
concurrently across the available hardware: SSD reads (FLOW 2 worker),
RAM-to-VRAM DMA transfers (the per-device copy streams), GPU
computation (compute streams), CPU expert computation (CPU threads of the
CPU backend) and predictor execution (section 10, its own stream). The
synchronization and ownership state is device-specific and independent
(sections 5, 13); no cross-device barriers are introduced; GPU
peer-to-peer support is not assumed (the shared RAM cache is the exchange
point, section 13); and the design does not assume that simultaneous
operations achieve their respective maximum theoretical bandwidths - the
shared PCIe link, the host-memory bandwidth and the actual topology bound
the achievable overlap, which is why no unconditional latency guarantee
is made (below).

CUDA graph compatibility. CUDA graph functionality is preserved wherever
technically compatible; no MoE operation is categorically excluded from
graph capture. The capture decision is per graph in the backend
(ggml-cuda.cu:2872-2919), so the handling is per MoE region:

- the all-resident path is capture-compatible. When the expert set of a
  layer is fully resident, any selection is satisfied by the on-device
  residency lookup (get_rows over the device residency map, the S2
  pattern without the fill op) and the whole region is static dataflow:
  no host plan is needed, no fill op is in the graph, and the graph
  captures as the standard llama.cpp graphs do. The residency map is a
  device buffer that the engine updates by H2D on the copy stream only
  when a residency change occurs, with a compute-stream event wait
  enqueued before the graph launch when the map changed; such a change
  triggers a graph rebuild as any other graph-shape change does.
- the host-driven fill op is not capture-safe and remains excluded: the
  backend disables capture of a graph containing a MOE_FILL node because
  the fill handler re-reads the live router output and cache state on the
  CPU every step (ggml-cuda.cu:2905-2912). That is a genuine
  implementation constraint of the host-driven path, documented here; it
  is not an architectural requirement on the engine.
- the unit execution path (dynamic unit order, DMA events, CPU
  completion handling) is inherently host-driven and runs outside
  captured graphs; while the per-layer execution path is active for a
  layer, the graphs of that layer are not captured.
- non-MoE graph execution is unaffected: the capture decision walks the
  nodes of the graph being captured; graphs without a host-driven MoE
  region capture exactly as today (no regression in non-MoE execution).

The unavoidable limitation is therefore narrow: capture is preserved for
the all-resident steady state (the common case once the working set of
the generated sequence fits in VRAM) and suspended only while a layer
runs the host-driven unit execution path. Both are flag-guarded and
documented (section 21).

Performance and numerical correctness. No unconditional guarantee is
derived from a simplified transfer-overlap latency formula: the actual
overlap depends on the hardware capabilities (PCIe generation, copy-engine
count), the memory-bandwidth contention between concurrent transfers and
computation, the readiness of the experts (the FLOW 2 hit pattern) and
the scheduling overhead (unit grouping, combine enqueue). The performance
improvement of the per-layer execution mechanism is established by the
implementation measurements of section 20, not assumed. Bit-identical
GPU numerical equivalence between the standard graph and the unit
execution is the validation objective of section 20.1 (the per-expert
independence and the preserved reduction order are the argument; the
measurement is the proof). For mixed CPU and GPU execution, where the
backend arithmetic differs (different accumulation types, different kernel
variants), the appropriate numerical tolerances of section 20 apply. No
configuration, scheduling choice or optimization in this section
sacrifices inference correctness for additional concurrency: the
correctness constraints (complete expert FFN, the unit slices, the
reduction order, the reference lifetimes) are invariants of the mechanism,
not tunables.

First-implementation scope. Per the architectural decision of section 11:
the mechanism uses the standard llama.cpp, GGML and CUDA infrastructure -
the backend compute stream and the backend event API
(ggml-backend.h:126-133), the raw CUDA streams and events on the device
context for the engine's own copy path, and the standard graph
construction of llama-graph.cpp. No dependency on the previous
experimental KVEX memory pool, the dynamic KV-cache or other unfinished
KVEX components is introduced; the KV cache stays statically allocated
with the supported quantization options (section 11). Future KVEX
infrastructure integration remains transparent to this section: the
streams, events and subgraph mechanism do not assume any KVEX allocation
substrate.

Implementation pseudocode:

    # G1: fine-grained router-result synchronization (layer fill point)

    at the fill point of layer il (S2 fill op, llama-graph.cpp:2585-2603):
        ggml_backend_tensor_get_async(backend, sel, ids)
        ggml_backend_event_record(evt_sel, backend)
        ggml_backend_event_synchronize(evt_sel)
            # CPU blocks only until the selection D2H completes, not on
            # the whole backend
            # fallback on devices without event support
            # (ggml-backend.h:160-161): the full backend sync - the only
            # backend-wide sync, documented in section 21
        required = the (rank, token) units of ids, with their experts

    # G2: per-layer execution partition (observe_routing, section 4)

        partition = observe_routing(il, token_pos, seq, ids)
            # GPU: the expert is VRAM-resident on the owning device
            # CPU: the expert is RAM-resident
            # MISSING: the expert is not in RAM; the execution reference
            # is taken and a coalesced P0 load is enqueued (18.2)
        # the partition is fixed for the current token; a mid-layer
        # promotion of a selected expert takes effect from the next
        # token (18.3, trace I)

    # G3: per-layer concurrent execution (D11, the A/B unit mechanism)

        A group, GPU: take the compute reference of each selected
            VRAM-resident expert (protects it from demotion during the
            layer, section 7.4); launch its unit subgraphs on the
            compute stream, grouped into one cgraph per launch
        A group, CPU: take the compute reference of each selected
            RAM-resident expert; launch its unit subgraphs on the
            CPU thread pool
            # the two groups start together; no barrier between them
        B groups: when a MISSING unit's load completes (the planner
            event of section 18.3): take the compute reference and
            launch the unit on the CPU thread pool, batched per
            arrival cluster
            # no fixed round count, no empty launches; a unit is
            # launched exactly once, when ready
        when the set of not-yet-enqueued units becomes empty:
            enqueue the combine (G10)
            # the barrier is at the actual dependency point: before the
            # combine, not before the expert computation (spec 4)

    # G4: promotion DMA (the FLOW 1 protocol, section 2)

        on a scheduled promotion of e on d (UERM, section 7.5):
            reserve the slot s of e (RESERVED_DESTINATION, section 5)
            phys[e] = TRANSFERRING
            refs[e].transfer += 1
            on the copy stream: H2D the residency-map entry (e -> s),
            then H2D the weights of e from its RAM allocation into s
            cudaEventRecord(evt_dma, copy_stream)
            cudaLaunchHostFunc(copy_stream, on_dma_complete, e)
                # no polling; no dependence on any graph node
            on the compute stream, before the units of e:
            cudaStreamWaitEvent(compute_stream, evt_dma)
                # the units of e start the moment the DMA finishes, even
                # before the CPU processes the completion

    # G5: transfer completion (checksum readback, publish or roll back)

        on_dma_complete(e):   # runs on the CUDA host thread
            on the copy stream: D2H readback of s (overlapped with
            compute), then compare the checksum with record[e].checksum
            match: notify_transferred(e, d, ok = true)   # section 4
                # the VRAM state is published, the transfer reference is
                # released, the RAM allocation returns to the free list
                # (exactly one valid copy, section 5), FLOW 2 is
                # notified that the buffer is reusable
            mismatch: the TRANSFER_FAILED rollback (section 2, step 6)
                # the slot is freed, the physical state stays RAM, the
                # RAM copy is re-validated (re-loaded if corrupt), the
                # failure is logged (invariant 8); the unit of e for the
                # current token runs on the CPU
            # short atomic transitions only (section 4); heavy work is
            # deferred to the scheduler thread

    # G6: demotion release (boundary crossing, section 2)

        on a scheduled demotion of e on d (UERM, section 7.4):
            when refs[e].compute == 0 and no in-flight DMA on s:
                on the copy stream: H2D the residency-map entry
                (e -> -1), then cudaFreeAsync(s)
                on the free completion:
                    phys[e] = SSD
                    vram_resident[d] -= e
                    cooldown[e] = current token     # 7.7
                    # the expert re-enters the RAM tail on its next
                    # mandatory load (sections 2, 5); the release never
                    # blocks compute and never waits on FLOW 2

    # G7: deferred promotion (the budget is full)

        when the budget of d cannot accommodate e even after the
        demotions (every candidate protected by an in-flight transfer or
        an active compute reference):
            e stays in the pending promotions queue
            the units of e for the current token run on the CPU (G9)
            the promotion is retried at the next release event
            (release_computation / notify_transferred, section 4)
                # defined behavior, not a failure; measured (invariant
                # 8, section 2)

    # G8: release_computation at unit completion

        for each launched unit group:
            record an event after the group on the compute stream
            host callback: release the compute reference of the experts
            used by the group, the moment their last op completes
                # the VRAM slot is release-eligible again (demotion or
                # tail release, section 7); it is not released
                # automatically
        CPU units: the compute reference is released by the thread
        completion of the unit (G9)

    # G9: CPU unit execution (RAM-resident and MISSING units)

        for a unit whose expert e is RAM-resident (or whose load has
        just completed):
            D2H the layer input (small: [n_embd, n_tokens])
            run the unit subgraph on the CPU backend with the RAM
            allocation as the weight tensor (the original quantized
            bytes, section 12; compatible kernels per section 21)
            H2D the unit result into its slice of the result buffer
            release the compute reference of e
                # the result slice is consumed by the combine on the
                # GPU; router selection, weights, routing coefficients
                # and reduction order are unchanged
        if the promotion of e is in flight (TRANSFERRING): the RAM
        source is still valid (single-copy rule, section 5) - the CPU
        unit runs from it; the promotion completes and the next token
        gets the GPU unit (trace I, 18.12)

    # G10: final result combination

        combine subgraph: per-slot views + sequential add chain in rank
        order (llama-graph.cpp:2533-2546) over the result buffer
            # the original reduction order
            # enqueued on the compute stream immediately after the last
            # required unit's work is enqueued (a GPU unit subgraph, or
            # the compute-stream wait of a CPU unit's result H2D):
            # stream order guarantees the combine runs after every unit,
            # no completion wait is needed for the combine

    Genuine GGML implementation constraints requiring further work
    (recorded in section 21):

    1. the standard graph is one cgraph per layer; the engine path
       decomposes the MoE region into per-unit subgraphs and drives them
       from the engine (a graph-builder change plus a per-layer compute
       path beside the scheduler's splits); the S2 fill op already forces
       the split boundary at the fill point (llama-graph.cpp:2596-2601),
       so the boundary exists - extending it to per-unit subgraphs is the
       work item
    2. the backend event API records only on the backend's own compute
       stream (ggml-cuda.cu:5090-5094); the cross-stream events of this
       design (copy stream -> compute stream) use raw CUDA events and
       cudaStreamWaitEvent on the device context - a backend API
       extension could absorb this but is not required
    3. the backend event API has no non-blocking query; CPU knowledge of
       completion comes from the host callback (cudaLaunchHostFunc) or a
       blocking event synchronize
    4. capture: the host-driven fill/unit path is not capture-safe
       (ggml-cuda.cu:2905-2912); the all-resident device-map path is
       capture-compatible (above)

------------------------------------------------------------------------
## 15. Relevant existing source files and functions

The reference map is organized by the engine's modules (sections 2-14).
Each entry gives the file and function, the current responsibility, and
whether the functionality is reused directly or requires modification.
Tags: [standard] = vanilla llama.cpp/GGML functionality; [branch] =
experimental modification already present in the current working tree
(the uncommitted S2 work and earlier branch changes); [missing] = does
not exist yet, new engine work (the work items are collected in
section 17). Line numbers refer to the current working tree.

FLOW 1 (VRAM residency, allocation, eviction, DMA and completion
events):

- ggml/include/ggml-backend.h: the buffer allocation API
  (ggml_backend_buft_alloc_buffer), ggml_backend_dev_host_buffer_type
  (per-device pinned host buffer), the event API
  (ggml_backend_event_new/record/wait/synchronize, 129-133).
  [standard] Reused for VRAM destination and pinned source allocation.
  The event API has no non-blocking query and records only on the
  backend's own stream (ggml-cuda.cu:5090-5094); the engine's
  cross-stream events and completion host callbacks therefore use raw
  CUDA on the device context (section 14) - [missing from the backend
  API], standard CUDA.
- ggml/src/ggml-cuda/ggml-cuda.cu: the CUDA host (pinned) buffer type
  (1401-1461, alloc_buffer 1433, cudaHostAlloc with fallback), the
  device host buffer type (5769-5772, 6320); the CUDA event
  implementation (5090-5113 record/wait, 6307-6310 synchronize); the
  backend-internal concurrent fork/join events (4813, 4906) as the
  precedent for event-based cross-stream synchronization.
  [standard] Reused directly.
- src/llama-model-loader.cpp: the async upload path (1620-1669):
  device capability check (async / host_buffer / events, 1625), pinned
  buffer allocation (1640), per-buffer event creation (1651); the
  event record after the set (1808) and the synchronize (1785, 1848).
  [standard] The closest existing precedent for FLOW 1 (pinned source
  + event synchronization); the pattern is reused, not the code.
- src/llama-moe-cache.cpp: the S2 fill() (638-682): the sel read plus
  backend-wide sync (649-650), the plan, the tensor_set_async uploads
  on the compute stream, the slot map publish. [branch] The fill point
  of section 14; requires modification: the backend-wide sync becomes
  the fine-grained event wait (G1) and the uploads move to the engine's
  copy stream with event + host-callback completion (G4, G5).
- [missing] the engine VRAM residency state (the physical states of
  section 5), the reference counts (reservation, transfer, compute,
  execution), the completion host callback (sections 5, 14): new engine
  code.

FLOW 2 (RAM allocation, residency, eviction, SSD queue and GGUF
reads):

- ggml/include/ggml-backend.h: ggml_backend_cpu_buffer_type (462).
  [standard] Reused directly for the RAM cache allocation (section 11).
- src/llama-memory.h / .cpp: llama_memory_bufs (llama-memory.h:36-47,
  alloc_buf), memory_breakdown (llama-memory.cpp:100). [standard]
  Reused for buffer bookkeeping.
- src/llama-mmap.h / .cpp: llama_file (llama-mmap.h:20-45): seek,
  read_raw, read_raw_unsafe, read_aligned_chunk, read_alignment; the
  64 MiB direct-I/O staging constant (llama-mmap.h:9-10); the Linux
  O_DIRECT path with st_blksize alignment (llama-mmap.cpp:200-207) and
  the bounded staging read (320-355), the buffered fallback
  (184-196). [standard] Reused directly for the SSD reads (section
  12). [missing] interruptible reads and the completed-byte-range
  tracking for RAM_PARTIAL resumption (sections 6, 12): the existing
  read path is synchronous and all-or-nothing; the range tracking is new
  engine code on top of llama_file.
- src/llama-model-loader.h / .cpp: llama_tensor_weight {idx, offs}
  (llama-model-loader.h:32-49, the bounds check 45-47); TENSOR_NOT_REQUIRED
  (llama-model-loader.h:65, the no-allocation path 1169-1171); the loader
  stride computation (llama-model-loader.cpp:1330-1336); the tensor
  materialization loop (llama-model-loader.cpp:1698-1844: the host buffer
  read 1754-1761, the pinned async upload 1764-1815, the direct-IO bounce
  read 1816-1839), which must not fire for the streamed tensors.
  [standard] Reused for the expert location index (section 12); the
  streamed-tensor registration (allocation skip for present tensors,
  offsets retained) is a small loader extension (section 17).
- ggml/include/gguf.h: GGUF_DEFAULT_ALIGNMENT (46); ggml/src/gguf.cpp:
  the general.alignment metadata handling (622-633), the data section
  padding (781), gguf_get_tensor_offset (1213). [standard] Reused
  directly.
- ggml/include/ggml.h: ggml_blck_size / ggml_type_size / ggml_row_size
  (767-769). [standard] Reused for the quantized region arithmetic
  (section 12).
- [missing] the FLOW 2 queue, the P0-P4 levels, the RAM_PARTIAL state
  machine, the RAM tail release implementation (sections 3, 6, 7, 11):
  new engine code.

Shared asynchronous interface and buffer ownership:

- ggml/include/ggml-backend.h: the scheduler copy callback API
  (ggml_backend_sched_set_copy_callback, 379; the type at 330) and
  ggml_backend_sched_set_tensor_backend (358): the existing
  split-boundary and per-tensor backend mechanism the S2 fill op builds
  on (llama-graph.cpp:2589, 2595). [standard] Reused directly; no
  modification.
- [missing] the UERM controller API (section 4) and the buffer
  ownership structures, the reference counts (section 5): new engine
  code; a communication contract only, no backend change.

Head 184 (native GGML graph, GGUF loading, input capture, asynchronous
execution):

- ggml/src/ggml.c: the graph construction primitives (the tensor and
  op constructors, e.g. ggml_mul_mat_id 3459, ggml_moe_fill 5744);
  ggml/include/ggml-backend.h: ggml_backend_graph_compute_async (110),
  ggml_backend_sched_new (341) and the split graph compute (362-367).
  [standard] Reused directly for the predictor graph (section 10).
- The tap capture (branch): src/llama-cparams.h:73
  (embeddings_layer_inp), src/llama-context.cpp:1200 (get), 1403
  (set), 2450 (extract_layer_inputs), the public API
  llama_set/get_embeddings_layer_inp (4376-4407),
  src/models/qwen4exp.cpp:505-508 (the per-layer t_layer_inp
  registration). [branch] Reused directly as the predictor input
  capture (section 10).
- The head 184 assets (research data, not a runtime dependency):
  expert-stream/research/data/traces/compact/heads/184_5tap_head_2M.json
  and the companion .pt (head configuration, weights, provenance);
  expert-stream/research/sim/predict_184.py and predict_184_sep5.py
  (reference predictor implementations), head_latency.py,
  verify_heads.py, dump_head.py, pred184.npz and pred184_sep5.npz
  (reference predictions, the section 20.2 validation inputs).
- [missing] the native predictor graph construction, the GGUF export of
  the head, the async job queue and slot ownership ring (section 10):
  new engine work.

Per-layer MoE computation (router, complete expert FFN, the A/B unit
mechanism, the final reduction):

- src/llama-graph.cpp: build_moe_ffn (2111, 2159): the router
  consumption, the gate/up/down matmuls via build_lora_mm_id (1671;
  call sites 2347, 2366, 2379, 2492), the architecture-specific tail
  (2501-2520: down bias add, per-expert norm, routing weight scale),
  the per-slot views and the sequential add chain (2524-2546);
  build_moe_cache_slots (2558-2619): the S2 path (2585-2604: the
  MOE_FILL op plus the on-device get_rows lookup, no host slot map
  weight read) and the legacy copy-callback path (2606-2618).
  [standard, the S2 path is branch] The per-unit subgraph
  decomposition of section 14 modifies this MoE region builder
  (section 17); the standard path is preserved when the engine is
  disabled.
- src/llama-context.cpp: sched_copy_experts (2824+): the scheduler
  copy callback, the sel read plus backend sync (2853-2854), the
  grouped expert upload (2868-2903); the callback registration (767).
  [standard, the MoE-cache branch of it is branch] The legacy fill
  path; superseded by the S2 fill op when enabled.
- ggml/src/ggml.c: ggml_moe_fill (5744-5763), the handler
  registration (5730-5742), the op string (1090);
  ggml/include/ggml.h: GGML_OP_MOE_FILL (579), the ggml_moe_fill API
  (2577-2586). [branch] The S2 fill op.
- ggml/src/ggml-cuda/ggml-cuda.cu: the MOE_FILL dispatch (2671-2672);
  ggml/src/ggml-cuda/moe-fill-thin.cu / .cuh (new files): the thin
  CUDA hook forwarding the op to the registered handler together with
  the compute stream; ggml/src/ggml-cpu/ggml-cpu.cpp:445-447: the CPU
  backend refuses MOE_FILL (supports_op false - the hook op is
  computed only by the backend that registered the handler).
  [branch]
- src/llama-moe-cache.cpp: the SLRU plan (49-187), the banks and
  groups (220-257), get_slot_map (515-526), get_experts (528-531),
  copy_experts (533-566), copy() (568-636), fill() (638-682), the
  per-instance handler registry (17-46, 701-715), memory_breakdown
  (749-760). [branch] The current branch MoE cache. The design builds
  on the S2 fill op and the bank/slot pattern (per-layer VRAM slot
  pool plus the on-device residency map, section 14); the SLRU plan is
  not reused - the engine's residency and release are the UERM window
  and tail-release policies (sections 7, 17).
- ggml/include/ggml.h + src/llama-cparams.h + include/llama.h +
  common/common.h + common/arg.cpp: the moe_fill_op flag
  (llama-cparams.h:61, llama.h:401 [EXPERIMENTAL], common.h:603,
  --moe-fill-op at arg.cpp:2808-2811). [branch]

CPU execution (RAM-resident units):

- ggml/src/ggml-cpu/ggml-cpu.c: ggml_compute_forward_mul_mat_id
  (1483-1563, the chunked path 1492), the dispatch (1885);
  ggml/src/ggml-cpu/tiled/tiled.cpp:838 (the tiled per-expert path).
  [standard] Reused directly for the CPU unit execution (section 14
  G9); per-quantization compatibility is verified per format
  (section 21), not assumed.
- ggml/include/ggml-backend.h: ggml_backend_graph_compute_async (110)
  on the CPU backend: the unit subgraph execution and the input/result
  transfers of G9. [standard]
- [missing] the unit-level CPU execution driver (the input D2H, the
  result H2D, the reference lifetimes, section 14 G9): new engine code.

Standard multi-GPU device placement and memory accounting:

- src/llama-model.cpp: the per-layer device assignment (the dev_layer
  vector, 1302), make_gpu_buft_list (1222), the tensor_split handling
  (886-905, 1360); model.tensor_split() and model.dev_layer(il) (the
  API used for example at llama-moe-cache.cpp:314, 348).
  [standard] Reused directly: the engine consumes the resulting
  placement only and does not modify it (section 13).
- ggml/include/ggml-backend.h: ggml_backend_sched (341-382) - the
  multi-backend split and pipeline execution. [standard]
- src/llama-kv-cache.cpp: the static per-stream K/V pool (the tensor
  creation 363-366: [n_embd_gqa, kv_size, n_stream] per type; the buffer
  allocation 408-413 via llama_memory_bufs::alloc_buf,
  llama-memory.cpp:73-90); the quantized KV types (type_k / type_v:
  src/llama-context.cpp:526, the validation 4174-4195; the CLI
  --cache-type-k / --cache-type-v, common/common.cpp:1784). [standard]
  The static KV cache commitment that the per-device capacity
  accounting subtracts (sections 2, 11, 13).
- [missing] the per-device expert-cache capacity accounting (the
  available capacity from the actual device commitments, sections 2,
  11, 13): new engine code.

Historical references (listed for traceability; per the section 11
decision they are not dependencies of the first implementation):

- src/kvex/kv_stream_manager.cu: the CUDA-direct transport and pinned
  allocation pattern of the previous experimental KVEX
  infrastructure. [historical] The engine uses the standard backend
  plus raw CUDA infrastructure instead (sections 11, 14).
- The KVEX remnants in src/llama-kv-cache.cpp (the kv_host_attn init
  and type validation 234-246, the host-KV cache registration 415-440,
  the dense raw pool 447-554, the materialized buffer 556-605, the
  on-demand grow 704-744, the kvex_ring_size override of the standard
  pool size 363) and the GGML_OP_KV_HOST_ATTN(_FILL) ops
  (ggml-cuda.cu:2895-2903, 6229-6231): the previous experimental
  dynamic KV cache. [historical] Not used by the first implementation.

Branch change set (uncommitted, for traceability): the working tree
differs from HEAD 90efe9052 in: common/arg.cpp, common/common.cpp,
common/common.h, common/speculative.cpp; ggml/include/ggml.h,
ggml/src/ggml.c, ggml/src/ggml-cpu/ggml-cpu.cpp,
ggml/src/ggml-cuda/ggml-cuda.cu; ggml/src/ggml-cuda/moe-fill-thin.cu
and .cuh (new); include/llama.h; src/llama-context.cpp,
src/llama-cparams.h, src/llama-graph.cpp, src/llama-moe-cache.cpp and
.h, src/models/qwen4exp.cpp. The S2 fill op and the MoE cache
extensions are the branch components the design builds on; the KVEX
pool, the dynamic KV cache, the compression and the host attention are
not dependencies of the first implementation (section 11).

------------------------------------------------------------------------
## 16. Components that can be reused

This section is an inventory of the existing components the engine reuses,
classified per reuse strategy. It does not redesign FLOW 1, FLOW 2, the
predictor or the computation pipeline.

Reuse categories:

- A (direct reuse): the existing implementation is used without
  modification; it already satisfies the requirement.
- B (backward-compatible extension): the component is extended; the new
  behavior is gated by the KVEX MoE configuration parameters, and the
  original behavior is unchanged for configurations that do not enable
  the engine.
- C (alternative implementation): a separate KVEX-specific path is
  implemented; it reuses existing internal functions, data structures and
  kernels where appropriate; it is active only through explicit optional
  configuration parameters.

Backward compatibility (project-wide requirement): when no new KVEX MoE
parameter is specified, llama.cpp retains its original behavior: the
original model loading and initialization, the original inference
computation and numerics, the original GGML and CUDA kernel selection,
the original memory allocation and residency, the original CPU and
multi-GPU execution, the original KV-cache configuration and supported
quantization, the original public interfaces and command-line behavior,
and the original performance without avoidable KVEX-related overhead.
Disabling the engine must not create worker threads, CUDA streams,
events, prediction graphs or additional memory allocations, and no
KVEX-specific synchronization or processing may enter the disabled
execution path.

Opt-in configuration: the engine is disabled by default and requires an
explicit engine-enable parameter (the CLI work item of section 17); it is
never activated implicitly because a model is MoE or compatible with the
streaming engine. The predictor (Head 184) is a sub-option with its own
parameter, dependent on the engine; without it, FLOW 2 operates with the
mandatory P0 demand level only. Per-layer concurrent execution (the
A/B unit mechanism) is part of the core engine mechanism, not an
independent switch. The
existing llama.cpp configuration semantics are preserved; the existing
branch parameters keep their meaning (--moe-cache-mib / moe_cache_size,
--moe-fill-op), and the parameters introduced by the design (--moe-ram-cap,
section 11; the engine enable and the predictor enable, section 17) are
additive and default to off.

Component classification:

1. The MoE cache banks and slot maps (llama-moe-cache.cpp). B.
   The per-layer bank storage and the on-device slot map publication are
   reused as the VRAM residency storage of section 14; the engine adds
   the section 5 residency state per slot and the UERM window and
   tail-release policies (section 7) in place of the SLRU plan on the
   engine path. Compatibility:
   the cache is itself an optional feature (moe_cache_size); the engine
   state machine is active only when the engine is enabled; the disabled
   path is unchanged.
2. GGML_OP_MOE_FILL and its hooks (ggml_moe_fill, ggml.c:5744-5763,
   moe-fill-thin.cu, the per-instance handler registry,
   llama-moe-cache.cpp:17-46, 701-715, --moe-fill-op). B. The op, the
   thin CUDA hook and the handler registry are kept; the fill handler is
   extended with the fine-grained event wait and the copy-stream
   completion of section 14 (G1, G4-G5). Compatibility: the op enters
   the graph only when the engine is enabled; the existing MOE_FILL
   capture exclusion (ggml-cuda.cu:2905-2912) is unchanged and affects
   only the enabled path.
3. Router selection acquisition (the sel D2H read:
   llama-moe-cache.cpp:649-650, llama-context.cpp:2853-2854). B. The
   async D2H read (ggml_backend_tensor_get_async) is reused as-is; the
   full backend synchronize that follows it is replaced on the engine
   path by the fine-grained event synchronization (event record plus
   synchronize: the CPU blocks only until the selection copy completes),
   with the full backend sync retained as the documented fallback for
   devices without the events flag (ggml-backend.h:160-161).
   Compatibility: the legacy copy-callback path keeps the full sync
   as-is.
4. build_moe_ffn and the original expert computation (llama-graph.cpp:
   2111, 2159-2556; the mul_mat_id kernels and their dispatch). A. The
   original grouped path (router consumption, the per-expert
   lora_mm_id matmuls, the per-slot views, the sequential add chain, the
   architecture-specific tail) and the mul_mat_id kernels are used
   without modification and remain the default path; the engine reuses
   the same path as the efficient computation when all selected experts
   are VRAM-resident (no B group, section 14). The per-unit subgraphs
   of section 14 (G3) are new engine code that reuses the same
   per-expert FFN builders and kernels; the B groups launch only when
   at least one of their units is ready, so no empty launches occur and
   the kernels require no skip guard.
   Compatibility: no modification of the original graph builder, kernels
   or dispatch; the all-resident steady state runs the original
   grouped computation without per-layer execution overhead.
5. llama_file and the GGUF loading metadata (llama-mmap.{h,cpp},
   llama_tensor_weight, the gguf offsets and alignment, gguf.cpp). A,
   with one B element. Reused unmodified for the FLOW 2 SSD reads and
   the exact quantized expert placement (section 12): seek plus
   read_raw supports RAM_PARTIAL resumption from the completed byte
   offset;
   the completed-range tracking is engine-side state, not a llama_file
   change. The streamed-tensor registration (allocation skip for present
   expert tensors, the llama_tensor_weight offsets retained) is a
   backward-compatible loader extension (B, section 17), active only
   when the engine is enabled. Compatibility: the standard loading path
   is unchanged; expert tensors become TENSOR_NOT_REQUIRED only under
   the engine flag.
6. The activation capture mechanism (embeddings_layer_inp / t_layer_inp:
   llama-cparams.h:73, llama-context.cpp:1200, 1403, 2450,
   qwen4exp.cpp:505-508). A. Reused unmodified as the predictor input
   capture (section 10); it is per-layer opt-in and costs nothing when
   no capture is enabled (the bool vector defaults to false). The
   predictor graph, the slot ring and the job queue are new engine code
   that does not modify the capture. Compatibility: capture is enabled
   only by explicit per-layer configuration.
7. The GGML CPU and CUDA backends. A. No backend modification: the
   standard buffers, compute and op support are reused; the CPU
   mul_mat_id forward (ggml-cpu.c) is reused as-is for the CPU unit
   execution (section 14 G9); the CPU backend's refusal of MOE_FILL as a
   hook op
   (ggml-cpu.cpp:445-447) is unchanged. The engine's cross-stream
   synchronization uses raw CUDA on the device context (section 14) -
   engine-side code, not a backend change. Compatibility: the original
   kernel selection and dispatch are unchanged.
8. The GGML and CUDA stream/event facilities (the backend event API,
   ggml-backend.h:129-133; the CUDA event implementation, ggml-cuda.cu;
   the async-upload event pattern, llama-model-loader.cpp:1620-1669,
   1806-1808). A for the API, C for the engine-owned streams. The
   backend event record/synchronize is reused for the fine-grained
   router synchronization (G1); the engine's own copy stream, the DMA
   completion events and the cudaLaunchHostFunc completion callback
   (G4-G5) are new engine infrastructure on standard CUDA. Compatibility:
   no backend modification; no event or stream is created in the
   disabled path.
9. The standard GGML memory allocators (ggml_backend_buft_alloc_buffer,
   the CPU buffer type, the CUDA host/pinned buffer type with CPU
   fallback, ggml-cuda.cu:1401-1461). A. Reused unmodified for the
   on-demand per-expert allocation (section 11), the pinned DMA sources
   and the predictor buffers. Compatibility: the allocations are created
   lazily only when the engine is enabled; the allocators are unchanged.
10. GGUF support for native Head 184 execution (the standard GGUF
    loading path, the ggml graph construction). A for the loading, C for
    the predictor graph. The head weights are loaded through the
    standard GGUF mechanism; the GGUF export of the research assets is a
    new offline tool, not a runtime change. The predictor graph
    construction, the slot-ownership ring and the async job queue are
    new engine code (section 10). Compatibility: the standard GGUF
    loading is unchanged; the predictor is enabled only by its explicit
    parameter.
11. The standard llama.cpp multi-GPU device placement (dev_layer,
    tensor_split, make_gpu_buft_list, the multi-backend scheduler:
    llama-model.cpp, ggml-backend.h:341-382). A. Reused unmodified; the
    engine consumes the resulting per-layer device assignment, does not
    modify it, and adds no distribution, balancing or migration
    (section 13). Compatibility: the placement and accounting semantics
    are unchanged.
12. The existing static and quantized KV-cache management
    (llama-kv-cache.cpp: the pool 363-366, 408-413; llama-memory.cpp:
    73-90; type_k / type_v). A. Retained unmodified: the static
    allocation, the supported quantization, the standard behavior. The
    per-device capacity accounting (sections 2, 11, 13) reads the
    committed KV-cache size; it does not modify the KV cache. The
    experimental KVEX KV-cache remnants are not used (section 11).

Preservation of the performance-critical original code:

- The GGML CUDA kernels and the mul_mat_id dispatch are not modified;
  the engine path reuses the existing kernels through the per-unit
  subgraphs and launches only ready units (item 4).
- Backend synchronization: the default path keeps its existing
  synchronization exactly; the fine-grained event synchronization exists
  only inside the engine fill (item 3).
- CUDA graph capture: the default capture behavior is unchanged; the
  MOE_FILL exclusion and the host-driven unit path affect only
  the enabled engine (section 14).
- Graph construction, memory allocation and model loading are unchanged
  when the engine is disabled; the per-unit subgraph construction and
  the streamed-tensor registration are active only when the engine is
  enabled.
- When all selected experts of a layer are already VRAM-resident, the
  enabled engine also keeps an efficient path: the original grouped
  computation without B groups or unit-launch overhead (section 14).

Compatibility validation (acceptance, section 20): llama.cpp must be
run with no new KVEX MoE parameters, and the inference outputs compared
against the original reference implementation; the model-loading
behavior, the CPU and GPU memory allocations and the standard
llama.cpp options must be checked; it must be verified that no KVEX
worker resources (threads, streams, events, graphs, allocations) are
initialized when the engine is disabled; the performance must be
measured to detect unintended regressions. A backward-compatibility
regression is an implementation defect, not an acceptable consequence of
introducing the engine.

Scope: per the section 11 decision, the first implementation uses the
standard llama.cpp, GGML and CUDA infrastructure; it does not depend on
the previous experimental KVEX memory pool or the dynamic KV-cache
implementation. The future integration with the experimental KVEX
infrastructure must remain transparent to the MoE module: the engine
depends only on the resulting per-layer device assignment and the
committed sizes.

------------------------------------------------------------------------
## 17. Components requiring replacement or modification

This section is the definitive source-change inventory of the approved
architecture (sections 2-16). It identifies the modifications; it does not
implement them, redesign the architecture or introduce new algorithms.
Line numbers refer to the current working tree. Verified existing code is
cited with file and line; functionality to be developed is marked as new.

Classifications:

- A (backward-compatible extension): existing code is extended without
  changing its original behavior.
- B (alternative implementation): a separate, explicitly enabled path is
  necessary to preserve the original behavior or performance.
- C (new component): functionality not currently provided by the existing
  infrastructure.

Global gating and backward compatibility:

- `--moe-stream` is the single principal option enabling the streaming
  engine. Without it, the original llama.cpp execution path is fully
  preserved: no engine objects, worker threads, CUDA streams, events,
  prediction graphs or allocations are created, and no KVEX-specific
  synchronization enters any path.
- The experimental S2 behavior already in the working tree
  (`--moe-cache-mib` / moe_cache_size, `--moe-fill-op`,
  llama_moe_cache, GGML_OP_MOE_FILL) is branch functionality, not the
  upstream llama.cpp default. The engine builds on it and does not
  change its meaning: `--moe-cache-mib` alone, without `--moe-stream`,
  keeps running S2 exactly as today.
- The obsolete `--moe-wait-rounds` option (fixed K B rounds) is removed
  from the design; it was never introduced in the code tree.
- Additional options configure genuinely optional features only:
  `--moe-predict` (the Head 184 predictor, dependent on `--moe-stream`)
  and `--moe-ram-cap <bytes>` (the static RAM cap of section 11, default
  unset). No complicated flag combination is required to enable the
  complete approved architecture.
- Kernel policy (reevaluation of the original proposal): the earlier
  plan to modify the mul_mat_id kernels (mmvq_mmid / mmq / mmf paths)
  with a negative-ID skip guard served the obsolete fixed-round pipeline
  and is withdrawn. The approved per-layer execution mechanism
  (section 14 G3) launches each unit only when it is ready, so no
  placeholder ids, skip guard or kernel modification is required. The
  original
  mul_mat_id kernels and their dispatch are used unmodified on both the
  default path and the engine path (the per-unit FFN tails).

Genuine GGML implementation constraints (recorded in section 14,
absorbed here as concrete work items):

1. The standard graph is one cgraph per layer; the engine path
   decomposes the MoE region into per-unit subgraphs driven from the
   engine (item 5.2/5.4). The S2 fill op already forces the split
   boundary at the fill point (llama-graph.cpp:2585-2603); extending it
   to per-unit subgraphs is the work item.
2. The backend event API records only on the backend's own compute
   stream (ggml-cuda.cu:5090-5094); the cross-stream events (copy
   stream -> compute stream) use raw CUDA events and
   cudaStreamWaitEvent on the device context (item 1.4).
3. The backend event API has no non-blocking query; CPU knowledge of
   completion comes from the host callback (cudaLaunchHostFunc) or a
   blocking event synchronize (items 1.4, 5.1).
4. The host-driven fill/unit path is not capture-safe
   (ggml-cuda.cu:2905-2912); the all-resident device-map path is
   capture-compatible (item 6.2).

Module ownership (invariants): UERM is the single owner of the policy
state (scores, ranking, windows, logical residency, section 4); FLOW 1
never makes residency decisions (it transfers exactly what UERM has
placed in the windows) and never manages RAM allocations; FLOW 2 never
manages VRAM allocations or GPU kernel execution; the flows and the
execution planner communicate exclusively through the UERM controller
API (section 4); Head 184 provides prediction information
(update_predictions) without controlling model routing; the planner
coordinates unit execution without owning the RAM or VRAM resources.
These are logical module boundaries in the engine sources (new sources
under src/), not six independent libraries.

Module 1: FLOW 1 (VRAM manager)

1.1 Per-device residency state and ownership. C. New engine sources
under src/. Extends the existing per-layer bank / slot-map storage
(llama-moe-cache.cpp:220-257, the group/bank setup 308-345): each slot
gains the section 2 slot state (EMPTY / RESERVED_DESTINATION /
TRANSFERRING / VRAM), the reference counts (reservation, transfer,
compute, execution, section 5) and the on-device residency-map entry;
the state and the capacity are per device (section 13). Flag: --moe-stream. Preserved: the existing
moe_cache_size cache (S2) is unchanged without the flag. Deps: 3.1,
FLOW 2 (via the interface). Risk: state transitions must stay short
atomic operations (section 4); heavy work is deferred to the scheduler
thread.
1.2 Per-device dynamic VRAM capacity. C. The available capacity is
computed from the actual device commitments: the static KV-cache pool
(llama-kv-cache.cpp:363-366, 408-413), the permanent tensors, the
computation buffers and the predictor allocations (sections 10, 11,
13); no new allocation mechanism, the standard allocators only. Flag:
--moe-stream. Preserved: the default allocation paths are untouched.
Deps: 1.1. Risk: the commitment list must read actual buffer sizes, not
estimates; an incomplete list over-commits the device.
1.3 Window-based VRAM residency and demotion. B. Replaces the SLRU
plan (llama-moe-cache.cpp:49-187) on the engine path only, with the
section 7.4 policy (the exact global ranking, the per-GPU VRAM windows
of section 7.3, the boundary-crossing demotion, no victim selection).
The SLRU plan stays for the non-engine S2 cache. Flag: --moe-stream.
Preserved: the S2 cache behavior under --moe-cache-mib without
--moe-stream. Deps: 1.1, 3.1. Risk: the demotion must never wait for
FLOW 2 (no circular wait, section 14) and never release a protected
slot (invariant 6); the window recompute is one walk of the ranking per
routed token (negligible, measured at step 7).
1.4 DMA submission and completion. C. One copy stream per device (a raw
CUDA stream on the device context of the backend buffer, low
priority); the H2D of the residency-map entry plus the expert weights;
cudaEventRecord plus cudaLaunchHostFunc after the transfer. The host
callback performs the section 2 step 6 actions through the UERM
controller API (section 4): the checksum re-validation of the
destination, notify_transferred (publish the VRAM state or run the
TRANSFER_FAILED rollback), the release of the RAM transfer reference
and the FLOW 2 reuse-eligibility notification; the compute stream
enqueues cudaStreamWaitEvent before the units of the expert. Flag:
--moe-stream.
Preserved: no stream or event is created when the engine is disabled.
Deps: 1.1, FLOW 2 delivery (via the interface), 5.4. Risk: raw CUDA on
the backend device context (GGML constraint 2); the callback must stay
short (it runs on the CUDA host thread pool).
1.5 Buffer ownership and immediate release. C. The reference counts of
section 5 (reservation, transfer, compute, execution) on the RAM
allocations and the VRAM slots: the transfer reference (the source RAM
allocation for the whole DMA, released by the host callback, 1.4) and
the compute references (the VRAM slot from planning, G2, until the last
consuming op completes, released by the per-unit event plus host
callback, G8; the RAM allocation for the CPU units, G9); independent
RAM/VRAM lifetimes; no release is deferred to a later layer or token
(section 14). Flag: --moe-stream. Preserved: not applicable (new
mechanism). Deps: 1.1, 1.4, 5.4. Risk: a missed release leaks slots or
allocations; the releases must be idempotent.
1.6 Planner completion events. C. The planner wake-up events: the
notify_loaded delivery of a MISSING unit (on_missing_unit_loaded,
section 18.3) and the notify_transferred publication of a promoted
expert (section 18.5); consumed by the execution planner (5.4);
event-driven, no polling. Flag: --moe-stream. Deps: 1.4, 3.1, 5.4.

Module 2: FLOW 2 (RAM and SSD manager)

2.1 Dynamic RAM expert cache. C. On-demand per-expert allocation
through the standard CPU buffer type (ggml-backend.h:462); logical
eviction (free list) versus physical release; the floor is the largest
expert plus alignment/metadata (section 11; reference 3,481,600 B), so
the cache operates with a single expert at the floor. Flag:
--moe-stream, with the optional --moe-ram-cap cap (default unset).
Preserved: no RAM allocation when the engine is disabled. Deps: 3.1.
Risk: the per-expert allocation fragmentation is bounded by the floor
and the free list (section 11).
2.2 Five-level loading queue (P0-P4). C. The request classes of spec
section 5: P0 mandatory (the router selected an expert not present in
the RAM window; required for the current token) is derived from the
router, always available when the engine is enabled; P1-P4 (the Head
184 positions 0-3: position 0 = the current token's remaining layers,
positions 1-3 = tokens t+1..t+3) require the predictor (4.7). Requests
are coalesced per expert identity (section 6; 7.7). Flag:
--moe-stream (P1-P4 additionally under --moe-predict). Preserved: no
SSD worker thread when the engine is disabled. Deps: 3.1, 2.3, 2.5.
Risk: the queue stays bounded by the coalescing and the P0 cap.
2.3 Mandatory priority and SSD preemption. C. P0 preempts in-flight
loads at the earliest safe boundary (the approved preemption rule); the
preemption points are between the aligned chunk reads of llama_file.
Flag: --moe-stream. Deps: 2.2, 2.4. Risk: a preemption must never
corrupt the partial state of the preempted load (2.4).
2.4 Partial-read preservation and resumption. C. The completed byte
range of each load is tracked by the engine; the resumption is a seek
plus read_raw from the completed offset through the standard
llama_file (llama-mmap.cpp); the RAM_PARTIAL state (section 6)
preserves the partially written RAM buffer until resumption or
cancellation. No
llama_file modification. Flag: --moe-stream. Preserved: the standard
read paths are unchanged. Deps: 2.3. Risk: the resume offset must be
recorded atomically with the buffer state.
2.5 RAM tail release and admission budgets. C. The section 7.6/7.7
policy (the tail of the ranking, the minimum-score rule for predicted
admissions, the cooldown T_c, the coalescing, the deferred or dropped
predicted requests); a mandatory request is always admitted, releasing
from the tail as needed (section 7.6). Flag: --moe-stream. Deps: 2.1,
2.2, 3.1. Risk: the admission of a predicted request is re-evaluated at
every release event (event-driven, no busy-waiting).
2.6 Per-expert delivery to UERM. C. The notify_loaded interface call
per expert (no batched delivery, section 4): UERM places the expert in
the RAM population at its rank position, applies the tail release if the
population exceeds the budget, and schedules the FLOW 1 promotion if
the expert is inside a VRAM window. Flag: --moe-stream. Deps: 2.1,
3.1.

Module 3: shared asynchronous interface

3.1 The UERM controller API. C. The seven operations of section 4
(observe_routing, residency, notify_loaded, notify_transferred,
release_computation, request_load, update_predictions), the reference
counts (section 5) and the pending transfer queues (section 18.1).
Non-blocking calls, short atomic transitions; an engine-internal module
in the new sources. Flag: --moe-stream. Preserved: no backend or
llama.cpp API change. Deps: all modules. Risk: the API is also called
from the CUDA host callback threads (1.4) and the FLOW 2 worker thread
(2.6); the call sites must follow the atomic-transition plus deferral
pattern of section 4.

Module 4: Head 184 (predictor)

4.1 GGUF export of the research assets. C, offline tool (under
expert-stream/tools/), not a runtime dependency: it converts the head
184 weights (184_5tap_head_2M, section 10) into a GGUF checkpoint. Flag:
none (build-time artifact).
4.2 Head checkpoint loading. A plus C. The head GGUF is loaded with the
standard GGUF mechanism (gguf.cpp) and allocated with the standard
allocators on the selected backend, in its own ggml context; the
registration code is new engine code. Flag: --moe-predict (requires
--moe-stream). Preserved: the standard model loading is unchanged.
Deps: 4.1.
4.3 Native GGML predictor graph. C. The head 184 model (3 layers,
taps (0,12,24,36,47), d=512, n_heads=8, d_ff=2048; VB=16384, DIM=2560,
NSTATS=240, NKEYS=24576; 33,492,992 parameters; the 98,304-logit
output, section 10) is built once with the standard ggml graph
primitives and executed with ggml_backend_graph_compute_async
(ggml-backend.h:110). Flag: --moe-predict. Preserved: nothing in the
default path. Deps: 4.2, 4.5, 4.6.
4.4 Backend selection. C. The predictor runs on its own stream per
device (section 10), on the GPU when a CUDA device is available and on
the CPU backend otherwise. Flag: --moe-predict. Deps: 4.3.
4.5 Efficient input capture. A. The existing per-layer
embeddings_layer_inp / t_layer_inp mechanism (llama-cparams.h:73,
llama-context.cpp:1200, 1403, 2450, qwen4exp.cpp:505-508), opt-in per
layer and zero-cost when unused; the captured tensors feed the
predictor job queue. Flag: --moe-predict (per-layer enable). Preserved:
the capture mechanism is unchanged. Deps: 4.6.
4.6 Asynchronous prediction execution. C. The bounded job queue and the
slot-ownership ring, independent of the decode loop (section 10); the
jobs run on the predictor stream. Flag: --moe-predict. Deps: 4.3, 4.4,
4.5. Risk: the queue is bounded and never blocks the decode loop.
4.7 Prediction-set publication and lifecycle. C. The
update_predictions interface call (section 4) with the complete
horizon positions 0-3 (P1-P4, spec section 5); the prediction entries
feed the FLOW 2 levels P1-P4 and the RAM-tail admission and expire with
the token lifecycle (section 9). Flag: --moe-predict. Deps: 4.6, 2.2.

Module 5: per-layer execution planner

5.1 Fine-grained router synchronization at the fill point. B. Extends
the S2 fill handler (moe_fill_handler, llama-moe-cache.cpp:28-46,
reached through moe-fill-thin.cu): the full
ggml_backend_synchronize (649-650) is replaced by the section 14 G1
sequence (ggml_backend_tensor_get_async, ggml_backend_event_record,
ggml_backend_event_synchronize: the CPU blocks only until the
selection D2H completes); on devices without the events flag
(ggml-backend.h:160-161) the full backend sync is retained as the
documented fallback. The legacy copy() path (568-636) is unchanged.
Flag: --moe-stream. Preserved: the S2 path without --moe-stream keeps
the full sync. Deps: 5.2, 3.1. Risk: none beyond the documented
fallback (GGML constraint 3).
5.2 Per-unit subgraph decomposition of the MoE region. B (graph
builder). Extends build_moe_ffn / build_moe_cache_slots
(llama-graph.cpp:2159-2556, 2558-2619): when the engine is enabled,
the MoE region of each layer is decomposed at graph construction into
per-unit subgraphs (one per (rank, token) unit: the complete expert
FFN - gate/up matmul, activation, the full tail of 2501-2520, the down
matmul, the routing coefficients - reading the weights through the
on-device residency lookup of the S2 pattern 2585-2603, writing the
complete result into the unit's slice of the same experts tensor
[n_embd, n_expert_used, n_tokens] of 2492) and one combine subgraph
(the original per-slot views plus the sequential add chain in rank
order, 2533-2546). The unit subgraphs are static per layer: built once
and reused on every step; no graph is rebuilt per step or per arrival.
Without the engine, the original region is built exactly as today.
Flag: --moe-stream. Preserved: the default graph is identical. Deps:
1.1 (the residency map), 5.4. Risk: GGML constraint 1 (the per-unit
drive beside the scheduler splits); the per-unit kernel-launch overhead
is amortized by the group batching (section 14).
5.3 Execution partition and mandatory loads. C. At the fill point,
after 5.1: observe_routing returns the per-unit partition (section
18.2): GPU (the expert is VRAM-resident on the owning device), CPU (the
expert is RAM-resident) or MISSING (the expert is not in RAM: the
execution reference is taken and a coalesced P0 load is enqueued,
request_load, section 4). Flag: --moe-stream. Deps: 5.1, 3.1, FLOW 2
(via the interface).
5.4 Per-layer concurrent execution. C. The per-layer compute path
beside the scheduler's splits (GGML constraint 1): at the layer start
the GPU group (the VRAM-resident units, the compute stream) and the CPU
group (the RAM-resident units, the CPU thread pool) start together
(D11); the B groups (the MISSING units) join the CPU group as their
loads complete (1.6); no fixed round count, no empty launches; a unit
is launched exactly once; the barrier is before the combine (5.6, spec
section 4). The deferred promotion (section 14 G7, section 18.5) keeps
a budget-full expert on the CPU until a release event frees the
budget. The engine drives ggml_backend_graph_compute_async
(ggml-backend.h:110) on the compute backend, serialized per layer
region with the scheduler. Flag: --moe-stream. Preserved: the standard
split execution without the engine. Deps: 5.2, 5.3, 1.4, 1.6. Risk:
the engine and the scheduler must not compute the same region
concurrently on one backend.
5.5 CPU unit execution. C. The units partitioned CPU (the expert is
RAM-resident, outside the VRAM window) and the MISSING units after
their load: the layer input is transferred D2H (small: [n_embd,
n_tokens]), the unit subgraph runs on the CPU backend with the RAM
allocation as the weight tensor (the original quantized bytes, section
12), the unit result is transferred H2D into its slice of the result
buffer, and the compute reference is released (section 14 G9). The
partition is fixed at the layer start; a mid-layer promotion of a
selected expert takes effect from the next token (18.3, trace I).
Flag: --moe-stream. Deps: 5.2, 2.1 (via the interface), 5.6. Risk:
per-quantization CPU kernel compatibility (section 21);
incompatibilities are documented, not silently routed.
5.6 Result management and final reduction. B. The combine subgraph (5.2)
is enqueued on the compute stream immediately after the last required
unit's work is enqueued (a GPU unit cgraph, or the compute-stream wait
of a CPU unit's result H2D); the stream order guarantees the combine
runs after every unit (section 14 G10). The complete per-unit results
are preserved in the result buffer across the layer; a unit whose
expert was already computed for an earlier unit copies the existing
slice instead of recomputing. The router selection, the routing
coefficients and the rank-order reduction are preserved by construction
(section 14); the bit-identical GPU equivalence is the validation
objective of section 20.1. Flag: --moe-stream. Deps: 5.2, 5.4, 5.5.
Risk: the result buffer lifetime must span the whole layer region.

Module 6: llama.cpp integration

6.1 Model loader: streamed expert tensors. B (loader extension). The
expert tensors of the engine's layers are registered so the allocation
is skipped for the present tensors while the llama_tensor_weight
{idx, offs} offsets are retained (llama-model-loader.h:32-49; the
TENSOR_NOT_REQUIRED no-allocation path 1169-1171 applies the
semantics); the tensor materialization loop
(llama-model-loader.cpp:1698-1844) must not fire for the streamed
tensors. Flag: --moe-stream. Preserved: the standard loading path
without the engine. Deps: 2.1, 2.4 (the offset consumers). Risk: the
tensor objects must stay valid (name, shape, offsets) while their data
is not materialized at load time; the consumers are the FLOW 2 reader
(offsets) and the graph's residency lookup (banks), not the tensors'
data pointers.
6.2 Computation graph: MoE region variants. B. Two engine graph
variants: the barrier variant (the MOE_FILL op at the split boundary,
llama-graph.cpp:2585-2603, whose handler runs 5.1-5.6 and keeps the
region host-driven, not capture-safe) and the all-resident variant
(the standard region topology with the on-device residency lookup, no
fill op, capture-compatible, section 14); the variant is selected per
layer at graph construction from the residency state, and a residency
change triggers a graph rebuild as any other graph-shape change.
Without the engine, the graph is built exactly as today. Flag:
--moe-stream. Preserved: the default graph and the S2 graph. Deps: 5.2,
1.1. Risk: the variant selection must be stable within a step.
6.3 Backend dispatch. A (retained) plus B (handler replacement). The
MOE_FILL dispatch (ggml-cuda.cu:2671) and the thin hook
(moe-fill-thin.cu) are kept; the fill handler behind them is replaced
by 5.1-5.6; the CPU backend's refusal of the hook op is unchanged
(ggml-cpu.cpp:445-447); the MOE_FILL capture exclusion is kept
(ggml-cuda.cu:2905-2912, GGML constraint 4). Flag: --moe-stream.
Preserved: the S2 dispatch without the engine. Deps: 5.1.
6.4 Multi-GPU placement. A (no modification). The engine consumes the
resulting per-layer device assignment (dev_layer / tensor_split,
llama-model.cpp:1302, 886-905; consumed at llama-moe-cache.cpp:314,
348) and adds no distribution, balancing or migration (section 13).
Flag: not applicable. Preserved: the standard placement.
6.5 CLI configuration. A (additive flags). common/arg.cpp,
common/common.h, src/llama-cparams.h, include/llama.h: --moe-stream
(the principal engine enable), --moe-predict (the predictor, requires
--moe-stream), --moe-ram-cap <bytes> (the RAM cap, default unset,
section 11). The existing branch flags --moe-cache-mib and
--moe-fill-op keep their meaning (arg.cpp:2798-2811). The obsolete
--moe-wait-rounds is removed (never introduced in the tree). Flag: not
applicable (this is the gate). Preserved: all existing options.
6.6 CMake integration. A. The new engine sources are added to the
llama target; the offline GGUF export tool (4.1) is added to the tools
build, not to the runtime. Flag: not applicable. Preserved: the
default build.

Coverage of the approved functionality: SSD request preemption (2.3);
safe preservation of partially loaded experts (2.4); single-expert
RAM-cache operation (2.1, the floor); independent RAM and VRAM buffer
lifetimes with immediate reference release (1.5); RAM tail release and
admission budgets (2.5); the prediction horizon and temporal lifecycle
(4.7); the native GGML/GGUF predictor (4.1-4.6); fine-grained CUDA
synchronization (5.1, 1.4); per-layer concurrent computation
(5.2, 5.4, 5.5); per-device VRAM management (1.1-1.4); original model
execution and numerical correctness (5.2, 5.6, validated by section
20.1); the fully backward-compatible default execution (global gating
plus the preserved-path entries above).

Scope: per the section 11 decision, the changes use the standard
llama.cpp, GGML and CUDA infrastructure; the standard layer and tensor
placement, the static KV-cache allocation with the existing supported
quantization and the standard memory-management facilities are
retained. No dependency on the previous experimental KVEX memory pool,
the dynamic KV-cache, the KV persistence or the alternative multi-GPU
layer distribution is introduced; the future integration with these
components must remain transparent to the MoE streaming engine.

------------------------------------------------------------------------
## 18. Concise implementation pseudocode

This section is the implementation pseudocode of the final architecture
approved in sections 1-17. It is design pseudocode, not production C++:
a small number of well-defined functions with explicit state transitions
and ownership. Every wait names the event or condition that guarantees
progress; there is no opaque wait, spin loop, device-wide sync or fixed
execution round anywhere in this section. The invariants below hold in
every block:

- ONE UERM controller owns the scores, the exact ranking, the windows and
  the logical residency (D1); the flows own only their physical resources;
- the ranking is exact after every score change (D3); the windows are
  adjacent slices of it (D4);
- VRAM membership is earned by observed routing only (D5); demotion is
  boundary crossing only (D6); there is no speculative buffer anywhere
  (D7);
- SSD loads enter at the RAM tail (D8); RAM-tail release is an ordinary
  removal (D9);
- predictions affect prefetch priorities only, never the score or the
  residency (D10);
- the logical state updates immediately; the physical transfers are
  scheduled and lag-safe (D12, D13); transfers happen only on membership
  changes (D14);
- the actual router selection always determines which experts are
  computed; the complete original expert FFN, the router coefficients and
  the original reduction order are preserved;
- steady state holds exactly one valid copy per expert (section 5).

### 18.1 UERM state

    uerm state:
        per layer l (L layers):
            hits[l][e]      int in [0, W]          # 7.1
            ring[l]         W x k int16 circular   # k = model top-k
            ring_pos[l]     next write index
        ranking             sorted array of (expert, hits), exact after
                            every update (D3)
        rank[e]             position of e in the ranking (one walk per
                            update)
        per device d:
            eligible[d]     the experts owned by d (8.1), fixed at init
            window[d]       the experts of the greedy fill (7.3)
            budget[d]       byte budget (section 11, dynamic)
            vram_resident[d]  the experts in the VRAM state on d
            slots           per-expert slot allocation (section 2 pool)
        population          the experts with a valid RAM allocation
                            (ram_slice members), ordered by rank (5)
        B_ram               RAM budget (section 11, dynamic)
        phys[e]             SSD / RAM_READING / RAM_PARTIAL / RAM /
                            TRANSFERRING / VRAM(d)
        refs[e]             {reservation, transfer, compute, execution}
                            reference counts (5)
        record[e]           checksum, alloc_bytes, desc (section 12)
        cooldown[e]         token stamp of the last demotion or release
                            (7.7); 0 when none
        pending             {promotions[d], demotions[d], loads} queues
        T_c                 cooldown in tokens (default 16, 7.7)
        W                   window length (CLI, default 256)

    policy writes: the main inference thread only (observe_routing).
    callbacks: short critical sections on the physical sets (population,
        vram_resident, refs, phys, pending) only (section 4).

### 18.2 observe_routing (per layer, per routed token)

    observe_routing(l, token_pos, seq, selected[k]):
        # --- score and exact re-rank (7.1, 7.2) ---
        old = ring[l][ring_pos[l]]
        for x in old:
            hits[l][x] -= 1
            reinsert(l, x)          # remove + exact-position insert
        for x in selected:
            hits[l][x] += 1
        ring[l][ring_pos[l]] = selected
        advance ring_pos[l]
        for x in selected:
            reinsert(l, x)
        walk ranking -> rank[e] for all e        # D3 holds exactly here

        # --- window recompute (7.3) ---
        for d in devices:
            window[d] = greedy_fill(ranking, eligible[d], budget[d])
        # the ram_slice boundary is the complement (derived, no state)

        # --- reconciliation (7.4): demotions first, then promotions ---
        for d in devices:
            for e in vram_resident[d] - window[d]:
                if refs[e].compute == 0 and no in-flight DMA on slots[e]:
                    schedule_demotion(e, d)
                else:
                    pending.demotions[d].keep(e)   # retried on release
            for e in window[d] - vram_resident[d]:
                if e is already pending: continue  # coalescing (7.7)
                if phys[e] == RAM:
                    if cooldown_allows(e, T_c):
                        schedule_promotion(e, d)
                elif phys[e] == SSD:
                    if cooldown_allows(e, T_c):
                        request_load(e, P0)        # promote on
                                                    # notify_loaded
                # RAM_READING / RAM_PARTIAL / TRANSFERRING:
                #   notify_loaded / notify_transferred re-checks

        # --- execution partition for the planner (18.3) ---
        partition = {}
        for r in 0..k-1:
            e = selected[r]
            d = owner(l)
            if phys[e] == VRAM(d):
                partition[r] = GPU
            elif phys[e] == RAM:
                partition[r] = CPU
            else:
                partition[r] = MISSING
                refs[e].execution += 1     # protects e through the load
                                           # wait (tail release skips it)
                request_load(e, P0)        # coalesced (6)
        return partition

    reinsert(l, x):
        remove (l, x) from ranking
        position = binary search on (hits[l][x], (l, x))
        insert (l, x) at position
        # after all reinsertions of the cycle, the ranking is exactly
        # sorted by (hits desc, (l, x) asc) - the D3 invariant

### 18.3 Per-layer execution (the planner, D11)

    plan_layer(l, selected, partition):
        gpu_units = {}; cpu_units = {}
        for r in 0..k-1:
            e = selected[r]
            d = owner(l)
            if partition[r] == GPU:
                refs[e].compute += 1        # immediate: protects e from
                                            # demotion during the layer
                gpu_units[r] = e
            elif partition[r] == CPU:
                refs[e].compute += 1
                cpu_units[r] = e
            else:  # MISSING: the execution reference is already held
                # (observe_routing); the unit waits for the load
                # completion event of e, then joins cpu_units

        # --- concurrent execution (D11) ---
        launch the GPU unit subgraph of gpu_units on the compute stream
            # grouped (the A/B unit mechanism, section 14); waits on
            # evt_dma of any in-flight promotion of a gpu unit
        launch the CPU unit subgraphs of cpu_units on the CPU thread pool
            # grouped; each unit reads the RAM allocation directly
            # (the original quantized bytes, section 12)
        # the two start together; no barrier between them
        wait: the GPU group completion event AND the last CPU unit
            # the barrier is at the actual dependency point: before the
            # combine, not before the expert computation (spec section 4)

        combine subgraph (the original reduction order, section 14)
        # compute references are released at each unit's completion
        # (host callback / thread completion), never deferred (5)

    on_missing_unit_loaded(e, r):     # the FLOW 2 completion for a
                                      # MISSING unit (notify_loaded ->
                                      # planner event)
        refs[e].compute += 1
        launch the CPU unit of e on the CPU thread pool
        # if the promotion of e is in flight (TRANSFERRING): the RAM
        # source is still valid (single-copy rule, 5) - the CPU unit
        # runs from it; the promotion completes and the next token gets
        # the GPU unit (trace I)

### 18.4 FLOW 2 worker (section 3, section 6)

    worker:
        while running:
            req = queue.take_highest_priority()
            if req is none:
                wait on the request-arrival event        # no polling
                continue
            if req.expert is no longer requested:
                drop req; continue
            grant = admit_ram(req)                # 18.7
            if grant is deferred:
                queue.requeue(req); continue
            reserve the exact-size allocation (free-list reuse or commit)
            refs[req.expert].reservation += 1
            phys[req.expert] = RAM_READING
            ok = read_ranges(req.desc, alloc)      # section 12 I/O;
                                                   # preemption-safe
            refs[req.expert].reservation -= 1
            if ok:
                verify all regions, total bytes == desc
                record[req.expert].checksum = checksum(alloc)
                phys[req.expert] = RAM
                notify_loaded(req.expert)          # 18.5 placement
            elif req is mandatory:
                bounded retries (default 3)
                on persistent failure: explicit error (invariant 6)
            else:
                drop the load; release the allocation (6)

    notify_loaded(e):                 # short critical section
        population += e at rank[e]     # ordered insertion; the rank is
                                       # unchanged by the load (5)
        if population_bytes > B_ram:
            tail_release(population_bytes - B_ram, min_score = none,
                         class = P0-equivalent)    # 18.7
        if e is in window[owner(e)] and phys[e] == RAM:
            if cooldown_allows(e, T_c):
                schedule_promotion(e, owner(e))
        if e has an execution reference (a MISSING unit waiting):
            signal the planner (on_missing_unit_loaded)

### 18.5 FLOW 1 promotion (section 2)

    schedule_promotion(e, d):
        pending.promotions[d] += e     # executed at the next
                                       # observe_routing drain

    drain_promotions(d):               # main thread, after the
                                       # reconciliation (18.2)
        for e in pending.promotions[d]:
            if e is not in window[d]:  # the rank moved; the logical
                continue               # state wins (D13)
            if budget[d] - used[d] < record[e].alloc_bytes:
                # the demotions of 18.2 have been scheduled; the space
                # is not free yet: defer (the expert executes on the
                # CPU; retried on the release event)
                continue
            promote(e, d)

    promote(e, d):
        s = reserve slot (record[e].alloc_bytes)   # RESERVED_DESTINATION
        phys[e] = TRANSFERRING
        refs[e].transfer += 1
        on the copy stream:
            H2D the residency-map entry (e -> s)
            H2D the weights (RAM allocation of e -> s)
            record evt_dma
            enqueue on_dma_complete(e, d, s)
        on the compute stream, before the first unit using e:
            cudaStreamWaitEvent(evt_dma)

    on_dma_complete(e, d, s):          # CUDA host thread
        on the copy stream: D2H readback of s (evt_ck);
        on the readback completion:
            if checksum(s) == record[e].checksum:
                phys[e] = VRAM(d)
                vram_resident[d] += e
                refs[e].transfer -= 1
                release the RAM allocation of e to the free list
                    # steady state: exactly one valid copy (5)
                notify FLOW 2: the buffer of e is reusable
            else:                      # TRANSFER_FAILED (section 2, 6)
                free slot s
                re-checksum the RAM copy of e:
                    if valid: phys[e] = RAM
                    else: release the RAM copy; phys[e] = SSD;
                          request_load(e, P0)
                log the failure (invariant 8)
                # the current token's unit of e executes on the CPU
                # (the RAM copy, or the reload) - never a silent
                # surrogate (invariant 6)

### 18.6 Demotion release (section 2)

    schedule_demotion(e, d):
        pending.demotions[d] += e

    drain_demotions(d):                # main thread, before the
                                       # promotions (18.2)
        for e in pending.demotions[d]:
            if e is in window[d]:      # the rank moved back: no action
                continue               # (D13; the cooldown, 7.7, gates
                                       # the re-promotion)
            if e is not in vram_resident[d]:
                continue
            if refs[e].compute > 0 or in-flight DMA on slots[e]:
                continue               # retried on the release event;
                                       # never forced (invariant 6)
            demote(e, d)

    demote(e, d):
        on the copy stream:
            H2D the residency-map entry (e -> -1)
            cudaFreeAsync(slots[e])
        on the free completion:
            phys[e] = SSD
            vram_resident[d] -= e
            cooldown[e] = current token     # 7.7
            # the expert is in the ram_slice (logical) and SSD-backed
            # (physical) - the single-copy consequence (5)

### 18.7 RAM admission and tail release (section 7.6)

    admit_ram(req):
        size = record[req.key].alloc_bytes
        if population_bytes + size <= B_ram:
            return granted (reserve in the worker, 18.4)
        if req.class == P0:
            return tail_release_until(size, min_score = none)
        else:
            grant = tail_release_until(size, min_score = score(req.key))
            if grant is none:
                return deferred      # or dropped: prediction expired,
                                     # or the cooldown (7.7)

    tail_release_until(size, min_score):
        while population_bytes + size > B_ram:
            e = the lowest-rank member of the population with
                refs[e] all zero
                and (min_score is none or score(e) <= min_score)
            if e is none:
                if min_score is none:
                    wait on the resource-release event    # event-driven,
                        # no busy-waiting; a mandatory request is
                        # always eventually admitted (7.6)
                    continue
                return none
            release the allocation of e to the free list
            population -= e
            phys[e] = SSD
            cooldown[e] = current token      # 7.7
        return granted

    contract():                         # physical release, section 11
        # trigger: OS memory pressure, allocation failure, or the user
        # cap; releases actual memory to the operating system
        release the free-listed allocations (free / cudaFreeHost)
        while still over budget:
            e = the lowest-rank releaseable member (refs all zero,
                no min_score restriction - a pressure release, not an
                admission)
            release the allocation of e to the OS (pinned: complete the
                outstanding DMA, release the host registration first)
            population -= e; phys[e] = SSD
            cooldown[e] = current token
        # never released: active SSD operations, in-flight DMA, active
        # computation, outstanding references; never below the floor
        # (section 11)

### 18.8 Transfer scheduling rules (D14, 7.7)

    cooldown_allows(e, T_c):
        return (current token - cooldown[e]) >= T_c or T_c == 0
        # P0 requests are never gated (mandatory precedence, 7.7)

    scheduling invariants (asserted in the unit tests, 20.1):
        - no promotion or demotion is scheduled without a window
          membership change since the last physical sync of e (D14);
        - at most one in-flight transfer per expert (coalescing);
        - a demotion is never scheduled for an expert with a live
          compute reference or an in-flight DMA (it is retried on the
          release event instead);
        - a promotion is never scheduled for an expert whose RAM source
          is not valid (phys[e] == RAM) or that is not inside
          window[owner(e)] (D5, D12);
        - the logical state is never rolled back by a physical failure
          (D13): a TRANSFER_FAILED expert keeps its rank and its window
          membership; the physical state is repaired by the rollback
          (18.5) and the reconciliation re-schedules at the next
          observe_routing.

### 18.9 Head 184 publication (D10, section 9)

    update_predictions(job):           # the publish path of section 10
        for j in 0..3, for layer l:
            install top24[j][l] with job.generation
                # install rules: newer generation only; progressive
                # expiry (9.1); no reactivation of expired layers
        for (j, l, x) in the installed predictions:
            if x is outside the RAM window and not queued and
               phys[x] != RAM:
                if cooldown_allows(x, T_c):
                    request_load(x, class = P1+j)   # P1..P4
        # NEVER: hits, score, window membership, VRAM residency (D10)
        # the load, if admitted, enters at the RAM tail (18.4, D8)

### 18.10 Shutdown

    shutdown:
        stop the predictor thread: drain the job queue (bounded, section
            10) or cancel; release the predictor resources
        stop accepting loads: drain the FLOW 2 queue:
            the in-flight read finishes (deterministic drain) or is
            cancelled with safe termination (RAM_PARTIAL -> drop +
            release)
        wait for the in-flight DMA and the checksum readbacks (events)
        release the VRAM slots (the pools) and the RAM allocations
            (pinned: release the host registrations)
        release the engine streams and events
        # every resource is released exactly once; the drain is
        # deterministic (no timer, no spin)

### 18.11 Invariant checklist (per block)

    18.2   D3 (exact re-rank), D4 (window recompute), D5 (promotion
           source), D13 (logical first), D14 (reconcile on difference)
    18.3   D11 (concurrent launch), invariant 6 (references), the
           combine barrier at the dependency point (spec section 4)
    18.4   D8 (tail entry), D9 (tail release), invariant 6 (no silent
           surrogate on mandatory failure), section 12 I/O safety
    18.5   D12 (re-validation, no VRAM before complete), single-copy
           release (5), D5 (membership check at drain)
    18.6   D6 (boundary crossing only), invariant 6 (never forced),
           D13 (rank moved back: no action)
    18.7   D9 (tail = ordinary removal), 7.6 (admission rules), 7.7
           (cooldown stamps), section 11 (floor, no chunk)
    18.8   D14 (no transfer without a membership change), 7.7
           (coalescing, cooldown)
    18.9   D10 (priorities only), 7.7 (cooldown on predicted admissions)
    18.10  invariants 6-7 (deterministic drain, complete release)

### 18.12 Critical execution traces

The traces below are design walkthroughs of the pseudocode above; none
has been executed or benchmarked (section 20).

A. All ten selected experts resident in the VRAM window of the owning
   device.
   - starts: observe_routing; the partition is all GPU.
   - progress: none - no FLOW 2 traffic, no FLOW 1 traffic (D14: no
     membership change, no transfer).
   - protected: the compute references of all ten experts, taken at
     planning.
   - completion: the GPU group + the combine; the references released
     at the per-unit completion events.

B. Nine in the VRAM window, one in RAM (demoted by the last re-rank).
   - starts: the demotion of the ninth... of the one expert is pending;
     the partition is 9 GPU + 1 CPU.
   - progress: the GPU group and the CPU unit start CONCURRENTLY (D11);
     the demotion release proceeds asynchronously (the slot is freed
     when the references drop).
   - completion: the combine after both; the expert's rank is below the
     window (logical SSD-backed after the release, 5).

C. Nine in the VRAM window, one SSD-backed (freshly demoted, or never
   loaded).
   - starts: the partition is 9 GPU + 1 MISSING; the execution reference
     is taken; a P0 load is enqueued.
   - progress: the GPU group runs while the SSD read proceeds (the
     single-stream worker, 6); at the load completion the CPU unit runs.
   - completion: the combine after both; the hit of the selection has
     already re-ranked the expert (observe_routing) - if it is inside
     the window now, the promotion is scheduled (18.4 notify_loaded)
     for the NEXT tokens (D13: the current token runs on the CPU).

D. All ten in RAM (the VRAM window of the device is empty, or the
   scores of the device's experts are the lowest of the global ranking).
   - starts: the partition is all CPU.
   - progress: one CPU group; FLOW 1 idle for the device.
   - completion: the combine (on the owning GPU: the CPU results are
     H2D into the result buffer, consumed by the combine, section 14);
     the hits of the selection schedule the promotions of the selected
     experts (logical; physical at the next reconciliation).

E. All ten SSD-backed (cold start, or heavy churn).
   - starts: the partition is all MISSING; ten P0 loads are queued
     (one at a time, the single-stream worker, 6).
   - progress: each unit runs on the CPU as its load
     completes, while the next read proceeds; T_layer is bounded by the
     total read time (measured, section 20).
   - completion: the combine after the last unit; the ten hits re-rank
     the experts; the promotions follow at the reconciliation.

F. A device budget that fits exactly one expert.
   - the window holds the single highest-ranked expert that fits
     (7.3); the other nine units run on the CPU (RAM) or wait on their
     loads (SSD) as in B/C/E; the promotion/demotion churn is bounded
     by the cooldown (7.7).

G. A device budget that fits no expert.
   - the window is empty (8.6); every unit runs on the CPU; FLOW 1 is
     idle for the device; the system operates (the RAM/CPU path, spec
     section 4, D11).

H. A predicted read in flight; a mandatory request arrives.
   - the predicted read is interrupted at the next range boundary (6);
     the state is RAM_PARTIAL with the completed ranges kept; the
     mandatory
     read proceeds; the predicted load resumes at its queue position (or
     is dropped: prediction expired); the allocation is never released
     while the I/O may still write it (12).

I. A promotion of e in flight (TRANSFERRING); e is selected for the
   current token.
   - the partition is MISSING (phys is not VRAM yet); the execution
     reference is taken; the P0 load is coalesced - e is in RAM (the
     source of the in-flight transfer, still valid, single-copy rule
     5): the load completes trivially (already RAM), the CPU unit runs
     from the RAM source while the DMA continues; the promotion
     completes and is validated; the next token gets the GPU unit.
   - the DMA is never cancelled by a selection (D12: active weights are
     never invalidated; the source stays valid until the destination is
     validated).

J. Repeated cache churn (repeated demotion/reload cycles under a moving
   routing distribution).
   - the rolling window (7.1) smooths the scores; the cooldown (7.7)
     bounds the physical transfers per expert per T_c tokens; the
     checksums (18.5, 18.4) re-validate every load and every transfer;
   - verified: the exact router-selected expert identities, the
     complete FFN per unit, the original reduction order, and the
     numerical inference within the tolerance policy of section 20
     after repeated eviction and reload.

Scenario-to-step assignment: step 4 covers A-J in the serial execution
mode (the correctness-first paths, the missing-expert progress, the
preemption, the floor, the single-copy interactions, the scripted
churn; sections 20.6, 20.7); step 5 covers the concurrent re-run of A-J
(section 20.11); step 6 covers H with the live predictions (section
20.8); step 7 covers H and J under the full benchmark (the I/O and the
churn behavior).

Verified per scenario:

- Exact router-selected expert identities (the sel tensors identical to
  the baseline run, asserted).
- Correct association of weights and expert outputs (each unit's FFN
  uses its own expert's weights).
- Complete gate/up/activation/down computation per unit.
- Correct router coefficients (the top-k gate values unchanged).
- Correct expert combination (the original reduction order, the combine
  output identical to the standard graph within the section 20
  tolerances).
- The residency bookkeeping: no VRAM-resident report before the
  transfer completes and the checksum passes (invariant 7); no active
  weight invalidation (invariant 6); no transfer without a membership
  change (D14).

------------------------------------------------------------------------
## 19. Practical incremental implementation plan

This section is the definitive implementation roadmap of the approved
architecture (sections 1-18). The order is the authoritative order of the
decision record section 7 (D16-D18):

    1. Complete step 2 (capture + equivalence report, gate) and update
       SPEC/DESIGN (Phase C).
    2. Implement the unified ranking and the adjacent VRAM/RAM residency
       windows (UERM core: score, ranking, states, admission, tail
       release; unit tests; no GPU).
    3. Implement asynchronous SSD loading and RAM/VRAM repositioning.
    4. Establish a numerically correct streaming inference baseline.
    5. Implement true per-layer concurrent CPU/GPU expert execution.
    6. Integrate Head 184 predictive prefetch.
    7. Benchmark the complete system and iteratively optimize the
       bottlenecks discovered.

Status at this revision (Phase C): the documentation half of step 1
(this design report and the companion specification) is COMPLETE. The
step 2 capture half - the production code (`--moe-predict`, flag-off
zero overhead verified), the capture tool, the validator and the replay
pipeline - is done and built; the actual capture run is user-run
(`expert-stream/step2/run_capture.ps1`, needs free VRAM/RAM), and the
capture-equivalence report (user approval) gates ONLY step 6 (the Head
184 runtime integration), not the documentation and not steps 2-5. The
already completed pre-work (steps 0-1 of the previous numbering: the
baselines and the head export/replay/equivalence, user-approved) is the
starting baseline, not a step of this plan.

Principle (D17, D16): implement first, measure and optimize afterward.
Microbenchmarks may guide development decisions but do not block the
implementation of the heterogeneous execution path; the CPU/GPU execution
performance is validated on the integrated implementation (step 5 and
step 7 measurements), not on isolated microbenchmarks as a gate.

Workflow (binding for every step):

- one step at a time: a step is developed, tested, reviewed and approved
  before the next one starts; no step is implemented automatically after
  the previous one completes;
- a step is not complete when only its data structures exist: the
  acceptance tests of the step must pass;
- no step is committed without explicit user approval;
- all new functionality is explicitly opt-in: without the new flags the
  original execution path and its performance are unaffected (D18);
- numerical acceptance uses full-logit comparisons with the documented
  tolerance policy (section 20), never generated text alone;
- the engine uses static llama.cpp KV-cache management (the existing
  supported quantization) throughout.

Step 1 - Step 2 capture and equivalence report (gate for step 6 only)

    Deliverable:
        the live capture run of the step 2 configuration (the S2 baseline
        flags plus --moe-predict, user-run, run_capture.ps1); the
        capture-equivalence report: the semantic mapping of the capture
        to the reference layout, the capture self-consistency (SHA256,
        token chain, the tap layer self-check), the replay of the
        captured features through both head implementations against the
        replay reference (the head184_replay equivalence), the node delta
        audit (~ +960 nodes with the flag on, zero overhead with the
        flag off) and the documented limitation (no same-prompt bit
        comparison: the batch-002b prompts live on the research
        machine).
    Modules:
        no engine code; the step 2 tools (check_capture.py,
        gen_replay_ref.py, the harness).
    Prerequisites:
        free VRAM/RAM (the guards of run_capture.ps1); the built
        step 2 tree.
    Acceptance:
        the report is written and the user approves it.
    Gate:
        user approval of the capture-equivalence report; gates step 6
        only.

Step 2 - UERM core (no GPU)

    Deliverable:
        the UERM controller of sections 4, 7, 8: the per-layer rolling
        window (hits, ring, section 7.1), the exact global ranking
        (section 7.2), the per-GPU window derivation (section 8.2), the
        global RAM population (section 8.3), the reconciliation
        (promotion/demotion on boundary crossing, section 7.4), the
        transfer schedule with the cooldown and coalescing (section
        7.7, 18.8), the RAM admission and tail release (section 7.6),
        and the unit-test harness that drives the state machine with
        scripted routing events (section 7.9). The core is pure logic:
        no I/O, no GPU, no allocation, flag-gated, no production path
        change when off.
    Modules:
        the new UERM core sources (a new module under src/, section 17
        inventory); the unit tests under expert-stream/.
    Prerequisites:
        step 1 documentation half (this report); no capture dependency.
    Acceptance:
        the section 20.3 unit tests pass: the exact ordering after
        every event (D3 asserted), the window adjacency (D4), the
        boundary-crossing governance (D5, D6), the tail-release
        semantics (D9), the admission rules (7.6), the cooldown (7.7),
        the edge cases (7.8), the determinism (identical state traces
        on identical input sequences).
    Gate:
        user review and approval of the UERM core and its test report.

Step 3 - Asynchronous SSD loading and RAM/VRAM repositioning

    Deliverable:
        FLOW 2 (sections 3, 6, 12): the SSD queue and worker, the
        mandatory/predicted classes, the admission integration with the
        UERM core, the exact GGUF per-expert range loading directly into
        the final RAM allocation, the preemption and RAM_PARTIAL handling,
        the load-time checksum, the entry at the RAM tail (D8); FLOW 1
        (section 2): the per-device copy-stream promotions, the
        destination pools and the residency map, the re-validation
        (D12), the single-copy release (section 5), the demotion
        release; the RAM capacity management integration (section 11:
        the available-os admission, the free list, the floor, the
        optional --moe-ram-cap, the physical contraction); the
        streamed-tensor loader extension (the TENSOR_NOT_REQUIRED
        semantics for the expert tensors, section 12, so that disabling
        mmap for them does not allocate the full weights).
    Modules:
        the FLOW 1 / FLOW 2 sources (section 17 inventory); the loader
        extension; the UERM core wiring (the physical sets, the
        callbacks of section 4).
    Prerequisites:
        step 2 (the UERM core it drives); the reference GGUF file.
    Acceptance:
        the section 20.4 tests (byte-exactness, I/O behavior, safety
        rules - isolated, no GPU) and the section 20.5 tests (the RAM
        window under stress: the tail release, the floor sequence, the
        free-list reuse, the --moe-ram-cap; the FLOW 1 promotions: the
        re-validation with an injected checksum mismatch, the single-
        copy assertion, the minimum-transfer assertion (D14), the no-
        invalidation assertion, the demotion safety) pass.
    Gate:
        user review and approval of the I/O and the repositioning
        correctness reports.

Step 4 - Numerically correct streaming inference baseline

    Deliverable:
        the engine wired into the decode path with the streaming flags
        on and the CONCURRENT execution off (the serial execution mode,
        the correctness-testing mode of D11): the per-layer planning
        (18.3) with the GPU units and the CPU units executed serially
        (GPU group, then CPU group, then the combine), the missing-
        expert path (the P0 load, the wait, the CPU unit), the full
        expert FFN per unit, the original router coefficients and the
        original reduction order (the combine). The system streams
        experts through the RAM window and the VRAM windows under real
        inference: every selected expert is computed, from wherever its
        validated physical state is.
    Modules:
        the graph builder changes (the per-unit subgraphs beside the
        scheduler splits, section 14, constraint 1), the planner wiring
        (observe_routing -> partition -> plan_layer), the CPU unit
        execution path (the CPU backend on the RAM allocations,
        section 12 kernels), the combine at the dependency point.
    Prerequisites:
        step 3.
    Acceptance:
        the section 20.6 tests: the full-logit equivalence with the
        flag-off baseline on the fixed prompts (the all-resident
        GPU-only path bit-identical to the standard graph; the mixed
        CPU/GPU path within the documented tolerance policy); the
        scenarios A-J of section 18.12 (the correctness-first
        scenarios); the churn scenario J: the numerical inference
        within the tolerance policy after repeated eviction and
        reload.
    Gate:
        user review and approval of the numerical baseline report.

Step 5 - True per-layer concurrent CPU/GPU execution

    Deliverable:
        the concurrent execution of D11: within the same MoE layer, the
        VRAM-window units (GPU) and the RAM-window units (CPU) start
        concurrently (18.3); `T_layer = max(T_CPU, T_GPU) + sync
        overhead`, not the serial sum; the serial mode is preserved as
        the correctness-testing mode (a flag); the per-layer
        breakdown measurements (CPU time, GPU time, the sync overhead,
        the overlap); the identification of every GGML/backend obstacle
        to the concurrency (section 21.1) with the exact API usage and
        the benchmarked alternatives; the per-GPU layer ownership
        examination on the two-GPU hardware (D11, section 13).
    Modules:
        the concurrent launch path (the GPU group on the compute stream
        and the CPU group on the CPU thread pool started together),
        the measurement instrumentation (section 20.7), the obstacles
        document (section 21.1).
    Prerequisites:
        step 4 (the baseline the concurrency must not regress
        numerically).
    Acceptance:
        the section 20.7 overlap validation: the concurrent T_layer
        measured against the serial T_layer and against
        max(T_CPU, T_GPU) + sync on the integrated system (not a
        microbenchmark gate, D16); the numerical equivalence of step 4
        re-confirmed (the concurrency changes WHEN each unit is
        computed, never WHAT is computed in what order); no silent
        fallback (the concurrent path is asserted used when the flag is
        on and supported).
    Gate:
        user review and approval of the overlap report and the
        obstacles document.

Step 6 - Head 184 predictive prefetch integration

    Deliverable:
        the runtime integration of the head (section 10): the in-graph
        capture feeding the predictor (the --moe-predict path, the tap
        and stats of qwen4exp.cpp and llama-graph.cpp), the
        asynchronous predictor execution (the bounded job queue, the
        slot ownership), the publication path (update_predictions,
        section 18.9) with the D10 use (the SSD read priorities P1-P4,
        the RAM-tail admission at the minimum score) and the D10
        prohibitions (never the hit counters, the score or the
        residency); the predictor backend calibration (section 10).
    Modules:
        the predictor sources (section 17 inventory), the capture
        wiring (already present from the step 2 work), the UERM
        publication integration (18.9).
    Prerequisites:
        step 4 (or step 5); the step 1 capture gate (the approved
        capture-equivalence report).
    Acceptance:
        the section 20.8 tests: the prediction effectiveness (the
        top-24 precision/recall per position, the prefetch hit rate,
        the SSD bandwidth savings with vs without prediction); the
        logits invariance with the prediction on/off (D10: the
        predictions never change the computed values, only the
        preloading); the failure modes (no GGUF, no backend, dropped
        jobs) leave the inference correct (P0 only).
    Gate:
        user review and approval of the prediction integration report.

Step 7 - Full-system benchmark and iterative optimization

    Deliverable:
        the complete-system benchmark against the step 0 recorded
        references (TTFT, decode throughput, warm and cold, the
        reference platform configuration); the component measurements
        (section 20.12): the CPU execution time, the GPU execution
        time, the PCIe transfers (the negotiated links measured, N7),
        the SSD I/O (bandwidth, per-expert latency), the
        synchronization overhead, the residency movements (the
        promotion/demotion/load counts and bytes), the prediction
        effectiveness, the end-to-end tokens/s; the iterative
        optimization loop (D17): measure -> identify the bottleneck ->
        optimize -> re-measure, with every optimization flag-gated and
        comparable (D18).
    Modules:
        the benchmark harness (expert-stream/), the measurement
        instrumentation, the optimization changes (each a separate,
        flag-gated, reviewed unit).
    Prerequisites:
        steps 4-6 (the integrated system; the optimization work does
        not require step 6 to be complete if the user approves the
        ordering).
    Acceptance:
        the section 20.12 measurements recorded; the optimization
        decisions taken on the full-system evidence (no isolated
        microbenchmark gate, D16/D17); the flag-off baseline
        unmodified (section 20.11 re-run).
    Gate:
        user review and approval of the benchmark report; the
        optimization iterations continue as separately approved work.

Once the integrated system is working, the detailed measurements
(section 20.12) are the input of every further decision: if measured
results contradict expectations (the overlap is lower than
max(T_CPU, T_GPU) + sync, the SSD is the bottleneck, the churn
exceeds the cooldown bound), the evidence refines the scheduler, the
scoring window, the transfer policies or the execution strategy
(decision record section 7).

------------------------------------------------------------------------
## 20. Minimal correctness and performance validation plan

This section is the definitive validation plan of the KVEX engine:
correctness, compatibility, concurrency, resource safety and
performance. It is aligned one-to-one with the section 19 roadmap
(steps 1-7). Description only: nothing here is executed as part of the
design phase; no statement in this section is a claimed measurement.

### 20.1 Overall validation philosophy

The validation process distinguishes six classes of evidence:

    A. Functional correctness.
    B. Numerical correctness.
    C. Resource ownership and memory safety.
    D. Concurrency and forward progress.
    E. Backward compatibility.
    F. Performance.

A stage is not accepted because it compiles, does not crash or produces
plausible generated text. Every test group specifies: the objective; the
setup and controlled conditions; the required instrumentation; the
expected observable behavior; the acceptance/failure criteria; the
applicable implementation step.

Class to test-group mapping:

    A: 20.3 (UERM core), 20.4 (SSD I/O), 20.5 (RAM window and
       repositioning), 20.7 (MoE equivalence), 20.8 (prediction
       bookkeeping), 20.10 (multi-GPU windows).
    B: 20.6 (full logits), 20.8 (logits invariance with prediction
       on/off), 20.9 (the churn scenario).
    C: 20.5 (the references, the single-copy assertion), 20.9 (fault
       injection).
    D: 20.5 (the async boundary), 20.7 (the missing-expert progress),
       20.9 (deadlock scenarios), 20.11 (the overlap).
    E: 20.12 (re-run at every step that touches shared source).
    F: 20.11 (the overlap, step 5), 20.13 (step 7) on the step 0
       recorded references.

No result is claimed before the measurement exists; every measurement
is recorded in the validation report of the step that produced it.

### 20.2 Reference baselines

Three distinct references are maintained:

    1. Upstream-compatible llama.cpp with no new KVEX MoE options.
       This is the definition of default llama.cpp behavior.
    2. The existing S2 behavior where applicable (--moe-cache-mib /
       --moe-fill-op, the recorded working tree). S2 is NOT the
       definition of default behavior.
    3. The new KVEX engine with the UERM flags on (--moe-stream,
       optionally --moe-window / --moe-ram-cap / --moe-predict /
       the cooldown parameter).

Every recorded run carries: the model checkpoint and GGUF file hash;
the quantization format; the backend and device placement; the
KV-cache type (static pool, supported quantization); the context
length; the prompt and the fixed token sequence (teacher-forced where
necessary); the deterministic generation settings (fixed seed); the
software versions (tree revision, the S2 snapshot identifier, CUDA
driver/runtime, OS); the numerical outputs (full logits dump); the
performance measurements.

Numerical comparisons use the same fixed input tokens and compare the
full logits. Matching sampled text alone is not sufficient. The
recorded baselines reproduce run-to-run (determinism, verified at the
step 0 pre-work) and are re-run as a regression at every step (20.12).

### 20.3 UERM core unit tests (step 2, no GPU)

Objective: the complete state machine of sections 7-8 under scripted
routing sequences (section 7.9), with the policy invariants asserted
after every event.

- Score and window (7.1): the hit counters after scripted cycles; the
  expiration of the oldest cycle; the denominator stays W on a cold
  cache; the per-layer isolation (a cycle of layer l changes only the
  scores of the experts of l).
- Exact ordering (D3): after every event, the ranking is asserted
  exactly sorted by (hits desc, (layer, expert) asc) - the full walk,
  not a sample.
- Tie-breaking: equal hits order by the (layer, expert) index; two
  runs on the same input produce identical rankings (determinism).
- Windows (7.3, 8.2, 8.3): the per-GPU greedy fill (the budget
  exhaustion, the stop-at-first-that-does-not-fit, the strict rank
  order); the adjacency (no expert in two windows, no gap: the
  complement is the RAM slice); the per-device independence (a score
  change of one device's experts does not reshuffle the other
  device's window when the relative order of its own experts is
  unchanged, 8.4).
- Promotion/demotion governance (D5, D6): a promotion is scheduled
  only for an expert inside its device's window; a demotion only for
  an expert that left its device's window; no victim selection
  (assertion on the schedule log); VRAM membership never granted by a
  prediction (the 20.8 invariance at the core level).
- Tail release and admission (7.6): the mandatory precedence (a P0
  releases any non-protected tail expert); the minimum-score rule for
  predicted admissions (no release of a higher-score expert); the
  protected experts are skipped, never forced; the event-driven wait
  (no busy-wait, the wait names the release event).
- Cooldown (7.7): a demoted/tail-released expert is not re-admitted by
  a predicted request within T_c tokens; a P0 is never gated; the
  coalescing (one in-flight transfer per expert).
- Edge cases (7.8): the new expert (zero score, the tie-break
  position); the cold cache; the all-protected device (the promotion
  defers, the CPU execution is chosen); the one-expert budget; the
  zero-expert budget; the floor (the release stops at the floor).
- Determinism: two full runs (a scripted sequence of thousands of
  cycles) produce identical state traces (counters, ranking, windows,
  scheduled transfers).

### 20.4 SSD I/O correctness (step 3, no GPU)

Objective: exact expert-weight reconstruction from the GGUF and safe
asynchronous I/O. FLOW 2 is CUDA-independent: host I/O and host memory
only; no GPU in the test loop.

Byte-exactness (setup: the reference GGUF, the model loaded normally,
the isolated host harness):

- Correct tensor locations and file offsets (the section 12 formula:
  GGML strides + GGUF general.alignment, cross-checked against the
  loader's own materialized offsets on a tensor sample).
- Quantized block sizes and alignment (the UD-IQ4_XS block layout; no
  assumption of one range per tensor).
- Fused gate/up layouts (the per-expert ranges spanning the fused
  tensor regions).
- Multiple GGUF shards (the reference model is 3 shards; shard
  boundaries handled).
- Correct expert identity across layers (the region(e) mapping; no
  cross-layer bleed, per-layer checksums).
- Exact expected byte counts per (layer, expert).
- Integrity: the loaded bytes compared against the trusted source
  ranges; the load-time checksum (18.4) computed and recorded.

I/O behavior (each case exercised and logged):

- Complete reads.
- Partial reads (interrupted at a chosen range boundary).
- Read cancellation.
- Read preemption by a mandatory request (at the next safe boundary).
- Resume from a valid partial buffer (missing ranges only; the loaded
  ranges untouched).
- Repeated requests for the same expert (coalesced, one read).
- Priority promotion during an active read (predicted -> mandatory).
- End-of-file, short-read and I/O errors (injected; the mandatory
  failure path: bounded retries then the explicit error, no crash, no
  silent surrogate; the predicted failure: the drop, the release).

Safety rules:

- No active I/O may write into a buffer that has been released or
  reassigned (canary checks; the reservation is released only after
  the I/O is confirmed complete or confirmed cancelled).
- Preemption is validated at real safe I/O completion/cancellation
  boundaries (section 6), not mid-range.
- A RAM_PARTIAL buffer is never published as RAM (the state assertion).

### 20.5 RAM window and repositioning tests (step 3)

Objective: the complete RAM window and the FLOW 1 repositioning under
stress, driven by the UERM core and a mock inference (scripted
selections, completions and releases).

RAM window (section 7.6, section 11):

- The tail release under pressure: the release order is the rank order
  (the lowest rank first); the protected experts are skipped; the
  release stops immediately when sufficient (never more than
  necessary); a released expert returns to the SSD state with its
  counters and its rank unchanged (D9: an ordinary removal).
- The admission: the mandatory always admitted (down to the floor);
  the predicted at the minimum score (deferred when the rule is not
  satisfiable); the free-list reuse (exact-size, no padding, the
  reused allocation is the one released).
- The floor: the single-largest-expert capacity; the sequential
  load/compute/release sequence without deadlock (the event-driven
  waits, no spin); the --moe-ram-cap honored as a growth bound.
- The physical contraction: the free-listed allocations released
  first; the pinned release (the DMA completed, the registration
  released) before the OS release; never below the floor + the active
  operations.
- The pinned/pageable: the pinned allocation path and the CPU-buffer
  fallback path (section 11); the total capacity never bounded by the
  pinned limit.

FLOW 1 promotions (section 2):

- The re-validation: the checksum match publishes the VRAM state; the
  injected mismatch rolls back (the slot freed, the physical state
  stays RAM, the RAM copy re-validated, the explicit log); an expert is
  never
  reported VRAM-resident before the transfer completes and the
  checksum passes (invariant 7, the state-timing assertion).
- The single residency copy (section 5): in steady state (no in-flight
  transfer) at most one valid copy per expert (the assertion on the
  state after every completion); the source stays valid during the
  transfer (the compute from the RAM source during a TRANSFERRING,
  trace I).
- The minimum transfer (D14): no promotion or demotion is scheduled
  without a window membership change since the last physical sync of
  the expert (the schedule-log assertion); equal scores and stable
  membership produce zero transfers.
- The no-invalidation (D12, invariant 6): an expert with a live
  compute reference is never demoted while referenced (assertion);
  the demotion is retried on the release event, never forced.
- The deferral: a promotion without free space (all candidates
  protected) defers; the expert executes on the CPU; the promotion
  completes on the next release event.

### 20.6 Numerical correctness (step 4)

Objective: the streamed execution is numerically the model.

- The all-resident GPU-only path: the full logits bit-identical to
  the standard graph on the fixed prompts (the per-expert
  independence and the preserved reduction order are the argument,
  section 14; the measurement is the proof).
- The mixed CPU/GPU path: within the documented tolerance policy -
  the max absolute logit difference, the per-position cosine
  similarity, and the generated-token agreement under controlled
  teacher-forced sequences; the tolerance is justified by the backend
  arithmetic difference (the CPU kernels, the accumulation types),
  documented per quantization format.
- The router invariance: the selection tensors (the sel of every
  layer) identical to the baseline run (asserted, the UERM changes
  where the weights live, never what the router selects).
- The reduction order: the combine in the original rank order
  (asserted from the graph structure).
- The churn (the scenario J): after N repeated eviction/reload
  cycles (N large, the scripted moving distribution), the logits
  remain within the tolerance policy (the checksums re-validate every
  load and every transfer; the weights are the original bytes,
  section 12).

### 20.7 Missing-expert progress (step 4)

Objective: the mandatory path always completes and never deadlocks.

- The P0 load completes and the unit runs (the scenario C/E): the
  wait is bounded by the read; the other units run meanwhile.
- The preemption (the scenario H): the P0 preempts the predicted read
  at the next safe boundary; the predicted resumes or drops.
- The persistent I/O failure: the explicit error, the no-silent-
  surrogate (invariant 6), the clean step abort.
- The floor operation (the scenario F/G at the RAM floor): the
  sequential sequence, no deadlock (the event waits are named).
- The TRANSFERRING selection (the scenario I): the CPU unit from the
  valid RAM source while the DMA completes; the next token gets the
  GPU unit.

### 20.8 Prediction bookkeeping (step 6)

Objective: the D10 invariance and the prediction usefulness.

- The logits invariance: with the prediction on vs off (same flags
  otherwise, same seed), the full logits are identical - the
  predictions change only the preloading and the retention, never
  the computed values (the assertion on the logits and on the sel
  tensors).
- The D10 prohibitions at the core level: a prediction never changes
  a hit counter, a score, a window membership or a VRAM residency
  (the state-trace assertion on the scripted sequences with the
  installed predictions).
- The install rules (9.1): the newer-generation-only replace; the
  progressive expiry (the layer execution expires the position-0
  entries); the no reactivation of expired layers; the gap handling
  (the skipped capture).
- The effectiveness (measurement B of the previous revision): the
  precision/recall of the predicted top-24 against the actual router
  selections, per horizon position; the prefetch hit rate (the
  predicted loads actually used within the horizon); the SSD
  bandwidth and read count with vs without prediction (the P0-only
  comparison).

### 20.9 Fault injection and deadlock scenarios (steps 3-5)

- The storage failures: the injected short read / I/O error (20.4);
  the mandatory -> the explicit error; the predicted -> the drop.
- The transfer corruption: the injected checksum mismatch (20.5);
  the rollback, the re-load, the no silent surrogate.
- The allocation failures: the OS allocation failure -> the
  contraction -> the retry; the pinned allocation failure -> the
  CPU-buffer fallback (section 11).
- The device budget exhaustion: the all-protected device -> the
  deferral -> the CPU execution (the deferral is measured, invariant
  8, never a silent fallback).
- The deadlock scenario suite: the floor + all-protected +
  preemption storm + the promotion/demotion churn; every wait is
  named (the release event, the completion event); the suite asserts
  forward progress on every scenario (the bounded completion).
- The shutdown (18.10): the deterministic drain (the in-flight I/O
  completes or is safely cancelled; the DMA completes; every resource
  released exactly once).

### 20.10 Multi-GPU window tests (steps 3-5)

- The ownership (8.1): the expert-to-device map from the standard
  placement (asserted against the framework's layer map).
- The window derivation (8.2): the greedy fill per device (the
  budget, the stop rule); the per-device independence (8.4: a score
  change of one device's experts does not reshuffle the other
  device's window when the relative order of its own experts is
  unchanged).
- The no non-local copies (assertion): every VRAM-resident expert is
  owned by the device that holds its copy (8.2: a copy is useful only
  on the owning device).
- The separate budgets: the exhaustion of one device never suspends
  the other (8.5); the shared RAM population is the exchange point
  (8.3): a demotion on either device enters the one population.
- The zero/one-expert budgets per device (7.8, 8.6).

### 20.11 Overlap validation (step 5, D11, D16)

Objective: the actual CPU/GPU overlap, measured on the integrated
system (not an isolated microbenchmark gate, D17).

- The per-layer decomposition (the instrumentation): the T_GPU of the
  GPU group, the T_CPU of the CPU group, the sync overhead, the
  combine time, per layer and in aggregate.
- The concurrency measure: the concurrent T_layer vs the serial
  T_layer (the serial flag mode) vs max(T_CPU, T_GPU) + sync; the
  overlap ratio (the hidden fraction of the smaller of the two);
  reported per scenario (A-J) and on the benchmark prompts.
- The no-silent-fallback assertion: with the concurrent flag on and
  the path supported, the concurrent path is used (the execution
  log); a fallback to serial is explicit and logged (invariant 8).
- The contention effects: the PCIe and the host-memory bandwidth
  contention between the concurrent transfers (the promotions) and
  the compute (the measurement, the optimization input of step 7).
- The numerical re-confirmation: the 20.6 equivalence holds with the
  concurrent execution (the concurrency changes WHEN, never WHAT,
  section 14).

### 20.12 Backward compatibility (every step)

- The flag-off path: with all the new flags off, the graph shape,
  the allocations, the logits and the performance are the unmodified
  baseline (the 20.2 baseline 1, re-run at every step that touches a
  shared source; the audit: no extra allocation, no graph change,
  zero overhead - the step 2 verification pattern).
- The flag combinations: each flag independently toggleable (D18):
  the streaming without the prediction, the prediction without the
  streaming (the capture only), the serial without the concurrent,
  the cooldown 0 / default.
- The S2 baseline compatibility: the S2 flags (--moe-cache-mib /
  --moe-fill-op) coexist with the new flags where the paths do not
  conflict (documented per combination).

### 20.13 Full-system performance (step 7)

The component measurements (the decision record section 7):

- The end-to-end: the TTFT and the decode throughput (tokens/s),
  warm and cold, against the step 0 recorded references, on the
  reference configuration.
- The CPU execution: the per-layer CPU time, the per-unit time, the
  thread utilization (the 12 threads).
- The GPU execution: the per-layer GPU time, the per-group time.
- The PCIe: the negotiated links measured (N7, not hardcoded), the
  H2D/D2H transfer bandwidth of the expert sizes, the promotion and
  the demotion transfer times.
- The SSD I/O: the sustained read bandwidth (the reference ~470 MB/s,
  measured on the actual device), the per-expert read latency, the
  preemption and the resume overhead.
- The synchronization: the router-result wait (the fine-grained event
  wait, section 14), the combine barrier time, the callback latency.
- The residency movements: the promotion/demotion/load counts and
  bytes per token and in aggregate; the churn rate vs the cooldown
  bound (7.7); the window stability (the membership change rate).
- The prediction: the predictor latency and contention (the
  calibration, section 10), the prefetch effectiveness (20.8).

The optimization loop (D17): every iteration is measure -> identify
the bottleneck -> the flag-gated optimization -> re-measure; the
decisions are taken on the full-system evidence (D16); the flag-off
baseline is re-run at every iteration (20.12).

------------------------------------------------------------------------
## 21. Genuine technical blockers

This section is the risk register of the approved UERM architecture
(sections 1-20). It records the unresolved implementation risks, the
physical limitations, the feasibility dependencies and the possible
blockers, with the current evidence status of each item. It does not
change any approved requirement.

Current engineering evidence, stated accurately:

- The pre-work is complete and execution-verified: the step 0 baselines
  (CPU part) and the step 1 head export/replay/equivalence (user
  approved: replay max_abs 4.1e-5, top-24 full-set 48/48 on the
  validated trace slice). The S2 tree and the step 2 capture toolchain
  are built; the flag-off zero overhead is verified by execution; the
  flag-on node delta is ~ +960.
- No part of the UERM engine is implemented; nothing below about the
  engine is runtime-verified. Every code-line citation is a source
  inspection result, not an execution result.
- One major feasibility dependency is not settled by design alone:
  the per-layer concurrent CPU/GPU execution mechanism (section 14,
  constraint 1; D11). The step 5 work item exists to identify the
  exact obstacle, with the exact API usage, against the actual
  GGML/CUDA infrastructure (section 21.1).
- Several risks have design-level solutions that are credible from
  source inspection (backend events, host callbacks, the scheduler
  split boundary, the loader materialization hooks). Credible is not
  verified: each item names the step and the test that verify it.
- No genuine contradiction in the approved architecture was found in
  this review.

Evidence status labels:

    VERIFIED: verified in existing source (code inspection; not
    runtime), or execution-verified by the completed pre-work.
    SUPPORTED: technically supported by design, not implemented.
    REQUIRES-VALIDATION: requires implementation validation (the
    test at the named step).
    REQUIRES-MEASUREMENT: requires hardware measurement.
    UNVERIFIED-DEPENDENCY: unverified feasibility dependency (step 5
    work item).

Blocking classes (used in 21.11):

    BLOCKING-NEXT: blocks the next implementation step that lists
    it.
    BLOCKING-LATER: blocks only a later step.
    MEASURE: non-blocking; requires measurement.
    ACCEPTED: accepted physical or design limitation.

Step numbers refer to the section 19 roadmap (decision record
section 7): 1 capture report; 2 UERM core; 3 asynchronous loading and
repositioning; 4 numerical baseline; 5 per-layer concurrency; 6 Head
184 integration; 7 full-system benchmark and optimization.

The risk item IDs are local to this section: the prefixes F, C, H, M,
MG, DL, NC, SD, PF. The unprefixed D and N citations (D11, N5, N7, ...)
refer to the decision record, not to risk items.

Superseded items from the original blocker list (for traceability):

- The four-category RAM eviction and the adaptive LFU VRAM eviction
  risks: removed with the architecture (the UERM boundary-crossing
  governance of section 7 replaces both; the risk items below refer
  to the UERM mechanisms).
- The "one re-admission per epoch" anti-oscillation rule: replaced by
  the transfer cooldown and coalescing (section 7.7, N5 resolved).
- The fixed-K pipeline, the hardcoded B rounds, the arbitrary memory
  thresholds: removed with the architecture (no fixed round count, no
  empty launches; capacity from real commitments, section 11).
- Uniform largest-expert RAM slabs: superseded by per-expert exact-
  size allocation (section 11); the floor remains the largest expert
  (3,481,600 B reference).
- Experimental KVEX memory pools / dynamic KV-cache: outside the
  first implementation scope (section 11: standard allocators, static
  KV pool).
- The bit-identical CPU/GPU assumption: replaced by the tolerance
  policy (21.8, NC6/NC8).

21.1 Feasibility dependency: per-layer concurrent CPU/GPU execution

The D11 mechanism (section 14: the per-layer partition into the GPU
unit group and the CPU unit group, started concurrently, the combine
barrier at the dependency point) is the major technical feasibility
dependency of this design. The exact requirements, and what the
source shows:

1. Runtime partitioning of the router-selected experts.
   SUPPORTED. The selection is read on the CPU through the fine-
   grained G1 sel event synchronize (section 14; the existing S2
   instance, llama-moe-cache.cpp:649-650 - one event synchronize per
   MoE layer, an accepted per-layer cost). The partition (GPU / CPU /
   MISSING, 18.2) is a host-side set operation over the UERM
   physical state. No new GGML mechanism is required.
2. Execution of the GPU unit group beside the scheduler splits.
   UNVERIFIED-DEPENDENCY. The scheduler drives the layer cgraph
   sequentially (one cgraph per layer, the standard model); no
   existing mechanism enqueues a partial MoE region after the
   scheduler has passed the layer. The S2 fill op already forces a
   split boundary at the fill point (llama-graph.cpp:2596-2601), so
   the boundary exists; extending it to engine-driven GPU-group
   launches beside the scheduler's splits is the work item (section
   14 constraint 1).
3. Execution of the CPU unit group while the GPU group is in
   flight.
   SUPPORTED, REQUIRES-VALIDATION. The CPU units execute on the
   engine's own ggml context and the CPU backend, fully independent
   of the CUDA backend and its compute stream: no GGML/CUDA coupling
   on this side. The question is not whether the CPU backend can
   compute while the GPU group runs (it can: separate context,
   separate backend), but the integration: the CPU unit subgraphs
   (get_rows from the RAM allocation, mul_mat_id, act, mul_mat) are
   built on the engine context, evaluated on the CPU thread pool
   (12 threads, the reference hardware), and their result H2D is
   stream-ordered before the combine. The combine is enqueued only
   after every required unit (GPU group completion event + CPU group
   completion + the CPU result H2D). Step 5 identifies the exact
   obstacle, if any, with the exact API usage; "identify the exact
   obstacle" is the step 5 deliverable (section 19), not an
   assumption.
4. Complete expert FFN execution.
   VERIFIED (kernel level). The individual ops are standard and are
   executed today in the S2 fill path (llama-graph.cpp:2111,
   2585-2604). What is unverified is their composition into the
   dynamically driven GPU group and the CPU group, not the kernels.
5. Correct scheduling across GPU streams.
   SUPPORTED. Raw CUDA streams/events on the device context (section
   11 scope; the backend unmodified). Per device: copy stream,
   compute stream, predictor stream - independent.
6. Synchronization with DMA completion.
   SUPPORTED (API), REQUIRES-VALIDATION (usage). cudaEventRecord +
   cudaLaunchHostFunc on the copy stream; the promotion completion
   callback (18.5). The backend event API records only on the
   backend's own compute stream (ggml-cuda.cu:5090-5094, constraint
   2), so the cross-stream events use raw CUDA; there is no non-
   blocking query (constraint 3), so completion knowledge comes from
   the host callback. Standard CUDA usage; the risk is integration,
   not capability.
7. Preservation of numerical dependencies.
   SUPPORTED. Per-expert independence + the router-order add chain
   (llama-graph.cpp:2533-2546); the combine is enqueued only after
   every required unit's work is enqueued; stream order and the
   CPU-group completion guarantee the ordering. Bit-identical
   equivalence on the GPU-only path is a validation objective
   (section 20.6), not an established result.
8. Reuse of existing GGML/CUDA kernels.
   VERIFIED. No kernel modification: the unit groups use the
   standard ops (section 17 kernel policy); the original grouped
   path is retained as the all-resident fast path.
9. Interaction with CUDA graph capture.
   VERIFIED (constraint, from source). The host-driven engine path
   is not capture-safe (ggml-cuda.cu:2905-2912, constraint 4); the
   all-resident device-map path is capture-compatible (section 14).
   Engine-on MoE layers are excluded from capture when the engine is
   on; documented, flag-guarded behavior, not a defect (F4).

If the proposed solution is not feasible (constraint 1 or 2 fails):

- report the blocker with the precise gap (the step 5 obstacles
  document);
- the minimum architectural decision requiring user approval: keep
  the serial execution mode (GPU group, then CPU group, then the
  combine - the correctness-testing mode of D11, already a first-
  implementation path in step 4) as the only execution mode. This
  preserves all correctness, resource safety and FLOW 1/FLOW 2
  behavior; what is lost is the CPU/GPU overlap (a performance
  limitation, PF1), not a correctness blocker;
- do not silently degrade: the serial mode is explicit, flag-
  selected, and the overlap report (section 20.11) states which
  constraint blocked the concurrent path.

Independence: the UERM core (step 2), FLOW 2 (step 3), FLOW 1
(step 3) and the non-concurrent numerical baseline (step 4) have no
dependency on the constraint 1/2 verdict; only step 5 and later
require a go.

F1 - Per-layer unit-group drive beside the scheduler splits
    (constraint 1).
    Component: section 14; section 17 items 5.2/5.4.
    Evidence: UNVERIFIED-DEPENDENCY (the split boundary exists per
    source inspection; the drive mechanism does not).
    Severity: high - gates step 5; does not gate steps 2-4.
    Resolution: step 5 (identify the exact obstacle; implement or
    the documented minimum decision).
    Verification: the step 5 obstacles document; section 20.11
    (the launch audit, the measured overlap, no empty launches).
    Mitigation: the serial mode as the only mode (the minimum
    decision above).
    Residual: no CPU/GPU overlap; the layer time is the serial sum
    (PF1).

F2 - Raw CUDA cross-stream events on the device context
    (constraint 2).
    Component: section 14; section 17 items 1.4/3.1.
    Evidence: SUPPORTED (the backend event API is own-stream-only,
    ggml-cuda.cu:5090-5094; raw CUDA on the device context is the
    designed route; no backend modification required).
    Severity: medium - every engine DMA/compute synchronization
    depends on it.
    Resolution: step 3.
    Verification: section 20.5 (the event timeline of the promotion
    completion; no unintended device-wide synchronization).
    Mitigation: a backend API extension for cross-stream events
    (a larger change, outside the first implementation scope).
    Residual: none expected; the fallback is an architectural
    change requiring approval.

F3 - Host-callback completion (constraint 3).
    Component: 18.5 (the promotion completion); section 17 item
    1.4.
    Evidence: SUPPORTED (no non-blocking query in the backend event
    API; cudaLaunchHostFunc is standard CUDA).
    Severity: medium - the host callback is the only completion
    path of the FLOW 1 protocol.
    Resolution: step 3.
    Verification: section 20.5 (the callback actions; the lock
    discipline; the race at the callback boundary).
    Mitigation: the blocking event synchronize (the documented
    fallback; the fine-grained G1 sync already uses it for the sel
    read).
    Residual: a bounded blocking wait per completion; no deadlock
    (the waiting thread holds no FLOW 2 resource, 21.2).

F4 - CUDA graph capture exclusion (constraint 4).
    Component: the capture path (ggml-cuda.cu:2905-2912); section
    14.
    Evidence: VERIFIED (source).
    Severity: low - documented behavior.
    Resolution: step 4 (the exclusion verified in the baseline).
    Verification: section 20.12 (no capture regression on non-MoE
    graphs and on the S2 path; the engine-on MoE layers excluded).
    Mitigation: the all-resident device-map path is capture-
    compatible; users requiring full-graph capture run the engine
    off.
    Residual: engine-on MoE layers are never captured.

21.2 Resource ownership and deadlock risks

The distinction, required for every item below:

- Deadlock: a wait cycle in which no participant can make
  progress. The design argues none exist (18.11); this section
  lists the candidate cycles and the guarantee that breaks each.
  The claim is not verified until the step 3-5 stress tests
  (sections 20.5/20.7/20.9) pass; until then it is SUPPORTED, not
  VERIFIED.
- Legitimate I/O wait: the worker waits for the disk, the reader
  waits for the worker. Bounded by the device; not a defect.
- Recoverable resource exhaustion: at floor capacity a request may
  wait on the release event until a consumer releases. Progress is
  guaranteed by the release obligations (18.11), not by extra
  capacity.

DL1 - FLOW 1 waits for FLOW 2 delivery; the FLOW 2 worker waits
    for RAM.
    Component: sections 3/6/18.4; 18.11 items 1-2.
    Evidence: SUPPORTED (design argument); REQUIRES-VALIDATION
    (stress).
    Severity: high - a cycle here freezes the engine.
    Resolution: step 3 (the worker and the admission).
    Verification: sections 20.5/20.9 (RAM pressure while a DMA is
    in flight; the floor test; the shutdown with pending
    requests).
    Guarantee: FLOW 2 loads into RAM independently of the VRAM
    state; the admission wait (18.7) is signalled by tail release,
    promotion completion (the RAM allocation returns to the free
    list) or compute release - none of which require FLOW 1 to hold
    a resource. No cycle.
    Mitigation: none required if the argument holds; the stress
    tests are the closure.
    Residual: none expected; a revealed cycle is a design defect
    requiring re-review, not a tuning.

DL2 - An active DMA holds the RAM reference while VRAM space is
    unavailable.
    Component: sections 2/5; 18.5; 18.11 item 4.
    Evidence: SUPPORTED; REQUIRES-VALIDATION.
    Severity: high.
    Resolution: step 3.
    Verification: section 20.5 (the deferral case); section 20.9
    (VRAM pressure while computation is active).
    Guarantee: no VRAM slot is allocated up front; a destination is
    reserved per promotion when the demotions have freed the space
    (7.4); an expert that cannot fit is DEFERRED (it keeps executing
    from RAM on the CPU) instead of waiting. An in-flight DMA never
    waits on VRAM; the callback publishes or rolls back.
    Mitigation: the deferral to CPU execution is the design-level
    answer (complete at step 3).
    Residual: none - the deferral is defined behavior and is
    measured (invariant 8).

DL3 - Predicted SSD reads block mandatory requests.
    Component: section 6; 18.4; 18.11 item 3.
    Evidence: SUPPORTED; REQUIRES-VALIDATION.
    Severity: medium - bounded wait, not a cycle.
    Resolution: step 3.
    Verification: section 20.4 (the preemption case); section 20.9
    (the mandatory request during predicted I/O).
    Guarantee: a P0 preempts an active predicted read at the next
    safe boundary (between ranges); the predicted load parks
    (RAM_PARTIAL) instead of evicting higher-priority useful data
    (18.4). The mandatory wait is bounded by the single in-progress
    range (SD5).
    Mitigation: n/a (the bound is by construction).
    Residual: a P0 arriving mid-range pays the rest of that range
    (bounded; measured at step 7).

DL4 - A RAM_PARTIAL buffer neither released nor completed.
    Component: 18.4; 18.11 item 6.
    Evidence: SUPPORTED; REQUIRES-VALIDATION.
    Severity: medium - a stuck RAM_PARTIAL is permanent capacity loss.
    Resolution: step 3.
    Verification: section 20.4 (the partial/cancel/resume cases);
    section 20.9 (the cancellation during partially completed
    reads).
    Guarantee: release requires confirmed completion or confirmed
    cancellation; a RAM_PARTIAL buffer is never published as RAM;
    resume reads the missing ranges only; an expired prediction
    drops the load and releases the allocation.
    Mitigation: n/a (the rules are by construction).
    Residual: none expected; the canary tests close it.

DL5 - Multiple deliveries of the same expert; duplicate release
    attempts.
    Component: the 18.4 state machine; 18.11 item 5.
    Evidence: SUPPORTED; REQUIRES-VALIDATION.
    Severity: high - a double-free is silent corruption.
    Resolution: step 3.
    Verification: section 20.5 (the duplicate delivery); section
    20.9 (the duplicate release).
    Guarantee: per-expert state is a single state machine (section
    5); the coalescing (7.7) keeps one in-flight transfer per
    expert; a second delivery into RAM is rejected; a transfer
    reference is released by exactly one of the promotion completion
    paths; a compute reference by the per-unit completion.
    Mitigation: n/a.
    Residual: none expected; the state machine is the closure.

DL6 - Multiple devices consume one RAM expert.
    Component: sections 5/8.3 (the shared RAM population).
    Evidence: SUPPORTED; REQUIRES-VALIDATION.
    Severity: high - a premature release corrupts an in-flight DMA
    or an active CPU compute.
    Resolution: step 3 (the references), step 5 (the multi-GPU
    validation).
    Verification: section 20.10 (the cross-device assertion);
    section 20.6 (the multi-GPU case).
    Guarantee: the references (reservation, transfer, compute,
    execution) are independent per use; the RAM buffer is released
    only when the last reference reaches zero (section 5).
    Mitigation: n/a.
    Residual: single-GPU operation is unaffected and fully
    supported.

DL7 - Simultaneous completion notifications.
    Component: section 4 (the short critical sections on the
    physical sets); 18.4/18.5.
    Evidence: SUPPORTED; REQUIRES-VALIDATION.
    Severity: medium.
    Resolution: step 3.
    Verification: section 20.5 (a new request arriving during a
    completion); section 20.9 (the simultaneous completions).
    Guarantee: the callbacks are non-blocking short atomic state
    transitions; completion actions are idempotent or rejected per
    state; the policy state is single-writer (observe_routing,
    section 4) so two callbacks can never both re-rank; the state
    is never double-published.
    Mitigation: n/a.
    Residual: none expected.

DL8 - Shutdown or error handling with operations in flight.
    Component: 18.10 (the deterministic drain).
    Evidence: SUPPORTED; REQUIRES-VALIDATION.
    Severity: medium - a leak at shutdown, not a runtime freeze.
    Resolution: step 4 (the engine wired, the shutdown path).
    Verification: section 20.9 (the shutdown case; the shutdown
    with pending requests; the allocation failures).
    Guarantee: shutdown completes or cancels every outstanding I/O,
    DMA and unit group before any resource is released; every wait
    names the condition that the drain signals.
    Mitigation: n/a.
    Residual: none expected.

DL9 - The floor configurations: one largest expert in RAM, one
    expert per VRAM window.
    Component: section 11 (the floor); 18.11 items 2/4/5; section
    7.6.
    Evidence: SUPPORTED (the argument); REQUIRES-VALIDATION.
    Severity: high - the worst-case configuration; a cycle here is
    a freeze under normal operation.
    Resolution: step 3.
    Verification: section 20.5 (the floor test: several sequential
    mandatory requests, canary-clean; the one-expert and zero-
    expert device windows, 7.8/8.6).
    Guarantee: at the floor, the sequential mandatory requests
    complete: load e1, compute, release, load e2; the admission
    wait (18.7) is signalled by the compute release; no up-front
    allocation means no permanent hold.
    Mitigation: n/a (the floor is the minimum, not a failure).
    Residual: throughput at the floor is dominated by I/O (PF2/PF3);
    correctness is unaffected.

DL10 - A prediction worker delayed or unavailable.
    Component: section 9; 18.9.
    Evidence: SUPPORTED; REQUIRES-VALIDATION.
    Severity: low.
    Resolution: step 6 (the integration); the property exists by
    construction from step 4 (the bounded queue).
    Verification: section 20.9 (the predictor unavailability);
    section 20.8 (the lifecycle).
    Guarantee: the predictor owns no resource the mandatory path
    needs; its job queue is bounded and drops, never blocks;
    predictions affect only the SSD queue priorities and the
    predicted admissions (D10).
    Mitigation: predictions off is the safe state.
    Residual: none - the mandatory path is unaffected by
    construction.

21.3 CPU execution feasibility

The requirement (section 1, D11): the RAM-window units of every
layer execute on the CPU from the RAM allocation (the original
quantized bytes), concurrently with the GPU group. The existing CPU
kernels are not assumed automatically compatible with the streamed
tensor representation; C2 is exactly that check.

C1 - Reuse of the GGML CPU operations.
    Component: section 14; section 17 item 5.5.
    Evidence: VERIFIED (source). The CPU mul_mat_id exists and is
    generic: ggml-cpu.c dispatches on src0->type via
    type_traits_cpu[type].vec_dot; it already handles i02 == -1
    (zero-fill and skip) and asserts the id range. The unit subgraph
    ops (get_rows, mul_mat_id, act, mul_mat) are standard CPU ops.
    Severity: low (the mechanism exists).
    Resolution: step 4 (the composition into the CPU unit group).
    Verification: section 20.6 (the mixed CPU/GPU logits within the
    tolerance policy).
    Mitigation: n/a.
    Residual: none at the kernel level; C2 covers the type
    question.

C2 - Quantization and layout compatibility of the streamed expert
    tensors on the CPU.
    Component: section 14; the init check (18.7 scope).
    Evidence: REQUIRES-VALIDATION. The CPU mul_mat_id requires a
    registered CPU vec_dot for src0->type and a non-permuted src0
    row. The reference model's expert tensors (the UD-IQ4_XS mixed
    quantization: IQ4_XS / Q4_0 block types) have CPU vec_dot
    kernels; but the expert weights of this model have never run on
    the CPU in the standard configuration, so coverage is a source-
    verified inference, not an established fact. The reference CPU
    is 6 cores / 12 threads (i5-12400F): the CPU group throughput
    is bounded by that (the ~25 t/s ceiling estimate, decision
    record section 9), measured at step 7.
    Severity: high for step 4 - the CPU path is useless if a type
    is unsupported.
    Resolution: step 4 (the per-quantization compatibility check
    at engine init: enumerate the expert tensor types from the
    GGUF, verify each has a CPU vec_dot (and a CUDA kernel on the
    GPU path), surface an unsupported format as an explicit init
    error, never a silent routing).
    Verification: the init check itself; section 20.6 (the mixed
    logits within the documented tolerance).
    Mitigation: none for an unsupported type - the engine refuses
    the engine mode for that model at init.
    Residual: a model whose expert types lack a CPU vec_dot has no
    CPU path; the refusal is the supported behavior.

C3 - Activation and result movement (the D2H input, the H2D
    result slice).
    Component: section 14; 18.3.
    Evidence: SUPPORTED. Standard cudaMemcpyAsync on the copy
    stream; the CPU result is H2D into the result buffer consumed
    by the combine; the combine waits on the H2D completion (the
    barrier at the dependency point, spec section 4).
    Severity: medium.
    Resolution: step 4.
    Verification: section 20.6 (the mixed CPU/GPU logits).
    Mitigation: n/a.
    Residual: the D2H/H2D traffic adds to the PCIe load (PF4).

C4 - RAM reference held through the CPU computation; numerical
    correctness.
    Component: section 5 (the compute reference); 18.3.
    Evidence: SUPPORTED. The RAM buffer is protected by the compute
    reference while the CPU unit runs; released after the actual
    last use (the per-unit completion). The CPU FFN uses the same
    quantized bytes as the GPU path but different arithmetic - the
    tolerance policy of section 20.6 applies (not bit-identical).
    Severity: medium.
    Resolution: step 4.
    Verification: section 20.6 (the mixed logits); section 20.9 (
    the RAM protection window assertion).
    Mitigation: n/a.
    Residual: none expected.

21.4 Head 184 risks

Two separate questions, neither assumed before testing:

    A. Does the native implementation reproduce the reference
       predictor? (the step 1 pre-work: DONE, execution-verified -
       replay max_abs 4.1e-5, top-24 full-set 48/48 on the
       validated trace slice)
    B. Are its predictions useful enough to improve expert
       residency and inference throughput? (step 6)

The predictor is advisory: P0 mandatory traffic always comes from
the actual router; the system is numerically correct with or
without predictions (section 9).

H1 - Actual checkpoint architecture and metadata.
    Evidence: VERIFIED (the step 1 pre-work: the checkpoint
    inspected, the exact tensor list and dtypes verified against
    the checkpoint itself, not the documentation).
    Severity: resolved.
    Verification: the step 1 report (user approved).
    Residual: none.

H2 - Reliable GGUF conversion (the offline tool).
    Evidence: VERIFIED (the head184.gguf loads through the standard
    GGUF mechanism; the step 1 replay consumed it).
    Severity: resolved.
    Residual: none.

H3 - Native GGML operator support.
    Evidence: VERIFIED (the graph builds and evaluates on the CPU
    backend; the step 1 replay ran it). GPU backend support for the
    predictor is an open calibration item (H7).
    Severity: resolved for the CPU backend.
    Residual: the GPU backend calibration at step 6 (H7).

H4 - Exact five-tap capture semantics.
    Component: section 10 (the taps (0,12,24,36,47)); the step 2
    capture (qwen4exp.cpp tap, the stats, the ids).
    Evidence: REQUIRES-VALIDATION (the live capture run is user-
    run; the replay pipeline is validated without the model on the
    trace slice). The tap points exist in the source; the semantics
    (which tensor, which position, the normalization state) must
    match the Python training pipeline exactly.
    Severity: high for (B); none for correctness - the taps are
    read-only observations, the engine is unaffected.
    Resolution: step 1 (the capture-equivalence report, the gate
    for step 6).
    Verification: section 20.8 (the capture self-consistency; the
    replay equivalence).
    Mitigation: predictions off until the equivalence is
    established (the gate).
    Residual: none for the engine.

H5 - Router statistics and their timing (the 240 statistics).
    Evidence: REQUIRES-VALIDATION (same capture gate as H4).
    Severity: high for (B); none for correctness.
    Resolution: step 1.
    Verification: section 20.8 (the statistics with their original
    semantics).
    Known issue: one statistic uses log(probs) on the full 512-way
    softmax f32; a prob underflow to 0 gives NaN. The capture
    validator reports NaN/Inf as warnings; the issue is revisited
    only if the capture report shows NaN contamination affecting
    the replay equivalence.
    Residual: none for the engine.

H6 - Previous/current token alignment; prediction horizon
    alignment.
    Component: section 9.1; 18.9.
    Evidence: SUPPORTED (the absolute token position tagging; the
    generation rules); REQUIRES-VALIDATION under live traffic.
    Severity: medium for (B).
    Resolution: step 1 (the capture tagging), step 6 (the horizon
    alignment).
    Verification: section 20.8 (the temporal alignment; no stale
    predictions).
    Mitigation: the installed-generation assertion; a stale
    prediction is dropped, never applied.
    Residual: none for the engine.

H7 - CPU versus GPU backend execution of the head.
    Component: section 10.
    Evidence: CPU VERIFIED (the step 1 replay); GPU REQUIRES-
    VALIDATION. The head is small (33,492,992 parameters, 3 layers);
    it is expected to run on both; the per-backend tolerances are
    documented.
    Severity: low.
    Resolution: step 6 (the backend calibration).
    Verification: section 20.8 (the per-backend tolerances).
    Mitigation: the CPU backend is the guaranteed one; the GPU
    backend is an optimization for the predictor latency (PF5).
    Residual: a GPU backend without full op support falls back to
    the CPU.

H8 - Prediction latency and total-inference overhead; late,
    unavailable or inaccurate predictions.
    Component: section 9; 18.9; PF5.
    Evidence: REQUIRES-MEASUREMENT (the latency/overhead on the
    integrated system); REQUIRES-VALIDATION (the late/unavailable
    behavior). The research reference (8.14 ms mean / 9.29 ms p95
    on 6 CPU threads) is an offline PyTorch measurement, not a
    runtime value of the GGML port.
    Severity: performance for (B); none for correctness -
    inaccurate predictions only waste prefetch; the mandatory path
    is unaffected.
    Resolution: step 6 (the measurement and the behavior
    validation); step 7 (the contention with the CPU group on the
    12 threads).
    Verification: section 20.8 (the on/off measurements); section
    20.9 (the predictor unavailability; the queue saturation).
    Mitigation: the bounded job queue drops, never blocks; the late
    predictions are handled by the generation and expiry rules
    (9.1).
    Residual: if the head inference is slower than the decode
    interval on the available hardware, the prediction coverage
    degrades (PF5); the system remains correct.

21.5 SSD and GGUF loading risks

SD1 - Correct quantized expert offsets and byte ranges.
    Component: section 12.
    Evidence: SUPPORTED (the formula: GGML strides + GGUF
    general.alignment padding); REQUIRES-VALIDATION.
    Severity: high - a wrong offset is silently wrong weights
    until the checksum test catches it.
    Resolution: step 3.
    Verification: section 20.4 (the offset cross-check against
    the loader's materialized offsets; the byte-exact checksums);
    the step 4 logits gate as the final backstop.
    Mitigation: the integrity check per loaded expert (section
    20.4); a failed expert is never published.
    Residual: none expected.

SD2 - Fused and split expert tensor layouts; multiple GGUF shards.
    Component: section 12.
    Evidence: SUPPORTED (no single-range assumption; the per
    (layer, expert) range decomposition; the reference model is 3
    shards); REQUIRES-VALIDATION.
    Severity: high.
    Resolution: step 3.
    Verification: section 20.4 (the fused layout, the split
    layout, the shard boundary cases).
    Mitigation: n/a (the range computation is the mechanism).
    Residual: none expected.

SD3 - Read alignment.
    Component: section 12; the standard llama_file path.
    Evidence: VERIFIED (source: the standard read path is used
    unmodified; the buffered path reads straight into the final
    allocation, no alignment requirement beyond the OS; the 64 MiB
    staging exists only on the Linux O_DIRECT path).
    Severity: low.
    Resolution: step 3.
    Verification: section 20.4.
    Mitigation: n/a.
    Residual: none.

SD4 - Partial-read preservation; safe preemption at supported I/O
    boundaries.
    Component: section 6; 18.4.
    Evidence: SUPPORTED (the preemption at range boundaries; the
    RAM_PARTIAL state); REQUIRES-VALIDATION.
    Severity: medium.
    Resolution: step 3.
    Verification: section 20.4 (the partial/cancel/preempt/
    resume cases).
    Mitigation: n/a.
    Residual: none expected.

SD5 - Cancellation semantics on Windows and other supported
    operating systems.
    Component: section 6; the FLOW 2 worker.
    Evidence: VERIFIED (OS behavior). An in-flight physical disk
    read cannot be assumed interruptible immediately from another
    thread on any supported OS (Windows: no portable mid-syscall
    abort of buffered reads; mmap-backed reads are not abortable).
    The design's preemption point (the range boundary) is the
    portable consequence, not a limitation: the worker reads
    synchronously per range on the worker thread and serves the
    preemption at the next boundary.
    Severity: low (the bounded wait of DL3).
    Resolution: step 3 (the behavior is by construction).
    Verification: section 20.4 (the preemption case).
    Mitigation: n/a.
    Residual: a P0 arriving mid-range waits for the range to
    complete (bounded by one range; measured at step 7).

SD6 - Storage errors and short reads.
    Component: section 6; 18.4.
    Evidence: SUPPORTED (the short-read retry/failure; the per-
    request completion status); REQUIRES-VALIDATION (the injected
    failures).
    Severity: medium - a silently corrupted buffer is the high-
    impact case, mitigated by the checksum; a failed buffer is
    never published.
    Resolution: step 3.
    Verification: section 20.4 (the I/O error injection); section
    20.9 (the SSD read failure).
    Mitigation: the re-request is permitted after a failed state.
    Residual: persistent storage failures make the engine
    inoperable for the affected experts (an explicit error, not
    a silent degradation).

SD7 - Actual storage device performance; OS filesystem caching
    effects.
    Component: the FLOW 2 bandwidth; PF3.
    Evidence: REQUIRES-MEASUREMENT. The ~470 MB/s figure is one
    measurement on one USB SSD at one time - not a universal
    hardware constant. The theoretical bandwidth of the interface
    class (USB/SATA/NVMe) bounds the achievable; the actual value
    on the deployment device is measured at step 7. The OS page
    cache makes warm reads faster than the device speed and cold
    reads device-bound; the benchmarks must record the cache state
    (cold = flushed).
    Severity: performance only (PF3).
    Resolution: step 7 (the measurement); the design does not
    depend on any specific value.
    Verification: section 20.13 (the SSD bandwidth, cold and
    warm).
    Mitigation: n/a (the value is environmental).
    Residual: at consumer SSD speeds the prefetch coverage is
    partial (PF3, accepted).

SD8 - Worst-case mandatory misses.
    Component: section 6 (P0); PF2.
    Evidence: SUPPORTED (by construction: a P0 miss = the SSD read
    + the CPU execution on the critical path; nothing can be
    overlapped with an expert that is not yet in RAM except the
    concurrent execution of the other units, 18.3).
    Severity: a performance bottleneck (PF2), not a correctness
    blocker.
    Resolution: step 3 (the behavior); step 7 (the measurement);
    step 6 reduces the frequency via predictions, not the cost.
    Verification: section 20.13 (the cold per-miss cost).
    Mitigation: predictions (step 6) make the mandatory misses
    rarer.
    Residual: a cold mandatory miss costs (the SSD read + the CPU
    execution) per miss, overlapped with the concurrent units
    where possible.

21.6 Memory allocation and pinned-memory risks

M1 - Actual OS-available RAM versus the --moe-ram-cap.
    Component: section 11.
    Evidence: REQUIRES-MEASUREMENT (the available RAM at
    deployment). The capacity is dynamic from the real
    commitments (section 11); the floor is the largest expert
    (3,481,600 B reference); no arbitrary fixed size is imposed.
    Severity: functional - a capacity below the floor makes the
    engine refuse to start (an explicit error).
    Resolution: step 3 (the admission test); step 7 (the
    measurement).
    Verification: section 20.5 (the floor test; the growth/shrink
    under pressure).
    Mitigation: --moe-ram-cap bounds the growth when set.
    Residual: none.

M2 - VRAM remaining after the permanent model and the static KV-
    cache allocations.
    Component: section 2 (the per-GPU destination pools); section
    11 (the dynamic capacity from the actual commitments).
    Evidence: REQUIRES-MEASUREMENT (per device, per model). The
    capacity is computed from the commitments, not configured, per
    device (never pooled, clarification 4). A model whose permanent
    footprint leaves less than one expert on a device operates
    with the CPU path for that device (7.8); if the CPU path is
    unsupported for the model's types (C2), the engine refuses
    the model/device at init.
    Severity: functional.
    Resolution: step 3 (the capacity from the commitments); step
    4 (the CPU path); step 7 (the measurement).
    Verification: section 20.5 (the limited-memory run); section
    20.10 (the below-one-expert per-device windows).
    Mitigation: the CPU path; the init refusal.
    Residual: none.

M3 - Quantization-dependent expert sizes; alignment and
    fragmentation.
    Component: section 11 (the per-expert exact-size allocation).
    Evidence: SUPPORTED (the exact sizing from the GGML strides;
    the alignment from the GGUF/tensor alignment).
    Severity: low-medium (the fragmentation of the free list is
    bounded by the per-expert sizing).
    Resolution: step 3.
    Verification: section 20.5 (the floor test; the logical vs
    physical).
    Mitigation: n/a.
    Residual: none expected.

M4 - Best-effort host-memory pinning; CUDA host-memory
    registration failure.
    Component: section 11 (the host buffer type); ggml-cuda.cu
    (the pinned path with the CPU / pageable fallback exists).
    Evidence: VERIFIED (source). Windows VirtualLock and
    cudaHostRegister can fail under memory pressure or policy
    limits.
    Severity: performance - a pageable transfer is less
    asynchronous and slower; the transfer must not be claimed to
    remain equally asynchronous or equally efficient when the
    registration fails.
    Resolution: step 3 (the fallback wiring); step 7 (the
    pinned-vs-pageable measurement).
    Verification: section 20.9 (the pinned registration failure);
    section 20.13 (the DMA throughput per mode).
    Mitigation: the safe fallback is the functional, slower
    pageable path; the actual limitation per hardware/OS is
    recorded in the build notes (spec section 8).
    Residual: the DMA throughput drops on the fallback; the
    capacity is never limited (spec section 8).

M5 - Memory pressure during concurrent I/O and DMA.
    Component: sections 5/17; 18.11 item 5.
    Evidence: REQUIRES-VALIDATION (the allocation-failure
    scenarios).
    Severity: medium - an allocation failure must degrade to the
    fallback, not crash or leak.
    Resolution: step 3.
    Verification: section 20.5 (the failed DMA/allocation case);
    section 20.9 (the allocation failures; the RAM/VRAM pressure
    scenarios).
    Mitigation: the per-promotion reservation decision (DL2); the
    failed-load handling (SD6).
    Residual: none expected.

M6 - Physical release of cached memory when necessary.
    Component: section 11 (the logical vs the physical).
    Evidence: SUPPORTED (the logical removal is immediate; the
    physical release to the OS follows the free-list drain / the
    capacity contraction); REQUIRES-VALIDATION (that the OS
    reclaims it; no unbounded retention).
    Severity: medium - retention is host pressure; the engine
    must not hold released RAM.
    Resolution: step 3.
    Verification: section 20.5 (the logical vs physical
    distinction; the canary-clean freed buffers).
    Mitigation: n/a.
    Residual: none expected.

21.7 Multi-GPU and synchronization risks

MG1 - Independent per-GPU windows, pools, streams and events.
    Component: sections 13/8.2.
    Evidence: SUPPORTED (the per-device structures; the raw CUDA
    on the device context); REQUIRES-VALIDATION.
    Severity: medium.
    Resolution: step 3 (the per-device structures); step 5 (the
    validation).
    Verification: section 20.10 (the window independence; the
    per-device budget independence, 8.4).
    Mitigation: n/a.
    Residual: single-GPU operation is fully supported.

MG2 - Shared RAM population with simultaneous device consumers.
    Component: sections 5/8.3.
    Evidence: SUPPORTED (the independent references per use);
    REQUIRES-VALIDATION.
    Severity: high - a premature release corrupts an in-flight
    DMA or an active CPU compute.
    Resolution: step 3 (the references); step 5 (the cross-device
    validation).
    Verification: section 20.10 (the cross-device assertion: the
    buffer released only when every consumer reference is
    released); section 20.6 (the multi-GPU case).
    Mitigation: n/a.
    Residual: single-GPU operation is unaffected.

MG3 - Standard llama.cpp layer/tensor placement.
    Component: section 8.1 (consumed as-is).
    Evidence: VERIFIED (source: tensor_split llama-model.cpp:886-
    905, dev_layer llama-model.cpp:1302; unmodified).
    Severity: low.
    Resolution: step 2 (the ownership filter consumes the layer-
    to-device map); step 5 (the validation).
    Verification: section 20.10 (the ownership assertion against
    the framework's layer map).
    Mitigation: n/a.
    Residual: none.

MG4 - Missing peer-to-peer support.
    Component: section 13 (no P2P assumption).
    Evidence: SUPPORTED (by design: every device copies from the
    shared RAM host buffer; the RAM population is the exchange
    point); REQUIRES-MEASUREMENT (confirm the platform has no P2P
    and that the no-P2P path is used; the RTX 4060 Ti 16 GB + RTX
    3060 12 GB - do not assume P2P, do not assume identical
    capabilities).
    Severity: low.
    Resolution: step 7 (the measurement with the negotiated
    links, N7).
    Verification: section 20.10 (the residency independence log:
    each device DMAs its own copy from the shared RAM population).
    Mitigation: n/a (the design has no P2P path).
    Residual: none.

MG5 - GPU memory pressure and scheduling interference across
    devices.
    Component: section 13; the per-device budget loop.
    Evidence: REQUIRES-VALIDATION (a pressure storm on one device
    must not stall the other).
    Severity: medium.
    Resolution: step 5.
    Verification: section 20.10 (the robustness case).
    Mitigation: the independent per-device reconciliation; no
    cross-device synchronization by design.
    Residual: none expected.

MG6 - Avoidance of unintended global synchronization.
    Component: section 14 (the raw CUDA events); section 13.
    Evidence: SUPPORTED (the per-device events; no cross-device
    wait by design); REQUIRES-VALIDATION (the sync log audit).
    Severity: medium - a global sync is a throughput collapse of
    the second device.
    Resolution: step 3 (the single-GPU audit); step 5 (the
    multi-GPU audit).
    Verification: section 20.11 (the no-unintended-device-wide-
    sync audit; the no-unnecessary-cross-device-sync check).
    Mitigation: n/a.
    Residual: none expected.

Properties requiring actual hardware validation (step 5/7): the
PCIe lane width and the bandwidth per device (N7: measured, not
hardcoded); the P2P availability (expected absent); the per-device
VRAM after the standard placement; the pinned allocation behavior
under pressure; the cross-device interference under concurrent
load.

21.8 Numerical correctness risks

NC1 - Incorrect expert indexing (wrong weights for a unit).
    Component: the unit groups (section 14); the residency map
    (section 2).
    Evidence: REQUIRES-VALIDATION (the risk is real until the
    audit passes).
    Severity: high - silent wrong output.
    Resolution: step 4 (the baseline), step 5 (the concurrent
    path).
    Verification: section 20.6 (the sel tensors identical to the
    baseline, asserted; the launch audit).
    Mitigation: the per-scenario identity assertions; the
    checksums (SD1).
    Residual: none expected.

NC2 - Stale or partially copied weights (a DMA reading a buffer
    mid-release; a RAM_PARTIAL published).
    Component: sections 5/7 (the protection sets); 18.4.
    Evidence: SUPPORTED (the tail release and the demotion never
    touch a referenced buffer; a RAM_PARTIAL is never RAM);
    REQUIRES-VALIDATION.
    Severity: high.
    Resolution: step 3 (the I/O safety and the transfer
    protection).
    Verification: sections 20.4/20.5/20.9 (the canaries; the
    protection assertions).
    Mitigation: n/a (the protection sets are the mechanism).
    Residual: none expected.

NC3 - Duplicate or missing expert execution.
    Component: the unit groups; the combine (section 14).
    Evidence: SUPPORTED (the launch audit design); REQUIRES-
    VALIDATION.
    Severity: high.
    Resolution: step 4.
    Verification: section 20.6 (no missing, duplicated or stale
    contributions); the combine only after every required unit.
    Mitigation: the per-unit launch audit.
    Residual: none expected.

NC4 - Incorrect routing coefficients.
    Component: the unmodified router (spec section 7); section 14.
    Evidence: SUPPORTED (the coefficients come from the in-graph
    router; the router is unmodified); REQUIRES-VALIDATION.
    Severity: high.
    Resolution: step 4.
    Verification: section 20.6 (the sel tensors asserted identical
    to the baseline run).
    Mitigation: n/a.
    Residual: none expected.

NC5 - Different FFN operation ordering; changed reduction order.
    Component: the unit groups; the combine (section 14).
    Evidence: SUPPORTED (the per-expert FFN op sequence is
    unchanged; the combine is the original router-order add chain,
    llama-graph.cpp:2533-2546); REQUIRES-VALIDATION (the bit-
    identical objective on the GPU-only path).
    Severity: high - the core gate.
    Resolution: step 4.
    Verification: section 20.6 (the all-resident GPU-only path bit-
    identical where the same kernel and order are used; any
    deviation investigated).
    Mitigation: n/a (the original order is preserved by design).
    Residual: none expected; a deviation is a defect, not a
    tolerance.

NC6 - CPU/GPU backend differences (the mixed execution).
    Component: section 14; section 20.6.
    Evidence: SUPPORTED (the tolerance policy is defined).
    Severity: medium - expected and documented, not a defect.
    Resolution: step 4.
    Verification: section 20.6 (the maximum absolute/relative
    differences reported).
    Mitigation: the explicitly justified tolerance.
    Residual: the mixed configurations are never bit-identical
    (different arithmetic: the dequant/dot on the CPU vs the
    tensor kernels on the GPU).

NC7 - Quantization handling (the bytes must be the original
    quantized bytes; no requantization anywhere in the flow).
    Component: section 12 (the RAM buffer holds the original file
    bytes); sections 2/3.
    Evidence: SUPPORTED; REQUIRES-VALIDATION (the checksum + the
    logits gate).
    Severity: high.
    Resolution: step 3.
    Verification: section 20.4 (the byte-exact); section 20.6
    (the logits gate).
    Mitigation: n/a.
    Residual: none expected.

NC8 - Bit-identical output is not a universal guarantee.
    Statement: the bit-identical expectation applies only where
    the same arithmetic operations, kernels and ordering are used
    (section 20.6). It must not be represented as a guarantee
    across different computational backends; the CPU/GPU and the
    mixed configurations use the tolerance policy.
    Evidence: n/a (policy).
    Severity: n/a.
    Resolution: n/a (applies to every step that reports
    numerics).
    Verification: n/a.
    Mitigation: n/a.
    Residual: n/a.

21.9 Backward compatibility risks

Any proven compatibility regression is an implementation defect
(spec section 7 mandate); it is not accepted because the engine
works when enabled.

B1 - Graph construction (engine off).
    Component: section 17 items 6.1/6.2 (the gated registration;
    the engine graph variant).
    Evidence: SUPPORTED (the variant is built only when the engine
    flag is set); REQUIRES-VALIDATION (the no-flag graph
    unchanged).
    Severity: high - a regression here is a default-path defect.
    Resolution: every step that touches the graph (4, 5).
    Verification: section 20.12 (the no-flag run identical to the
    upstream baseline); the graph shape check.
    Mitigation: the flag gating.
    Residual: none expected.

B2 - Model loading (engine off).
    Component: section 17 item 6.1 (the loader extension); the
    materialization loop (llama-model-loader.cpp:1698-1844).
    Evidence: SUPPORTED (the streamed-tensor registration is
    inactive without the flag; the loop unmodified); REQUIRES-
    VALIDATION.
    Severity: high.
    Resolution: step 3 (the loader change); re-verified at every
    step.
    Verification: section 20.12 (every expert materialized; the
    load path unchanged).
    Mitigation: the flag gating.
    Residual: none expected.

B3 - CUDA kernel dispatch (engine off).
    Component: section 17 item 6.3 (the MOE_FILL dispatch kept
    with the original handler); the kernel policy (no mul_mat_id
    modification).
    Evidence: SUPPORTED (the dispatch kept; the kernels
    unmodified); REQUIRES-VALIDATION.
    Severity: high.
    Resolution: step 3.
    Verification: section 20.12 + section 20.2 (the S2 path bit-
    identical to the S2 baseline).
    Mitigation: n/a.
    Residual: none expected.

B4 - Memory allocation and CUDA graph capture (engine off).
    Component: section 17 (the disabled engine creates no
    threads/streams/events/allocations); 18.1.
    Evidence: SUPPORTED; REQUIRES-VALIDATION (the resource
    audit).
    Severity: medium.
    Resolution: step 3 onward.
    Verification: section 20.12 (the handle/buffer/thread count
    audit; no capture regression on non-MoE graphs).
    Mitigation: n/a.
    Residual: none expected.

B5 - Runtime threads and synchronization (engine off).
    Component: 18.1 (the disabled-path gate).
    Evidence: SUPPORTED (no FLOW 2 thread, no predictor thread,
    no copy stream when the flags are off); REQUIRES-VALIDATION.
    Severity: medium.
    Resolution: step 3 onward.
    Verification: section 20.12 (the thread audit).
    Mitigation: n/a.
    Residual: none expected.

B6 - Existing CLI options, inference outputs, performance (engine
    off).
    Component: section 17 item 6.5 (the additive CLI); section
    20.2 (the baselines).
    Evidence: SUPPORTED (--moe-cache-mib / --moe-fill-op keep
    their meaning); REQUIRES-VALIDATION (the performance within
    the variability; the logits identical).
    Severity: high - a performance regression is a defect.
    Resolution: every step (the no-flag regression re-run).
    Verification: section 20.12 (the no-flag regression at every
    step; the section 20.2 baseline).
    Mitigation: n/a.
    Residual: none expected.

21.10 Physical performance limits

PF1 - Compute/DMA and CPU/GPU overlap unavailable (if F1 falls
    back to the serial mode).
    Classification: a performance bottleneck; an accepted
    limitation if the minimum decision is taken at step 5. A
    correct but slow implementation is not an architectural
    failure.
PF2 - Cold mandatory miss latency (SD8): per miss, (the SSD read +
    the CPU execution), overlapped with the concurrent units where
    possible.
    Classification: a performance bottleneck. Predictions reduce
    the frequency (step 6); the SSD speed is the lever (SD7).
PF3 - SSD bandwidth bounds the prefetch coverage.
    Evidence: REQUIRES-MEASUREMENT (device-specific; the ~470
    MB/s reference is one measurement, not a constant - SD7).
    Worst case: a token's working set (48 layers x 10 experts x
    3.48 MB ~ 1.66 GB) exceeds the per-token prefetch budget at
    any consumer SSD speed by an order of magnitude; full
    coverage of even one future token (~595 MB) is at the edge of
    the budget at the reference speed. The design assumes partial
    coverage, always biased toward the nearest layers by the
    priority order, and degrades to the P0 reads (SD8).
    Classification: an accepted physical limit at consumer SSD
    speeds; the coverage is measured at step 6/7. A faster SSD
    is the single biggest performance lever.
PF4 - PCIe transfer bandwidth (the DMA, the CPU result H2D).
    Evidence: REQUIRES-MEASUREMENT (per device: the lane width,
    the pinned vs the pageable; the negotiated links, N7). No
    number is assumed.
    Classification: a performance bottleneck for the miss path.
PF5 - Prediction latency versus the decode interval; CPU thread
    contention.
    Evidence: REQUIRES-MEASUREMENT (the head is 33,492,992
    parameters, 3 layers; the research reference is 8.14 ms mean /
    9.29 ms p95 on 6 CPU threads - an offline PyTorch measurement,
    not a runtime value). The predictor shares the 12 CPU threads
    with the CPU unit group; if the head inference is slower than
    the decode interval on the available hardware, the predictions
    arrive late or are dropped (the bounded queue); the coverage
    degrades gracefully.
    Classification: a performance bottleneck; the correctness is
    unaffected.
PF6 - Context-dependent memory usage and concurrent resource
    contention.
    Evidence: REQUIRES-MEASUREMENT (the static KV cache grows
    with the context; the per-device VRAM capacity for the expert
    windows shrinks accordingly - the dynamic capacity from the
    commitments handles it; the contention between I/O, DMA and
    compute is measured).
    Classification: a performance bottleneck; the floor
    configuration still works.

Classification statement: a correctness blocker (the F1 go/no-go,
the C2 type coverage, NC1-NC5 until verified); a functional feature
limitation (M1/M2 the capacity, M4 the pinning); a performance
bottleneck (PF1-PF6); an optimization opportunity (the DMA grouping,
the copy-stream priority, the greedy-fill lookahead of section
7.3, the grouping granularity - step 7). A correct but slow
implementation is not automatically an architectural failure.

21.11 Risk-to-step mapping

All major risks mapped to the section 19 steps. "blocks" = the
first implementation step blocked until the risk is resolved.
Property: no step's blocking set contains a risk whose resolution
step is later than the step itself.

    ID      blocks     class              supported until resolved
    F1      5          BLOCKING-NEXT      serial mode, no overlap
    F2      3          BLOCKING-NEXT      engine unusable
    F3      3          BLOCKING-NEXT      blocking sync fallback
    F4      4          ACCEPTED           MoE layers uncaptured
    DL1     3, 4       BLOCKING-NEXT      18.11 argument (unverified)
    DL2     3          BLOCKING-NEXT      promotion defers to CPU
    DL3     3          BLOCKING-NEXT      bounded wait, one range
    DL4     3          BLOCKING-NEXT      confirmed release rule
    DL5     3          BLOCKING-NEXT      state machine (unverified)
    DL6     3, 5       BLOCKING-LATER     single-GPU operation
    DL7     3          BLOCKING-NEXT      atomic transition
    DL8     4          BLOCKING-NEXT      deterministic drain
    DL9     3          BLOCKING-NEXT      18.11 argument (unverified)
    DL10    6          BLOCKING-LATER     mandatory path unaffected
    C1      -          VERIFIED           n/a
    C2      4          BLOCKING-NEXT      init refusal, no CPU path
    C3      4          BLOCKING-NEXT      GPU-only path
    C4      4          BLOCKING-NEXT      GPU-only path
    H1      -          VERIFIED           step 1 pre-work done
    H2      -          VERIFIED           step 1 pre-work done
    H3      -          VERIFIED           CPU backend (GPU: H7)
    H4      1          BLOCKING-NEXT      no live prediction (gate)
    H5      1          BLOCKING-NEXT      no live prediction (gate)
    H6      1, 6       BLOCKING-NEXT      no live prediction
    H7      6          BLOCKING-NEXT      head on the CPU backend
    H8      6          MEASURE            predictions off / dropped
    SD1     3          BLOCKING-NEXT      FLOW 2 unusable
    SD2     3          BLOCKING-NEXT      FLOW 2 unusable
    SD3     3          BLOCKING-NEXT      standard read path
    SD4     3          BLOCKING-NEXT      FLOW 2 unusable
    SD5     3          ACCEPTED           preemption at boundaries
    SD6     3          BLOCKING-NEXT      failed load, never published
    SD7     7          MEASURE            design value-independent
    SD8     3          ACCEPTED           overlapped miss cost
    M1      3          MEASURE            init refusal below floor
    M2      3, 4       MEASURE            CPU path or init refusal
    M3      3          BLOCKING-NEXT      floor test
    M4      3          ACCEPTED           pageable fallback
    M5      3          BLOCKING-NEXT      fallback decision
    M6      3          BLOCKING-NEXT      logical removal only
    MG1     3, 5       BLOCKING-LATER     single-GPU
    MG2     3, 5       BLOCKING-LATER     single-GPU
    MG3     2          BLOCKING-NEXT      standard placement
    MG4     7          MEASURE            host-buffer copy
    MG5     5          BLOCKING-LATER     single-GPU
    MG6     3, 5       BLOCKING-NEXT      per-device events
    NC1     4, 5       BLOCKING-NEXT      logits gate
    NC2     3          BLOCKING-NEXT      protection sets + checksum
    NC3     4          BLOCKING-NEXT      group audit
    NC4     4          BLOCKING-NEXT      sel assertion
    NC5     4          BLOCKING-NEXT      original add chain
    NC6     4          ACCEPTED           GPU-only path
    NC7     3          BLOCKING-NEXT      byte-exact test
    NC8     -          ACCEPTED           tolerance policy
    B1-B6   every step BLOCKING-NEXT      no-flag path = baseline
    PF1     5 (if F1)  ACCEPTED           serial mode performance
    PF2     3, 7       MEASURE            overlapped miss cost
    PF3     6, 7       ACCEPTED           partial coverage
    PF4     3, 7       MEASURE            no bandwidth assumption
    PF5     6, 7       MEASURE            graceful degradation
    PF6     7          MEASURE            floor still works

Where a risk is unavoidable (SD5, M4, PF3, the F4 capture exclusion,
the NC6 tolerance), the exact behavior supported until it is
resolved (or measured) is the stated fallback: the preemption at
the range boundary, the pageable transfer, the partial coverage
biased by priority, the engine-off capture, and the tolerance
policy respectively.
