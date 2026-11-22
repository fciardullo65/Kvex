# KVEX-Math - Mathematical formulation of predictive MoE memory management

Status: v1 (post-E0). E0 passed with a structural refutation: the single-regime
per-byte model is invalid, replaced by the two-regime model of section 2.7.
All hardware parameters are calibration inputs, never hardcoded. Research only.
No production code is modified by this line.

The objective is fixed: minimize the total wall-clock time T(N) to generate N
tokens, with exact computational and numerical behavior. Hit rate, transfer
volume and every other quantity are means, not objectives.

Method order: formulate -> solve offline (exact where possible) -> solve
stochastic -> derive the optimal decision structure -> derive an efficient
online approximation -> validate.

------------------------------------------------------------------------
## 1. Audit of system parameters

### 1.1 Verified against source code or direct measurement

| Parameter | Value | Source | Status |
|---|---|---|---|
| Expert count | 48 layers x 512 experts, top-10 per layer | model + trace | verified |
| Expert sizes | 3 values: 2329600 B (43 layers), 3148800 B (layers 4,30,46,47), 3481600 B (layer 2) | expert_sizes.json, derived from GGUF quantization (down IQ4_NL 921600 + gate/up IQ3_S 704000 each) | measured from file |
| Total expert weights | 56762.5 MiB = 59.52 GB (decimal) | sum of per-layer sizes | matches R64_G log (33950 + 22812.5 MiB host experts) |
| VRAM cache, R64_G | CUDA0 11139.84 MiB, CUDA1 7986.57 MiB (total 19126.41 MiB) | R64_G/server.err.log | measured |
| Cache topology | groups = (device, expert layout); a group is one SLRU over n_slots layer-expert pairs shared by the group's layers; within a device the VRAM budget is split by free-VRAM fraction, each group caching the same fraction of its experts | src/llama-moe-cache.cpp lines 234-396 | from source |
| RAM tier (production) | host experts are the model's CPU-side expert tensors, loaded from the mmap'ed GGUF; the OS page cache serves them and is the effective RAM tier. OS-managed, partially observable, not controllable in production. The S2 work (GGML_OP_MOE_FILL) makes SSD->RAM an explicit controllable transfer | llama.cpp GGUF loading + S2 design | from source; mmap-vs-copy on this platform to be confirmed |
| Warm decode anchor | 15.01 t/s, T_warm = 66.60 ms/token (mean of 254 spacings) | R64_G req2 | measured |
| Cold decode anchor | req1: 8.94 t/s mean (0.1119 s/token); first20 0.2891, last20 0.0818 s/token | R64_G req1 decode (255 tok in 28.42 s) | measured; the 3.965 s/token value was the 65K PREFILL time, mislabeled as decode (anchor correction) |
| Prefill fault-in rate | net SSD->RAM 78.85 MB/s (75.20 MiB/s) over 631 s | R64_G req1 prefill working-set growth | measured; provisional anchor for decode c_ssd, see 2.7 |
| Non-resident expert fraction | 3.91% = (59.52 - 57.19) / 59.52 GB | R64_G ws plateau vs expert file | measured; evidence for the fault mechanism, NOT a rigorous upper bound on demand-weighted fault probability |
| SSD raw sequential | 470 MiB/s | canary over GGUF shards | measured |
| Demand trace | batch-002b: 83784 decode rows, 110 requests (median 399 rows), 7 sessions; every (row, layer) has exactly 10 distinct experts | compact trace, verified | measured |
| Reuse statistics | P(return gap within d | last gap) = 1.00 for d < 256, 0.0073 for 256-512, 0.0 for >= 512; no heterogeneity by frequency bucket or layer; 20.08M gap events (TRAIN half) | reuse_prob.json | measured on TRAIN |
| Head 184 | 24 ranked candidates per layer, 5 taps (multi-token); per-rank same-layer precision on TRAIN: 0.950, 0.907, 0.858, 0.802, 0.744, 0.679, 0.612, 0.542, 0.471, 0.400, 0.334, 0.279, ... | p10_gate.json (corrected, identity-verified) | measured IN-SAMPLE; OOS validation pending |
| Head latency, single token | 8.14 ms mean / 9.29 p95 on 6 CPU threads (14.46 ms on 1 thread) | head_latency.py | measured (batch-1, CPU) |

### 1.2 Calibrated (E0, post-refutation) - parameter bands, not constants

| Parameter | Value | How obtained | Status |
|---|---|---|---|
| bw (effective H2D, RAM->VRAM) | band [5.96, 25] GB/s; point 5.96 | E0 two-regime fit: warm anchor + cold slope lower bound + PCIe upper bound; (C, bw) not separately identifiable from 2 anchors (see results/e0_validation.md 3.2) | calibrated band; ranking-invariant within it for warm-regime comparisons |
| C (per-token non-fill floor) | band [43.7, 61.2] ms | same fit (C = b - M2/bw along the band) | calibrated band; absorbs 48 x (compute + D2H + full sync) + sampling |
| c_ssd (SSD->RAM fault rate) | provisional anchor 78.85 MB/s (75.20 MiB/s); admissible region [10, 80] MB/s | prefill net working-set growth (large sequential compute-constrained reads); decode faults are random 4KB at queue depth 1, so the prefill rate is NOT representative | provisional; to be replaced by a direct decode-fault measurement in E3/E4 |
| q (demand-weighted fault fraction) | fitted 2.82% (req1 first20), 2.10% (req1 mean); consistent with the 3.91% working-set gap | E0 cold-anchor fit; the gap is evidence, not a bound (OS can reclaim under pressure) | free parameter p_t in [0,1] in the formulation |

Retired: C_RAM = 12288 MiB/s (board estimate, never measured), c_ssd = 35 MiB/s
(fitted to the mislabeled prefill anchor; the P10/P11 grid at 35 and the
~38-39 MiB/s crossover are invalid), phi = 0.9833 (scalar page-cache proxy).

### 1.3 To be measured before the optimization campaign

1. C_RAM on this board: one-off H2D/D2H CUDA benchmark (~10 min, research script).
2. Effective SSD rate for expert-size reads at queue depth 1/4/16 over the GGUF
   shards (~1 h, research script). This replaces the single fitted c_ssd with a
   small measured curve c_ssd(qd, pattern).
3. Per-layer C_l: profile the production build with a fully warm cache, or derive
   from S2 fill logs when the S2 validation campaign completes.
4. Layer -> group -> device map: parse R64_G startup log.
5. RAM-tier behavior: confirm mmap path on this platform; with S2 fills explicit,
   measure the interaction with the OS page cache (does the OS still cache the
   file behind the explicit tier?).

------------------------------------------------------------------------
## 2. System model

### 2.1 Objects

E = {(l, e) : l in 0..47, e in 0..511}, |E| = 24576.
Size s(l, e) in bytes (three distinct values, section 1.1).
Group map g: l -> G, from the source (device + layout); each group owns a VRAM
bank on one device.

### 2.2 Tiers

- T0 SSD: permanent backing copy of every expert. Read channel with capacity
  c_ssd (bytes/s), shared across all SSD->RAM transfers; queue depth and read
  pattern affect the achievable rate (measured curve, section 1.3).
- T1 RAM: capacity K_ram (bytes).
  - Variant A (production): the OS page cache of the mmap'ed GGUF.
    Externally managed, not controllable; characterized statistically (phi as a
    function of working set and time). Partly observable.
  - Variant B (S2 / target architecture): an explicit, controllable expert
    buffer. Fully observable and controllable.
  The formulation is written for variant B; variant A is a special case in
  which SSD->RAM transfers are uncontrollable and only their statistical
  behavior is known.
- T2 VRAM: capacity K(g) per group g (measured per device, section 1.1).
  Eviction is free: weights are immutable, no write-back.

An expert may be resident in several tiers simultaneously.

### 2.3 Demand

a(l, e, t) in {0,1}: expert e of layer l is active for token t.
For every (l, t): sum_e a(l, e, t) = 10 (verified on the full trace).
Tokens are generated sequentially (batch 1); token t+1 may not start compute
before token t's last layer finishes, but transfers for t+1 may overlap with
compute of t (this overlap is the whole point of prediction).

### 2.4 Computation

Token t executes layers l = 0..47 in order on their assigned devices.
Layer (l, t) has compute duration C_l (per-layer, to be measured).
Layer (l, t) may start only when:
  (i) layer (l-1, t) has finished (layer (l, t-1) has finished: token seriality),
  (ii) every active expert of (l, t) is resident in the VRAM group g(l).
GPU compute and DMA transfers on the same device overlap (separate engines);
the model must represent this, not assume it.

### 2.5 Transfers

A transfer is (expert, source tier, destination tier). It is initiated at some
real time, occupies channel bandwidth while in flight, and completes at a
later time. Initiation and completion are distinct decision-relevant events.
Transfer size = s(l, e); transfer time on a dedicated channel = s / c.
Channels: one SSD channel (shared), one PCIe channel per device (shared by
RAM->VRAM transfers to that device). Transfers are at expert granularity
(2.2-3.4 MB); preemption is assumed unnecessary (to be verified: with
unit-rate channels and expert granularity, an optimal schedule exists among
non-preemptive ones - this is standard and cheap to check numerically on the
toy instances).

Doing nothing is always an admissible decision (no transfer, no eviction).

### 2.6 State and observability

Controllable state (variant B): VRAM residency per group, RAM residency,
in-flight transfers (channel, size, elapsed), slot maps.
Externally managed (variant A): OS page cache residency - modeled only through
calibrated statistics.
Predictive information: see section 8 (separate from physical state; it is an
input to decisions, never a physical resource).

### 2.7 Two-regime cost structure and policy dominance (post-E0)

E0 refuted the single-regime model T_t = C + M_t/bw (two-anchor fit gives
bw = 1.49 GB/s, C = -25.0 ms: see results/e0_validation.md 3.1 for the full
numerical audit). The validated model, per token:

    warm host (all miss bytes resident):   T_t = C + M_t / bw
    cold host (part of M_t faults):        T_t = C + M_t / bw + F_t / c_ssd

M_t = bytes of experts fetched RAM->VRAM (miss bytes); F_t = bytes of those
that first fault SSD->RAM; 0 <= F_t <= M_t. C = per-token non-fill floor
(48 x (compute + router D2H + sync) + sampling). In production F_t is
ENDOGENOUS: the OS page cache decides SSD->RAM; S2 makes RAM->VRAM explicit
and controllable but does NOT control SSD->RAM residency. The controllable
3-tier model of this formulation is therefore an idealized relaxation; the
production-constrained problem has F_t = f(access pattern, history) under the
OS policy.

Dominance. For two policies A, B with (M, F) aggregates over the horizon:
Delta_T = T_A - T_B = Delta_M/bw + Delta_F/c_ssd, with the structural
constraint Delta_F <= Delta_M (fault bytes are a subset of miss bytes).

- Pareto (regime-independent): A dominates B for ALL hardware parameters
  iff Delta_M <= 0 and Delta_F <= 0 (strict in one). This is the only
  ranking-invariant notion.
- Warm regime (F = 0 for all policies, host fully resident): A beats B iff
  Delta_M < 0. Ranking by miss bytes alone; invariant across the whole
  (C, bw) calibration band. This is the regime where E1's M_t comparison is
  exact.
- Cold trade, PCIe->SSD (Delta_M < 0 < Delta_F): A beats B iff
  Delta_F / (-Delta_M) < c_ssd / bw = 1/rho, where rho = bw/c_ssd is the
  bandwidth ratio. Calibrated region: rho in [75, 2500] (bw in [5.96, 25]
  GB/s, c_ssd in [10, 80] MB/s). A policy that saves PCIe bytes by adding SSD
  bytes wins only when the byte trade exceeds rho : 1 in favor of PCIe,
  i.e. it must cut PCIe bytes by >75x the SSD bytes it adds (worst case of
  the region). SSD bytes are 75-2500x more expensive per byte than PCIe
  bytes: SSD traffic is the dominant cost, PCIe traffic secondary.
- Cold trade, SSD->PCIe (Delta_M > 0 > Delta_F): A beats B iff
  Delta_M / (-Delta_F) < rho. Cheap in this direction: adding a few PCIe
  bytes to avoid SSD bytes wins almost always.
- Crossover boundary in (Delta_M, Delta_F) space: the line
  Delta_F / (-Delta_M) = 1/rho (Delta_M < 0 < Delta_F quadrant); policies on
  opposite sides of the line flip ranking when the hardware point crosses
  rho = -Delta_M / Delta_F. E1 checks on toy instances whether the optimal
  decision changes across the admissible (rho, C, capacities) region.

Consequence for E1: the exact objective is the pair (M, F) - or equivalently
T = C + M/bw + F/c_ssd evaluated over the admissible region - NOT the miss
count. Miss count = M with all sizes equal and F = 0; it is one (degenerate)
projection. The miss-vs-makespan counterexample (E1) is the instance where
the projection is strictly wrong.

------------------------------------------------------------------------
## 3. Decision variables

For a policy (or an offline schedule) over tokens 1..N:

- u1(l, e, t): SSD->RAM transfer initiated during token t (or at the token
  boundary; the exact decision epoch is defined in section 7, level 1).
- u2(l, e, t): RAM->VRAM transfer initiated during token t.
- r1(l, e, t), r2(l, e, t) in {0,1}: residency in RAM / VRAM at the start of
  token t (derived from the transfer and eviction decisions).
- ev1, ev2: eviction decisions (free: no write-back; only opportunity cost).
- z(l, t): start time of layer (l, t) (endogenous in the continuous model).
- Channel occupancy: derived from the initiated transfers and their sizes.

------------------------------------------------------------------------
## 4. Constraints

1. Capacity: for every group g and token t, sum over resident experts in g of
   s . r2 <= K(g); for RAM, sum s . r1 <= K_ram.
2. Tier precedence: r2 can become 1 only after a RAM->VRAM transfer completes;
   that transfer can start only when r1 = 1 (or, for variant A, when the page
   cache has the bytes, which the model handles statistically).
3. Compute precedence: z(l, t) >= max(end of (l-1, t), end of (l, t-1),
   VRAM-ready times of the 10 active experts of (l, t)).
4. Bandwidth: on each channel, the integral of in-flight bytes rate never
   exceeds the channel capacity (shared: all transfers on the channel contend).
5. Consistency: an expert may not be evicted from VRAM while any layer compute
   that uses it is in flight (in-flight protection; the production SLRU already
   has this: protected slots).
6. Causality (online policies only): a decision made at real time theta may use
   only information available at theta: observed activations up to the current
   token, predictions issued at or before theta, controllable state. Perfect
   future knowledge is reserved for the designated offline oracle experiments.

------------------------------------------------------------------------
## 5. Objective

minimize T(N) = z(47, N) + C_47, the completion time of the last layer of the
last token. For a long stream this is equivalent to maximizing N / T(N).

Accounting rules (no double counting):
- every byte is charged exactly once per tier boundary it crosses
  (SSD->RAM once, RAM->VRAM once), regardless of usefulness;
- speculative bytes that are never used, arrive late, or are evicted before use
  are charged in full;
- physical traffic is reported per tier, separately, next to T(N);
- the objective is wall time only. Secondary quantities (traffic, hit rate,
  churn) are reported for diagnosis, never optimized directly.

------------------------------------------------------------------------
## 6. Structural properties (hypotheses to be proven and used)

P1. Per-layer disjointness. Expert sets are disjoint across layers. The only
coupling between layers is through shared resources: VRAM group budgets,
RAM budget, the SSD channel, the PCIe channels. Therefore the Lagrangian
relaxation of the shared-resource constraints decomposes the problem into 48
per-layer subproblems parameterized by a small number of dual variables
(shadow prices of the shared resources).

P2. No write-back, immutable weights. Eviction cost is pure opportunity cost;
a resident expert can always be re-fetched at a known cost. This is a
replenishable caching problem, not a write-back one; it removes the dirty-page
complexity and is what makes per-layer subproblems well-behaved.

P3. Demand sparsity. 10 of 512 experts per (layer, token). Within any horizon
window the set of decision-relevant experts per layer is small (active set +
predicted candidates + current residents, bounded by capacity). This is the
source of tractability of the per-layer subproblems.

P4. Canonical channel schedules - restricted applicability (E1 verifies).
Two regimes, proven/verified separately, not assumed:
(a) SERIAL regime (no compute-transfer overlap, time-independent per-byte
    costs - the production R64_G regime, S2 off): any unrestricted schedule
    (early fetches, deferred fetches, prefetch) admits a canonical
    fetch-on-miss schedule with no greater cost. Exchange argument: moving a
    fetch to its use point cannot increase cost (cost is time-independent)
    and frees the slot earlier, which can only reduce forced evictions.
    Consequence: the optimization reduces to residency/eviction decisions;
    the schedule layer is eliminated analytically. E1 verifies numerically
    (unrestricted DP vs canonical DP must agree).
(b) OVERLAP regime (fetches may hide behind compute - the S2/predictive
    target): (a) is FALSE. Counterexample (E1, capacity 1): evict A at t and
    prefetch B during t's compute; B is ready at t+1 with zero stall, while
    canonical stalls t+1 by the full fetch time. Strict gain. Jackson's rule
    (1||Lmax) applies only under: single channel, non-preemptive, known
    release dates, no precedence beyond the channel, objective = max
    lateness/makespan with deadlines as the layer critical paths. Outside
    those assumptions the schedule layer must be retained in the
    optimization or a justified relaxation derived. E1 constructs the
    counterexample and the positive test.

P5. Degenerate reduction to Belady MIN - exact conditions. The reduction to
MIN holds iff ALL of: (i) equal expert sizes (or the cost is a pure miss
count), (ii) equal miss cost per expert regardless of source tier (fetch-free
lower tier, or a single tier), (iii) no deadlines / serial time-independent
costs, (iv) one cache level. Then the offline optimum = MIN (farthest-in-
future) on the effective union capacity, and any solver must reproduce MIN's
miss count exactly on toy instances. With unequal sizes and/or tiered costs
the reduction is invalid: the optimum is a size- and cost-weighted
replacement rule (exactly the E1 counterexample regime). MIN is a correctness
anchor, never a target policy outside (i)-(iv).

P6. Monotonicity. The optimal T(N) is non-increasing in every hardware
parameter (capacities, bandwidths, C_l) and non-decreasing in demand
uncertainty. Used for the regime map (section 12) and as a sanity invariant
in every experiment.

------------------------------------------------------------------------
## 7. Solution methods

### 7.1 Two-level architecture

Level 1 (discrete abstraction, used for optimization): time steps are tokens;
per-layer deadlines D(l) = sum_{l' <= l} C_{l'} inside the token; per-token
bandwidth budgets on each channel (c . T_token, with the sharing captured by
the channel constraint); a transfer initiated at step t is available from step
t+1 if it fits in the budget, earlier-layer deadlines are honored by charging
the unmet bytes to the token critical path. This is the model the optimizer
actually solves. It is an abstraction; the gap to level 2 is measured, not
assumed.

Level 2 (continuous discrete-event model, DES, the evaluation ground truth):
events = layer completions and transfer completions; explicit per-GPU PCIe
sharing, SSD queue, per-expert deadlines, in-flight protection. The DES
evaluates any policy (optimizer output, P1 production SLRU, P10, P11, the P8
oracle) on the same traces and reports T(N), per-tier traffic and the per-token
latency distribution. The current fluid model T = max(Tc + phi*M/C_RAM,
(1-phi)*(M+H)/c_ssd) is retired from evaluation duty; it may be kept as a
cheap sanity cross-check. Its known defects: no per-layer deadlines (a late
expert on layer 3 does not delay the whole token if the fetch overlaps layers
0-2), no channel contention, one phi for all bytes, no transfer latency.

### 7.2 Deterministic offline (future demand known)

M1. Per-layer time-expanded MILP / CP-SAT. Variables: residency and transfer
booleans over a horizon of H tokens (H = 128-256), 512 experts per layer:
512 x H booleans plus transfer variables; constraints: capacity (3 size
classes), tier precedence, per-token channel budgets, demand satisfaction with
deadline charges. Objective: sum of per-token critical-path contributions
(= T(N) under the discrete model). Expected size: 65k-130k booleans per layer
per solve; expected solve time well under a second (to be measured). Solver:
CP-SAT first (zero cost, pip-installable on this machine), MILP solver as
cross-check where available.

M2. Lagrangian decomposition for the coupled problem. Dualize the 4 shared
resources (P1): per-layer M1 solves with dual prices; subgradient updates on
the prices. Output: a dual bound (certificate) on the coupled instance plus a
feasible primal (repair by rounding and conflict resolution on capacity
violations). The gap between them is reported as the decomposition cost.

M3. Exact DP on the active set (small instances only). State = which of the
active-window experts are resident; transitions = the demand of the next token
+ admissible transfers under the budget. Feasible for window size <= ~20.
Purpose: prove optimality on toy instances and cross-validate M1 (the two must
agree).

M4. Receding-horizon reference optimum at trace scale. Solve M1/M2 on rolling
windows over the full 83784-row trace. This is the best certified reference at
scale; where the dual gap is nonzero it is reported, and the result is labeled
as a bounded optimum, not a proven optimum (honesty requirement).

### 7.3 Stochastic (future demand unknown)

Demand model (calibrated, section 8). Formulation: minimize E[T(N)] over causal
policies. The exact MDP is intractable (state = residency vectors over 24576
experts x 3 tiers). Approaches, in order of increasing ambition:

S1. Per-expert index policy (derived, not invented). Under per-layer
decomposition and weak cross-expert interaction, each expert is a two-state
(restless) bandit with a shared capacity budget; the Lagrangian capacity price
lambda turns it into a per-expert optimal stopping problem under the renewal
demand model. The admission rule "admit iff V(l, e, t) > lambda" with V the
per-expert expected critical-path value is DERIVED from the formulation;
lambda is the shadow price of the capacity constraint, not a tuned coefficient.
The same structure gives the eviction rule (evict the resident expert with the
smallest V). This is the candidate for the production decision rule.

S2. Scenario MPC (sample average approximation). At each decision epoch, sample
M future-demand scenarios over horizon H from the calibrated demand model,
solve M1 on each (or on an aggregate), commit the first step. Robustness to the
demand-model error is direct: a wrong model only moves the scenarios, the
physics is unchanged.

S3. Event-driven receding horizon (the online algorithm deliverable).
Re-optimize only at decision-relevant events (token boundary, transfer
completion, prediction update), warm-started from the previous solution, with
the S1 index as the between-optimizations policy. Complexity budget: total
per-token overhead (head forward + re-optimization) must stay below a measured
fraction of T_warm (66 ms); the head alone is 8.1 ms on 6 CPU threads and must
be overlapped with compute, and a closed/absent prediction must cost zero
(no head forward at all).

### 7.4 Value-of-information ladder (the stochastic evaluation)

The same optimizer, the same physics, five information regimes:
  R1 no prediction (marginal baseline 10/512),
  R2 statistical only (renewal model),
  R3 head 184 only,
  R4 combined,
  R5 perfect future (offline oracle).
Report E[T(N)] per regime on data NOT used to calibrate anything (OOS
requirement; the head is in-sample on batch-002b, so the final ladder must
include a non-training trace or the author holdout split). This replaces
"policy vs policy" comparison with "information source vs information source"
under identical physics, and quantifies exactly how much each source is worth.

------------------------------------------------------------------------
## 8. Predictive information model

Three components, combined by the demand model P(a(l, e, t) = 1 | history):

1. Marginal baseline: 10/512 per (layer, token).
2. Statistical renewal model: calibrated on TRAIN (20.08M gap events).
   Measured structure: return gap approximates the previous gap (bursty
   working sets); P(return within d | last gap) = 1.00 for d < 256, 0.0073 for
   256-512, 0.0 for >= 512; no measurable heterogeneity by frequency bucket or
   layer. Formalized as a conditional distribution F(gap' | gap) fitted from
   the gap histogram, used for horizons beyond the neural taps.
3. Neural (head 184): 24 ranked candidates per layer, 5 taps (multi-token
   leads). Scores are ranks, not calibrated probabilities. Calibration:
   per-rank same-layer precision (p10_gate.json, identity-verified:
   sum_{k<10} px[k] = 10 x cov@10) gives P(active | rank k); the residual
   mass is distributed over non-candidates by the chain rule
   P(active | not in candidates) = (10/512 - (1/24) sum_k px[k]) / (1 - 24/512).
   All calibrations are fitted on TRAIN; OOS validation is mandatory before
   the final ladder (R3/R4 on non-training data).

Non-anticipativity: a decision at real time theta uses only observations up to
theta and predictions issued at or before theta. Predictions are inputs, never
physical resources; a wrong prediction degrades decisions but cannot corrupt
state (consistency constraint 5 protects in-flight compute regardless).

------------------------------------------------------------------------
## 9. Relationship to established problems

| Established problem | Relationship |
|---|---|
| Belady MIN (1966) offline page replacement | degenerate case (P5); the correctness anchor |
| Offline hierarchical storage / file migration (time-expanded min-cost flow) | the single-tier, uniform-size, cost-objective relaxation of our problem; provides strong bounds and the time-expanded-network technique |
| Caching with prefetch (optimal replacement with a prefetcher) | same family; our twist: makespan (critical path) objective, not miss count |
| Resource-constrained project scheduling (RCPSP), makespan | the continuous model is an RCPSP instance; NP-hard in general; our sparsity (P3) and canonical scheduling (P4) are the tractability sources |
| Restless bandits / Gittins indices (Whitt) | the per-expert stochastic structure under a shared budget (S1); index policies with provable near-optimality under weak-interaction conditions, which our per-layer disjointness (P1) provides |
| Model predictive control (receding horizon) | the standard offline-to-online bridge (S3); known performance guarantees under contraction |
| Primal-dual online caching | the dual prices used in S1 are the same object studied there; the offline solution gives us the duals explicitly |

------------------------------------------------------------------------
## 10. Computational complexity (honest estimates, to be confirmed)

- M1 per-layer solve: 65k-130k booleans, sparse constraints; CP-SAT expected
  sub-second to a few seconds. 48 layers decoupled: embarrassingly parallel.
- M2: per-layer M1 cost x (layers) x (subgradient iterations, tens) -> minutes
  per full re-solve offline.
- M3: 2^(window) states, window <= ~20, pruned; seconds per toy instance.
- S3 online per token: head 8.1 ms (overlapped) + warm-started M1 on affected
  layers only with H ~ 32 and active-set pruning (effective items ~ 60-100,
  not 512): target < 10 ms, to be measured; between events: zero work.
- Full-trace offline reference (M4): rolling M1/M2 over 83784 rows; expected
  hours, not days, with per-layer parallelism.

------------------------------------------------------------------------
## 11. Smallest experiments to validate the formulation

Ordered; each has a go/no-go gate. All research-only.

E0. Performance model (the gate). DONE - PASS (results/e0_validation.md).
  The single-regime model was refuted (audit: bw = 1.49 GB/s, C = -25.0 ms);
  the two-regime model (2.7) validated with 6/6 gates: calibrated band
  bw in [5.96, 25] GB/s, C in [43.7, 61.2] ms, c_ssd provisional anchor
  78.85 MB/s, fault mechanism consistent (fitted q = 2.82% vs 3.91% working-
  set gap, evidence not bound). The miss-byte engine (production SLRU port)
  is the validated deliverable: M_t exact, independent of (C, bw).

E1. Toy exact optimum (formulation sanity) - DONE (results:
   results/e1_results.md). One layer, 3 tiers, 64 real tokens (640 layer
   accesses: 10 distinct experts per token; the per-access serial model
   is exactly equivalent to the per-token batch model for the layer's
   total fill bytes). Instances (deviations from the approved K=10 toy,
   documented): K=10 with capacities 8/10 is degenerate on real data
   (union capacity 18 >= K: everything fits, no eviction decision; the
   real trace has >= 7 distinct experts per 64-token window, 25 in the
   densest one), so the toy uses: T0 synthetic K=5 (N=12, C_V=2, C_R=2,
   three-way exact check); TA trace-derived K=16 (the real layer-39
   64-token window, K=25, experts merged by frequency rank, C_V=6,
   C_R=6, union 12 < 16); TB fully real K=25 (layer 39, the 64-token
   window with the fewest distinct experts in the whole trace, approved
   capacities C_V=8, C_R=10); T3 counterexample K=3 (sizes 100/1/1,
   C_V=101, C_R=1, X Y Z Y X).
  (a) M1 CP-SAT solve vs (b) M3 exact sparse DP cross-check (must agree,
      both exact): agree on real 20-step prefixes (6/6, all OPTIMAL) and
      on the tiny instances at every rho; the DP frontier exceeds 300K
      states at t = 40 on every tested prefix (40/60/80 steps), so the
      full instances are CP-SAT only - no small-state exact DP at
      production granularity (first concrete evidence);
  (c) P5 check: fetch-free degenerate case (rho = 0, unit sizes -> the
      tiers collapse to one tier of capacity C_V): optimum equals Belady
      MIN on the full instances (TA 246, TB 176; MIN implementation
      verified against exhaustive search);
  (d) P4 check: serial regime - canonical DP vs unrestricted full state
      space agree on T0 (P4a confirmed); overlap regime - the capacity-1
      prefetch counterexample gives a strict gain (f, 2f) at equal fetch
      count (P4a false in overlap);
  (e) counterexample requirement: T3 - the miss-minimizing policy (Belady
      MIN) is strictly makespan-suboptimal: opt = 102(1+rho)+1 vs MIN =
      202(1+rho), gap = 100(1+rho)-1 > 0 for all rho >= 0, both with the
      same 4 misses (unequal sizes break the P5 reduction);
  (f) hardware-region analysis: all 12 region solves (2 instances x 6
      rho) proven OPTIMAL; the optimal (P, Q) line is a single one across
      the whole calibrated region [74.5, 2500] (TA (277, 23), TB
      (179, 25)); every lower-envelope crossover lies below rho = 2.27,
      unreachable for any admissible (bw, c_ssd) pair - the optimal
      decision does not change inside the admissible hardware region.
  (d) and (e) validate the core premise that hit rate and wall time are
  different objectives.

E2. Decomposition validation. A 4-8 layer instance (or all 48 layers with
N = 32): joint solve (M1 with shared constraints) vs per-layer M2
Lagrangian. Report the gap (dual bound vs best feasible primal). Pass
criterion: gap < 1-2% -> the decomposition is validated for scale-up; otherwise
the decomposition structure must be revisited before E3.

E3. Scale + information ladder. One full request (~400 rows) or the full trace:
per-layer M1/M2 on rolling windows, evaluated in the DES. Run the R1-R5 ladder
(section 7.4). Report: T(N) per regime, the gap of every implementable regime
to the R5 oracle, per-tier traffic, and the distance of P1/P10/P11 (re-run in
the DES) to the optimum. This is the replacement for "policy comparison".

E4. Regime map (parametric hardware). Reuse E3 machinery; sweep the
admissible region of section 1.2: rho = bw/c_ssd in [75, 2500] (bw in
[5.96, 25] GB/s, c_ssd in [10, 80] MB/s at measured rates, NOT the retired
35/470 MiB/s grid), K_vram, C (compute floor). Report the boundaries where:
predictive prefetch becomes (stops being) advantageous, RAM staging becomes
(stops being) advantageous, VRAM growth hits diminishing returns, and the
prediction overhead outweighs its benefit. Deliverable: HARDWARE_REGIMES.md.

Estimated total: E0 ~1-2 days, E1 ~1 day, E2 ~1 day, E3 ~2-3 days (solver
tuning), E4 ~1 day.

------------------------------------------------------------------------
## 12. Deliverable map

1. MATHEMATICAL_FORMULATION.md - this document (refined after approval).
2. SOLUTION_METHODS.md - M1-M4, S1-S3 details, solver selection, complexity
   measurements.
3. OFFLINE_OPTIMIZER - the M1/M2/M3/M4 research implementation.
4. STOCHASTIC_MODEL.md - the demand model, calibration, non-anticipativity,
   S1-S3 formal treatment.
5. OPTIMAL_POLICY_ANALYSIS.md - proofs/verifications of P1-P6, the derived
   admission/eviction rule and where its coefficients come from.
6. ONLINE_ALGORITHM.md - the S3 event-driven algorithm, overhead budget,
   distance-from-optimum.
7. PERFORMANCE_MODEL.md - the DES, its validation (E0), the accounting rules.
8. HARDWARE_REGIMES.md - the E4 regime map.
9. VALIDATION_REPORT.md - E1-E4 results, bounds, reproducibility.
10. REPORT.md - consolidated findings.

Existing baselines for comparison (re-implemented in the DES, not modified):
P1 (production SLRU), P8 (oracle), P10, P11. P10/P11 are no longer developed
as policies; they are reference points for the gap-to-optimum.

------------------------------------------------------------------------
## 13. Open questions for approval

1. Objective granularity: T(N) makespan over the whole request (as fixed) -
   confirm that per-request makespan (not per-stream amortized) is the right
   unit for the ladder and regime map, given the trace is multi-request.
2. Solver: CP-SAT via pip on this machine (zero cost, fast install) as the
   primary solver, MILP as cross-check - confirm, or specify a preferred
   solver/license.
3. RAM tier variant: formulate primarily for variant B (explicit controllable
   RAM, the S2 target), with variant A (page cache, statistical) as the
   production special case - confirm this ordering.
4. E0 anchor tolerance: 10% on both the cold and warm anchors as the go/no-go
   - confirm or tighten.
5. E3 scale: start with one full request (~400 rows, fast iteration) before
   committing to the full 83784-row trace - confirm.
