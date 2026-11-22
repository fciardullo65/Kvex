# E1 results - toy exact optimum, structural checks, counterexample, region analysis

Status: E1 (post-E0, two-regime model of MATHEMATICAL_FORMULATION.md 2.7).
All solvers exact where stated. Research only; no production code modified.

## 0. Model and instances

One layer, three tiers (VRAM / RAM / SSD), serial canonical regime
(fetch-on-miss). Per-access cost in bytes of fill traffic (wall time =
N*C + bytes/bw + faults/bw*rho... see 2.7; the compute floor C is an
additive constant and drops out of the optimization).

- T0: synthetic tiny, K=5, N=12, C_V=2, C_R=2, unit sizes. Three-way
  exact check (DP / brute-force unrestricted / CP-SAT).
- TA: trace-derived, K=16 (the real layer-39 64-token window, K=25,
  experts merged by frequency rank: 7 hottest singleton, the other 18
  paired into 9 groups), N=640 accesses (64 tokens x 10 experts),
  C_V=6, C_R=6, unit sizes.
- TB: real trace, K=25 (layer 39, the 64-row window with the fewest
  distinct experts in the whole trace), N=640, C_V=8, C_R=10 (approved
  capacities), unit sizes.
- T3: counterexample, K=3, N=5, sizes (100, 1, 1), C_V=101, C_R=1,
  demand X Y Z Y X.

Serial equivalence note: the 10 experts of a token are distinct, so the
per-access serial cost (positions 0..9 in order) equals the per-token
batch cost: each expert's fill cost depends only on the pre-token
residency, and the reachable post-token VRAM sets coincide. The serial
model is therefore exact for the layer's total fill bytes.

Solver status legend: OPTIMAL = proven; FEASIBLE = incumbent, best bound
reported, gap = incumbent - bound.

## 1. X1: CP-SAT vs exact sparse DP (must agree, both exact)

Agreement on real 20-step (2-token) prefixes, the largest whose frontier
stays under the 300K cap (40-step prefixes exceed it, see below):

| instance | rho    | DP      | CP-SAT   | status  | frontier | DP time | CP-SAT time | agree |
|----------|--------|---------|----------|---------|----------|---------|-------------|-------|
| TA pre20 | 1      | 21.0    | 21.0     | OPTIMAL | 26096    | 11.5 s  | 0.08 s      | PASS  |
| TA pre20 | 75     | 687.0   | 687.0    | OPTIMAL | 26096    | 11.5 s  | 0.07 s      | PASS  |
| TA pre20 | 2500   | 22512.0 | 22512.0  | OPTIMAL | 26096    | 11.6 s  | 0.07 s      | PASS  |
| TB pre20 | 1      | 22.0    | 22.0     | OPTIMAL | 36864    | 29.2 s  | 0.10 s      | PASS  |
| TB pre20 | 75     | 762.0   | 762.0    | OPTIMAL | 36864    | 27.8 s  | 0.08 s      | PASS  |
| TB pre20 | 2500   | 25012.0 | 25012.0  | OPTIMAL | 36864    | 27.3 s  | 0.10 s      | PASS  |

Plus the tiny full instances, where DP and CP-SAT agree at every rho:
T0 at rho in {0, 1} (X2, four solvers equal) and T3 at rho in {0, 1, 75,
1000, 2500} (X4). The two formulations encode the same problem on real
demand; at equal size CP-SAT is ~100x faster, and the only place where
the DP is competitive is below ~26K frontier states.

DP state growth (measured): the reachable (V, R) frontier exceeds the
300K state cap at t = 40 on the full instances (TB raw ~290K at t=40
before the Pareto-pruning pass; pruning removes little - the frontier
is wide, not deep). It exceeds the cap on EVERY tested prefix length:
TA prefixes of 40/60/80 steps (~117-122 s each to the cap) and TB
prefixes of 40/60 steps (715-1328 s). A 20-step prefix is the largest
that fits (TB ~44K states at t=20). The DP is exact but exponential in
the reachable frontier; CP-SAT is the scalable exact solver for these
instances (11-14 s per full instance, all proven OPTIMAL). This is the
first concrete evidence that the full problem does not admit a
small-state exact dynamic program at production granularity.

## 2. X2: three-way exact check on T0 (and unrestricted = P4a)

| rho | dp_canonical | brute_unrestricted | cpsat_canonical | cpsat_unrestricted | all equal |
|-----|--------------|--------------------|-----------------|--------------------|-----------|
| 0   | 9            | 9                  | 9 (OPTIMAL)     | 9 (OPTIMAL)        | PASS      |
| 1   | 15           | 15                 | 15 (OPTIMAL)    | 15 (OPTIMAL)       | PASS      |

P4a (serial regime): the unrestricted policy space (any expert may enter
any tier early, at the same per-byte cost) achieves EXACTLY the same
optimum as canonical fetch-on-miss. Numerically confirmed on T0 (both
rho) by brute force over the full state space and by CP-SAT. The
schedule layer is eliminated in the serial regime.

## 3. X3: P5 - Belady MIN degenerate check

| instance | dp (rho=0) | cpsat (rho=0) | belady_min | agree |
|----------|------------|---------------|------------|-------|
| T0 (K=5) | 9          | 9 (OPTIMAL)   | 9          | PASS  |
| TA (K=16, N=640, full) | -  | 246 (OPTIMAL) | 246        | PASS  |
| TB (K=25, N=640, full) | -  | 176 (OPTIMAL) | 176        | PASS  |

At rho = 0 with unit sizes the tiers collapse (RAM and SSD cost the same
per byte); the problem reduces to a single tier of capacity C_V with
unit miss cost, and the optimum must equal MIN's miss count. Confirmed
on the full 640-step instances, not only on toys.

MIN implementation sanity: the textbook reference 7 0 1 2 0 3 0 4 2 3
0 3 gives cap 3 -> 7 misses, cap 4 -> 6, verified against an exhaustive
shortest-path search over cache subsets (the 9/10 often quoted for this
reference are the FIFO column of the textbook table, not OPT).

## 4. X4: T3 - miss-minimizing is strictly makespan-suboptimal

| rho    | opt cost 102(1+rho)+1 | MIN cost 202(1+rho) | gap 100(1+rho)-1 | misses (opt / MIN) | DP vs CP-SAT |
|--------|-----------------------|---------------------|------------------|--------------------|--------------|
| 0      | 103                   | 202                 | 99               | 4 / 4              | agree        |
| 1      | 205                   | 404                 | 199              | 4 / 4              | agree        |
| 75     | 7753                  | 15352               | 7599             | 4 / 4              | agree        |
| 1000   | 102103                | 202202              | 100099           | 4 / 4              | agree        |
| 2500   | 255103                | 505202              | 250099           | 4 / 4              | agree        |

Every policy has exactly 4 VRAM misses on T3 (3 cold misses + the
inevitable eviction of X or Y at t2, whose victim's next access is a
miss), so the miss count is constant across policies; what differs is
the tier mix. Belady MIN evicts farthest-in-future (X, next use t4,
farther than Y's t3) and pays a second 100-byte SSD fault at t4. The
makespan-optimal policy evicts Y instead and re-fills Y from RAM at t3
(1 byte). MIN is strictly worse by 100(1+rho) - 1 bytes for every rho
in the admissible region, including the fetch-free limit: unequal
sizes alone invalidate the P5 reduction. This is the required instance
where minimizing cache misses is strictly inferior to minimizing
wall-clock makespan.

## 5. X5: P4b - overlap regime counterexample (capacity 1)

| demand | canonical 2/3*(f+C) | prefetch f+2/3*C | gain | fetches |
|--------|---------------------|------------------|------|---------|
| AB     | 0.12 (f=0.01, C=0.05) | 0.11           | f    | equal   |
| ABA    | 0.18                | 0.16             | 2f   | equal   |

With fetch time f <= C (fetches hide behind compute), canonical
fetch-on-miss stalls; prefetching the next demand during the current
window removes the stall with the same number of fetches. (a) of P4 is
therefore FALSE in the overlap regime; the schedule layer must be
retained there (the S2/predictive target).

## 6. X6: hardware region analysis

All 12 solves (2 instances x 6 rho) proven OPTIMAL by CP-SAT (11-14 s
each; TA rho=1 needed 837 s without hints, subsequent rho warm-started
with hints).

TB (K=25, C_V=8, C_R=10):

| rho    | cost | P  | Q   |
|--------|------|----|-----|
| 0      | 176  | 176| 399 |
| 1      | 203  | 176| 27  |
| 75     | 2054 | 179| 25  |
| 317    | 8104 | 179| 25  |
| 1000   | 25179| 179| 25  |
| 2500   | 62679| 179| 25  |

TA (K=16, C_V=6, C_R=6):

| rho    | cost | P   | Q   |
|--------|------|-----|-----|
| 0      | 246  | 246 | 450 |
| 1      | 286  | 252 | 34  |
| 75     | 2002 | 277 | 23  |
| 317    | 7568 | 277 | 23  |
| 1000   | 23277| 277 | 23  |
| 2500   | 57777| 277 | 23  |

Envelope structure (lower envelope of cost = P + rho*Q lines; crossover
rho* = (P1 - P0)/(Q0 - Q1)):

- TB: line (176, 399) optimal only at rho = 0; line (176, 27) optimal
  for 0 < rho <= 1.5; line (179, 25) optimal for rho > 1.5.
- TA: line (246, 450) optimal for rho < 0.0144; line (252, 34) optimal
  for 0.0144 < rho <= 2.273; line (277, 23) optimal for rho > 2.273.

Consequences:
- The optimal (P, Q) policy is a SINGLE line across the entire
  calibrated region rho in [74.5, 2500]: (179, 25) on TB, (277, 23) on
  TA. No optimal decision changes anywhere in the admissible hardware
  region: every crossover lies below rho = 2.27, far under the region
  floor 74.5. Within the region the optimum minimizes Q (SSD fault
  bytes) with P fixed.
- At rho = 0 (fetch-free) the optimum jumps to a high-Q, low-P line
  (faults free, fill bytes dominate): the fetch-free limit and the
  calibrated region select different policies (Q = 450/399 vs 23/25).
- Degeneracy: between adjacent rho inside the calibrated region the
  CP-SAT V masks still differ at 29-70 accesses (TA) and 56-297 (TB)
  even though (P, Q) - and hence the cost at every rho - is identical.
  These are equal-cost alternative optima, not decision changes; the
  cost-relevant decision structure is unique.
- Wall time: cost is in unit-expert bytes; real fill traffic = cost x
  (expert fill size), wall = N*C + P/bw + Q/c_ssd (2.7). The crossover
  rho* = 1.5/2.27 would require c_ssd = bw/rho* in the multi-GB/s range
  (e.g. bw = 5.96 GB/s -> c_ssd = 2.6-4.0 GB/s), far above the
  admissible band [10, 80] MB/s: the crossovers are unreachable for any
  admissible (bw, c_ssd) pair.

## 7. Mathematical simplifications identified

1. C (per-token compute floor) is an additive constant: drops out of
   the optimization; only the fill/fault bytes are decisions.
2. Serial regime: the schedule layer is eliminated (P4a, X2).
3. Cost = P + rho*Q: two objectives, one parameter; the calibrated
   region is a 1-D slice; crossovers are the breakpoints of the lower
   envelope (X6).
4. rho = 0 collapse: tiers merge, MIN is the reference (P5, X3).
5. Superset dominance: a state with more residency and no greater cost
   dominates; exact Pareto pruning of the DP frontier (used in the
   solver; also the policy-level (M, F) dominance of 2.7).

## 8. Limitations

- TA is a frequency-preserving merge of the real window (K 25 -> 16):
  the per-group access sequence is real, the group sizes are not
  physical expert sizes (unit). TB is fully real.
- Full 640-step exact DP infeasible (frontier exceeds 300K states by
  t=40); DP-vs-CP-SAT agreement is on real prefixes (auto-scaled) plus
  the tiny T0/T3 instances, where it holds at every rho tested.
- CP-SAT TA rho=1 needed 837 s cold (hints make the rest fast); all
  12 region solves are proven OPTIMAL, no open gaps.
- c_ssd provisional (78.85 MB/s prefill anchor); rho region
  [74.5, 2500] is the admissible envelope, not a measurement.
- The 64-token window (640 accesses) is the E1 scale; per the approved
  plan, E2/E3 extend to 4-8 layers and full requests. The single-layer
  optimum here is a necessary, not sufficient, statement for the
  multi-layer problem (shared RAM/SSD bandwidth across layers is
  modeled only through the serial cost in E1).
