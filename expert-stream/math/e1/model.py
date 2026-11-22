# E1 toy model: one layer, three tiers (VRAM / RAM / SSD), serial regime.
# Research only. No production code is touched.
#
# Cost units: bytes (of fill traffic), i.e. wall time scaled by bw.
# Per token, expert e of size s_e, pre-state (v, r):
#   e in v:              0
#   e in r, not in v:    s_e              (RAM -> VRAM fill)
#   e in neither:        (1 + rho) * s_e  (SSD fault + fill)
# rho = bw / c_ssd (dimensionless). Calibrated region: bw in [5.96, 25] GB/s,
# c_ssd in [10, 80] MB/s -> rho in [74.5, 2500]. rho = 0 is the fetch-free
# degenerate limit (P5).
#
# Tiers: v = VRAM residency (S2-controllable), r = RAM page residency
# (variant B: explicit; production: OS page cache, endogenous).
# Serial canonical = fetch-on-miss: only the accessed expert may enter the
# tiers at its access time. The unrestricted variant (P4a check) allows early
# entries (prefetch) at the same per-byte cost; the optimum must not improve
# (theorem P4a, verified numerically on the tiny instance).
#
# Note: the per-token compute floor C does not appear here: it is an additive
# constant N*C, identical for every policy, so it drops out of the
# optimization (reported in the E1 results, not modeled).
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.join(r"D:\AI\llama.cpp", "expert-stream", "research", "data",
                  "traces", "compact", "batch-002b")

# rho sweep: 0 = P5 degenerate (fetch-free), 1 = legacy single-regime point,
# 75..2500 = the calibrated region (header)
RHO_SWEEP = [0.0, 1.0, 75.0, 317.0, 1000.0, 2500.0]
RHO_CALIB = [75.0, 317.0, 1000.0, 2500.0]


class Instance:
    def __init__(self, demand, sizes, C_V, C_R, name):
        self.demand = [int(x) for x in demand]
        self.sizes = [float(x) for x in sizes]
        self.K = len(self.sizes)
        self.C_V = float(C_V)  # bytes (unit sizes: number of slots)
        self.C_R = float(C_R)  # bytes
        self.name = name
        self.N = len(self.demand)

    def vbytes(self, v):
        return sum(self.sizes[i] for i in range(self.K) if (v >> i) & 1)

    def rbytes(self, r):
        return sum(self.sizes[i] for i in range(self.K) if (r >> i) & 1)


def bits(m):
    out = []
    i = 0
    while m:
        if m & 1:
            out.append(i)
        m >>= 1
        i += 1
    return out


def real_window(layer, rows, trace_dir=TR):
    # demand + relabeled expert ids for rows[0]..rows[1] of one layer
    exp = np.load(os.path.join(trace_dir, "experts.npy"))
    w = exp[rows[0]:rows[1], layer]
    ids = {}
    demand = []
    for row in w:
        for e in row:
            e = int(e)
            if e not in ids:
                ids[e] = len(ids)
            demand.append(ids[e])
    return demand, len(ids)


def min_distinct_window(layer, n=64, step=1, trace_dir=TR):
    # start row of the n-row window with the fewest distinct experts
    exp = np.load(os.path.join(trace_dir, "experts.npy"))
    N = exp.shape[0]
    best = None
    for s in range(0, N - n + 1, step):
        d = len(np.unique(exp[s:s + n, layer]))
        if best is None or d < best[1]:
            best = (s, d)
    return best


def make_ta(n=64, K=16, C_V=6, C_R=6, rho=1.0):
    # Trace-derived synthetic: the real layer-39 window (global min distinct
    # experts in any 64-row window, K=28), experts merged by frequency rank
    # into K groups (top experts stay singleton, the rest paired). Unit sizes.
    layer = 39
    s, d = min_distinct_window(layer, n, step=1)
    demand, Kd = real_window(layer, (s, s + n))
    assert Kd == d, (Kd, d)
    # frequency rank (desc); the K - (Kd - K) hottest experts stay singleton,
    # the rest are merged pairwise
    freq = np.bincount(demand, minlength=Kd)
    order = list(np.argsort(-freq, kind="stable"))
    n_single = K - (Kd - K)
    assert n_single >= 0 and n_single <= Kd
    group = [None] * Kd
    for rank, e in enumerate(order[:n_single]):
        group[e] = rank
    rest = order[n_single:]
    for i in range(0, len(rest) - 1, 2):
        a, b = rest[i], rest[i + 1]
        group[a] = n_single + i // 2
        group[b] = n_single + i // 2
    if len(rest) % 2 == 1:
        group[rest[-1]] = n_single + (len(rest) - 1) // 2
    assert all(g is not None for g in group)
    mdemand = [group[e] for e in demand]
    md = len(set(mdemand))
    return Instance(mdemand, [1.0] * md, C_V, C_R, "TA-merged-K%d" % md)


def make_tb(n=64, C_V=8, C_R=10, rho=1.0):
    # Real trace instance, no relabeling: layer 39 best window, K=28, unit
    # sizes, approved capacities.
    layer = 39
    s, d = min_distinct_window(layer, n, step=1)
    demand, Kd = real_window(layer, (s, s + n))
    assert Kd == d
    return Instance(demand, [1.0] * Kd, C_V, C_R, "TB-real-K%d" % Kd)


def make_t0(rho=1.0):
    # Tiny instance for the three-way exact check (brute force / DP / CP-SAT).
    demand = [0, 1, 2, 0, 3, 1, 4, 2, 0, 1, 3, 2]
    return Instance(demand, [1.0] * 5, 2, 2, "T0-tiny-K5")


def make_t3(rho=1.0):
    # Miss-vs-makespan counterexample. Sizes: X=100, Y=1, Z=1.
    # C_V = 101 bytes: X+Y or X+Z fits, X+Y+Z = 102 does not.
    # C_R = 1 byte: only Y or Z fits in RAM, never X (SSD-bound), and
    # Y+Z = 2 does not fit either.
    # Sequence: X Y Z Y X.
    # Every policy has exactly 4 VRAM misses: 3 cold misses (X, Y, Z) plus
    # one eviction at t2 (X+Y+Z does not fit in C_V), whose victim's next
    # access is a miss. The miss count is therefore constant across policies;
    # what differs is the tier mix:
    #   Belady MIN (evict farthest-in-future): evicts X at t2 (next use t4,
    #   farther than Y's t3) -> X re-faults from SSD at t4:
    #     cost = 100(1+rho) + 1(1+rho) + 1(1+rho) + 100(1+rho) = 202(1+rho)
    #   Makespan-optimal: evicts Y at t2; Y re-fills from RAM at t3 (cost 1),
    #   X stays resident and hits at t4:
    #     cost = 100(1+rho) + 1(1+rho) + 1(1+rho) + 1 = 102(1+rho) + 1
    #   gap = 100(1+rho) - 1 > 0 for all rho >= 0 (the counterexample holds
    #   even in the fetch-free rho = 0 limit: unequal sizes alone break MIN).
    # This is the P5 non-applicability regime: sizes unequal, tiers cost-
    # weighted; MIN is count-optimal but strictly makespan-suboptimal.
    demand = [0, 1, 2, 1, 0]
    sizes = [100.0, 1.0, 1.0]
    return Instance(demand, sizes, 101, 1, "T3-counterexample")
