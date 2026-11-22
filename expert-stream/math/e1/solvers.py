# E1 exact solvers for the 3-tier toy model (model.py).
# Research only.
#
#   dp_canonical   : sparse shortest-path DP, canonical (fetch-on-miss) actions
#   brute_unrestricted : full state-space shortest path, unrestricted actions
#                        (any expert may enter the tiers early; P4a check)
#   belady_min     : MIN (farthest-in-future), the P5 reference
#   overlap_sim    : discrete overlap model for the P4b counterexample
import itertools

from model import Instance, bits

INF = float("inf")


def _frontier(pairs):
    # pairs: (mask, cost); keep the Pareto frontier under (mask-superset,
    # cost <=). Sorted by cost; retro-drop only needed at equal cost.
    pairs = sorted(pairs, key=lambda p: p[1])
    front = []
    for m, c in pairs:
        if any((fm & m) == fm and fc <= c for fm, fc in front):
            continue
        front = [(fm, fc) for fm, fc in front
                 if not ((m & fm) == fm and c <= fc)]
        front.append((m, c))
    return front


def _prune(inst, states):
    # Exact dominance at one step: (v1 sup v2, r1 sup r2, c1 <= c2) makes
    # state 2 useless (any continuation from state 2 is feasible from state 1
    # with <= cost: couple evictions, superset residency only lowers access
    # costs). Two cheap exact stages: equal-v r-frontier, equal-r v-frontier.
    # Cross-stage (both masks strict) dominance is not applied; the pruning
    # remains exact, just less aggressive.
    kept = {}
    by_v = {}
    for (v, r), c in states.items():
        by_v.setdefault(v, []).append((r, c))
    for v, lst in by_v.items():
        for r, c in _frontier(lst):
            kept[(v, r)] = c
    by_r = {}
    for (v, r), c in kept.items():
        by_r.setdefault(r, []).append((v, c))
    out = {}
    for r, lst in by_r.items():
        for v, c in _frontier(lst):
            out[(v, r)] = c
    return out


# ----------------------------------------------------------------------
# canonical DP
# ----------------------------------------------------------------------

def dp_canonical(inst, rho, cap=300000):
    # State (v, r) residency masks -> min fill bytes so far.
    # Canonical actions (fetch-on-miss), dominated branches pruned:
    #   v' = v | e, or (v | e) minus one of v when v is full (eviction choice)
    #   the page enters r only on an SSD fault of e; kept if r has room
    #     (keep/drop both kept when room; eviction choice when full)
    #   voluntary eviction with free capacity is dominated (holding is free
    #   and weakly better): not explored.
    prev = {(0, 0): 0.0}
    best = (0.0, (0, 0))
    parent = []
    traj_states = [dict(prev)]
    n_states_max = 1
    for t, e in enumerate(inst.demand):
        em = 1 << e
        s = inst.sizes[e]
        cur = {}
        par = {}
        for (v, r), cost in prev.items():
            c = 0.0 if (em & v) else (s if (em & r) else s * (1.0 + rho))
            # v' options: the accessed expert must end in VRAM; evict only as
            # needed to restore the byte capacity (weighted)
            v2 = v | em
            if inst.vbytes(v2) <= inst.C_V:
                vopts = [(v2, None)]
            else:
                vopts = []
                for x in bits(v2):
                    if x == e:
                        continue
                    vp = v2 & ~(1 << x)
                    if inst.vbytes(vp) <= inst.C_V:
                        vopts.append((vp, x))
            # r' options: the page enters RAM only on an SSD fault of e
            faulted = not (em & v) and not (em & r)
            if not faulted:
                ropts = [r]
            else:
                r2 = r | em
                if inst.rbytes(r2) <= inst.C_R:
                    ropts = [r2, r]  # keep or drop the page
                else:
                    ropts = [r]  # drop the page
                    for x in bits(r2):
                        rp = r2 & ~(1 << x)
                        if inst.rbytes(rp) <= inst.C_R:
                            ropts.append(rp)
            for vp, ev in vopts:
                for rp in ropts:
                    key = (vp, rp)
                    nc = cost + c
                    old = cur.get(key)
                    if old is None or nc < old:
                        cur[key] = nc
                        par[key] = ((v, r), ev)
        if not cur:
            raise RuntimeError("empty DP frontier at t=%d" % t)
        cur = _prune(inst, cur)
        n = len(cur)
        if n > cap:
            return None  # state explosion; caller falls back to CP-SAT
        n_states_max = max(n_states_max, n)
        prev = cur
        parent.append(par)
        traj_states.append(dict(cur))
    # best terminal state
    bs = min(prev.items(), key=lambda kv: kv[1])
    # reconstruct
    states = [None] * (inst.N + 1)
    states[inst.N] = bs[0]
    for t in range(inst.N - 1, -1, -1):
        states[t] = parent[t][states[t + 1]][0]
    states[0] = (0, 0)
    return {
        "cost": bs[1],
        "states": states,          # (v, r) after each token, states[0] = cold
        "n_states_max": n_states_max,
    }


def pq_of_traj(inst, rho, states):
    # (P, Q) of a trajectory: P = total fill bytes (PCIe), Q = SSD fault bytes
    P = 0.0
    Q = 0.0
    misses = 0
    for t in range(inst.N):
        v, r = states[t]
        e = inst.demand[t]
        em = 1 << e
        if em & v:
            continue
        s = inst.sizes[e]
        P += s
        misses += 1
        if em & r:
            continue
        P += rho * s
        Q += s
    return P, Q, misses


# ----------------------------------------------------------------------
# unrestricted brute force (tiny instances only)
# ----------------------------------------------------------------------

def brute_unrestricted(inst, rho):
    # Full state-space shortest path over ALL (v, r) masks with ALL
    # capacity-feasible transitions (any expert may enter any tier early).
    # Transition cost for (v, r) -> (v', r'):
    #   e in v'\v:        s_e            (VRAM fill)
    #   e in (v'\v) U (r'\r), e not in v U r:  rho * s_e  (SSD fault)
    K = inst.K
    full = 1 << K
    feasible = []
    for v in range(full):
        if inst.vbytes(v) > inst.C_V:
            continue
        for r in range(full):
            if inst.rbytes(r) > inst.C_R:
                continue
            feasible.append((v, r))
    # per-expert entry costs
    def trans_cost(v, r, vp, rp):
        c = 0.0
        for e in range(K):
            em = 1 << e
            in_v, in_r = (em & v) != 0, (em & r) != 0
            if (em & vp) and not in_v:
                c += inst.sizes[e]
                if not in_r:
                    c += rho * inst.sizes[e]
            elif (em & rp) and not in_r:
                c += rho * inst.sizes[e]
        return c

    prev = {(0, 0): 0.0}
    for t, e in enumerate(inst.demand):
        em = 1 << e
        cur = {}
        for (v, r), cost in prev.items():
            for (vp, rp) in feasible:
                if not (em & vp):
                    continue  # accessed expert must end in VRAM
                nc = cost + trans_cost(v, r, vp, rp)
                old = cur.get((vp, rp))
                if old is None or nc < old:
                    cur[(vp, rp)] = nc
        prev = cur
    return min(prev.values()) if prev else INF


# ----------------------------------------------------------------------
# Belady MIN reference
# ----------------------------------------------------------------------

def belady_min(demand, C):
    # Single tier, unit miss cost, cold start. Farthest-in-future.
    nxt = _next_use(demand)
    K = max(demand) + 1
    cache = set()
    misses = 0
    for t, e in enumerate(demand):
        if e in cache:
            continue
        misses += 1
        if len(cache) < C:
            cache.add(e)
        else:
            ev = max(cache, key=lambda x: nxt[t][x])
            cache.discard(ev)
            cache.add(e)
    return misses


def _next_use(demand):
    # nxt[t][e] = first access of e strictly after t, or INF
    N = len(demand)
    K = max(demand) + 1
    nxt = [[INF] * K for _ in range(N)]
    last = [INF] * K
    for t in range(N - 1, -1, -1):
        nxt[t] = list(last)
        last[demand[t]] = t
    return nxt


# ----------------------------------------------------------------------
# overlap model (P4b counterexample)
# ----------------------------------------------------------------------

def overlap_sim(demand, f, C, policy="canonical"):
    # Capacity-1 cache. Token t: if the demand is cached, window = C
    # (compute); else window = f + C (serial fetch, then compute). A
    # prefetch of the next demand started in the window completes by the next
    # window start iff f <= C (it overlaps compute only).
    cache = None
    inflight = None
    T = 0.0
    for t, e in enumerate(demand):
        if inflight is not None:
            cache = inflight
            inflight = None
        if cache == e:
            T += C
        else:
            T += f + C
            cache = e
        if policy == "prefetch" and t + 1 < len(demand):
            nx = demand[t + 1]
            if nx != cache and f <= C:
                inflight = nx
    return T
