# M2a per-expert Lagrangian subproblem (row-based).
# Research only.
#
# The joint problem (serial regime, E1 cost model) has per-layer separable
# costs and shared capacity constraints, per row r:
#   per group g:  VRAM_g(r) <= K_g     (accessed 10 per layer + kept)
#   global:       RAM(r) <= K_ram      (kept pages + accessed pages)
#
# Dualizing the capacities with prices (lam^g_r >= 0 per group row,
# mu_r >= 0 per row) removes the capacity constraints; the per-layer
# objective is then separable per expert, so the per-layer subproblem =
# a sum of per-expert shortest paths over the access rows.
#
# State per expert per interval (between two access rows) = the tier held
# over the interval, 4 possibilities (v, p):
#   V=(1,0)  in VRAM            B=(1,1)  in VRAM and page in RAM
#   R=(0,1)  page in RAM        S=(0,0)  in SSD only
# At the access row T itself: v = 1 forced (the expert is computed in
# VRAM); the page is present (p = 1) unless the effective pre-state is V
# (no fault, no load): p_T = 1 iff eff_pre != V.
#
# Effective pre-state of access i = the tier during row acc[i] - 1:
#   - gap (acc[i] - acc[i-1] > 1): the post-state of access i-1
#   - consecutive (acc[i] - acc[i-1] == 1): row acc[i-1] is an access row,
#     so v = 1 there; p = 1 iff eff_pre(i-1) != V  ->  V or B
# Cold start: eff_pre(0) = S.
#
# With prices >= 0, dropping v or p earlier can only save holding cost, so
# the optimal drop is immediate (row T+1) or never (to the next access);
# the interval DP below is the exact per-expert minimizer of the
# Lagrangian (cross-validated against CP-SAT, cpsat2.subproblem).
V, B, R, S = 0, 1, 2, 3
STATES = (V, B, R, S)
POST_V = {V: 1, B: 1, R: 0, S: 0}
POST_P = {V: 0, B: 1, R: 1, S: 0}


class ExpertDP:
    def __init__(self, acc, s, N, rho, Lp, Mp):
        # acc: sorted access rows; Lp/Mp: prefix sums (len N+1) of the VRAM
        # price of this expert's group / the RAM price
        self.acc = acc
        self.s = s
        self.N = N
        self.rho = rho
        self.Lp = Lp
        self.Mp = Mp
        self.m = len(acc)
        self._tr = [self._trans(i) for i in range(self.m)]

    def _trans(self, i):
        # (eff_pre, post) -> cost of access i (access + holding over
        # [T, Tn)); None = infeasible
        T = self.acc[i]
        Tn = self.acc[i + 1] if i + 1 < self.m else self.N
        s, rho = self.s, self.rho
        Lp, Mp = self.Lp, self.Mp
        lam_T = Lp[T + 1] - Lp[T]
        mu_T = Mp[T + 1] - Mp[T]
        lam_h = Lp[Tn] - Lp[T] - lam_T  # rows (T, Tn)
        mu_h = Mp[Tn] - Mp[T] - mu_T    # rows (T, Tn)
        out = {}
        for a in STATES:
            acc = 0.0 if a in (V, B) else (s if a == R else (1 + rho) * s)
            pA = 0.0 if a == V else s * mu_T
            for b in STATES:
                if POST_P[b] and a == V:
                    continue  # page cannot appear without a fault or a page
                c = acc + s * lam_T + pA \
                    + POST_V[b] * s * lam_h + POST_P[b] * s * mu_h
                out[(a, b)] = c
        return out

    def _eff_next(self, e, b, i):
        # effective pre-state of access i+1 from (e(i), post b)
        if i + 1 < self.m and self.acc[i + 1] == self.acc[i] + 1:
            return V if e == V else B
        return b

    def _eff_seq(self, states):
        # effective pre-state per access, given the post-state trajectory
        e = S
        out = []
        for i in range(self.m):
            if i > 0:
                if self.acc[i] == self.acc[i - 1] + 1:
                    e = V if e == V else B
                else:
                    e = states[i - 1]
            out.append(e)
        return out

    def solve(self, forbids=None):
        # forbids: {interval i: set of forbidden post-states}; returns
        # (value, post-states per interval) or (None, None)
        tr = self._tr
        # F: (post of prev access, eff pre of this access) -> value
        F = {(S, S): 0.0}
        bp = []
        for i in range(self.m):
            fb = forbids.get(i) if forbids else None
            Fn = {}
            arg = {}
            for key, v in F.items():
                e = key[1]
                for b in STATES:
                    if fb is not None and b in fb:
                        continue
                    c = tr[i].get((e, b))
                    if c is None:
                        continue
                    e2 = self._eff_next(e, b, i)
                    key2 = (b, e2)
                    t = v + c
                    if key2 not in Fn or t < Fn[key2]:
                        Fn[key2] = t
                        arg[key2] = key
            if not Fn:
                return None, None
            F = Fn
            bp.append(arg)
        key = min(F, key=F.get)
        val = F[key]
        states = [0] * self.m
        for i in range(self.m - 1, -1, -1):
            states[i] = key[0]
            key = bp[i][key]
        return val, states

    def occupancy(self, states):
        # inV / inP booleans over all N rows (during-row occupancy)
        inV = [False] * self.N
        inP = [False] * self.N
        eff = self._eff_seq(states)
        for i in range(self.m):
            T = self.acc[i]
            Tn = self.acc[i + 1] if i + 1 < self.m else self.N
            b = states[i]
            inV[T] = True
            if eff[i] != V:
                inP[T] = True
            if POST_V[b]:
                for t in range(T + 1, Tn):
                    inV[t] = True
            if POST_P[b]:
                for t in range(T + 1, Tn):
                    inP[t] = True
        return inV, inP


def prefix(arr):
    p = [0.0] * (len(arr) + 1)
    for i, a in enumerate(arr):
        p[i + 1] = p[i] + a
    return p


class LayerSub:
    # per-layer M2a subproblem aggregate over its state experts
    def __init__(self, layer, lam, mu, rho):
        # lam/mu: price per row (len N) of this layer's group / global RAM
        self.layer = layer
        self.rho = rho
        Lp = prefix(lam)
        Mp = prefix(mu)
        self.experts = {}
        self.value = 0.0
        inV = [False] * layer.N
        inP = [False] * layer.N
        vc = [0] * layer.N
        pc = [0] * layer.N
        for e in layer.state:
            edp = ExpertDP(layer.acc[e], layer.size, layer.N, rho, Lp, Mp)
            val, states = edp.solve()
            self.experts[e] = (edp, val, states)
            self.value += val
            a, b = edp.occupancy(states)
            for t in range(layer.N):
                if a[t]:
                    inV[t] = True
                    vc[t] += 1
                if b[t]:
                    inP[t] = True
                    pc[t] += 1
        self.inV = inV
        self.inP = inP
        self.vc = vc
        self.pc = pc

    def occupancy_bytes(self):
        # per-row VRAM / RAM bytes of the state experts (per-expert count)
        s = self.layer.size
        return ([s * c for c in self.vc], [s * c for c in self.pc])

    def marginal(self, e, i, kind):
        # exact cost increase of forbidding tier kind over access interval
        # i of expert e: kind 'v' forbids V,B (frees VRAM), 'p' forbids B,R
        # (frees RAM); the expert re-optimizes all its intervals
        edp, val, states = self.experts[e]
        forb = {V, B} if kind == "v" else {B, R}
        v2, _ = edp.solve(forbids={i: forb})
        if v2 is None:
            return float("inf")
        return v2 - val
