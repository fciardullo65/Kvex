# Offline cache simulator for the expert streaming engine (STAT-MODEL v1, section 9).
# Research only: no production code. Pure Python + numpy, no GPU.
#
# Runs the 11 policies of STAT-MODEL section 9 on the ordered decode traces
# (aswinkumar99 compact/batch-002b: 83784 rows = decode tokens, 48 layers,
# top-10 experts per layer, 110 requests in 7 sessions), with the exact
# production slot structure (5 groups, slot counts from the R64_G server log)
# and a 3-tier t/s model calibrated on the R64_G baseline (COLD req1, WARM req2).
#
# OOS protocol: the global/per-domain priors and the M_a conditional are built
# on the first half of the trace; policies are scored on the second half.
# Dynamic policies also run the first half as warmup (not scored). Oracle
# policies (P7, P8) use request/future knowledge by construction.
#
# t/s model: t_s = max(t_compute + phi*M/c_ram, (1-phi)*(M+H)/c_ssd),
# M = reactive miss bytes/token, H = proactive (prefetched in time) bytes/token.
# The SSD must serve the total cold traffic (reactive + proactive); the RAM is
# on the critical path only for the misses that were not prefetched.
# Anchors: WARM req2 = 15.07 t/s; COLD req1 = 0.25 t/s (page cache empty).
#   t_compute = T_warm - phi*M_P1/c_ram; c_ssd = M_P1/(T_cold - t_compute).
import collections
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRACE = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact\batch-002b"
OUT = os.path.join(HERE, "results.json")

N_LAYERS = 48
N_EXPERT = 512
K_TOP = 10
MI = 1048576.0  # bytes per MiB
INF = 1 << 60

# exact production groups: (name, layers, n_slots, bytes/expert)
# slot counts from the R64_G server.err.log ("N slots (P%)")
GROUPS = [
    ("g0a", [0, 1, 3] + list(range(5, 29)), 4535, 2329600),
    ("g0b", [2], 167, 3481600),
    ("g0c", [4], 167, 3148800),
    ("g1a", [29] + list(range(31, 46)), 2868, 2329600),
    ("g1b", [30, 46, 47], 536, 3148800),
]
LAYER_GROUP = {}
for gi, (_, layers, _, _) in enumerate(GROUPS):
    for l in layers:
        LAYER_GROUP[l] = gi

# static seed capacity per layer; the per-group sums equal the group slots
K_STATIC = np.zeros(N_LAYERS, dtype=np.int64)
for gi, (_, layers, n_slots, _) in enumerate(GROUPS):
    base = n_slots // len(layers)
    rem = n_slots - base * len(layers)
    for i, l in enumerate(layers):
        K_STATIC[l] = base + (1 if i < rem else 0)

# calibration anchors from R64_G (expert-stream/matrix/results/R64_G)
T_WARM_S = 1.0 / 15.07     # req2 decode per token
T_COLD_S = 1011.0 / 255.0  # req1 decode per token (cold page cache)
C_RAM = 12.0 * 1024.0      # MiB/s, RAM -> VRAM PCIe calibration
PHI_GRID = (0.90, 0.95, 0.9833)  # page-cache hit ratio of the miss bytes
PHI_DEF = 0.95
T_ROW_S = T_WARM_S         # row budget for the prefetch bandwidth caps

# policy parameters (single default point; grid later)
TAU_SESSION = 2048   # M2: decay of the session observation counts
TAU_RECENT = 128     # M3: recency decay of the eviction score
LAMBDA_Q = 0.95      # M3: lambda = LAMBDA_Q * p95(p_hat) per layer
W_SCAN = 32          # M3/belady: victim scan window (oldest slots)
W_CAND = 24          # M4: M_a candidates per layer
MARGIN = 2.0         # M4: prefetch gate, score >= MARGIN * K/E
H_USELESS = 16       # M4: "useless prefetch" horizon
H_PY = 256           # P11: reuse window of the victim p_y estimate (rows)
H_AVOID = 16         # avoidable-eviction horizon

DOM_UNKNOWN = 6      # session_index -1 maps to domain 6

POLICIES = [
    # name, eviction, reseed, prior, prefetch
    ("P1_slru", "slru", None, None, None),
    ("P2_lru", "lru", None, None, None),  # upstream eviction (moe_cache_lru, #29887)
    ("P2b_classlru", "classlru", None, None, None),  # 2-bit clock (DESIGN name)
    ("P3_static_global", "slru", "global", None, None),
    ("P4_context", "m3", None, "global", None),
    ("P5_context_prefetch", "m3", None, "global", "ma"),
    ("P6_static_session", "slru", "session", None, None),
    ("P7_static_request", "slru", "request", None, None),
    ("P8_oracle_future", "belady", None, None, "oracle"),
    ("P10_184_head", "slru", None, None, "head184"),  # M4: author's 5-tap head
    ("P11_184_util", "slru", None, None, "head184_util"),  # P10 + U(x,y) gate
]


def load_trace():
    exp = np.load(os.path.join(TRACE, "experts.npy"), mmap_mode="r")
    req = np.load(os.path.join(TRACE, "req_index.npy"))
    pos = np.load(os.path.join(TRACE, "req_pos.npy"))
    ses = np.load(os.path.join(TRACE, "session_index.npy"))
    exp = np.array(exp, dtype=np.int32)  # [N, 48, 10]
    n = exp.shape[0]
    order = np.lexsort((pos, req))
    req = req[order]
    pos = pos[order]
    ses = ses[order]
    exp = exp[order]
    cut = np.flatnonzero(pos == 0)
    reqs = []
    dom_of_row = np.zeros(n, dtype=np.int32)
    for i, s in enumerate(cut):
        e = cut[i + 1] if i + 1 < len(cut) else n
        d = int(ses[s]) + 1  # -1 -> DOM_UNKNOWN
        reqs.append((int(s), int(e), d))
        dom_of_row[s:e] = d
    return exp, reqs, dom_of_row


def build_counts(exp, dom_of_row, n_train):
    # per-layer and per-domain per-layer counts on the train half
    g = np.zeros((N_LAYERS, N_EXPERT), dtype=np.int64)
    d = np.zeros((7, N_LAYERS, N_EXPERT), dtype=np.int64)
    dm = dom_of_row[:n_train]
    dom_rows = [np.flatnonzero(dm == di) for di in range(7)]
    for li in range(N_LAYERS):
        picks = exp[:n_train, li, :].ravel()
        g[li] = np.bincount(picks, minlength=N_EXPERT)
        for di in range(7):
            d[di, li] = np.bincount(picks[dom_rows[di]], minlength=N_EXPERT)
    return g, d


def topk_idx(counts, k):
    k = min(int(k), N_EXPERT)
    if k <= 0:
        return np.zeros(0, dtype=np.int32)
    order = np.lexsort((np.arange(N_EXPERT), -counts))
    return np.ascontiguousarray(order[:k], dtype=np.int32)


def build_ma_conditional(exp, reqs, n_train):
    # M_a: per-layer first-order co-occurrence P(e in S_t | e' in S_{t-1}), train
    C = [np.zeros((N_EXPERT, N_EXPERT), dtype=np.int32) for _ in range(N_LAYERS)]
    for s, e, _ in reqs:
        if s >= n_train:
            break
        e = min(e, n_train)
        if e - s < 2:
            continue
        for li in range(N_LAYERS):
            prev = exp[s:e - 1, li, :]
            cur = exp[s + 1:e, li, :]
            for a in range(K_TOP):
                np.add.at(C[li], (prev[:, a][:, None], cur), 1)
    return C


def precompute_ma_preds(exp, reqs, C, W):
    # per row per layer: top-W experts by the M_a score of the previous row.
    # preds int16 (-1 at the first row of a request), scores float16.
    n = exp.shape[0]
    preds = np.full((n, N_LAYERS, W), -1, dtype=np.int16)
    scores = np.zeros((n, N_LAYERS, W), dtype=np.float16)
    for li in range(N_LAYERS):
        Cl = C[li].astype(np.float64)
        rowsum = Cl.sum(axis=1)
        for s, e, _ in reqs:
            if e - s < 2:
                continue
            prev = exp[s:e - 1, li, :]  # [m, 10]
            score = np.zeros((e - s - 1, N_EXPERT), dtype=np.float64)
            for a in range(K_TOP):
                score += Cl[prev[:, a]]
            nz = rowsum[prev].sum(axis=1)
            nz[nz == 0] = 1
            score /= nz[:, None]
            idx = np.argpartition(-score, W, axis=1)[:, :W]
            sc = np.take_along_axis(score, idx, axis=1)
            preds[s + 1:e, li, :] = idx.astype(np.int16)
            scores[s + 1:e, li, :] = sc.astype(np.float16)
    return preds, scores


def build_use_lists(exp):
    # per layer per expert: sorted rows where the expert is used
    lists = []
    n = exp.shape[0]
    for li in range(N_LAYERS):
        picks = exp[:, li, :].ravel().astype(np.int64)
        rows = np.repeat(np.arange(n, dtype=np.int64), K_TOP)
        pair = np.lexsort((rows, picks))
        e_sorted = picks[pair]
        r_sorted = rows[pair]
        change = np.flatnonzero(np.diff(e_sorted)) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(e_sorted)]))
        exps = e_sorted[starts]
        lists.append({int(e): r_sorted[a:b] for a, b, e in zip(starts, ends, exps)})
    return lists


class GroupCache:
    # one production group: shared slots across its layers
    def __init__(self, gi, eviction):
        self.gi = gi
        self.n = GROUPS[gi][2]
        self.layers = GROUPS[gi][1]
        self.b_bytes = GROUPS[gi][3]
        self.key = np.full(self.n, -1, dtype=np.int32)  # il*512+e or -1
        self.res = [np.full(N_EXPERT, -1, dtype=np.int32) for _ in self.layers]
        self.pos = {l: i for i, l in enumerate(self.layers)}
        self.prev = np.arange(-1, self.n - 1, dtype=np.int32)
        self.next = np.arange(1, self.n + 1, dtype=np.int32)
        self.next[-1] = -1
        self.head = np.array([0, -1], dtype=np.int32)
        self.tail = np.array([self.n - 1, -1], dtype=np.int32)
        self.prot = np.zeros(self.n, dtype=bool)
        self.n_prot = 0
        self.occupied = 0
        self.last_use = np.zeros(self.n, dtype=np.int64)
        self.last_fill = np.zeros(self.n, dtype=np.int64)
        self.prefilled = np.zeros(self.n, dtype=bool)
        self.cls = np.zeros(self.n, dtype=np.uint8)  # classlru 2-bit clock
        self.hand = 0
        self.eviction = eviction
        self._seed_ptr = 0

    def reset(self, row):
        self.key[:] = -1
        self.res = [np.full(N_EXPERT, -1, dtype=np.int32) for _ in self.layers]
        self.prev[:] = np.arange(-1, self.n - 1)
        self.next[:] = np.arange(1, self.n + 1)
        self.head[0], self.tail[0] = 0, self.n - 1
        self.head[1], self.tail[1] = -1, -1
        self.prot[:] = False
        self.n_prot = 0
        self.occupied = 0
        self.cls[:] = 0
        self.hand = 0
        self.prefilled[:] = False
        self.last_fill[:] = row
        self.last_use[:] = row
        self._seed_ptr = 0

    def _unlink(self, s):
        seg = 1 if self.prot[s] else 0
        p, nx = int(self.prev[s]), int(self.next[s])
        if p >= 0:
            self.next[p] = nx
        else:
            self.head[seg] = nx
        if nx >= 0:
            self.prev[nx] = p
        else:
            self.tail[seg] = p
        self.prev[s] = -1
        self.next[s] = -1

    def _attach(self, s, seg):
        self.prev[s] = int(self.tail[seg])
        self.next[s] = -1
        if self.tail[seg] >= 0:
            self.next[int(self.tail[seg])] = s
        else:
            self.head[seg] = s
        self.tail[seg] = s

    def _move(self, s, seg):
        if int(self.tail[seg]) == s and (self.prot[s] == (seg == 1)):
            return
        was = 1 if self.prot[s] else 0
        self._unlink(s)
        self._attach(s, seg)
        if was != seg:
            self.prot[s] = (seg == 1)
            self.n_prot += int(seg == 1) - int(was == 1)

    def _oldest(self, w):
        # occupied slots in LRU order (oldest first), segment 0; on a cold
        # cache the walk crosses the untouched free prefix first (O(n) for
        # the first rows only, O(w) once the cache is full)
        out = []
        s = int(self.head[0])
        k = 0
        while s >= 0 and k < w:
            if int(self.key[s]) >= 0:
                out.append(s)
                k += 1
            s = int(self.next[s])
        return out

    def _place_free(self, il, e, row):
        s = self._seed_ptr
        while s < self.n and self.key[s] >= 0:
            s += 1
        self._seed_ptr = s + 1
        self.key[s] = il * N_EXPERT + e
        self.res[self.pos[il]][e] = s
        self._unlink(s)  # slot is already in the reset chain
        self._attach(s, 0)
        self.occupied += 1
        self.last_fill[s] = row
        self.last_use[s] = row
        self.prefilled[s] = False

    def _occupy(self, s, il, e, row, prefilled):
        self.key[s] = il * N_EXPERT + e
        self.res[self.pos[il]][e] = s
        self._move(s, 0)
        self.last_fill[s] = row
        self.last_use[s] = row
        self.prefilled[s] = prefilled
        self.cls[s] = 0  # a newly placed page starts in class F

    def touch(self, s, row):
        if self.last_use[s] == row:
            return
        self.last_use[s] = row
        if self.eviction == "slru":
            self._move(s, 1)
            if self.n_prot > self.n // 2:
                h = int(self.head[1])
                if h >= 0:
                    self._move(h, 0)
        elif self.eviction == "classlru":
            c = self.cls[s]
            if c < 3:
                self.cls[s] = c + 1
        else:
            self._move(s, 0)

    def victim(self, il, exclude, p_hat_l, lam_l, next_use, row):
        # returns a slot for (il, *); never takes a slot of the current picks
        if self.eviction in ("slru", "lru"):
            # "lru": plain single-list LRU (upstream before #30637); the
            # protected segment stays empty because touch never promotes
            for seg in (0, 1):
                s = int(self.head[seg])
                while s >= 0:
                    k = int(self.key[s])
                    if k < 0 or k // N_EXPERT != il or (k % N_EXPERT) not in exclude:
                        return s
                    s = int(self.next[s])
            raise RuntimeError("no slru victim")
        if self.eviction == "classlru":
            fallback = -1
            for _ in range(2 * self.n):
                h = self.hand % self.n
                k = int(self.key[h])
                if k >= 0 and k // N_EXPERT == il and (k % N_EXPERT) in exclude:
                    self.hand += 1
                    continue
                if fallback < 0:
                    fallback = h
                c = self.cls[h]
                if k < 0 or c == 0:
                    self.hand += 1
                    return h
                self.cls[h] = c - 1  # second chance: A->L, L->R, R->F
                self.hand += 1
            if fallback >= 0:
                return fallback
            raise RuntimeError("no classlru victim")
        # m3 and belady: free slot first (production order); the free
        # prefix is contiguous at the head, so the scan is O(1)
        if self.occupied < self.n:
            s = int(self.head[0])
            while s >= 0:
                if int(self.key[s]) < 0:
                    return s
                s = int(self.next[s])
        # full cache: scan a window of the oldest slots
        window = self._oldest(W_SCAN)
        best_s = -1
        best_v = None
        for s in window:
            k = int(self.key[s])
            if k < 0:
                return s
            e = k % N_EXPERT
            if k // N_EXPERT == il and e in exclude:
                continue
            if self.eviction == "m3":
                v = p_hat_l[e] + lam_l * math.exp(
                    -(row - self.last_use[s]) / TAU_RECENT)
            else:
                v = -next_use(k // N_EXPERT, e, row)  # maximize distance
            if best_v is None or v < best_v:
                best_v, best_s = v, s
        if best_s >= 0:
            return best_s
        s = int(self.head[0])
        while s >= 0:
            k = int(self.key[s])
            if k < 0:
                return s
            if k // N_EXPERT != il or (k % N_EXPERT) not in exclude:
                return s
            s = int(self.next[s])
        raise RuntimeError("no victim")

    def fill(self, il, e, row, p_hat_l, lam_l, next_use, exclude, prefilled):
        s = self.victim(il, exclude, p_hat_l, lam_l, next_use, row)
        k = int(self.key[s])
        if k >= 0:
            self.res[self.pos[k // N_EXPERT]][k % N_EXPERT] = -1
        else:
            self.occupied += 1
        self._occupy(s, il, e, row, prefilled)
        return s, k  # slot, evicted key (-1 if the slot was empty)


class Sim:
    def __init__(self, name, eviction, reseed, prior, prefetch, ctx):
        self.name = name
        self.eviction = eviction
        self.reseed = reseed
        self.prior = prior
        self.prefetch = prefetch
        self.caches = [GroupCache(gi, eviction) for gi in range(len(GROUPS))]
        self.exp = ctx["exp"]
        self.reqs = ctx["reqs"]
        self.n_train = ctx["n_train"]
        self.g_counts = ctx["g_counts"]
        self.d_counts = ctx["d_counts"]
        self.ma_preds = ctx["ma_preds"]
        self.ma_scores = ctx["ma_scores"]
        self.h_preds = ctx.get("h_preds")
        self.h_scores = ctx.get("h_scores")
        self.rank_p = ctx.get("rank_p")  # P11: per-rank usage prob (train-calibrated)
        self.use_lists = ctx["use_lists"]
        self.lu1 = np.full((N_LAYERS, N_EXPERT), -1, dtype=np.int32)  # P11: last use row
        self.c_ssd = 118.0  # set by main before the run (calibrated)
        self.n_obs = np.zeros((N_LAYERS, N_EXPERT), dtype=np.float64)
        self.gamma = math.exp(-1.0 / TAU_SESSION)
        self.g_f = self.g_counts.astype(np.float64)
        self.d_f = self.d_counts.astype(np.float64)
        self.g_sum = self.g_f.sum(axis=1)
        self.d_sum = self.d_f.sum(axis=(1, 2))
        self.last_dom = -1
        self.stats = collections.defaultdict(float)
        self.per_req = []
        self.cur_r = None
        self.useless_q = collections.deque()
        self.cur_dom = 0

    def next_use(self, li, e, row):
        arr = self.use_lists[li].get(e)
        if arr is None:
            return INF
        i = np.searchsorted(arr, row, side="right")
        if i < len(arr):
            return int(arr[i])
        return INF

    def p_hat(self, li):
        # p_hat(l, e | C_t) = (n0 + n_obs) / (N0 + T_obs); the flat prior part
        # is implicit in n0 (it never decays, M2)
        if self.prior == "global":
            n0, N0 = self.g_f[li], self.g_sum[li]
        else:
            n0, N0 = self.d_f[self.cur_dom, li], self.d_sum[self.cur_dom]
        p = (n0 + self.n_obs[li]) / max(N0 + self.n_obs[li].sum(), 1.0)
        return p, float(np.quantile(p, LAMBDA_Q))

    def row_p_hat(self):
        # p_hat of all layers for the current row, one vectorized pass
        if self.prior == "global":
            num = self.g_f + self.n_obs
            den = (self.g_sum + self.n_obs.sum(axis=1))[:, None]
        else:
            num = self.d_f[self.cur_dom] + self.n_obs
            den = (self.d_sum[self.cur_dom]
                   + self.n_obs.sum(axis=1))[:, None]
        P = num / np.maximum(den, 1.0)
        return P, np.quantile(P, LAMBDA_Q, axis=1)

    def do_reseed(self, di, s0, e0):
        exp = self.exp
        if self.reseed == "global":
            for c in self.caches:
                c.reset(s0)
                for l in c.layers:
                    for e in topk_idx(self.g_counts[l], int(K_STATIC[l])):
                        c._place_free(l, int(e), s0)
        elif self.reseed == "session":
            for c in self.caches:
                c.reset(s0)
                for l in c.layers:
                    for e in topk_idx(self.d_counts[di, l], int(K_STATIC[l])):
                        c._place_free(l, int(e), s0)
        elif self.reseed == "request":
            for c in self.caches:
                c.reset(s0)
                for l in c.layers:
                    cnt = np.bincount(exp[s0:e0, l, :].ravel(),
                                      minlength=N_EXPERT)
                    for e in topk_idx(cnt, int(K_STATIC[l])):
                        c._place_free(l, int(e), s0)

    def batch_oracle(self, trow, stats):
        # P8: place the picks of the target row trow now (lead = 1 row),
        # evicting the occupied slots with the farthest next use (Belady)
        exp = self.exp
        for c in self.caches:
            need_keys = set()
            for l in c.layers:
                for e in exp[trow, l, :]:
                    need_keys.add(l * N_EXPERT + int(e))
            new = []
            for l in c.layers:
                sl = c.res[c.pos[l]]
                for e in exp[trow, l, :]:
                    e = int(e)
                    if sl[e] < 0:
                        new.append((l, e))
            if not new:
                continue
            sched = trow - 1
            # candidates: LRU order, stop once enough (the farthest next use is
            # almost always among the oldest slots)
            cand = []
            s = int(c.head[0])
            scanned = 0
            max_scan = max(W_SCAN * 2, len(new) + 8)
            while s >= 0:
                k = int(c.key[s])
                if k >= 0:
                    scanned += 1
                    if k not in need_keys:
                        cand.append((k // N_EXPERT, k % N_EXPERT, s))
                if scanned >= max_scan and len(cand) >= len(new):
                    break
                s = int(c.next[s])
            # farthest next use first
            cand.sort(key=lambda t: self.next_use(t[0], t[1], sched), reverse=True)
            for (l, e) in new:
                if c.res[c.pos[l]][e] >= 0:
                    continue
                if not cand:
                    # group has no other occupied slot; take any free slot
                    for s2 in range(c.n):
                        if int(c.key[s2]) < 0:
                            c.occupied += 1
                            c._occupy(s2, l, e, sched, True)
                            stats["pref_bytes"] += c.b_bytes
                            if self.cur_r is not None:
                                self.cur_r["pref_bytes"] += c.b_bytes
                            self.useless_q.append((sched + H_USELESS, c.gi, s2))
                            break
                    else:
                        continue
                    continue  # free slot taken, nothing to evict
                l_ev, e_ev, s = cand.pop(0)
                c.res[c.pos[l_ev]][e_ev] = -1
                c._occupy(s, l, e, sched, True)
                stats["pref_bytes"] += c.b_bytes
                if self.cur_r is not None:
                    self.cur_r["pref_bytes"] += c.b_bytes
                stats["evictions"] += 1
                self.useless_q.append((sched + H_USELESS, c.gi, s))
                if self.next_use(l_ev, e_ev, sched) - sched <= H_AVOID:
                    stats["avoidable_evictions"] += 1

    def prefetch_next(self, row, e0):
        # place the predicted picks of row+1 now (lead = 1 row)
        if self.prefetch is None:
            return
        if self.prefetch == "oracle":
            self.batch_oracle(row + 1, self.stats)
            return
        # M4: global budget allocation over the per-layer candidates of row+1
        if self.prefetch == "ma":
            preds, scores, gate = self.ma_preds, self.ma_scores, MARGIN * K_TOP / N_EXPERT
        elif self.prefetch == "head184_util":
            # P11: same candidates as head184, marginal-utility gate below
            preds, scores, gate = self.h_preds, self.h_scores, None
        else:  # head184: rank-only candidates, no score gate
            preds, scores, gate = self.h_preds, self.h_scores, None
        b_ram = C_RAM * T_ROW_S
        b_ssd = self.c_ssd * T_ROW_S
        cands = []
        for li in range(N_LAYERS):
            c = self.caches[LAYER_GROUP[li]]
            sl = c.res[c.pos[li]]
            for w in range(W_CAND):
                e = int(preds[row + 1, li, w])
                if e < 0 or sl[e] >= 0:
                    continue
                sc = float(scores[row + 1, li, w])
                if gate is not None and sc < gate:
                    continue
                cands.append((sc, li, e, w))
        cands.sort(reverse=True)
        used_ram = 0.0
        used_ssd = 0.0
        for sc, li, e, w in cands:
            c = self.caches[LAYER_GROUP[li]]
            b = c.b_bytes / MI
            if used_ram + PHI_DEF * b > b_ram:
                break
            if used_ssd + (1.0 - PHI_DEF) * b > b_ssd:
                break
            if self.prefetch == "head184_util":
                # U(x,y): the x SSD bytes are paid either way (prefetch or
                # reactive miss), so only the critical-path part saves cost;
                # the net SSD change is (1-px+py) prefetch bytes. Admit when
                # (py-px)*phi*b/c_ram + (1-px+py)*(1-phi)*b/c_ssd < 0
                s = c.victim(li, set(), None, None, self.next_use, row)
                k = int(c.key[s])
                if k >= 0:
                    l_ev, e_ev = k // N_EXPERT, k % N_EXPERT
                    lu = int(self.lu1[l_ev, e_ev])
                    py = min(1.0, H_PY / max(row - lu, 1)) if lu >= 0 else 0.0
                    px = float(self.rank_p[w])
                    A = PHI_DEF * b / C_RAM
                    B = (1.0 - PHI_DEF) * b / self.c_ssd
                    if (py - px) * A + (1.0 - px + py) * B >= 0.0:
                        continue
            used_ram += PHI_DEF * b
            used_ssd += (1.0 - PHI_DEF) * b
            p, lam = self.p_hat(li)
            s, kold = c.fill(li, e, row, p, lam, self.next_use, set(), True)
            self.stats["pref_bytes"] += c.b_bytes
            if self.cur_r is not None:
                self.cur_r["pref_bytes"] += c.b_bytes
            self.useless_q.append((row + H_USELESS, LAYER_GROUP[li], s))
            if kold >= 0:
                l_ev, e_ev = kold // N_EXPERT, kold % N_EXPERT
                self.stats["evictions"] += 1
                if self.next_use(l_ev, e_ev, row) - row <= H_AVOID:
                    self.stats["avoidable_evictions"] += 1

    def run(self):
        exp = self.exp
        for rs, (s0, e0, di) in enumerate(self.reqs):
            self.cur_dom = di
            in_test = s0 >= self.n_train
            if di != self.last_dom and self.prior is not None:
                self.n_obs[:] = 0.0  # context window = session (domain)
            self.last_dom = di
            if in_test:
                self.cur_r = {"hits": 0, "misses": 0, "proactive": 0, "rows": 0,
                              "miss_bytes": 0, "pref_bytes": 0, "dom": di,
                              "idx": rs}
            if self.reseed is not None:
                self.do_reseed(di, s0, e0)
            for row in range(s0, e0):
                if self.prior is not None:
                    self.n_obs *= self.gamma
                    for li in range(N_LAYERS):
                        np.add.at(self.n_obs[li], exp[row, li, :], 1)
                if self.eviction == "m3":
                    P, L = self.row_p_hat()
                else:
                    P, L = None, None
                for li in range(N_LAYERS):
                    c = self.caches[LAYER_GROUP[li]]
                    sl = c.res[c.pos[li]]
                    uniq = sorted(set(int(x) for x in exp[row, li, :]))
                    if self.prefetch == "head184_util":
                        self.lu1[li, uniq] = row
                    if self.eviction == "m3":
                        p, lam = P[li], L[li]
                    else:
                        p, lam = None, None
                    # production plan: touch all hits first, then fill the
                    # misses sorted by expert id
                    for e in uniq:
                        s = int(sl[e])
                        if s >= 0:
                            proactive = (c.prefilled[s]
                                         and c.last_use[s] == c.last_fill[s])
                            c.touch(s, row)
                            if in_test:
                                self.cur_r["hits"] += 1
                                self.stats["hits"] += 1
                                if proactive:
                                    self.cur_r["proactive"] += 1
                                    self.stats["proactive"] += 1
                    exclude = set(uniq)
                    for e in uniq:
                        if sl[e] < 0:
                            s, kold = c.fill(li, e, row, p, lam, self.next_use,
                                             exclude, False)
                            if in_test:
                                self.cur_r["misses"] += 1
                                self.stats["misses"] += 1
                                self.cur_r["miss_bytes"] += c.b_bytes
                                self.stats["miss_bytes"] += c.b_bytes
                            if kold >= 0:
                                self.stats["evictions"] += 1
                                l_ev, e_ev = kold // N_EXPERT, kold % N_EXPERT
                                if self.next_use(l_ev, e_ev, row) - row <= H_AVOID:
                                    self.stats["avoidable_evictions"] += 1
                if row + 1 < e0:
                    self.prefetch_next(row, e0)
                while self.useless_q and self.useless_q[0][0] <= row:
                    due, gi, s = self.useless_q.popleft()
                    c = self.caches[gi]
                    if c.last_use[s] == c.last_fill[s] == due - H_USELESS:
                        self.stats["useless_pref"] += 1
                if in_test:
                    self.cur_r["rows"] += 1
            if in_test:
                self.per_req.append(self.cur_r)
        self.stats["rows"] = float(sum(r["rows"] for r in self.per_req))


def steady_mib(per_req):
    # miss and proactive bytes per token over the last 75% of the test rows
    rows_tot = sum(r["rows"] for r in per_req)
    acc = 0
    kth = int(0.25 * rows_tot)
    mb = 0.0
    hb = 0.0
    rows = 0
    for r in sorted(per_req, key=lambda r: r["idx"]):
        if acc >= kth:
            mb += r["miss_bytes"]
            hb += r["pref_bytes"]
            rows += r["rows"]
        acc += r["rows"]
    return mb / MI / max(rows, 1), hb / MI / max(rows, 1)


def main():
    import sys
    c_ssd_override = None
    policy_filter = None
    out_name = "results.json"
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--c-ssd":
            c_ssd_override = float(args[i + 1])
            i += 2
        elif args[i] == "--policies":
            policy_filter = set(args[i + 1].split(","))
            i += 2
        elif args[i] == "--out":
            out_name = os.path.basename(args[i + 1])
            i += 2
        else:
            i += 1
    if policy_filter is not None:
        policy_filter.add("P1_slru")  # calibration reference, always run
    t0 = time.time()
    exp, reqs, dom_of_row = load_trace()
    n = exp.shape[0]
    n_train = n // 2
    print("rows=%d train=%d test=%d requests=%d" % (n, n_train, n - n_train,
                                                    len(reqs)))
    assert int(exp.min()) >= 0 and int(exp.max()) < N_EXPERT
    chk = exp[:2000]
    for r in chk[::37]:
        for li in range(N_LAYERS):
            assert len(set(int(x) for x in r[li])) == K_TOP

    cache_file = os.path.join(HERE, "precompute.npz")
    if os.path.exists(cache_file):
        print("loading precompute cache...")
        z = np.load(cache_file)
        g_counts, d_counts = z["g_counts"], z["d_counts"]
        ma_preds, ma_scores = z["ma_preds"], z["ma_scores"]
    else:
        print("building counts...")
        g_counts, d_counts = build_counts(exp, dom_of_row, n_train)
        print("building M_a conditional...")
        C = build_ma_conditional(exp, reqs, n_train)
        print("precomputing M_a top-%d preds..." % W_CAND)
        ma_preds, ma_scores = precompute_ma_preds(exp, reqs, C, W_CAND)
        np.savez(cache_file, g_counts=g_counts, d_counts=d_counts,
                 ma_preds=ma_preds, ma_scores=ma_scores)
    print("building use lists...")
    use_lists = build_use_lists(exp)
    h_file = os.path.join(HERE, "pred184.npz")
    h_preds = h_scores = None
    if os.path.exists(h_file):
        z = np.load(h_file)
        h_preds, h_scores = z["preds"], z["scores"]
    g_file = os.path.join(HERE, "p10_gate.json")
    rank_p = None
    if os.path.exists(g_file):
        rank_p = json.load(open(g_file, "r"))["by_rank_train"]
    ctx = {"exp": exp, "reqs": reqs, "dom_of_row": dom_of_row,
           "n_train": n_train, "g_counts": g_counts, "d_counts": d_counts,
           "ma_preds": ma_preds, "ma_scores": ma_scores, "use_lists": use_lists,
           "h_preds": h_preds, "h_scores": h_scores, "rank_p": rank_p}
    print("precompute done in %.1f s" % (time.time() - t0))

    # P1 first: its steady miss rate calibrates the t/s model (c_ssd, t_compute)
    order = [0] + list(range(1, len(POLICIES)))
    results = {}
    m1 = None
    for pi in order:
        name, eviction, reseed, prior, prefetch = POLICIES[pi]
        if policy_filter is not None and name not in policy_filter:
            continue
        t1 = time.time()
        sim = Sim(name, eviction, reseed, prior, prefetch, ctx)
        if name == "P1_slru":
            sim.run()
            st = sim.stats
            m1, h1 = steady_mib(sim.per_req)
            tc = max(0.01, T_WARM_S - PHI_DEF * m1 / C_RAM)
            c_ssd = m1 / max(T_COLD_S - tc, 0.1)
            if c_ssd_override is not None:
                c_ssd = c_ssd_override
            print("%-22s (calibration: M=%.0f MiB/tok, tc=%.1f ms, "
                  "c_ssd=%.0f MiB/s)" % (name, m1, tc * 1000, c_ssd))
        else:
            sim.c_ssd = c_ssd
            sim.run()
            st = sim.stats
        tot = st["hits"] + st["misses"]
        per_tok = max(st["rows"], 1)
        mb = st["miss_bytes"] / MI / per_tok
        hb = st["pref_bytes"] / MI / per_tok
        print("%-22s hit=%6.2f%% proactive=%6.2f%% miss=%6.1f MiB/tok "
              "pref=%6.1f useless=%d avoid_ev=%d (%.1f s)" %
              (name, 100.0 * st["hits"] / max(tot, 1),
               100.0 * st["proactive"] / max(tot, 1), mb, hb,
               st["useless_pref"], st["avoidable_evictions"], time.time() - t1))
        results[name] = {"stats": dict(st), "per_req": sim.per_req}

    out = {"M_P1_MiB_tok": m1, "anchors": {"T_warm_s": T_WARM_S,
                                           "T_cold_s": T_COLD_S,
                                           "c_ram_MiB_s": C_RAM}}
    for phi in PHI_GRID:
        tc = max(0.01, T_WARM_S - phi * m1 / C_RAM)
        c_ssd = m1 / max(T_COLD_S - tc, 0.1)
        if c_ssd_override is not None:
            c_ssd = c_ssd_override
        print("\nphi=%.4f  t_compute=%.1f ms  c_ssd=%.0f MiB/s" %
              (phi, tc * 1000, c_ssd))
        print("%-22s %8s %10s %10s %8s %10s" %
              ("policy", "hit%", "M MiB/tok", "H MiB/tok", "t_s(ms)", "t/s"))
        row = {}
        for name, _, _, _, _ in POLICIES:
            if name not in results:
                continue
            st = results[name]["stats"]
            hr = 100.0 * st["hits"] / max(st["hits"] + st["misses"], 1)
            m, h = steady_mib(results[name]["per_req"])
            t_s = max(tc + phi * m / C_RAM, (1.0 - phi) * (m + h) / c_ssd)
            print("%-22s %8.2f %10.1f %10.1f %8.1f %10.2f" %
                  (name, hr, m, h, t_s * 1000, 1.0 / t_s))
            row[name] = {"hit_pct": hr, "M_MiB_tok": m, "H_MiB_tok": h,
                         "t_s_ms": t_s * 1000, "tps": 1.0 / t_s}
        out["phi_%.4f" % phi] = {"t_compute_ms": tc * 1000,
                                 "c_ssd_MiB_s": c_ssd, "rows": row}

    # Q2: P4 context warm-up within a session (hit rate by request index
    # within the domain, test only)
    if "P4_context" in results:
        print("\nP4_context: hit rate by request index within domain (Q2):")
        by_dom = collections.defaultdict(list)
        for r in results["P4_context"]["per_req"]:
            by_dom[r["dom"]].append(r)
        for di, rs in sorted(by_dom.items()):
            rs.sort(key=lambda r: r["idx"])
            parts = []
            for p_i in (0, 1, 2):
                if p_i < len(rs):
                    r = rs[p_i]
                    parts.append("req%d=%.1f%%" % (p_i + 1,
                                 100.0 * r["hits"] /
                                 max(r["hits"] + r["misses"], 1)))
            rest = rs[3:]
            if rest:
                h = sum(x["hits"] for x in rest)
                m = sum(x["misses"] for x in rest)
                parts.append("req4+=%.1f%%" % (100.0 * h / max(h + m, 1)))
            print("  dom%d (%d reqs): %s" % (di, len(rs), "  ".join(parts)))

    # per-domain hit rates
    print("\nper-domain hit%% (test):")
    hdr = "%-22s" % "policy"
    for di in range(7):
        hdr += " dom%d(%d)" % (di, sum(1 for r in results["P1_slru"]["per_req"]
                                       if r["dom"] == di))
    print(hdr)
    for name, _, _, _, _ in POLICIES:
        if name not in results:
            continue
        line = "%-22s" % name
        for di in range(7):
            rs = [r for r in results[name]["per_req"] if r["dom"] == di]
            h = sum(r["hits"] for r in rs)
            m = sum(r["misses"] for r in rs)
            line += " %8.1f" % (100.0 * h / max(h + m, 1))
        print(line)

    out_path = os.path.join(HERE, out_name)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("\nwrote", out_path)


if __name__ == "__main__":
    main()
