# Production SLRU port (src/llama-moe-cache.cpp, moe_cache_slru: plan/victim/touch).
# Research only. Group topology and slot counts from the R64_G server log
# ("N layers, type: S slots (P%)").
import numpy as np

N_LAYERS = 48
N_EXPERT = 512

# (name, device, layers, n_slots, bytes_per_expert)
GROUPS = [
    ("g0a", 0, [0, 1, 3] + list(range(5, 29)), 4535, 2329600),
    ("g0b", 0, [2], 167, 3481600),
    ("g0c", 0, [4], 167, 3148800),
    ("g1a", 1, [29] + list(range(31, 46)), 2868, 2329600),
    ("g1b", 1, [30, 46, 47], 536, 3148800),
]
LAYER_GROUP = {}
for gi, (_, _, layers, _, _) in enumerate(GROUPS):
    for l in layers:
        LAYER_GROUP[l] = gi


class SLRUGroup:
    # one production group: shared slots across its layers
    def __init__(self, gi, n_slots=None):
        self.gi = gi
        name, dev, layers, n, b = GROUPS[gi]
        self.dev = dev
        self.layers = layers
        self.n = int(n_slots) if n_slots is not None else n
        self.b_bytes = b
        self.key = np.full(self.n, -1, dtype=np.int64)
        self.res = [np.full(N_EXPERT, -1, dtype=np.int64) for _ in layers]
        self.pos = {l: i for i, l in enumerate(layers)}
        self.reset()

    def reset(self):
        n = self.n
        self.key[:] = -1
        self.res = [np.full(N_EXPERT, -1, dtype=np.int64) for _ in self.layers]
        self.prev = np.arange(-1, n - 1, dtype=np.int64)
        self.next = np.arange(1, n + 1, dtype=np.int64)
        self.next[-1] = -1
        self.head = np.array([0, -1], dtype=np.int64)
        self.tail = np.array([n - 1, -1], dtype=np.int64)
        self.prot = np.zeros(n, dtype=bool)
        self.n_prot = 0
        self.occupied = 0

    def _unlink(self, s):
        seg = 1 if self.prot[s] else 0
        p, nx = self.prev[s], self.next[s]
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
        t = self.tail[seg]
        self.prev[s] = t
        self.next[s] = -1
        if t >= 0:
            self.next[t] = s
        else:
            self.head[seg] = s
        self.tail[seg] = s

    def _move(self, s, seg):
        if self.tail[seg] == s and (self.prot[s] == (seg == 1)):
            return
        was = 1 if self.prot[s] else 0
        self._unlink(s)
        self._attach(s, seg)
        if was != seg:
            self.prot[s] = (seg == 1)
            self.n_prot += int(seg == 1) - int(was == 1)

    def _touch(self, s):
        self._move(s, 1)
        if self.n_prot > self.n // 2:
            h = self.head[1]
            if h >= 0:
                self._move(h, 0)

    def _victim(self, il, exclude):
        # probation first, then protected; never takes the current picks
        for seg in (0, 1):
            s = self.head[seg]
            while s >= 0:
                k = self.key[s]
                if k < 0 or k // N_EXPERT != il or (k % N_EXPERT) not in exclude:
                    return s
                s = self.next[s]
        raise RuntimeError("no slru victim")

    def apply(self, il, ids, row):
        # production plan(): uniq in appearance order, touch the hits first,
        # then fill the misses sorted by expert id
        # returns (n_hit, n_miss, miss_bytes, n_evicted)
        seen = set()
        uniq = []
        for x in ids:
            e = int(x)
            if e not in seen:
                seen.add(e)
                uniq.append(e)
        sl = self.res[self.pos[il]]
        n_hit = 0
        for e in uniq:
            s = sl[e]
            if s >= 0:
                self._touch(s)
                n_hit += 1
        mb = 0
        n_ev = 0
        for e in sorted(uniq):
            if sl[e] < 0:
                s = self._victim(il, uniq)
                k = self.key[s]
                if k >= 0:
                    self.res[self.pos[k // N_EXPERT]][k % N_EXPERT] = -1
                    n_ev += 1
                else:
                    self.occupied += 1
                self.key[s] = il * N_EXPERT + e
                sl[e] = s
                self._move(s, 0)
                mb += self.b_bytes
        return n_hit, len(uniq) - n_hit, mb, n_ev
