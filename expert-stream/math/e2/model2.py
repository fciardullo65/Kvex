# E2 multi-layer instance builder: real expert sizes, production cache-group
# structure (slru.py, R64_G log), shared trace window, capacity regimes.
# Research only. No production code is touched.
#
# Demand: the shared 64-row window (layer-39 min-distinct window, start 8252,
# from E1); every layer processes the same token rows. One model step = one
# token row; per row, each layer accesses 10 distinct experts, all resident
# in its group at once (production SLRU touch), so the per-row capacity
# counts the 10 accessed experts plus the kept ones.
#
# Tiers per expert per row (during the row):
#   v = in VRAM (accessed experts forced v = 1 at their rows)
#   p = page in RAM. Page appears on fault (loaded SSD->RAM->VRAM) and on
#   RAM fill (it persists); it is reclaimed at row boundaries, p non-
#   increasing between access rows.
#
# Capacity regimes (all derived from measured data, no invented constants):
#  A: production banks (R64_G slots) + warm host (all experts fit in RAM).
#  B: production-coverage scaled to the window: per-group production
#     coverage cov_g = (bank_g / n_g) / mean(ws_mean over group layers)
#     (ws_mean: per-prompt working set, flatness.json) applied to the window
#     union of the included layers; RAM = measured ws/RAM ratio (0.896).
#  C: E1-calibrated per-layer quotas, shifted by the 10 demanded per row:
#     E1 had 8 VRAM slots (1 demanded + 7 kept) and 10 RAM pages
#     (1 accessed + 9 kept) per layer; row analog: 10 + 7 VRAM,
#     10 + 9 RAM pages per layer. Strong-pressure stress test.
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "des"))
from slru import GROUPS, LAYER_GROUP  # noqa: E402  (production group map)

TR = os.path.join(r"D:\AI\llama.cpp", "expert-stream", "research", "data",
                  "traces", "compact", "batch-002b")
RES = os.path.join(r"D:\AI\llama.cpp", "expert-stream", "research")

WINDOW_START = 8252  # layer-39 min-distinct 64-row window (E1)
NROWS = 64
WS_RATIO_RAM = 0.896  # measured: 57.19 GB flat ws / 63.8 GB RAM (R64_G)
RHO_CALIB = [75, 317, 1000, 2500]

# ladder subsets: all 5 groups and all 3 expert sizes covered from n=8
LADDER = {
    4: [0, 2, 4, 30],
    8: [0, 1, 2, 4, 29, 30, 46, 47],
    16: [0, 1, 2, 3, 4, 5, 6, 7, 29, 30, 31, 32, 33, 34, 46, 47],
    24: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 29, 30, 31, 32, 33,
         34, 35, 36, 37, 38, 46, 47],
    48: list(range(48)),
}

_siz = None
_fla = None
_win = {}


def _sizes():
    global _siz
    if _siz is None:
        _siz = json.load(open(os.path.join(RES, "expert_sizes.json")))
    return _siz


def _flat():
    global _fla
    if _fla is None:
        _fla = json.load(open(os.path.join(RES, "flatness.json")))["layers"]
    return _fla


def _window_raw(layer, start, n_rows):
    # full [n_rows, 10] window for a layer (loaded once per layer)
    if (layer, start, n_rows) not in _win:
        exp = np.load(os.path.join(TR, "experts.npy"))
        _win[(layer, start, n_rows)] = exp[start:start + n_rows, layer]
    return _win[(layer, start, n_rows)]


class Layer:
    def __init__(self, layer, rows, size, group):
        # rows: list of NROWS lists of 10 expert ids (per row)
        self.layer = layer
        self.size = int(size)
        self.group = group
        self.N = len(rows)
        self.rows = rows
        ids = {}
        for r in rows:
            for e in r:
                e = int(e)
                if e not in ids:
                    ids[e] = len(ids)
        self.demand = [[ids[int(e)] for e in r] for r in rows]
        self.K = len(ids)
        self.acc = [[] for _ in range(self.K)]
        for r in range(self.N):
            for e in self.demand[r]:
                self.acc[e].append(r)
        # experts with >= 2 access rows; single-access experts have no state
        # decision (keeping them has no future benefit, only capacity use),
        # lossless reduction
        self.state = [e for e in range(self.K) if len(self.acc[e]) >= 2]
        self.single = [e for e in range(self.K) if len(self.acc[e]) == 1]

    def single_row_counts(self):
        # per row: how many single-access experts are accessed (each forces
        # VRAM and a page at its row, constant for any policy)
        sset = set(self.single)
        return [len(set(self.demand[r]) & sset) for r in range(self.N)]


class Inst:
    def __init__(self, name, layers, start, n_rows):
        self.name = name
        self.layers = layers
        self.n = len(layers)
        self.N = layers[0].N
        self.start = start
        self.n_rows = n_rows
        self.groups = sorted({l.group for l in layers})
        self.reg = self._regimes()

    def _regimes(self):
        out = {}
        # A: production banks, warm host
        K = {}
        for gi in self.groups:
            K[gi] = GROUPS[gi][3] * GROUPS[gi][4]
        out["A"] = {"K_g": K, "K_ram": sum(512 * l.size for l in self.layers)}
        # B: production coverage scaled to the window union
        K = {}
        for gi in self.groups:
            name, dev, all_l, nslots, s = GROUPS[gi]
            ws = np.mean([_flat()[str(l)]["ws_mean"] for l in all_l])
            cov = (nslots / len(all_l)) / ws
            u = set()
            for l in self.layers:
                if l.group == gi:
                    for r in range(l.N):
                        u.update(l.demand[r])
            n_incl = sum(1 for l in self.layers if l.group == gi)
            K[gi] = max(10 * n_incl, int(round(cov * len(u)))) * s
        out["B"] = {"K_g": K,
                    "K_ram": int(WS_RATIO_RAM * sum(l.K * l.size
                                                    for l in self.layers))}
        # C: E1 per-layer quotas shifted by the 10 demanded per row
        K = {}
        for gi in self.groups:
            n_incl = sum(1 for l in self.layers if l.group == gi)
            K[gi] = 17 * n_incl * GROUPS[gi][4]
        out["C"] = {"K_g": K, "K_ram": 19 * sum(l.size for l in self.layers)}
        return out

    def info(self):
        lines = ["%s: n=%d N=%d window=[%d,%d)"
                 % (self.name, self.n, self.N, self.start,
                    self.start + self.n_rows)]
        for l in self.layers:
            lines.append("  L%-2d g%d K=%3d m2=%3d single=%3d size=%d"
                         % (l.layer, l.group, l.K, len(l.state),
                            len(l.single), l.size))
        for r in "ABC":
            reg = self.reg[r]
            kg = " ".join("g%d=%d" % (g, reg["K_g"][g]) for g in self.groups)
            lines.append("  regime %s: %s  K_ram=%d (%.1f MiB)"
                         % (r, kg, reg["K_ram"], reg["K_ram"] / 1048576))
        return "\n".join(lines)


def build(n_layers, start=WINDOW_START, n_rows=NROWS):
    layers = []
    for l in LADDER[n_layers]:
        raw = _window_raw(l, start, n_rows)
        rows = [list(map(int, raw[r])) for r in range(n_rows)]
        size = _sizes()[str(l)]["per_expert_bytes"]
        layers.append(Layer(l, rows, size, LAYER_GROUP[l]))
    return Inst("L%d" % n_layers, layers, start, n_rows)
