# Level-2 decode model (DES) of the production expert cache, R64_G architecture.
# Research only. No production code.
#
# Modeled architecture (production SLRU, no prefetch, batch 1):
# - 5 VRAM groups, per-group SLRU, slots from the R64_G log (slru.py)
# - host tier: the expert file of the mmap'ed GGUF
#     warm host: fully resident in RAM (measured: flat 57.1 GB working set,
#     no working-set growth during all R64_G decodes)
#     cold host: LRU page cache (capacity k_pc) + SSD channel at c_ssd
# - layers are serial per token; a miss in layer l exposes its H2D fill on
#   the critical path (production: the fill is enqueued after the router,
#   the slot lookup waits for it; no overlap between layers, no channel
#   contention in decode)
#
#     T_t = C + sum_l miss_bytes_l(t) / c_pcie[dev(l)]          (warm host)
#
# C absorbs all per-token non-fill cost: layer compute, the per-layer fill
# syncs, sampling, overhead. c_pcie and C are calibrated on the R64_G
# anchors (validate_r64g.py).
import collections
import os

import numpy as np

from slru import GROUPS, LAYER_GROUP, N_EXPERT, N_LAYERS, SLRUGroup

N_DEVICES = 2


class DES:
    def __init__(self, c_pcie, C, c_ssd=75e6, k_pc=0.0, host_warm=True, slot_scale=1.0):
        self.c_pcie = np.full(N_DEVICES, float(c_pcie))
        self.C = float(C)
        self.c_ssd = float(c_ssd)
        self.k_pc = float(k_pc)
        self.host_warm = host_warm
        self.groups = []
        for gi in range(len(GROUPS)):
            n = int(round(GROUPS[gi][3] * slot_scale)) if slot_scale != 1.0 else None
            self.groups.append(SLRUGroup(gi, n_slots=n))
        self.reset()

    def reset(self):
        for g in self.groups:
            g.reset()
        self.pc = collections.OrderedDict()
        self.pc_bytes = 0

    def _pc_touch(self, key, b):
        if self.host_warm:
            return 0.0
        # returns the fault bytes (0 if resident)
        if key in self.pc:
            self.pc.move_to_end(key)
            return 0.0
        fault = float(b)
        self.pc[key] = b
        self.pc_bytes += b
        while self.k_pc > 0 and self.pc_bytes > self.k_pc:
            _, old_b = self.pc.popitem(last=False)
            self.pc_bytes -= old_b
        return fault

    def run_rows(self, exp, row0, row1):
        # exp: [n, 48, 10]; rows row0..row1-1; per-row times and miss bytes
        n = row1 - row0
        t_out = np.zeros(n)
        mcb_out = np.zeros((n, N_DEVICES))
        sfb_out = np.zeros(n)
        hits = misses = evictions = 0
        for i in range(row0, row1):
            t = self.C
            sfb = 0.0
            for li in range(N_LAYERS):
                g = self.groups[LAYER_GROUP[li]]
                n_hit, n_miss, mb, n_ev = g.apply(li, exp[i, li], i)
                hits += n_hit
                misses += n_miss
                evictions += n_ev
                if mb:
                    t += mb / self.c_pcie[g.dev]
                    mcb_out[i - row0, g.dev] += mb
                    if not self.host_warm:
                        # fault the missed experts of this layer (one pass;
                        # the production staging reads each expert region once)
                        for e in exp[i, li]:
                            key = li * N_EXPERT + int(e)
                            sfb += self._pc_touch(key, g.b_bytes)
            if sfb:
                t += sfb / self.c_ssd
            sfb_out[i - row0] = sfb
            t_out[i - row0] = t
        return {"t": t_out, "mcb": mcb_out.sum(axis=1), "mcb_dev": mcb_out,
                "sfb": sfb_out, "hits": hits, "misses": misses,
                "evictions": evictions}


def load_trace(trace_dir):
    # rows in the on-disk order; asserts that it is the (req, pos) order
    exp = np.load(os.path.join(trace_dir, "experts.npy")).astype(np.int32)
    req = np.load(os.path.join(trace_dir, "req_index.npy"))
    pos = np.load(os.path.join(trace_dir, "req_pos.npy"))
    order = np.lexsort((pos, req))
    assert np.all(order == np.arange(len(req))), "trace rows are not in (req, pos) order"
    cut = np.flatnonzero(pos == 0)
    n = exp.shape[0]
    reqs = []
    for i, s in enumerate(cut):
        e = cut[i + 1] if i + 1 < len(cut) else n
        reqs.append((int(s), int(e)))
    return exp, reqs
