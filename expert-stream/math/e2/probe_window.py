# E2 data probe: per-layer distinct experts in the shared 64-row window
# (layer-39 best window, start=8252, from E1), expert sizes, group map.
# Research only.
import json
import os
import platform
import sys

import numpy as np

TR = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact\batch-002b"
SIZES = json.load(open(r"D:\AI\llama.cpp\expert-stream\research\expert_sizes.json"))

# production groups (math/des/slru.py, from the R64_G log)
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

START, NROWS = 8252, 64


def main():
    print("cpu:", os.cpu_count(), platform.processor())
    exp = np.load(os.path.join(TR, "experts.npy"))
    print("trace:", exp.shape, exp.dtype)
    w = exp[START:START + NROWS]
    assert w.shape == (NROWS, 48, 10)
    # sanity: every (row, layer) has exactly 10 distinct experts
    bad = 0
    for r in range(NROWS):
        for l in range(48):
            if len(np.unique(w[r, l])) != 10:
                bad += 1
    print("rows with !=10 distinct experts:", bad)
    # per-layer distinct in the window
    print("layer K_l (distinct in window) and size:")
    tot = {}
    for l in range(48):
        k = len(np.unique(w[:, l]))
        s = SIZES[str(l)]["per_expert_bytes"]
        assert s == GROUPS[LAYER_GROUP[l]][4], (l, s)
        tot[l] = (k, s)
    for l in range(48):
        k, s = tot[l]
        print("  L%2d  K=%3d  size=%d  group=g%d" % (l, k, s, LAYER_GROUP[l]))
    # ladder subsets
    lad = {
        4: [0, 2, 4, 30],
        8: [0, 1, 2, 4, 29, 30, 46, 47],
        16: [0, 1, 2, 3, 4, 5, 6, 7, 29, 30, 31, 32, 33, 34, 46, 47],
        24: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 29, 30, 31, 32, 33,
             34, 35, 36, 37, 38, 46, 47],
        48: list(range(48)),
    }
    print("ladder: per-layer K, per-group included layers, per-group distinct:")
    for n, layers in lad.items():
        ks = [tot[l][0] for l in layers]
        grp = {}
        for l in layers:
            grp.setdefault(LAYER_GROUP[l], []).append(l)
        gline = []
        for gi, ls in sorted(grp.items()):
            d = len(set(np.unique(w[:, l]).tolist() for l in ls)) if False else None
            # distinct experts in the group = union of layer sets
            u = set()
            for l in ls:
                u.update(np.unique(w[:, l]).tolist())
            gline.append("g%d:%dL/%du" % (gi, len(ls), len(u)))
        print("  n=%2d  K range %d-%d  %s"
              % (n, min(ks), max(ks), " ".join(gline)))
    # regime A occupancy: demand floor vs group bank (per step, per included
    # layer exactly 10 experts are accessed; the union resident set floor is
    # the 10 per layer)
    print("regime A (production banks): demand floor per group (experts):")
    for n, layers in lad.items():
        for gi, ls in sorted({LAYER_GROUP[l]: l for l in layers}.items()):
            pass
    for n, layers in lad.items():
        grp = {}
        for l in layers:
            grp.setdefault(LAYER_GROUP[l], []).append(l)
        line = []
        for gi, ls in sorted(grp.items()):
            name, dev, all_l, nslots, s = GROUPS[gi]
            floor = 10 * len(ls)  # experts resident at any step
            u = set()
            for l in ls:
                u.update(np.unique(w[:, l]).tolist())
            line.append("%s floor=%d bank=%d union=%d" % (name, floor, nslots, len(u)))
        print("  n=%2d  %s" % (n, " | ".join(line)))


if __name__ == "__main__":
    sys.exit(main())
