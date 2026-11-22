# Verify the by_rank metric of the 184 head predictions.
#
# The first by_rank computation used .any(axis=1) on eq [R, 48, rank, actual],
# i.e. any over the LAYER axis: it measured "the rank-k candidate of SOME layer
# matches an actual slot of SOME layer" (cross-layer union), not the per-layer
# rank precision. The correct reduction is .any(axis=2) (any over the actuals
# of the SAME layer).
#
# Consistency identity (same rows): with per-layer precision
#     sum_k by_rank[k] over k<10  ==  10 * cov@10
#     sum_k by_rank[k] over k<24  ==  10 * cov@24
# (the predicted candidates are distinct experts, the actuals too).
#
# Also writes the corrected per-rank precision on the TRAIN half to
# p10_gate.json (the p_x calibration of the P11 gate; the old values are
# kept in p10_gate_v1.json).
import json
import os

import numpy as np

HERE = r"D:\AI\llama.cpp\expert-stream\research\sim"
base = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact"

z = np.load(HERE + r"\pred184.npz")
preds = z["preds"]  # [n, 48, 24]
exp = np.load(base + r"\batch-002b\experts.npy", mmap_mode="r")
n = exp.shape[0]
nt = n // 2


def metrics(rows):
    p10 = preds[rows, :, :10]
    p24 = preds[rows, :, :24]
    a = np.asarray(exp[rows])
    eq10 = p10[:, :, :, None] == a[:, :, None, :]  # [R, 48, 10, 10]
    eq24 = p24[:, :, :, None] == a[:, :, None, :]  # [R, 48, 24, 10]
    c10 = eq10.any(axis=3).sum(axis=2)  # [R, 48] actuals covered by top-10
    c24 = eq24.any(axis=3).sum(axis=2)
    cov10 = float((c10 / 10.0).mean())
    cov24 = float(np.minimum(c24 / 10.0, 1.0).mean())
    correct = [float(eq24[:, :, k, :].any(axis=2).mean()) for k in range(24)]
    broken = [float(eq24[:, :, k, :].any(axis=1).mean()) for k in range(24)]
    return cov10, cov24, correct, broken


for tag, rows in (("TEST", np.arange(nt, n, 8)), ("TRAIN", np.arange(1, nt, 8))):
    cov10, cov24, correct, broken = metrics(rows)
    s10 = sum(correct[:10])
    s24 = sum(correct)
    print("%s rows=%d cov@10=%.4f cov@24=%.4f" % (tag, len(rows), cov10, cov24))
    print("  identity check: 10*cov10=%.4f vs sum by_rank[:10]=%.4f | "
          "10*cov24=%.4f vs sum by_rank[:24]=%.4f" %
          (10 * cov10, s10, 10 * cov24, s24))
    print("  correct (per-layer): " +
          " ".join("%.3f" % v for v in correct[:12]))
    print("  broken  (cross-layer): " +
          " ".join("%.3f" % v for v in broken[:12]))

# corrected p_x calibration on the TRAIN half
cov10, cov24, correct, broken = metrics(np.arange(1, nt, 8))
g_file = os.path.join(HERE, "p10_gate.json")
if os.path.exists(g_file):
    os.replace(g_file, os.path.join(HERE, "p10_gate_v1.json"))
with open(g_file, "w") as f:
    json.dump({"by_rank_train": correct, "rows_checked": int(len(np.arange(1, nt, 8))),
               "note": "per-layer rank precision (any over the actuals axis); "
                       "v1 (cross-layer) kept in p10_gate_v1.json"}, f, indent=1)
print("\nwrote", g_file)
