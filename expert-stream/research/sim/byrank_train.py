# Per-rank usage probability of the 184 head candidates, calibrated on the
# TRAIN half (OOS w.r.t. the test scoring) - p_x of the P11 utility gate.
import json

import numpy as np

HERE = r"D:\AI\llama.cpp\expert-stream\research\sim"
base = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact"

z = np.load(HERE + r"\pred184.npz")
preds = z["preds"]  # [n, 48, 24] top-24 per layer, score-sorted
exp = np.load(base + r"\batch-002b\experts.npy", mmap_mode="r")
nt = exp.shape[0] // 2

rows = np.arange(1, nt, 8)  # train rows (row 0 has no prediction)
p24 = preds[rows, :, :]  # [R, 48, 24]
a = np.asarray(exp[rows])  # [R, 48, 10]
eq = p24[:, :, :, None] == a[:, :, None, :]  # [R, 48, 24, 10]
by_rank = [float(eq[:, :, k, :].any(axis=1).mean()) for k in range(24)]
out = {"by_rank_train": by_rank, "rows_checked": int(len(rows))}
print(json.dumps(out, indent=1))
with open(HERE + r"\p10_gate.json", "w") as f:
    json.dump(out, f, indent=1)
