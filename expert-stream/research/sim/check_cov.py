# Proper per-layer cov@10 / cov@24 of the 184 head predictions (vectorized).
import json

import numpy as np

HERE = r"D:\AI\llama.cpp\expert-stream\research\sim"
base = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact"

z = np.load(HERE + r"\pred184.npz")
preds = z["preds"]  # [n, 48, 24] top-24 per layer, score-sorted
exp = np.load(base + r"\batch-002b\experts.npy", mmap_mode="r")
n = exp.shape[0]
nt = n // 2

rows = np.arange(nt, n, 8)
p10 = preds[rows, :, :10]  # [R, 48, 10]
p24 = preds[rows, :, :24]  # [R, 48, 24]
a = np.asarray(exp[rows])  # [R, 48, 10]

eq10 = p10[:, :, :, None] == a[:, :, None, :]  # [R, 48, 10, 10]
c10 = eq10.any(axis=2).sum(axis=2)  # [R, 48] matched actuals per layer
eq24 = p24[:, :, :, None] == a[:, :, None, :]  # [R, 48, 24, 10]
c24 = eq24.any(axis=2).sum(axis=2)

cov10 = (c10 / 10.0).mean(axis=1)  # per row
cov24 = np.minimum(c24 / 10.0, 1.0)
by_rank = [float(eq10[:, :, k, :].any(axis=1).mean()) for k in range(10)]

out = {"cov10": float(cov10.mean()), "cov24": float(cov24.mean()),
       "by_rank": by_rank, "rows_checked": int(len(rows))}
print(json.dumps(out, indent=1))
with open(HERE + r"\pred184_cov.json", "w") as f:
    json.dump(out, f, indent=1)
