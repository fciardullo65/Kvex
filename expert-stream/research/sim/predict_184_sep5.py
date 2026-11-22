# Run the author's 184 5-tap head on sep5_s01 (the author's holdout/dev
# batch, NOT one of the head's 10 training sources) and emit per-row top-24
# candidates per layer. Coverage measured here is genuinely out-of-sample.
# Emits pred184_sep5.npz + cov@10 summary vs the author's sep5_dev numbers
# (holdout mean 0.5918, sep5_dev mean 0.6286, from the head JSON).
import json
import os
import time

import numpy as np

import torch

sys_path = r"D:\AI\Temp\opencode\moe-prediction\policies"
import sys
sys.path.insert(0, sys_path)
from lib.route_drafter import L, E, build_model  # noqa: E402

base = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact\sep5_s01"
HERE = os.path.dirname(os.path.abspath(__file__))

torch.set_num_threads(6)

taps = np.load(os.path.join(base, "taps.npy"), mmap_mode="r")
stats = np.load(os.path.join(base, "stats.npy"), mmap_mode="r")
tok = np.load(os.path.join(base, "token_id.npy"))
exp = np.load(os.path.join(base, "experts.npy"), mmap_mode="r")
n = exp.shape[0]
W = 24
print("rows=%d token_id max=%d" % (n, int(tok.max())))

state = torch.load(os.path.join(base, "..", "heads", "184_5tap_head_2M.pt"),
                   map_location="cpu", weights_only=False)
cfg = state["cfg"]
assert cfg["M"] == 1 and cfg["gamma"] == 4 and cfg["use_id"] \
    and cfg["use_stats"] and cfg["use_ctx_ids"] and not cfg.get("joint"), cfg
model = build_model(mean=state["mean"], std=state["std"],
                    stats_mean=state["stats_mean"], stats_std=state["stats_std"],
                    **cfg)
model.load_state_dict(state["state_dict"])
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
print("model params: %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

preds = np.full((n, L, W), -1, dtype=np.int16)
scores = np.zeros((n, L, W), dtype=np.float16)
B = 512
t0 = time.time()
with torch.no_grad():
    for r0 in range(1, n, B):
        r1 = min(r0 + B, n)
        b = r1 - r0
        cs = torch.from_numpy(np.ascontiguousarray(
            taps[r0 - 1:r1 - 1].astype(np.float32))).view(b, 1, 5, 2560)
        st = torch.from_numpy(np.ascontiguousarray(
            stats[r0 - 1:r1 - 1].astype(np.float32))).view(b, 1, 240)
        cv = torch.ones((b, 1), dtype=torch.bool)
        ci = torch.from_numpy(tok[r0 - 1:r1 - 1].astype(np.int64)).view(b, 1)
        ids = torch.from_numpy(tok[r0:r1].astype(np.int64))
        logits = model(cv, ids, ctx_states=cs, ctx_stats=st, ctx_ids=ci)
        cur = logits[:, 0, :].view(b, L, E)  # position 0 -> routing of row r
        top = torch.topk(cur, W, dim=-1)
        preds[r0:r1] = top.indices.numpy().astype(np.int16)
        scores[r0:r1] = top.values.numpy().astype(np.float16)
        if r0 % (8 * B) == 1:
            print("  rows %d/%d (%.1f s)" % (r1, n, time.time() - t0))

np.savez(os.path.join(HERE, "pred184_sep5.npz"), preds=preds, scores=scores)

# request boundaries (for the in-request-only cov variant)
req = np.load(os.path.join(base, "req_index.npy"))
pos = np.load(os.path.join(base, "req_pos.npy"))
cut = np.flatnonzero(pos == 0)
first_of_req = set(int(s) for s in cut)

# cov@10 on the author's test split [72599, 90749)
TS, TE = 72599, 90749
cov_all, cov_inreq = [], []
for r in range(TS, TE, 16):
    t10 = preds[r, :, :10]
    actual = set(int(x) for x in np.asarray(exp[r]).ravel())
    predset = set(int(x) for x in t10.ravel())
    cov_all.append(len(predset & actual) / (10.0 * L))
    if r not in first_of_req:
        cov_inreq.append(len(predset & actual) / (10.0 * L))
cov = {"cov10_test_all": float(np.mean(cov_all)),
       "cov10_test_in_request": float(np.mean(cov_inreq)),
       "n_test_rows": TE - TS,
       "author_sep5_dev_mean": 0.6286158990623276,
       "author_holdout_mean": 0.5918249101231969,
       "rows": n}
with open(os.path.join(HERE, "pred184_sep5_cov.json"), "w") as f:
    json.dump(cov, f, indent=1)
print(json.dumps(cov, indent=1))
print("done in %.1f s" % (time.time() - t0))
