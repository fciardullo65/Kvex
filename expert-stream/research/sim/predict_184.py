# Run the author's 184 5-tap head on batch-002b and emit per-row top-24
# candidates per layer for the strong-predictor policy (P10).
#
# Model (route_drafter.py, cfg M=1 gamma=4): decision at the start of row r
# uses row r-1 as context (five taps, 5x48 stats, token id) plus token id of
# row r at block position 0; output position j is the routing of row r+j.
# The 1-row-lead prediction of row r is therefore position 0 of decision r.
#
# NOTE: batch-002b is one of the head's training sources (2.03M rows), so
# coverage here is in-sample, not the holdout/sep5 DEV numbers of the README.
import json
import os
import sys
import time
import types

import numpy
import numpy.core.multiarray

_core = types.ModuleType("numpy._core")
_core.multiarray = numpy.core.multiarray
sys.modules["numpy._core"] = _core
sys.modules["numpy._core.multiarray"] = numpy.core.multiarray

import torch  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, r"D:\AI\Temp\opencode\moe-prediction\policies")
from lib.route_drafter import L, E, build_model  # noqa: E402

base = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact"
HERE = os.path.dirname(os.path.abspath(__file__))

taps = np.load(os.path.join(base, "batch-002b", "taps.npy"), mmap_mode="r")
stats = np.load(os.path.join(base, "batch-002b", "stats.npy"), mmap_mode="r")
tok = np.load(os.path.join(base, "batch-002b", "token_id.npy"))
exp = np.load(os.path.join(base, "batch-002b", "experts.npy"), mmap_mode="r")
n = exp.shape[0]
W = 24
print("rows=%d token_id max=%d" % (n, int(tok.max())))

state = torch.load(os.path.join(base, "heads", "184_5tap_head_2M.pt"),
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

np.savez(os.path.join(HERE, "pred184.npz"), preds=preds, scores=scores)

# cov@10 sanity: coverage of the head's top-10 (position 0) against the
# actual picks of the predicted row (should be ~the README in-sample level)
# and of the context row (chance level ~ 10/512)
nt = n // 2
cov_cur, cov_prev = [], []
for r in range(nt, n, 16):
    t10 = preds[r, :, :10]
    cov_cur.append(len(set(int(x) for x in t10.ravel())
                       & set(int(x) for x in np.asarray(exp[r]).ravel()))
                   / (10.0 * L))
    cov_prev.append(len(set(int(x) for x in t10.ravel())
                        & set(int(x) for x in np.asarray(exp[r - 1]).ravel()))
                    / (10.0 * L))
cov = {"cov10_vs_row": float(np.mean(cov_cur)),
       "cov10_vs_prev_row": float(np.mean(cov_prev)),
       "rows": n, "test_from": nt}
with open(os.path.join(HERE, "pred184_cov.json"), "w") as f:
    json.dump(cov, f, indent=1)
print("cov@10 vs row: %.3f | vs prev row: %.3f" %
      (cov["cov10_vs_row"], cov["cov10_vs_prev_row"]))
print("done in %.1f s" % (time.time() - t0))
