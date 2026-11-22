# Single-token online latency of the 184 head (investigation item 6).
#
# The offline average (72 s / 83784 rows = 0.86 ms/row) is a batched number
# (B=512) and does not establish the single-token cost the decode loop pays
# online. This script times batch-1 forwards, sequentially, with no_grad, on
# the real trace features (taps/stats/token id), default threads and 1 thread.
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
from lib.route_drafter import build_model  # noqa: E402

base = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact"
taps = np.load(os.path.join(base, "batch-002b", "taps.npy"), mmap_mode="r")
stats = np.load(os.path.join(base, "batch-002b", "stats.npy"), mmap_mode="r")
tok = np.load(os.path.join(base, "batch-002b", "token_id.npy"))

state = torch.load(os.path.join(base, "heads", "184_5tap_head_2M.pt"),
                   map_location="cpu", weights_only=False)
model = build_model(mean=state["mean"], std=state["std"],
                    stats_mean=state["stats_mean"], stats_std=state["stats_std"],
                    **state["cfg"])
model.load_state_dict(state["state_dict"])
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

r0 = 1  # first row with a full context (row 0 as context)


def forward(i):
    # decision at the start of row i uses row i-1 as context
    cs = torch.from_numpy(np.ascontiguousarray(
        taps[i - 1:i].astype(np.float32))).view(1, 1, 5, 2560)
    st = torch.from_numpy(np.ascontiguousarray(
        stats[i - 1:i].astype(np.float32))).view(1, 1, 240)
    cv = torch.ones((1, 1), dtype=torch.bool)
    ci = torch.from_numpy(tok[i - 1:i].astype(np.int64)).view(1, 1)
    ids = torch.from_numpy(tok[i:i + 1].astype(np.int64))
    with torch.no_grad():
        logits = model(cv, ids, ctx_states=cs, ctx_stats=st, ctx_ids=ci)
    return logits[:, 0, :]


def bench(n_iter, label):
    for _ in range(30):  # warmup: allocator, page faults
        forward(r0)
    ts = []
    t0 = time.time()
    for k in range(n_iter):
        i = min(r0 + k, len(tok) - 1)
        t1 = time.time()
        forward(i)
        ts.append((time.time() - t1) * 1000.0)
    ts = np.array(ts)
    print("%s: mean=%.2f ms median=%.2f p95=%.2f max=%.2f ms "
          "(%.1f s total, %d iters)" %
          (label, ts.mean(), np.median(ts), np.percentile(ts, 95), ts.max(),
           time.time() - t0, n_iter))
    return ts


print("model params: %.1fM, torch threads default=%d" %
      (sum(p.numel() for p in model.parameters()) / 1e6,
       torch.get_num_threads()))
t_def = bench(400, "default threads")
torch.set_num_threads(1)
t_one = bench(200, "1 thread")
print("\nfeature bytes per token (taps f16 5x2560 + stats f16 5x48): %.1f KiB"
      % ((5 * 2560 + 5 * 48) * 2 / 1024.0))
