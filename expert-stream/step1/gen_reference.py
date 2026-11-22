# Step 1 reference generation: run the original PyTorch head 184 on a fixed
# row set of batch-002b and record the predictor inputs plus the full
# prediction output (all 4 positions x 24,576 keys) and the per-layer
# top-24 expert selections of position 0 (the one-row-lead prediction).
#
# The recorded files are the replay inputs of head184_replay and the
# numerical reference it compares against.
#
# Usage: py -3 gen_reference.py <out_dir> [start_row] [n_rows]
import json
import os
import sys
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
from lib.route_drafter import L, E, NSTATS, build_model  # noqa: E402

BASE = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact"


def main():
    out_dir = sys.argv[1]
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    os.makedirs(out_dir, exist_ok=True)

    taps = np.load(os.path.join(BASE, "batch-002b", "taps.npy"), mmap_mode="r")
    stats = np.load(os.path.join(BASE, "batch-002b", "stats.npy"), mmap_mode="r")
    tok = np.load(os.path.join(BASE, "batch-002b", "token_id.npy"))
    ntotal = tok.shape[0]
    if start < 1 or start + n > ntotal:
        print("row range out of bounds: start=%d n=%d total=%d" % (start, n, ntotal))
        return 1
    rows = np.arange(start, start + n)

    state = torch.load(os.path.join(BASE, "heads", "184_5tap_head_2M.pt"),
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

    b = n
    cs = torch.from_numpy(np.ascontiguousarray(
        taps[rows - 1].astype(np.float32))).view(b, 1, 5, 2560)
    st = torch.from_numpy(np.ascontiguousarray(
        stats[rows - 1].astype(np.float32))).view(b, 1, 240)
    cv = torch.ones((b, 1), dtype=torch.bool)
    ci = torch.from_numpy(tok[rows - 1].astype(np.int64)).view(b, 1)
    ids = torch.from_numpy(tok[rows].astype(np.int64))

    with torch.no_grad():
        logits = model(cv, ids, ctx_states=cs, ctx_stats=st, ctx_ids=ci)  # [b, gamma, NKEYS]

    gamma = logits.shape[1]
    logits_np = logits.numpy().astype(np.float32)  # [b, gamma, NKEYS]
    cur = logits_np[:, 0]  # [b, NKEYS] the one-row-lead prediction
    top = np.zeros((b, L, 24), dtype=np.int16)
    topv = np.zeros((b, L, 24), dtype=np.float32)
    for i in range(b):
        c = cur[i].reshape(L, E)  # [L, E]
        idx = np.argsort(-c, axis=1)[:, :24]  # [L, 24]
        top[i] = idx
        topv[i] = np.take_along_axis(c, idx, axis=1)

    def dump(name, arr):
        p = os.path.join(out_dir, name)
        np.ascontiguousarray(arr).tofile(p)
        print("  %s %s" % (os.path.basename(p), arr.shape))

    print("rows %d..%d (%d) ->" % (start, start + n - 1, n))
    dump("in_taps.bin", taps[rows - 1].astype(np.float32))     # [b, 5, 2560]
    dump("in_stats.bin", stats[rows - 1].astype(np.float32).reshape(b, NSTATS))  # [b, 240]
    dump("in_ids.bin", np.stack([tok[rows - 1], tok[rows]], axis=1).astype(np.int32))  # [b, 2]
    dump("ref_logits.bin", logits_np.reshape(b, gamma * L * E))  # [b, 98304]
    dump("ref_top24.bin", top)
    dump("ref_top24_scores.bin", topv)

    meta = {
        "rows": start, "n_rows": n, "gamma": gamma, "L": L, "E": E,
        "n_keys": L * E, "cfg": cfg,
    }
    with open(os.path.join(out_dir, "ref_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
