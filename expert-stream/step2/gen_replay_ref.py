# Step 2 replay reference: run the original PyTorch head 184 on a fixed
# row set of the step 2 live capture (the capture_dump output) and record
# the predictor inputs plus the full prediction output (all 4 positions
# x 24,576 keys) and the per-layer top-24 expert selections of position 0
# (the one-row-lead prediction).
#
# The recorded files are the replay inputs of the step 1 head184_replay
# tool, which compares the GGUF head against this PyTorch reference; the
# format is identical to step 1 gen_reference.py (exactly 256 rows).
#
# Usage: py -3 gen_replay_ref.py <capture_dir> <out_dir> [start_row] [n_rows]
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

HEAD = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact\heads\184_5tap_head_2M.pt"


def main():
    capture_dir = sys.argv[1]
    out_dir = sys.argv[2]
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    os.makedirs(out_dir, exist_ok=True)

    # the capture layout: taps [N, 5, 2560] f32, stats [N, 240] f32
    # stat-major q*48+l, token_ids [N, 2] i32 (input_id, sampled_id)
    taps = np.fromfile(os.path.join(capture_dir, "taps.bin"), dtype=np.float32)
    stats = np.fromfile(os.path.join(capture_dir, "stats.bin"), dtype=np.float32)
    ids = np.fromfile(os.path.join(capture_dir, "token_ids.bin"), dtype=np.int32)
    n_rows = ids.shape[0] // 2
    taps = taps.reshape(n_rows, 5, 2560)
    stats = stats.reshape(n_rows, NSTATS)
    ids = ids.reshape(n_rows, 2)
    tok = ids[:, 0]  # the exact input ID consumed by each row
    if start < 1 or start + n > n_rows:
        print("row range out of bounds: start=%d n=%d total=%d" % (start, n, n_rows))
        return 1
    rows = np.arange(start, start + n)

    state = torch.load(HEAD, map_location="cpu", weights_only=False)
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
    cs = torch.from_numpy(np.ascontiguousarray(taps[rows - 1])).view(b, 1, 5, 2560)
    st = torch.from_numpy(np.ascontiguousarray(stats[rows - 1])).view(b, 1, 240)
    cv = torch.ones((b, 1), dtype=torch.bool)
    ci = torch.from_numpy(tok[rows - 1].astype(np.int64)).view(b, 1)
    ids_t = torch.from_numpy(tok[rows].astype(np.int64))

    with torch.no_grad():
        logits = model(cv, ids_t, ctx_states=cs, ctx_stats=st, ctx_ids=ci)  # [b, gamma, NKEYS]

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

    print("capture rows %d..%d (%d) ->" % (start, start + n - 1, n))
    dump("in_taps.bin", taps[rows - 1])  # [b, 5, 2560]
    dump("in_stats.bin", stats[rows - 1])  # [b, 240]
    dump("in_ids.bin", np.stack([tok[rows - 1], tok[rows]], axis=1).astype(np.int32))  # [b, 2]
    dump("ref_logits.bin", logits_np.reshape(b, gamma * L * E))  # [b, 98304]
    dump("ref_top24.bin", top)
    dump("ref_top24_scores.bin", topv)

    meta = {
        "source": "step 2 live capture: " + os.path.abspath(capture_dir),
        "rows": start, "n_rows": n, "gamma": gamma, "L": L, "E": E,
        "n_keys": L * E, "cfg": cfg,
    }
    with open(os.path.join(out_dir, "ref_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
