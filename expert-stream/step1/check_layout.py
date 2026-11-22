# Numerical bisection: numpy reimplementation of the head184_replay.cpp graph,
# using the exported GGUF tensors, compared against the PyTorch model.
#
# If numpy matches PyTorch -> the bug is in the C++ ggml execution.
# If not -> the printed per-layer diffs show where the layout diverges.
#
# Usage: py -3 check_layout.py [ref_dir] [n_rows]
import math
import os
import sys
import types

import numpy
import numpy.core.multiarray

_core = types.ModuleType("numpy._core")
_core.multiarray = numpy.core.multiarray
sys.modules["numpy._core"] = _core
sys.modules["numpy._core.multiarray"] = numpy.core.multiarray

import torch  # noqa: E501, E402
import numpy as np  # noqa: E402
from gguf import GGUFReader  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D, N_LAYERS, N_HEADS, HD = 512, 3, 8, 64
GAMMA, D_FF = 4, 2048
DIM_TAP, N_TAPS, NSTATS = 2560, 5, 240
N_ID = 16384
LN_EPS = 1e-5
ATT_SCALE = 0.125
NKEYS = 48 * 512


def load_weights():
    r = GGUFReader(os.path.join(HERE, "head184.gguf"))
    by_name = {t.name: t for t in r.tensors}

    def mat(name, ne0, ne1):
        flat = by_name[name].data.reshape(-1)
        return flat.reshape(ne1, ne0).T  # E[i0, i1] = flat[i0 + i1*ne0]

    W = {}
    W["tap_proj"] = mat("h184.tap_proj", DIM_TAP, D)
    W["tap_proj_b"] = mat("h184.tap_proj.b", D, 1)
    W["stats_proj"] = mat("h184.stats_proj", NSTATS, D)
    W["stats_proj_b"] = mat("h184.stats_proj.b", D, 1)
    W["pos_emb"] = mat("h184.pos_emb", D, 1)
    W["blk_emb"] = mat("h184.blk_emb", D, GAMMA)
    W["tap_emb"] = mat("h184.tap_emb", D, N_TAPS)
    W["stats_emb"] = mat("h184.stats_emb", D, 1)
    W["ctx_id_emb"] = mat("h184.ctx_id_emb", D, 1)
    W["id_emb"] = mat("h184.id_emb", D, N_ID)
    W["mean"] = mat("h184.mean", DIM_TAP, N_TAPS)
    W["std"] = mat("h184.std", DIM_TAP, N_TAPS)
    W["smean"] = mat("h184.smean", NSTATS, 1)
    W["sstd"] = mat("h184.sstd", NSTATS, 1)
    for i in range(N_LAYERS):
        p = "h184.l%d." % i
        W[p + "ln1_w"] = mat(p + "ln1.w", D, 1)
        W[p + "ln1_b"] = mat(p + "ln1.b", D, 1)
        W[p + "ln2_w"] = mat(p + "ln2.w", D, 1)
        W[p + "ln2_b"] = mat(p + "ln2.b", D, 1)
        W[p + "q"] = mat(p + "attn_q", D, D)
        W[p + "q_b"] = mat(p + "attn_q.b", D, 1)
        # kv projections stored [d, 2d] (ne0 = d): mul_mat out = [2d, G]
        W[p + "kvb"] = mat(p + "kv_blk", D, 2 * D)
        W[p + "kvb_b"] = mat(p + "kv_blk.b", 2 * D, 1)
        W[p + "kvc"] = mat(p + "kv_ctx", D, 2 * D)
        W[p + "kvc_b"] = mat(p + "kv_ctx.b", 2 * D, 1)
        W[p + "o"] = mat(p + "attn_o", D, D)
        W[p + "o_b"] = mat(p + "attn_o.b", D, 1)
        W[p + "up"] = mat(p + "ff_up", D, D_FF)
        W[p + "up_b"] = mat(p + "ff_up.b", D_FF, 1)
        W[p + "dn"] = mat(p + "ff_dn", D_FF, D)
        W[p + "dn_b"] = mat(p + "ff_dn.b", D, 1)
    W["lnf_w"] = mat("h184.lnf.w", D, 1)
    W["lnf_b"] = mat("h184.lnf.b", D, 1)
    W["out"] = mat("h184.out", D, NKEYS)
    W["out_b"] = mat("h184.out.b", NKEYS, 1)
    return W


def ln(x, w, b):
    mu = x.mean(axis=0)
    xc = x - mu
    var = (xc * xc).mean(axis=0)
    return xc / np.sqrt(var + LN_EPS) * w + b


def gelu(x):
    f = np.frompyfunc(lambda v: 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))), 1, 1)
    return f(x).astype(np.float32)


def softmax(x, axis):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float32)


def mul_mat(a, b):
    # mul_mat(a [k, i], b [k, j]) -> [i, j]
    return a.T @ b


def attn(q, k, v):
    o_full = np.zeros((D, GAMMA), dtype=np.float32)
    for ih in range(N_HEADS):
        s0 = HD * ih
        q_i = q[s0:s0 + HD]
        k_i = k[s0:s0 + HD]
        v_i = v[s0:s0 + HD]
        qkt = mul_mat(k_i, q_i) * ATT_SCALE      # [S, G]
        sm = softmax(qkt, axis=0)                # over keys
        o_i = mul_mat(sm, v_i.T).T               # [HD, G]
        o_full[s0:s0 + HD] = o_i
    return o_full


def forward_np(W, taps, stats, ctx_id, cur_id, parts=False):
    taps = np.asarray(taps, dtype=np.float32)            # [5, 2560]
    stats = np.asarray(stats, dtype=np.float32)          # [240]
    ctx_id %= N_ID
    cur_id %= N_ID

    x = (taps.T - W["mean"]) / W["std"]                 # [2560, 5]
    c0 = mul_mat(W["tap_proj"], x)
    c = c0 + W["tap_proj_b"] + W["tap_emb"] + W["pos_emb"]
    xs = (stats[:, None] - W["smean"]) / W["sstd"]
    cs0 = mul_mat(W["stats_proj"], xs)
    cs = cs0 + W["stats_proj_b"] + W["stats_emb"] + W["pos_emb"]
    cc = W["id_emb"][:, ctx_id:ctx_id + 1] + W["ctx_id_emb"] + W["pos_emb"]
    ctx_t = np.concatenate([c, cs, cc], axis=1)          # [512, 7]

    h = W["blk_emb"].copy()
    h[:, 0] = h[:, 0] + W["id_emb"][:, cur_id:cur_id + 1][:, 0]
    inter = []
    for i in range(N_LAYERS):
        p = "h184.l%d." % i
        h_in = h
        h1 = ln(h, W[p + "ln1_w"], W[p + "ln1_b"])
        q = mul_mat(W[p + "q"], h1) + W[p + "q_b"]
        kvb = mul_mat(W[p + "kvb"], h1) + W[p + "kvb_b"]
        kvc = mul_mat(W[p + "kvc"], ctx_t) + W[p + "kvc_b"]
        k = np.concatenate([kvc[:D], kvb[:D]], axis=1)   # [512, 11]
        v = np.concatenate([kvc[D:], kvb[D:]], axis=1)
        ao = mul_mat(W[p + "o"], attn(q, k, v)) + W[p + "o_b"]
        h = h_in + ao
        h2 = ln(h, W[p + "ln2_w"], W[p + "ln2_b"])
        up = gelu(mul_mat(W[p + "up"], h2) + W[p + "up_b"])
        dn = mul_mat(W[p + "dn"], up) + W[p + "dn_b"]
        h = h + dn
        inter.append((h_in, h))
    hf = ln(h, W["lnf_w"], W["lnf_b"])
    logits = mul_mat(W["out"], hf) + W["out_b"]          # [24576, 4]
    return logits, ctx_t, inter, (c, cs, cc), (x, c0, xs, cs0)


def forward_pt(model, cv, ids, cs, st, ci):
    # manual copy of RouteDrafter._forward to capture intermediates
    b, M = cv.shape
    taps_l = model.taps
    x = (cs[:, :, list(taps_l)] - model.mean[list(taps_l)]) / model.std[list(taps_l)]
    pos = model.pos_emb[None, :, None]
    c = model.tap_proj(x) + model.tap_emb[list(taps_l)][None, None] + pos
    parts = [c.reshape(b, -1, D)]
    if model.use_stats:
        cs_ = model.stats_proj((st - model.smean) / model.sstd) + model.stats_emb + model.pos_emb[None]
        parts.append(cs_)
    if model.use_ctx_ids:
        cc = model.id_emb(ci % 16384) + model.ctx_id_emb + model.pos_emb[None]
        parts.append(cc)
    ctx = torch.cat(parts, dim=1)
    h = model.blk_emb[None].expand(b, GAMMA, -1).clone()
    if model.use_id:
        h[:, 0] = h[:, 0] + model.id_emb(ids % 16384)
    inter = []
    cmask = torch.ones((b, 7), dtype=torch.bool)
    for layer in model.layers:
        h_in = h
        h = layer(h, ctx, cmask)
        inter.append((h_in, h))
    hf = model.ln_f(h)
    logits = model.head(hf)                               # [b, gamma, NKEYS]
    return logits, ctx, inter


def main():
    ref_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "reference")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    in_taps = np.fromfile(os.path.join(ref_dir, "in_taps.bin"), np.float32).reshape(256, N_TAPS, DIM_TAP)[:n]
    in_stats = np.fromfile(os.path.join(ref_dir, "in_stats.bin"), np.float32).reshape(256, NSTATS)[:n]
    in_ids = np.fromfile(os.path.join(ref_dir, "in_ids.bin"), np.int32).reshape(256, 2)[:n]
    ref_logits = np.fromfile(os.path.join(ref_dir, "ref_logits.bin"), np.float32).reshape(256, GAMMA, NKEYS)[:n]

    W = load_weights()

    state = torch.load(os.path.join(os.path.dirname(HERE), "research", "data", "traces", "compact",
                                    "heads", "184_5tap_head_2M.pt"),
                       map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    sys.path.insert(0, r"D:\AI\Temp\opencode\moe-prediction\policies")
    from lib.route_drafter import build_model  # noqa: E402
    model = build_model(mean=state["mean"], std=state["std"],
                        stats_mean=state["stats_mean"], stats_std=state["stats_std"], **cfg)
    model.load_state_dict(state["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    b = n
    cv = torch.ones((b, 1), dtype=torch.bool)
    ids = torch.from_numpy(in_ids[:, 1].astype(np.int64))
    ci = torch.from_numpy(in_ids[:, 0].astype(np.int64)).view(b, 1)
    cs = torch.from_numpy(in_taps).view(b, 1, N_TAPS, DIM_TAP)
    st = torch.from_numpy(in_stats).view(b, 1, NSTATS)
    with torch.no_grad():
        ref, ctx_pt, inter_pt = forward_pt(model, cv, ids, cs, st, ci)

    # full-model ground truth (same call as gen_reference.py)
    with torch.no_grad():
        logits_model = model(cv, ids, ctx_states=cs, ctx_stats=st, ctx_ids=ci)
    print("manual vs model call max diff: %.3g" %
          float((ref - logits_model).abs().max().item()))

    worst = 0.0
    taps_l = list(model.taps)
    mean_np = np.asarray(state["mean"], dtype=np.float32)
    std_np = np.asarray(state["std"], dtype=np.float32)
    smean_np = np.asarray(state["stats_mean"], dtype=np.float32)
    sstd_np = np.asarray(state["stats_std"], dtype=np.float32)
    for r in range(n):
        logits_np, ctx_np, inter_np, (c_np, cs_np, cc_np), (x_np, c0_np, xs_np, cs0_np) = \
            forward_np(W, in_taps[r], in_stats[r], in_ids[r, 0], in_ids[r, 1])
        x_pt = (cs[r, 0].numpy() - mean_np[taps_l]) / std_np[taps_l]          # [5, 2560]
        # proj only (no bias), c0_np adds the bias separately
        c0_pt = torch.nn.functional.linear(torch.from_numpy(x_pt.astype(np.float32))[None, :, :],
                                           model.tap_proj.weight, bias=None).numpy()[0].T  # [512, 5]
        xs_pt = (st[r, 0].numpy() - smean_np) / sstd_np                        # [240]
        # proj only (no bias), cs0_np adds the bias separately
        cs0_pt = torch.nn.functional.linear(torch.from_numpy(xs_pt.astype(np.float32))[None, :],
                                            model.stats_proj.weight, bias=None).numpy().T
        d_x = float(np.abs(x_np - x_pt.T).max())
        d_c0 = float(np.abs(c0_np - c0_pt).max())
        d_xs = float(np.abs(xs_np - xs_pt[:, None]).max())
        d_cs0 = float(np.abs(cs0_np - cs0_pt).max())
        print("row %d: x %.3g c0 %.3g xs %.3g cs0 %.3g |" % (r, d_x, d_c0, d_xs, d_cs0), end=" ")
        for i in range(N_LAYERS):
            d_in = float(np.abs(inter_np[i][0].T - inter_pt[i][0][r].numpy()).max())
            d_out = float(np.abs(inter_np[i][1].T - inter_pt[i][1][r].numpy()).max())
            print("l%d in %.3g out %.3g" % (i, d_in, d_out), end=" ")
        d = float(np.abs(logits_np.T - ref_logits[r]).max())
        worst = max(worst, d)
        print("logits %.3g" % d)
    print("worst logits diff: %.3g" % worst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
