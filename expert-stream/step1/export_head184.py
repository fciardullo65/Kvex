# Offline GGUF export of the head 184 checkpoint (step 1, section 17 item 4.1).
#
# Reads the PyTorch checkpoint 184_5tap_head_2M.pt and writes a standard
# GGUF file that the standalone replay harness (head184_replay.cpp) loads
# through the regular GGUF reader. No llama.cpp production code is involved.
#
# Tensor layout conventions (ggml is column-major, first dim fastest):
#   - every Linear layer W [out, in] is stored transposed as W' [in, out],
#     so the graph computes mul_mat(W', x)
#   - the attention q/k/v/o feature layout is head-major (feature 64*ih+dh),
#     because PyTorch flattens (heads, head_dim) C-order; attn_o is stored
#     as-is, the graph assembles the 8 per-head outputs head-major
#
# Usage: py -3 export_head184.py [out.gguf]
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

from gguf import GGUFWriter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PT = (r"D:\AI\llama.cpp\expert-stream\research\data\traces"
      r"\compact\heads\184_5tap_head_2M.pt")

L, E, NKEYS = 48, 512, 48 * 512
DIM = 2560
NSTATS = 240
VB = 16384
NHEADS = 8
HD = 512 // NHEADS


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "head184.gguf")

    st = torch.load(PT, map_location="cpu", weights_only=False)
    cfg = st["cfg"]
    assert cfg == {"d": 512, "n_layers": 3, "n_heads": 8, "M": 1, "gamma": 4,
                   "use_id": True, "d_ff": 2048, "taps": (0, 1, 2, 3, 4),
                   "route_groups": 0, "use_stats": True, "use_ctx_ids": True}, cfg

    sd = {k: v.numpy() for k, v in st["state_dict"].items()}
    d = cfg["d"]
    n_layers = cfg["n_layers"]
    M = cfg["M"]
    gamma = cfg["gamma"]
    ntaps = len(cfg["taps"])
    assert ntaps == 5 and d == 512 and NHEADS == cfg["n_heads"] and M == 1

    w = GGUFWriter(out, "head184")
    w.add_string("head184.architecture", "head184")
    w.add_int32("head184.d", d)
    w.add_int32("head184.n_layers", n_layers)
    w.add_int32("head184.n_heads", NHEADS)
    w.add_int32("head184.head_dim", HD)
    w.add_int32("head184.m_ctx", M)
    w.add_int32("head184.gamma", gamma)
    w.add_int32("head184.d_ff", cfg["d_ff"])
    w.add_int32("head184.vocab", VB)
    w.add_int32("head184.dim_tap", DIM)
    w.add_int32("head184.n_stats", NSTATS)
    w.add_int32("head184.n_taps", ntaps)
    w.add_int32("head184.n_keys", NKEYS)
    w.add_array("head184.taps", [int(t) for t in cfg["taps"]])
    w.add_float32("head184.ln_eps", 1e-5)

    def t32(name, arr):
        # arr is the ggml element matrix [ne0 (fast), ne1]; the writer reverses
        # the dims and writes the C-order flat, so pass arr.T C-contiguous
        a = np.ascontiguousarray(arr, dtype=np.float32)
        w.add_tensor(name, np.ascontiguousarray(a.T))

    # embeddings and per-tap / per-position vectors (feature dim fastest, so
    # a row j is a contiguous d-vector extractable with get_rows)
    t32("h184.pos_emb", sd["pos_emb"].T)
    t32("h184.blk_emb", sd["blk_emb"].T)
    t32("h184.tap_emb", sd["tap_emb"].T)
    t32("h184.stats_emb", sd["stats_emb"].reshape(d, 1))
    t32("h184.ctx_id_emb", sd["ctx_id_emb"].reshape(d, 1))
    t32("h184.id_emb", sd["id_emb.weight"].T)  # [d, VB]

    # normalization buffers [ntaps, DIM]; the ggml matrix is the transpose (ne0 = DIM)
    t32("h184.mean", np.ascontiguousarray(st["mean"], dtype=np.float32).T)
    t32("h184.std", np.ascontiguousarray(st["std"], dtype=np.float32).T)
    t32("h184.smean", np.ascontiguousarray(st["stats_mean"], dtype=np.float32).reshape(NSTATS, 1))
    t32("h184.sstd", np.ascontiguousarray(st["stats_std"], dtype=np.float32).reshape(NSTATS, 1))

    # context projections
    t32("h184.tap_proj", sd["tap_proj.weight"].T)
    t32("h184.tap_proj.b", sd["tap_proj.bias"].reshape(d, 1))
    t32("h184.stats_proj", sd["stats_proj.weight"].T)
    t32("h184.stats_proj.b", sd["stats_proj.bias"].reshape(d, 1))

    for i in range(n_layers):
        p = "layers.%d." % i
        t32("h184.l%d.ln1.w" % i, sd[p + "ln1.weight"].reshape(d, 1))
        t32("h184.l%d.ln1.b" % i, sd[p + "ln1.bias"].reshape(d, 1))
        t32("h184.l%d.ln2.w" % i, sd[p + "ln2.weight"].reshape(d, 1))
        t32("h184.l%d.ln2.b" % i, sd[p + "ln2.bias"].reshape(d, 1))
        t32("h184.l%d.attn_q" % i, sd[p + "q.weight"].T)
        t32("h184.l%d.attn_q.b" % i, sd[p + "q.bias"].reshape(d, 1))
        t32("h184.l%d.kv_blk" % i, sd[p + "kv_blk.weight"].T)
        t32("h184.l%d.kv_blk.b" % i, sd[p + "kv_blk.bias"].reshape(2 * d, 1))
        t32("h184.l%d.kv_ctx" % i, sd[p + "kv_ctx.weight"].T)
        t32("h184.l%d.kv_ctx.b" % i, sd[p + "kv_ctx.bias"].reshape(2 * d, 1))

        # attention output projection: the per-head o outputs are assembled
        # head-major (feature 64*ih+dh), the same layout as q/k/v, so W_o is
        # stored as-is (no permutation)
        t32("h184.l%d.attn_o" % i, sd[p + "o.weight"].T)
        t32("h184.l%d.attn_o.b" % i, sd[p + "o.bias"].reshape(d, 1))

        t32("h184.l%d.ff_up" % i, sd[p + "ff.0.weight"].T)
        t32("h184.l%d.ff_up.b" % i, sd[p + "ff.0.bias"].reshape(cfg["d_ff"], 1))
        t32("h184.l%d.ff_dn" % i, sd[p + "ff.2.weight"].T)
        t32("h184.l%d.ff_dn.b" % i, sd[p + "ff.2.bias"].reshape(d, 1))

    t32("h184.lnf.w", sd["ln_f.weight"].reshape(d, 1))
    t32("h184.lnf.b", sd["ln_f.bias"].reshape(d, 1))
    t32("h184.out", sd["head.weight"].T)
    t32("h184.out.b", sd["head.bias"].reshape(NKEYS, 1))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    size = os.path.getsize(out)
    print("wrote %s (%.1f MB)" % (out, size / 1e6))


if __name__ == "__main__":
    main()
