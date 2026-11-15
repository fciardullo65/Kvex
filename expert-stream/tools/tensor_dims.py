# Show dimensions/offsets of named tensors across shards
import sys, json, glob

names = [
    "per_layer_token_embd.weight", "token_embd.weight", "output.weight",
    "blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight", "blk.2.ffn_gate_exps.weight",
    "blk.3.ffn_gate_exps.weight", "blk.4.ffn_gate_exps.weight",
    "blk.0.ffn_down_exps.weight", "blk.2.ffn_down_exps.weight", "blk.3.ffn_down_exps.weight",
    "blk.0.ffn_up_exps.weight", "blk.2.ffn_up_exps.weight",
    "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_down_shexp.weight",
    "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
    "blk.3.attn_q.weight", "blk.3.attn_output.weight", "blk.3.indexer.q_proj.weight",
    "blk.1.ple_key.weight", "blk.1.ple_value.weight",
    "blk.0.hc_attn_up.weight", "output_hc_up.weight",
    "blk.0.ssm_a.weight", "blk.0.ssm_b.weight", "blk.0.ssm_conv.weight",
]

for path in sorted(glob.glob(r"D:\models\unsloth-UD-IQ4_XS\*.gguf.json")):
    print("=" * 100)
    print(path.split("\\")[-1])
    d = json.load(open(path))
    tmap = {t["name"]: t for t in d["tensors"]}
    for n in names:
        if n in tmap:
            t = tmap[n]
            print("  %-40s %-10s %-22s off=%-13d %9.2f MB" % (
                n, t["type"], t["dims"], t["offset"], t["n_bytes"]/1e6))
    # also: list any tensor names we don't know about
    known = set(names)
    other = sorted(set(tmap) - known)
    print("  other tensor names (%d):" % len(other))
    print("   " + ", ".join(other[:80]))
