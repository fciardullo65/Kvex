# Aggregate model weight sizes by category across all shards
import sys, json, glob, re
from collections import defaultdict

cats = {
    "ple_table": lambda n: n == "per_layer_token_embd.weight",
    "embd_out":  lambda n: n in ("token_embd.weight", "output.weight"),
    "experts":   lambda n: ".ffn_gate_exps." in n or ".ffn_up_exps." in n or ".ffn_down_exps." in n or n.endswith(("ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight")),
    "shexp":     lambda n: n.endswith(("ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight","ffn_gate_inp_shexp.weight")),
    "router":    lambda n: n.endswith("ffn_gate_inp.weight"),
    "attn":      lambda n: re.match(r"^blk\.\d+\.attn_", n) or re.match(r"^blk\.\d+\.indexer\.", n),
    "ssm":       lambda n: re.match(r"^blk\.\d+\.ssm_", n),
    "hc":        lambda n: n.endswith(("hc_attn_norm.weight","hc_attn_down.weight","hc_attn_up.weight","hc_attn_inject.weight","hc_ffn_norm.weight","hc_ffn_down.weight","hc_ffn_up.weight","hc_ffn_inject.weight","output_hc_norm.weight","output_hc_down.weight","output_hc_up.weight")),
    "ple":       lambda n: n.endswith(("ple_key.weight","ple_value.weight","ple_norm_key.weight","ple_norm_query.weight","ple_norm_conv.weight","ple_conv1d.weight")),
    "norm":      lambda n: ("_norm." in n) and "hc" not in n and "attn" not in n and "ssm" not in n and "ple" not in n,
}

tot = 0
cat = defaultdict(lambda: [0, 0])
per_layer = defaultdict(lambda: defaultdict(int))
quant = defaultdict(lambda: [0, 0])
for path in sorted(glob.glob(r"D:\models\unsloth-UD-IQ4_XS\*.gguf.json")):
    d = json.load(open(path))
    for t in d["tensors"]:
        n = t["name"]
        b = t["n_bytes"]
        tot += b
        for k, f in cats.items():
            if f(n):
                cat[k][0] += 1
                cat[k][1] += b
                m = re.match(r"^blk\.(\d+)\.", n)
                if m:
                    per_layer[int(m.group(1))][k] += b
                break
        m = re.match(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$", n)
        if m:
            quant[(m.group(2), t["type"])][0] += 1
            quant[(m.group(2), t["type"])][1] += b
            continue

print("TOTAL: %.2f GB" % (tot/1e9))
print("- by category -")
for k in sorted(cat, key=lambda x: -cat[x][1]):
    print("  %-10s n=%-4d %10.1f MB" % (k, cat[k][0], cat[k][1]/1e6))
print("- expert tensor quantization (matrix, type) -> (n, MB) -")
for k in sorted(quant, key=lambda x: -quant[x][1]):
    print("  %-8s type=%-8s n=%-3d %10.1f MB" % (k[0], k[1], quant[k][0], quant[k][1]/1e6))
print("- per-layer expert bytes (MB) -")
for il in sorted(per_layer):
    row = per_layer[il]
    tot_l = sum(row.values())
    print("  blk %2d: experts=%7.1f  attn=%6.1f  ssm=%6.1f  other=%6.1f  TOTAL=%8.1f" % (
        il, row.get("experts",0)/1e6, row.get("attn",0)/1e6, row.get("ssm",0)/1e6,
        tot_l/1e6 - row.get("experts",0)/1e6 - row.get("attn",0)/1e6 - row.get("ssm",0)/1e6, tot_l/1e6))
