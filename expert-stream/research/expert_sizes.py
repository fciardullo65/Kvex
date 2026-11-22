# Per-layer routed-expert size ground truth from the unsloth split sidecars.
# Emits expert-stream/research/expert_sizes.json
import json
import glob
import re
from collections import Counter

TYPE_NAMES = {8: "Q8_0", 14: "Q6_K", 15: "Q8_K", 20: "IQ4_NL", 21: "IQ3_S", 23: "IQ4_XS"}
files = sorted(glob.glob(r"D:\models\unsloth-UD-IQ4_XS\*.gguf.json"))
layer = {}  # il -> {proj: (type, bytes)}
exp_re = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
for fp in files:
    d = json.load(open(fp, "rb"))
    for t in d["tensors"]:
        m = exp_re.match(t["name"])
        if m:
            il = int(m.group(1))
            proj = m.group(2)
            layer.setdefault(il, {})[proj] = (int(t["type"]), t["n_bytes"], t["dims"])

out = {}
for il in sorted(layer):
    p = layer[il]
    per_proj = {}
    tot = 0
    for proj, (ty, nb, dims) in p.items():
        per_proj[proj] = {"type": TYPE_NAMES.get(ty, str(ty)), "bytes": nb, "per_expert": nb // 512, "dims": dims}
        tot += nb
    out[str(il)] = {"total_bytes": tot, "per_expert_bytes": tot // 512, "per_proj": per_proj}

n = len(out)
tots = [v["total_bytes"] for v in out.values()]
print(f"layers: {n}, total routed bytes: {sum(tots)} = {sum(tots)/1048576:.1f} MiB")
print(f"per-layer total range: {min(tots)/1048576:.1f} .. {max(tots)/1048576:.1f} MiB")
print(f"per-expert bytes range: {min(v['per_expert_bytes'] for v in out.values())} .. {max(v['per_expert_bytes'] for v in out.values())}")
# show the distinct layer archetypes
arch = {}
for il, v in out.items():
    key = tuple(sorted((v["per_proj"][pr]["type"]) for pr in ("gate", "up", "down")))
    arch.setdefault(key, []).append(il)
for k, v in arch.items():
    print(f"archetype {k}: {len(v)} layers, e.g. {v[:5]}...{v[-2:]}")

dst = r"D:\AI\llama.cpp\expert-stream\research\expert_sizes.json"
json.dump(out, open(dst, "w"), indent=1)
print(f"wrote {dst}")
