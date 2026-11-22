# Aggregate MoE routed-expert tensor sizes per layer from the unsloth split .json sidecars.
# Tensors: blk.N.ffn_{gate,up,down}_exps.weight (the _shexp ones are the shared experts, excluded).
import json
import glob
import re
from collections import Counter, defaultdict

files = sorted(glob.glob(r"D:\models\unsloth-UD-IQ4_XS\*.gguf.json"))
layer_bytes = Counter()
layer_counts = Counter()
types_seen = Counter()
per_tensor = Counter()
n_expert = 0
samples = []
total_all = 0
exp_re = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
for fp in files:
    d = json.load(open(fp, "rb"))
    for t in d["tensors"]:
        total_all += t["n_bytes"]
        m = exp_re.match(t["name"])
        if m:
            n_expert += 1
            il = int(m.group(1))
            types_seen[str(t["type"])] += 1
            per_tensor[t["n_bytes"]] += 1
            layer_bytes[il] += t["n_bytes"]
            layer_counts[il] += 1
            if len(samples) < 4:
                samples.append((t["name"], t["type"], t["dims"], t["n_bytes"]))

print(f"shards: {len(files)}, total file bytes: {total_all} = {total_all/1073741824:.2f} GiB")
print(f"expert tensors: {n_expert}")
print(f"expert types: {dict(types_seen)}")
print(f"distinct per-tensor sizes: {dict(per_tensor)}")
print(f"layers: n={len(layer_bytes)}, tensor counts per layer: min={min(layer_counts.values())} max={max(layer_counts.values())}")
vals = sorted(layer_bytes.values())
print(f"per-layer expert bytes: min={vals[0]} max={vals[-1]} n_distinct={len(set(vals))} = {vals[0]/1048576:.1f} MiB/layer")
tot = sum(layer_bytes.values())
print(f"total routed expert bytes: {tot} = {tot/1048576:.1f} MiB = {tot/1073741824:.2f} GiB")
if per_tensor:
    b = sorted(per_tensor)[0]
    print(f"per expert (3 tensors): {3*b} bytes = {3*b/1048576:.3f} MiB")
for s in samples:
    print(f"sample: {s[0]} type={s[1]} dims={s[2]} bytes={s[3]}")
