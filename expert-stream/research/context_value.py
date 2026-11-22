# Quantify the value of context (domain) conditioning on the MoE cache hit rate,
# using per-prompt data. For each prompt we know its own per-expert pick counts
# (hits[512]) per layer. We compare, at a fixed VRAM budget, the per-prompt hit
# rate under:
#   - uniform random K experts (no information)
#   - GLOBAL top-K placement (the flat marginal; what M1 water-filling gives)
#   - DOMAIN-conditional top-K placement (M3 context)
#   - the prompt's OWN top-K (static-placement oracle upper bound)
# O4 says the global marginal is flat, so the interesting delta is
# domain vs global and own vs domain: that is where the statistical value lives.
# Emits expert-stream/research/context_value.json
import gzip
import json
from collections import defaultdict

DATA = r"D:\AI\llama.cpp\expert-stream\research\data\expert_map_sequences.jsonl.gz"
SIZES = json.load(open(r"D:\AI\llama.cpp\expert-stream\research\expert_sizes.json"))
N_EXPERT = 512
N_LAYER = 48
B_TOTAL = 19130.0  # MiB, the R64_G MoE cache budget

# per-layer budget and K (uniform allocation; O4 says uniform ~ optimal)
B_l = B_TOTAL / N_LAYER
K = {}
for il in range(N_LAYER):
    b_l = SIZES[str(il)]["per_expert_bytes"] / 1048576.0
    K[il] = min(N_EXPERT, int(B_l / b_l))

# accumulate: global per-layer importance; per-(domain,layer) importance
glob_imp = [[0.0] * N_EXPERT for _ in range(N_LAYER)]
dom_imp = defaultdict(lambda: [[0.0] * N_EXPERT for _ in range(N_LAYER)])
# per-prompt records we need to replay: (domain, layer -> hits array)
prompts = []

with gzip.open(DATA, "rt", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        dom = rec.get("domain")
        rows = {}
        for lstr, entry in rec.get("layers", {}).items():
            il = int(lstr)
            if il >= N_LAYER:
                continue
            h = entry.get("hits")
            m = entry.get("importance")
            if h is None:
                continue
            for e in range(N_EXPERT):
                w = m[e] if m is not None else h[e]
                glob_imp[il][e] += w
                dom_imp[dom][il][e] += w
            rows[str(il)] = h
        prompts.append((dom, rows))

print(f"prompts: {len(prompts)}, domains: {len(dom_imp)}")

# top-K sets
def topk(arr, k):
    order = sorted(range(N_EXPERT), key=lambda e: -arr[e])[:k]
    return set(order)

glob_topk = {il: topk(glob_imp[il], K[il]) for il in range(N_LAYER)}
dom_topk = {d: {il: topk(dom_imp[d][il], K[il]) for il in range(N_LAYER)} for d in dom_imp}

import random
random.seed(0)
rand_topk = {il: set(random.sample(range(N_EXPERT), K[il])) for il in range(N_LAYER)}

# replay each prompt: hit rate = (picks on cached experts) / (total picks)
acc = {"random": [0.0, 0], "global": [0.0, 0], "domain": [0.0, 0], "own": [0.0, 0]}
per_layer = {k: [0.0, 0] for k in acc}
for dom, rows in prompts:
    for lstr, h in rows.items():
        il = int(lstr)
        tot = sum(h)
        if tot <= 0:
            continue
        k = K[il]
        own = topk(h, k)
        for name, s in (("random", rand_topk[il]), ("global", glob_topk[il]),
                        ("domain", dom_topk[dom][il]), ("own", own)):
            hit = 0
            for e in s:
                hit += h[e]
            acc[name][0] += hit
            acc[name][1] += tot
            per_layer[name][0] += hit
            per_layer[name][1] += tot

def rate(t):
    return (t[0] / t[1] * 100.0) if t[1] else 0.0

out = {
    "budget_mib": B_TOTAL,
    "K_per_layer": {str(il): K[il] for il in range(N_LAYER)},
    "K_mean": sum(K.values()) / N_LAYER,
    "hit_rate_pct": {k: round(rate(v), 3) for k, v in acc.items()},
    "delta_domain_vs_global_pct": round(rate(acc["domain"]) - rate(acc["global"]), 3),
    "delta_own_vs_domain_pct": round(rate(acc["own"]) - rate(acc["domain"]), 3),
    "delta_own_vs_global_pct": round(rate(acc["own"]) - rate(acc["global"]), 3),
}
json.dump(out, open(r"D:\AI\llama.cpp\expert-stream\research\context_value.json", "w"), indent=1)

print(f"K per layer (uniform {B_l:.1f} MiB/layer): mean {out['K_mean']:.1f}, "
      f"range {min(K.values())}..{max(K.values())}")
for k in ("random", "global", "domain", "own"):
    print(f"hit rate {k:8s}: {rate(acc[k]):6.3f}%")
print(f"delta domain vs global: +{out['delta_domain_vs_global_pct']:.3f} pct")
print(f"delta own    vs domain: +{out['delta_own_vs_domain_pct']:.3f} pct")
print(f"delta own    vs global: +{out['delta_own_vs_global_pct']:.3f} pct")
print("wrote context_value.json")
