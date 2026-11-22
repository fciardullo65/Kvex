# Domain-conditioned shift of the expert importance distributions.
# For each layer and each domain, builds the top-K importance sets and measures
# how much they overlap across domains (Jaccard), vs a random baseline K/512.
# Emits expert-stream/research/domain_shift.json
import gzip
import json
from collections import defaultdict

DATA = r"D:\AI\llama.cpp\expert-stream\research\data\expert_map_sequences.jsonl.gz"
N_EXPERT = 512
N_LAYER = 48

# per (layer, domain) importance accumulator
acc = defaultdict(lambda: [0.0] * N_EXPERT)
domain_tokens = defaultdict(int)
per_domain_tokens = defaultdict(int)

with gzip.open(DATA, "rt", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        dom = rec.get("domain")
        layers = rec.get("layers", {})
        for lstr, entry in layers.items():
            il = int(lstr)
            m = entry.get("importance")
            if m is None:
                continue
            a = acc[(il, dom)]
            for e in range(N_EXPERT):
                a[e] += m[e]

domains = sorted(set(d for (_, d) in acc.keys()))
print(f"domains: {len(domains)}")

Ks = [32, 64, 128]
out = {"domains": domains, "layers": {}}
for il in range(N_LAYER):
    per_dom_sets = {}
    for dom in domains:
        a = acc.get((il, dom))
        if a is None:
            continue
        order = sorted(range(N_EXPERT), key=lambda e: -a[e])
        per_dom_sets[dom] = {k: frozenset(order[:k]) for k in Ks}
    # mean pairwise Jaccard per K
    res = {}
    for k in Ks:
        jacc = []
        doms = list(per_dom_sets.keys())
        for i in range(len(doms)):
            for j in range(i + 1, len(doms)):
                A = per_dom_sets[doms[i]][k]
                B = per_dom_sets[doms[j]][k]
                inter = len(A & B)
                uni = len(A | B)
                jacc.append(inter / uni if uni else 0.0)
        res[f"jaccard_top{k}"] = sum(jacc) / len(jacc) if jacc else 0.0
        res[f"baseline_top{k}"] = k / N_EXPERT
    out["layers"][str(il)] = res

json.dump(out, open(r"D:\AI\llama.cpp\expert-stream\research\domain_shift.json", "w"), indent=1)
# print summary: mean over layers
import statistics
for k in Ks:
    vals = [out["layers"][str(il)][f"jaccard_top{k}"] for il in range(N_LAYER)]
    base = k / N_EXPERT
    print(f"top{k}: mean cross-domain Jaccard = {statistics.mean(vals)*100:5.1f}%  "
          f"(random baseline {base*100:.1f}%), min {min(vals)*100:.1f}%, max {max(vals)*100:.1f}%")
