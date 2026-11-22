# Finding O4 follow-up: the global marginal is flat, so measure (a) how flat
# each layer is (normalized entropy deficit), (b) the per-prompt working-set
# size (ceiling of any per-prompt static cache), (c) overlap of per-prompt
# working sets and top-10 sets within-domain vs across-domains (coarse proxy
# of session locality; the dataset has no token order).
# Emits expert-stream/research/flatness.json
import gzip
import json
import math
import random
from collections import defaultdict

DATA = r"D:\AI\llama.cpp\expert-stream\research\data\expert_map_sequences.jsonl.gz"
N_EXPERT = 512
N_LAYER = 48
TOPK = 10

ws = {}       # (index, il) -> int bitmap of experts with hits > 0
topk_bm = {}  # (index, il) -> int bitmap of top-K experts by in-prompt importance
domain = {}
hits_layer = [[0.0] * N_EXPERT for _ in range(N_LAYER)]
imp_layer = [[0.0] * N_EXPERT for _ in range(N_LAYER)]

with gzip.open(DATA, "rt", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        idx = rec["index"]
        domain[idx] = rec.get("domain")
        for lstr, entry in rec.get("layers", {}).items():
            il = int(lstr)
            if il >= N_LAYER:
                continue
            h = entry.get("hits")
            m = entry.get("importance")
            if h is None:
                continue
            b = 0
            for e in range(N_EXPERT):
                if h[e] > 0:
                    b |= 1 << e
                    hits_layer[il][e] += h[e]
            ws[(idx, il)] = b
            if m is None:
                continue
            for e in range(N_EXPERT):
                imp_layer[il][e] += m[e]
            tb = 0
            for e in sorted(range(N_EXPERT), key=lambda e: -m[e])[:TOPK]:
                tb |= 1 << e
            topk_bm[(idx, il)] = tb

print(f"prompts: {len(domain)}")

def norm_entropy(counts):
    tot = sum(counts)
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / tot
            h -= p * math.log(p)
    return h / math.log(N_EXPERT)

def popcount(x):
    return bin(x).count("1")

def jacc(a, b):
    uni = popcount(a | b)
    return popcount(a & b) / uni if uni else 0.0

def quantile(vals, q):
    v = sorted(vals)
    return v[min(len(v) - 1, int(q * len(v)))]

layers = {}
for il in range(N_LAYER):
    eh = norm_entropy(hits_layer[il])
    ei = norm_entropy(imp_layer[il])
    sizes = [popcount(ws[(i, il)]) for i in domain if (i, il) in ws]
    layers[str(il)] = {
        "flat_hits": round(1.0 - eh, 4),   # entropy deficit of hits vs uniform
        "flat_imp": round(1.0 - ei, 4),
        "ws_mean": round(sum(sizes) / len(sizes), 1),
        "ws_p10": quantile(sizes, 0.10),
        "ws_p50": quantile(sizes, 0.50),
        "ws_p90": quantile(sizes, 0.90),
        "ws_min": min(sizes),
        "ws_max": max(sizes),
    }

# pairwise overlap within-domain (all pairs, capped) and across-domains (sampled)
random.seed(0)
by_domain = defaultdict(list)
for idx, dom in domain.items():
    by_domain[dom].append(idx)
doms = sorted(by_domain)

within_ws, cross_ws = [], []
within_top, cross_top = [], []
for di in range(len(doms)):
    for dj in range(di, len(doms)):
        A, B = by_domain[doms[di]], by_domain[doms[dj]]
        if di == dj:
            pairs = [(A[i], A[j]) for i in range(len(A)) for j in range(i + 1, len(A))]
            if len(pairs) > 3000:
                pairs = random.sample(pairs, 3000)
            sink_ws, sink_top = within_ws, within_top
        else:
            a, b = random.sample(A, 6), random.sample(B, 6)
            pairs = [(x, y) for x in a for y in b]
            sink_ws, sink_top = cross_ws, cross_top
        for i1, i2 in pairs:
            for il in range(N_LAYER):
                if (i1, il) in ws and (i2, il) in ws:
                    sink_ws.append(jacc(ws[(i1, il)], ws[(i2, il)]))
                    if (i1, il) in topk_bm and (i2, il) in topk_bm:
                        sink_top.append(jacc(topk_bm[(i1, il)], topk_bm[(i2, il)]))

def m(vals):
    return round(sum(vals) / len(vals), 4) if vals else None

out = {
    "n_prompts": len(domain),
    "n_domains": len(doms),
    "within_domain": {"ws_jaccard": m(within_ws), "top10_jaccard": m(within_top)},
    "across_domains": {"ws_jaccard": m(cross_ws), "top10_jaccard": m(cross_top)},
    "random_baseline": {"ws": None, "top10": None},
    "layers": layers,
}
# random baseline: expected Jaccard of two random w-subsets of E experts is w/(2E-w)
tot_ws = sum(v["ws_mean"] for v in layers.values()) / N_LAYER
out["random_baseline"]["ws"] = round(tot_ws / (2 * N_EXPERT - tot_ws), 4) if tot_ws else None
out["random_baseline"]["top10"] = round(TOPK / N_EXPERT, 4)

json.dump(out, open(r"D:\AI\llama.cpp\expert-stream\research\flatness.json", "w"), indent=1)

print(f"within-domain: ws Jaccard = {out['within_domain']['ws_jaccard']}, top10 = {out['within_domain']['top10_jaccard']}")
print(f"across-domains: ws Jaccard = {out['across_domains']['ws_jaccard']}, top10 = {out['across_domains']['top10_jaccard']}")
ws_all = [v["ws_mean"] for v in layers.values()]
print(f"per-prompt working set (mean over prompts): {min(ws_all):.0f} .. {max(ws_all):.0f} experts/layer")
fl = [v["flat_hits"] for v in layers.values()]
print(f"flatness deficit (1 - H/H_uniform) on hits: min {min(fl):.3f} max {max(fl):.3f} mean {sum(fl)/len(fl):.3f}")
fi = [v["flat_imp"] for v in layers.values()]
print(f"flatness deficit on importance: min {min(fi):.3f} max {max(fi):.3f} mean {sum(fi)/len(fi):.3f}")
print("wrote flatness.json")
