# Out-of-sample value of domain conditioning: for each domain, split its prompts
# into A (build the domain top-K) and B (measure the hit rate). This removes the
# leakage where the test prompt is inside its own domain aggregate. Compares the
# out-of-sample domain top-K against the global top-K on the SAME out-of-sample
# prompts B, so the delta is a clean generalization estimate of context value.
# Emits expert-stream/research/context_value_oos.json
import gzip
import json
from collections import defaultdict

DATA = r"D:\AI\llama.cpp\expert-stream\research\data\expert_map_sequences.jsonl.gz"
SIZES = json.load(open(r"D:\AI\llama.cpp\expert-stream\research\expert_sizes.json"))
N_EXPERT = 512
N_LAYER = 48
B_TOTAL = 19130.0
B_l = B_TOTAL / N_LAYER
K = {}
for il in range(N_LAYER):
    b_l = SIZES[str(il)]["per_expert_bytes"] / 1048576.0
    K[il] = min(N_EXPERT, int(B_l / b_l))

glob_imp = [[0.0] * N_EXPERT for _ in range(N_LAYER)]
dom_prompts = defaultdict(list)  # domain -> list of (layer -> hits)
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
            rows[str(il)] = h
        dom_prompts[dom].append(rows)

def topk(arr, k):
    return set(sorted(range(N_EXPERT), key=lambda e: -arr[e])[:k])

glob_topk = {il: topk(glob_imp[il], K[il]) for il in range(N_LAYER)}

acc_glob = [0.0, 0]
acc_dom = [0.0, 0]
n_B = 0
for dom, plist in dom_prompts.items():
    if len(plist) < 4:
        continue  # need enough for a split
    half = len(plist) // 2
    A, B = plist[:half], plist[half:]
    dom_imp = [[0.0] * N_EXPERT for _ in range(N_LAYER)]
    for rows in A:
        for lstr, h in rows.items():
            il = int(lstr)
            for e in range(N_EXPERT):
                dom_imp[il][e] += h[e]
    dom_topk = {il: topk(dom_imp[il], K[il]) for il in range(N_LAYER)}
    for rows in B:
        n_B += 1
        for lstr, h in rows.items():
            il = int(lstr)
            tot = sum(h)
            if tot <= 0:
                continue
            hg = sum(h[e] for e in glob_topk[il])
            hd = sum(h[e] for e in dom_topk[il])
            acc_glob[0] += hg
            acc_dom[0] += hd
            acc_glob[1] += tot
            acc_dom[1] += tot

def rate(t):
    return t[0] / t[1] * 100.0 if t[1] else 0.0

out = {
    "budget_mib": B_TOTAL,
    "n_out_of_sample_prompts": n_B,
    "hit_rate_global_oos_pct": round(rate(acc_glob), 3),
    "hit_rate_domain_oos_pct": round(rate(acc_dom), 3),
    "delta_domain_vs_global_oos_pct": round(rate(acc_dom) - rate(acc_glob), 3),
}
json.dump(out, open(r"D:\AI\llama.cpp\expert-stream\research\context_value_oos.json", "w"), indent=1)
print(f"out-of-sample prompts (B halves): {n_B}")
print(f"hit rate global (OOS): {rate(acc_glob):6.3f}%")
print(f"hit rate domain (OOS): {rate(acc_dom):6.3f}%")
print(f"delta domain vs global (OOS, no leakage): +{out['delta_domain_vs_global_oos_pct']:.3f} pct")
print("wrote context_value_oos.json")
