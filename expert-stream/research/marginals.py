# Per-layer marginal activation statistics from the activation-map dataset.
# Aggregates hits and importance across all prompts for each (layer, expert),
# then reports concentration: how few experts cover X% of total importance.
# Emits expert-stream/research/marginals.json
import gzip
import json
import math
import sys

DATA = r"D:\AI\llama.cpp\expert-stream\research\data\expert_map_sequences.jsonl.gz"
N_EXPERT = 512
N_LAYER = 48

# per-layer accumulators
hits = [[0.0] * N_EXPERT for _ in range(N_LAYER)]
imp = [[0.0] * N_EXPERT for _ in range(N_LAYER)]
n_prompts = 0
domains = set()

with gzip.open(DATA, "rt", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        n_prompts += 1
        domains.add(rec.get("domain"))
        layers = rec.get("layers", {})
        for lstr, entry in layers.items():
            il = int(lstr)
            if il < 0 or il >= N_LAYER:
                continue
            h = entry.get("hits")
            m = entry.get("importance")
            if h is None or m is None:
                continue
            hl = hits[il]
            ml = imp[il]
            for e in range(N_EXPERT):
                hl[e] += h[e]
                ml[e] += m[e]

print(f"prompts: {n_prompts}, domains: {len(domains)}")

out = {"n_prompts": n_prompts, "n_domains": len(domains), "layers": {}}
for il in range(N_LAYER):
    tot_h = sum(hits[il])
    tot_m = sum(imp[il])
    # importance-ordered coverage
    order = sorted(range(N_EXPERT), key=lambda e: -imp[il][e])
    # number of experts (above zero) 
    n_active = sum(1 for e in range(N_EXPERT) if imp[il][e] > 0)
    # coverage: smallest set of top experts covering >= X% of importance
    cov = {}
    run = 0.0
    idx = 0
    targets = [0.5, 0.9, 0.95, 0.99]
    ti = 0
    for e in order:
        run += imp[il][e]
        idx += 1
        while ti < len(targets) and tot_m > 0 and run >= targets[ti] * tot_m:
            cov[f"top_{int(targets[ti]*100)}pct"] = idx
            ti += 1
    # top expert share
    top1 = imp[il][order[0]] / tot_m if tot_m else 0.0
    # effective number (1 / sum p^2) on importance
    p = [imp[il][e] / tot_m for e in range(N_EXPERT) if tot_m]
    eff_n = 1.0 / sum(x * x for x in p) if tot_m else 0.0
    out["layers"][str(il)] = {
        "total_hits": tot_h,
        "total_importance": tot_m,
        "n_active_experts": n_active,
        "top1_share": top1,
        "effective_n": round(eff_n, 2),
        "coverage": cov,
    }
    c = cov
    print(f"L{il:2d} act={n_active:3d} top1={top1*100:5.1f}% effN={eff_n:6.1f} "
          f"90%={c.get('top_90pct','-'):>3} 95%={c.get('top_95pct','-'):>3} 99%={c.get('top_99pct','-'):>3}")

dst = r"D:\AI\llama.cpp\expert-stream\research\marginals.json"
json.dump(out, open(dst, "w"), indent=1)
print(f"wrote {dst}")
