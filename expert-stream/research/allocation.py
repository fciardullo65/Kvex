# Per-layer importance vectors (normalized) + budget allocation analysis.
# Emits expert-stream/research/importance_vectors.json and prints, for several
# VRAM budgets, the expected expert-fetch bytes/token for:
#   - uniform per-layer allocation (equal MiB per layer)
#   - greedy water-filling (each byte to the layer with highest marginal value)
# Objective: expected bytes transferred per token = sum_l 10 * b_l * (1 - cov_l),
# where cov_l is the importance fraction of layer l served from VRAM.
import gzip
import json

DATA = r"D:\AI\llama.cpp\expert-stream\research\data\expert_map_sequences.jsonl.gz"
SIZES = json.load(open(r"D:\AI\llama.cpp\expert-stream\research\expert_sizes.json"))
N_EXPERT = 512
N_LAYER = 48
TOP_K = 10

imp = [[0.0] * N_EXPERT for _ in range(N_LAYER)]
hits = [[0.0] * N_EXPERT for _ in range(N_LAYER)]
with gzip.open(DATA, "rt", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        for lstr, entry in rec.get("layers", {}).items():
            il = int(lstr)
            m = entry.get("importance")
            h = entry.get("hits")
            if m is None:
                continue
            for e in range(N_EXPERT):
                imp[il][e] += m[e]
                if h is not None:
                    hits[il][e] += h[e]

# per-layer sorted importance (descending) and per-expert bytes
layers = {}
for il in range(N_LAYER):
    tot = sum(imp[il])
    order = sorted(range(N_EXPERT), key=lambda e: -imp[il][e])
    b_l = SIZES[str(il)]["per_expert_bytes"]
    # normalized cumulative coverage
    cum = []
    s = 0.0
    for e in order:
        s += imp[il][e]
        cum.append(s / tot)
    layers[str(il)] = {
        "cum": cum,
        "per_expert_bytes": b_l,
        "top10_share": sum(imp[il][e] for e in order[:TOP_K]) / tot,
    }
json.dump(layers, open(r"D:\AI\llama.cpp\expert-stream\research\importance_vectors.json", "w"), indent=0)

def cov(cum, k):
    if k <= 0:
        return 0.0
    if k >= len(cum):
        return 1.0
    return cum[k - 1]

def bytes_per_token(alloc):
    # alloc: list of K per layer
    tot = 0.0
    for il in range(N_LAYER):
        b_l = layers[str(il)]["per_expert_bytes"] / 1048576.0
        tot += TOP_K * b_l * (1.0 - cov(layers[str(il)]["cum"], alloc[il]))
    return tot  # MiB/token

MIB = 1048576
budgets = [512, 2048, 4096, 8192, 14336, 19130]
print("budget(MiB) | uniform B/t(MiB) hit% | greedy B/t(MiB) hit% | greedy alloc min..max experts/layer")
for B in budgets:
    per_layer_mib = B / N_LAYER
    # uniform
    u_alloc = []
    for il in range(N_LAYER):
        b_l = layers[str(il)]["per_expert_bytes"] / MIB
        k = min(N_EXPERT, int(per_layer_mib / b_l))
        u_alloc.append(k)
    # greedy water-filling: next expert to the layer with max marginal importance * b_l
    g_alloc = [0] * N_LAYER
    total_spent = 0.0
    for _ in range(N_LAYER * N_EXPERT):
        best = -1
        best_val = -1.0
        for il in range(N_LAYER):
            if g_alloc[il] >= N_EXPERT:
                continue
            b_l = layers[str(il)]["per_expert_bytes"] / MIB
            if total_spent + b_l > B:
                continue
            w = cov(layers[str(il)]["cum"], g_alloc[il] + 1) - cov(layers[str(il)]["cum"], g_alloc[il])
            val = w * b_l
            if val > best_val:
                best_val = val
                best = il
        if best < 0 or best_val < 1e-12:
            break
        g_alloc[best] += 1
        total_spent += layers[str(best)]["per_expert_bytes"] / MIB
    u_bpt = bytes_per_token(u_alloc)
    g_bpt = bytes_per_token(g_alloc)
    # importance-weighted hit rate (equal weight per layer)
    u_hit = sum(cov(layers[str(il)]["cum"], u_alloc[il]) for il in range(N_LAYER)) / N_LAYER * 100
    g_hit = sum(cov(layers[str(il)]["cum"], g_alloc[il]) for il in range(N_LAYER)) / N_LAYER * 100
    print(f"{B:9d} | {u_bpt:12.3f} {u_hit:5.1f}%  | {g_bpt:12.3f} {g_hit:5.1f}%  | {min(g_alloc)}..{max(g_alloc)}")

# top-10 share sanity: the router picks 10 experts per token; their average importance share per layer
ts = [layers[str(il)]["top10_share"] for il in range(N_LAYER)]
print(f"mean top-10 importance share per layer: {sum(ts)/len(ts)*100:.1f}%")
