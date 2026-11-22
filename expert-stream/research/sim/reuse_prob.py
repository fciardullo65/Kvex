# Empirical conditional reuse probabilities for the P11 p_y calibration.
#
# For each expert (layer, expert), take the ordered use rows of the TRAIN
# half (OOS w.r.t. the test scoring). The gap d between two consecutive uses
# defines the event "reused within h rows" = (d <= h). This gives
#   P(reuse within h | last used d rows ago),
# binned by d, overall and by activation-frequency bucket, plus the per-layer
# spread and a comparison with the recency heuristic min(1, 256/d).
import json

import numpy as np

HERE = r"D:\AI\llama.cpp\expert-stream\research\sim"
base = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact"

HORIZONS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
DBINS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 1 << 30]
FBINS = [1, 3, 11, 51, 201, 1001, 1 << 30]

exp = np.load(base + r"\batch-002b\experts.npy", mmap_mode="r")
n, L, K = exp.shape
nt = n // 2
rows_all = np.arange(nt, dtype=np.int64)

n_db = len(DBINS) - 1
n_fh = len(HORIZONS)
tot = np.zeros((n_db, n_fh), dtype=np.int64)
reu = np.zeros_like(tot)
fb_tot = np.zeros((len(FBINS) - 1, n_db, n_fh), dtype=np.int64)
fb_reu = np.zeros_like(fb_tot)
layer_p = {h: [] for h in HORIZONS}
n_experts = 0
n_gaps = 0

for l in range(L):
    a = np.asarray(exp[:nt, l, :])  # [nt, 10]
    fe = a.ravel()
    fr = np.repeat(rows_all, K)  # row-major: flat index = row*K + slot
    order = np.lexsort((fr, fe))
    fe, fr = fe[order], fr[order]
    u, split = np.unique(fe, return_index=True)
    split = np.append(split, len(fr))
    lp = {h: [0, 0] for h in HORIZONS}  # [reused, total] for d in [1, 8)
    for i in range(len(u)):
        rr = fr[split[i]:split[i + 1]]
        if len(rr) < 2:
            continue
        n_experts += 1
        gaps = np.diff(rr)
        n_gaps += len(gaps)
        bidx = np.searchsorted(DBINS, gaps, side="right") - 1
        cnt = np.bincount(bidx, minlength=n_db)
        fb = int(np.searchsorted(FBINS, len(rr), side="right") - 1)
        fb_tot[fb] += cnt[:, None]
        m = (gaps >= 1) & (gaps < 8)
        for hi, h in enumerate(HORIZONS):
            bc = np.bincount(bidx, weights=(gaps <= h).astype(np.int64),
                             minlength=n_db).astype(np.int64)
            tot[:, hi] += cnt
            reu[:, hi] += bc
            fb_reu[fb, :, hi] += bc
            lp[h][0] += int(((gaps < 8) & (gaps <= h)).sum())
            lp[h][1] += int((gaps < 8).sum())
    for h in HORIZONS:
        if lp[h][1]:
            layer_p[h].append(lp[h][0] / lp[h][1])


def label(i):
    hi = DBINS[i + 1] if DBINS[i + 1] < (1 << 30) else "inf"
    return "%d-%s" % (DBINS[i], hi)


table = {}
for hi, h in enumerate(HORIZONS):
    row = []
    for i in range(n_db):
        t = int(tot[i, hi])
        row.append([label(i), t,
                    round(float(reu[i, hi] / t), 4) if t else None])
    table["h=%d" % h] = row

# comparison with the recency heuristic, on the H_PY=256 window
heur = []
for i in range(n_db):
    d = DBINS[i] if DBINS[i + 1] >= (1 << 30) else \
        int(round(np.sqrt(DBINS[i] * DBINS[i + 1])))
    t = int(tot[i, n_fh - 1])
    heur.append([label(i), d, t,
                 round(float(reu[i, n_fh - 1] / t), 4) if t else None,
                 round(min(1.0, 256.0 / d), 4)])

spread = {}
for h in (16, 64, 256):
    v = layer_p[h]
    spread["h=%d d<8" % h] = [round(float(np.min(v)), 4),
                             round(float(np.mean(v)), 4),
                             round(float(np.max(v)), 4)]

# frequency buckets x d bins, h=16 (headline) and h=256
fb_out = {}
for fb_i in range(len(FBINS) - 1):
    hi_lbl = FBINS[fb_i + 1] if FBINS[fb_i + 1] < (1 << 30) else "inf"
    for h_i, h in ((HORIZONS.index(16), 16), (HORIZONS.index(256), 256)):
        row = []
        for i in range(n_db):
            t = int(fb_tot[fb_i, i, h_i])
            row.append(round(float(fb_reu[fb_i, i, h_i] / t), 4) if t else None)
        fb_out["freq %d-%s h=%d" % (FBINS[fb_i], hi_lbl, h)] = row

out = {"experts_with_uses": int(n_experts), "gap_events": int(n_gaps),
       "train_rows": int(nt), "table": table, "heuristic_h256": heur,
       "layer_spread": spread, "freq": fb_out}
with open(HERE + r"\reuse_prob.json", "w") as f:
    json.dump(out, f, indent=1)

print("experts=%d gap_events=%d (train rows=%d)" %
      (n_experts, n_gaps, nt))
print("\nP(reuse within h | last used d rows ago):")
for hi, h in enumerate(HORIZONS):
    cells = []
    for i in range(n_db):
        t = int(tot[i, hi])
        cells.append("%.2f" % (reu[i, hi] / t) if t >= 100 else "-")
    print("  h=%4d: %s" % (h, " ".join("%7s" % c for c in cells)))
print("  d bins : " + " ".join("%7s" % label(i) for i in range(n_db)))
print("\nheuristic min(1,256/d) vs empirical P(h=256):")
for r in heur:
    if r[2] >= 100:
        print("  d=%-9s n=%-8d empirical=%s heuristic=%s" %
              (r[0], r[2], r[3], r[4]))
print("\nper-layer P(h=16|d<8) / P(h=64|d<8) / P(h=256|d<8) min/mean/max:")
for k in ("h=16 d<8", "h=64 d<8", "h=256 d<8"):
    print("  %s: %s" % (k, spread[k]))
