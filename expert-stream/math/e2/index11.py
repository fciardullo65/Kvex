# E2 requirement 11: do the dual variables (shadow prices) yield an
# efficient per-expert retention/eviction/transfer index? The M2a dual gives
# prices (lam per group/row for VRAM, mu per row for RAM); the per-expert
# subproblem (DP) is exactly the retention/eviction decision at those prices,
# and the marginal cost of evicting an expert over an interval is the index.
# This script computes the index for every (expert, interval), checks that it
# orders the retention decision (low index evicted, high index kept), and
# times the computation. Research only.
import argparse
import json
import os
import sys
import time

import dual2
import model2
import sim2
from dp2 import V, B, POST_V, POST_P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2_index.json")


def run(n_layers, regime, rho):
    inst = model2.build(n_layers)
    m = dual2.run_m2a(inst, regime, rho, variant="td", max_iter=600)
    src = m["first_ok_subs"] if m["first_ok_it"] >= 0 else m["subs"]
    # index: marginal cost of forbidding VRAM over each interval of each
    # state expert, at the optimal dual prices (exact DP re-solve)
    t0 = time.time()
    idx = []  # (layer, expert, interval, marginal, kept_in_v)
    for li, layer in enumerate(inst.layers):
        sub = src[li]
        for e in layer.state:
            edp, val, states = sub.experts[e]
            for i in range(edp.m):
                forb = {V, B}
                v2, _ = edp.solve(forbids={i: forb})
                marg = float("inf") if v2 is None else (v2 - val)
                kept = POST_V[states[i]]
                idx.append((layer.layer, e, i, marg, kept))
    idx_rt = time.time() - t0
    # agreement: the index of a kept interval is the exact cost of forcing
    # the eviction (>= 0); for an already-evicted interval the restriction
    # is redundant (marginal = 0). Perfect separation: max(evicted) <=
    # min(kept).
    kept = [x[3] for x in idx if x[4] and x[3] != float("inf")]
    evict = [x[3] for x in idx if not x[4] and x[3] != float("inf")]
    perfect = (not kept or not evict or max(evict) <= min(kept))
    rep = dual2.repair(inst, regime, rho, src)
    pol = dual2.policy_from_items(inst, rep["items"]) if rep["ok"] else None
    z = None
    if rep["ok"]:
        ver = sim2.verify(inst, pol, regime, rho)
        z = ver["cost"]
    return {"best_g": m["best_g"], "z_repaired": z,
            "gap": None if z is None else (z - m["best_g"]) / z,
            "n_idx": len(idx), "idx_compute_s": round(idx_rt, 3),
            "n_kept": len(kept), "n_evicted": len(evict),
            "kept_min": min(kept) if kept else None,
            "kept_max": max(kept) if kept else None,
            "evicted_min": min(evict) if evict else None,
            "evicted_max": max(evict) if evict else None,
            "perfect_separation": perfect}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--regime", default="B")
    ap.add_argument("--rho", type=int, default=317)
    a = ap.parse_args()
    res = {}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
    key = "L%d_%s_%d" % (a.n, a.regime, a.rho)
    print("== retention index", key, flush=True)
    r = run(a.n, a.regime, a.rho)
    res[key] = r
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(r, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
