# E2 requirement 3: the retention/eviction index computed with one forward
# and one backward pass over the expert's interval graph, instead of one
# exact DP re-solve per interval. Both marginals per expert come from the
# same passes:
#   VRAM index[i]: exact cost of forbidding post-states {V,B} on interval i
#   RAM  index[i]: exact cost of forbidding post-states {B,R} on interval i
# Exact for the Lagrangian subproblem at the given prices; O(C*m_e) per
# expert vs O(C*m_e^2) for the per-interval re-solves. Cross-checked
# interval-by-interval against the re-solve index (index11). Research only.
import argparse
import json
import os
import sys
import time

import dual2
import model2
import sim2
from dp2 import V, B, R, S, STATES, POST_V


def fb_index(edp):
    # returns (val, vram_marg, ram_marg) over the expert's m intervals
    tr = edp._tr
    m = edp.m
    f = [None] * m
    prev = {(S, S): 0.0}
    for i in range(m):
        cur = {}
        for (pb, e), c0 in prev.items():
            for b in STATES:
                c = tr[i].get((e, b))
                if c is None:
                    continue
                k = (b, edp._eff_next(e, b, i))
                t = c0 + c
                if k not in cur or t < cur[k]:
                    cur[k] = t
        f[i] = cur
        prev = cur
    val = min(f[m - 1].values())
    bwd = [None] * m
    bwd[m - 1] = {k: 0.0 for k in f[m - 1]}
    for i in range(m - 2, -1, -1):
        nxt = bwd[i + 1]
        cur = {}
        for k in f[i]:
            e = k[1]
            best = None
            for b in STATES:
                c = tr[i + 1].get((e, b))
                if c is None:
                    continue
                b2 = edp._eff_next(e, b, i + 1)
                if (b, b2) not in nxt:
                    continue
                t = c + nxt[(b, b2)]
                if best is None or t < best:
                    best = t
            cur[k] = best if best is not None else float("inf")
        bwd[i] = cur
    vram_marg = [0.0] * m
    ram_marg = [0.0] * m
    for i in range(m):
        av = min(f[i][k] + bwd[i][k] for k in f[i] if k[0] in (R, S))
        ap = min(f[i][k] + bwd[i][k] for k in f[i] if k[0] in (V, S))
        vram_marg[i] = av - val
        ram_marg[i] = ap - val
    return val, vram_marg, ram_marg


def run(n_layers, regime, rho):
    inst = model2.build(n_layers)
    m = dual2.run_m2a(inst, regime, rho, variant="td", max_iter=600)
    src = m["first_ok_subs"] if m["first_ok_it"] >= 0 else m["subs"]
    experts = []
    for li, layer in enumerate(inst.layers):
        for e in layer.state:
            experts.append((layer, src[li].experts[e]))
    # loop 1: current index (one exact re-solve per interval), timed
    t0 = time.time()
    cur_marg = []
    for layer, (edp, val, states) in experts:
        for i in range(edp.m):
            v2, _ = edp.solve(forbids={i: {V, B}})
            cur_marg.append(float("inf") if v2 is None else (v2 - val))
    t_res = time.time() - t0
    # loop 2: F/B index, timed; compare interval by interval
    t0 = time.time()
    worst_dev = 0.0
    kept = []
    evict = []
    k = 0
    for layer, (edp, val, states) in experts:
        val2, vm, rm = fb_index(edp)
        worst_dev = max(worst_dev, abs(val2 - val))
        for i in range(edp.m):
            dev = abs(cur_marg[k] - vm[i])
            worst_dev = max(worst_dev, dev)
            if POST_V[states[i]]:
                kept.append(vm[i])
            else:
                evict.append(vm[i])
            k += 1
    t_fb = time.time() - t0
    # evicted marginals are exactly 0 (redundant restriction); the ±1e-6
    # deviations are float association noise, so the separation is checked
    # with a tolerance far below any real marginal (>= s * O(1) bytes)
    tol = 1e-3
    res = {"best_g": m["best_g"], "n_experts": len(experts),
           "n_idx": len(cur_marg),
           "idx_resolves_s": round(t_res, 3), "idx_fb_s": round(t_fb, 3),
           "speedup": (t_res / t_fb if t_fb else None),
           "worst_dev": worst_dev,
           "n_kept": len(kept), "n_evicted": len(evict),
           "kept_min": min(kept) if kept else None,
           "kept_max": max(kept) if kept else None,
           "evicted_min": min(evict) if evict else None,
           "evicted_max": max(evict) if evict else None,
           "perfect_separation": (not kept or not evict
                                  or max(evict) - min(kept) <= tol)}
    rep = dual2.repair(inst, regime, rho, src)
    if rep["ok"]:
        pol = dual2.policy_from_items(inst, rep["items"])
        ver = sim2.verify(inst, pol, regime, rho)
        res["z_repaired"] = ver["cost"]
        res["gap"] = (ver["cost"] - m["best_g"]) / ver["cost"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--regime", default="B")
    ap.add_argument("--rho", type=int, default=317)
    a = ap.parse_args()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "results", "e2_index12.json")
    res = {}
    if os.path.exists(out):
        res = json.load(open(out))
    key = "L%d_%s_%d" % (a.n, a.regime, a.rho)
    print("== F/B index", key, flush=True)
    r = run(a.n, a.regime, a.rho)
    res[key] = r
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(r, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
