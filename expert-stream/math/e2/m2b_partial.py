# E2 requirement 2: the partial VRAM-hardening family. k = number of rows
# kept hard in the group subproblems (top-k by violation at the M2a best
# prices): k=0 prices all rows (M2a-equivalent), k=N keeps all hard (M2b).
# Every member is a valid dual; the question is how fast the certified gap
# vs the independently verified feasible primal shrinks with k, at what
# subproblem cost. Research only.
import argparse
import json
import os
import sys

import cpsat2
import dual2
import model2
import sim2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2_partial.json")


def row_violations(inst, reg, subs):
    # per-row max group VRAM violation of the reconstructed primal
    N = inst.N
    K_g = inst.reg[reg]["K_g"]
    sv = [l.single_row_counts() for l in inst.layers]
    vram = {g: [0.0] * N for g in inst.groups}
    for li, layer in enumerate(inst.layers):
        vb, pb = subs[li].occupancy_bytes()
        for r in range(N):
            vram[layer.group][r] += vb[r] + layer.size * sv[li][r]
    return [max(vram[g][r] - K_g[g] for g in inst.groups) for r in range(N)]


def policy_from_groups_p(inst, regime, lam, mu, hard_rows, rho,
                         sub_time=60.0):
    # re-solve each group at (lam, mu) with the given hard rows
    pol = {}
    for gi in inst.groups:
        pl = [int(max(0, round(v))) for v in lam[gi]]
        pm = [int(max(0, round(v))) for v in mu]
        out = cpsat2.group_subproblem(inst, gi, regime, pm, rho,
                                      time_limit=sub_time, lam=pl,
                                      hard_rows=hard_rows)
        st = out.get("states")
        if st is None:
            return None
        for li, layer in enumerate(inst.layers):
            if layer.group != gi:
                continue
            d = pol.setdefault(li, {})
            for e in layer.state:
                d[e] = (list(st[li][e][0]), list(st[li][e][1]))
    for li, layer in enumerate(inst.layers):
        d = pol.setdefault(li, {})
        for e in layer.single:
            v = [False] * layer.N
            p = [False] * layer.N
            v[layer.acc[e][0]] = True
            p[layer.acc[e][0]] = True
            d[e] = (v, p)
    return pol


def run(n, regime, rho, ks, z_ub, max_iter, sub_time):
    inst = model2.build(n)
    m = dual2.run_m2a(inst, regime, rho, variant="td", max_iter=600)
    src = m["first_ok_subs"] if m["first_ok_it"] >= 0 else m["subs"]
    worst = row_violations(inst, regime, src)
    top = sorted(range(inst.N), key=lambda r: -worst[r])
    out = {"m2a": {"best_g": m["best_g"], "best_it": m["best_it"]},
           "top_rows": top[:16],
           "worst_profile": [round(w) for w in worst[:16]]}
    for k in ks:
        hard = set(top[:k])
        p = dual2.run_m2b_partial(inst, regime, rho, hard,
                                  max_iter=max_iter, sub_time=sub_time,
                                  z_ub=z_ub)
        e = {"best_g": p["best_g"], "best_it": p["best_it"],
             "iters": len(p["record"]),
             "n_subopt": sum(r["subopt"] for r in p["record"]),
             "runtime_s": round(p["runtime_s"], 1),
             "best_feas_cost": p["best_feas_cost"],
             "best_feas_it": p["best_feas_it"]}
        if p["best_feas_mu"] is not None:
            pol = policy_from_groups_p(inst, regime, p["best_feas_lam"],
                                       p["best_feas_mu"], hard, rho)
            if pol is not None:
                try:
                    ver = sim2.verify(inst, pol, regime, rho)
                    e["best_feas_verified_z"] = ver["cost"]
                    e["gap"] = (ver["cost"] - p["best_g"]) / ver["cost"]
                except sim2.Violation as ex:
                    e["best_feas_verified_z"] = "Violation: %s" % ex
        out["k%d" % k] = e
        print("L%d %s k=%d g*=%.4e iters=%d rt=%.0fs feas=%s gap=%s"
              % (n, regime, k, p["best_g"], e["iters"], e["runtime_s"],
                 e.get("best_feas_verified_z"),
                 None if e.get("gap") is None else "%.4f" % e["gap"]),
              flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--regime", default="C")
    ap.add_argument("--rho", type=int, default=317)
    ap.add_argument("--ks", default="0,16,32,64")
    ap.add_argument("--z-ub", type=float, required=True)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--sub-time", type=float, default=10.0)
    a = ap.parse_args()
    res = {}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
    key = "L%d_%s_%d" % (a.n, a.regime, a.rho)
    ks = [int(x) for x in a.ks.split(",")]
    res[key] = run(a.n, a.regime, a.rho, ks, a.z_ub, a.iters, a.sub_time)
    json.dump(res, open(OUT, "w"), indent=1)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
