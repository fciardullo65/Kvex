# M2b certified run: group VRAM kept hard (CP-SAT per group), global RAM
# dualized with per-row integer prices. The dual value uses the solver
# bound, so it is a valid lower bound even when a group solve stops at
# FEASIBLE (n_subopt counts those). When the combined group policies are
# RAM-feasible at an all-OPTIMAL iterate, their exact cost is a feasible
# primal (best_feas); it is re-derived independently by re-solving the
# groups at those prices and verifying with sim2. Research only.
import argparse
import json
import os

import cpsat2
import dual2
import model2
import sim2

HERE = os.path.dirname(os.path.abspath(__file__))


def policy_from_groups(inst, regime, mu, rho, sub_time=60.0):
    # re-solve each group at mu and assemble the combined policy
    pol = {}
    for gi in inst.groups:
        out = cpsat2.group_subproblem(inst, gi, regime, mu, rho,
                                      time_limit=sub_time)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--regime", default="C")
    ap.add_argument("--rho", type=int, default=317)
    ap.add_argument("--z-ub", type=float, required=True)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--sub-time", type=float, default=6.0)
    ap.add_argument("--damping", type=float, default=0.3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    inst = model2.build(a.n)
    m = dual2.run_m2b(inst, a.regime, a.rho, max_iter=a.iters,
                      sub_time=a.sub_time, z_ub=a.z_ub, damping=a.damping)
    n_subopt = sum(r.get("subopt", 0) for r in m["record"])
    res = {"best_g": m["best_g"], "best_it": m["best_it"],
           "iters": len(m["record"]), "n_subopt": n_subopt,
           "maxviol_end": m["maxviol"], "converged": m["converged"],
           "runtime_s": round(m["runtime_s"], 1),
           "best_feas_cost": m["best_feas_cost"],
           "best_feas_it": m["best_feas_it"],
           "best_feas_mu": m["best_feas_mu"],
           "record": m["record"]}
    feas_z = None
    if m["best_feas_mu"] is not None:
        pol = policy_from_groups(inst, a.regime, m["best_feas_mu"], a.rho)
        if pol is not None:
            try:
                ver = sim2.verify(inst, pol, a.regime, a.rho)
                feas_z = ver["cost"]
            except sim2.Violation as e:
                feas_z = "Violation: %s" % e
        res["best_feas_verified_z"] = feas_z
    out = a.out or os.path.join(HERE, "m2b_%s_L%d.json" % (a.regime, a.n))
    json.dump(res, open(out, "w"))
    print("L%d %s M2b best_g=%.4e best_it=%d iters=%d n_subopt=%d rt=%.0fs"
          % (a.n, a.regime, m["best_g"], m["best_it"], len(m["record"]),
             n_subopt, m["runtime_s"]), flush=True)
    print("   certified gap vs z_ub(%.3e) = %.4f"
          % (a.z_ub, (a.z_ub - m["best_g"]) / a.z_ub), flush=True)
    if m["best_feas_cost"] != float("inf"):
        print("   best_feas it=%d cost=%.0f verified_z=%s"
              % (m["best_feas_it"], m["best_feas_cost"], feas_z), flush=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
