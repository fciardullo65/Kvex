# E1 fast checks: T0 three-way exact, T3 counterexample, P4b overlap.
# The big DP instances (TA/TB, 640 steps) are handled separately.
import json
import os
import sys
import time

import model as M
from solvers import dp_canonical, brute_unrestricted, belady_min, overlap_sim, pq_of_traj
from cpsat import cpsat

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
EPS = 1e-9


def close(a, b):
    return a is not None and b is not None and abs(a - b) <= EPS * max(1.0, abs(a), abs(b))


def main():
    out = {}
    t0 = time.time()

    # ---------------- X2: three-way exact check on T0 ----------------
    x2 = {}
    t0i = M.make_t0()
    for rho in (0.0, 1.0):
        dp = dp_canonical(t0i, rho)
        bf = brute_unrestricted(t0i, rho)
        csc = cpsat(t0i, rho, canonical=True, time_limit=30.0)
        csu = cpsat(t0i, rho, canonical=False, time_limit=30.0)
        x2["rho_%g" % rho] = {
            "dp_canonical": dp["cost"],
            "brute_unrestricted": bf,
            "cpsat_canonical": csc["cost"],
            "cpsat_unrestricted": csu["cost"],
            "cpsat_status": csc["status"],
            "all_equal": bool(close(dp["cost"], bf) and close(dp["cost"], csc["cost"])
                               and close(dp["cost"], csu["cost"])),
        }
        print("T0 rho=%g: %s" % (rho, x2["rho_%g" % rho]))
    out["X2_three_way_T0"] = x2

    # ---------------- X3a: P5 Belady MIN on T0 ----------------
    dp0 = dp_canonical(t0i, 0.0)
    min_c = belady_min(t0i.demand, int(t0i.C_V))
    cs0 = cpsat(t0i, 0.0, canonical=True, time_limit=30.0)
    x3 = {
        "T0": {"dp_rho0": dp0["cost"], "cpsat_rho0": cs0["cost"], "belady_min": min_c,
               "agree": bool(close(dp0["cost"], min_c) and close(cs0["cost"], min_c))},
        "MIN_implementation_textbook_check": {
            "ref": [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3],
            "cap3": belady_min([7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3], 3),
            "cap4": belady_min([7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3], 4),
            "expected_from_exhaustive_search": {"cap3": 7, "cap4": 6},
        },
    }
    print("P5 T0:", x3["T0"])
    print("MIN textbook:", x3["MIN_implementation_textbook_check"])
    out["X3_belady_min"] = x3

    # ---------------- X4: T3 miss-vs-makespan counterexample ----------------
    def min_cost2(inst, rho):
        # cleaner MIN simulation with page tracking
        from solvers import _next_use
        nxt = _next_use(inst.demand)
        v = 0
        r = 0
        cost = 0.0
        for t, e in enumerate(inst.demand):
            em = 1 << e
            s = inst.sizes[e]
            if em & v:
                continue
            faulted = (em & r) == 0
            cost += s * (1.0 + rho) if faulted else s
            v2 = v | em
            if inst.vbytes(v2) > inst.C_V:
                cands = [x for x in range(inst.K) if (v2 >> x) & 1 and x != e]
                ev = max(cands, key=lambda x: nxt[t][x])
                v2 &= ~(1 << ev)
            v = v2
            if faulted and inst.rbytes(r | em) <= inst.C_R:
                r = r | em
        return cost

    x4 = {}
    t3 = M.make_t3()
    for rho in (0.0, 1.0, 75.0, 1000.0, 2500.0):
        inst3 = M.Instance(t3.demand, t3.sizes, t3.C_V, t3.C_R, "T3")
        dp = dp_canonical(inst3, rho)
        cs = cpsat(inst3, rho, canonical=True, time_limit=30.0)
        P, Q, misses = pq_of_traj(inst3, rho, dp["states"])
        minc = min_cost2(inst3, rho)
        x4["rho_%g" % rho] = {
            "opt_cost": dp["cost"],
            "opt_misses": misses,
            "opt_P": P, "opt_Q": Q,
            "cpsat_cost": cs["cost"],
            "cpsat_status": cs["status"],
            "cpsat_agree": bool(close(dp["cost"], cs["cost"])),
            "hand_formula_opt_102_1rho_1": 102.0 * (1.0 + rho) + 1.0,
            "min_cost_sim": minc,
            "min_cost_formula_202_1rho": 202.0 * (1.0 + rho),
            "gap_min_minus_opt": minc - dp["cost"],
            "strictly_worse": minc > dp["cost"] + EPS,
        }
        print("T3 rho=%g:" % rho, x4["rho_%g" % rho])
    out["X4_t3_counterexample"] = x4

    # ---------------- X5: P4b overlap counterexample ----------------
    f, C = 0.01, 0.05
    x5 = {}
    for label, dem in (("AB", [0, 1]), ("ABA", [0, 1, 0])):
        xc = overlap_sim(dem, f, C, "canonical")
        xp = overlap_sim(dem, f, C, "prefetch")
        x5[label] = {"canonical": xc, "prefetch": xp, "gain": xc - xp,
                     "strict": xc > xp + EPS}
        print("overlap", label, x5[label])
    out["X5_overlap"] = x5

    out["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(RES, "e1_fast.json"), "w") as fp:
        json.dump(out, fp, indent=1)
    print("wrote results/e1_fast.json in %.1f s" % out["runtime_s"])


if __name__ == "__main__":
    main()
