# E1 main driver: TA/TB region sweep (CP-SAT exact + DP where feasible),
# solver agreement (X1), Belady P5 on TA (X3), policy-change / crossover
# analysis. The small-instance checks (X2 three-way, X4 counterexample,
# X5 overlap) live in run_e1_fast.py / results/e1_fast.json.
# Run with the kvmath venv (ortools).
import json
import os
import sys
import time

import model as M
from solvers import dp_canonical, belady_min
from cpsat import cpsat

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
EPS = 1e-9
DP_CAP = 200000


def close(a, b):
    return a is not None and b is not None and abs(a - b) <= EPS * max(1.0, abs(a), abs(b))


def main():
    t_start = time.time()
    out = {"instances": {}, "region": {}}

    ta = M.make_ta()
    tb = M.make_tb()
    for inst in (ta, tb):
        out["instances"][inst.name] = {
            "N": inst.N, "K": inst.K, "C_V": inst.C_V, "C_R": inst.C_R,
            "tokens": inst.N // 10,
            "union_capacity_ge_K": (inst.C_V + inst.C_R) >= inst.K,
            "note": "N = 640 layer accesses = 64 tokens x 10 experts",
        }
    print("instances:", {k: (v["K"], v["N"]) for k, v in out["instances"].items()})

    for name, inst in (("TA", ta), ("TB", tb)):
        region = []
        tl = 900.0 if name == "TA" else 300.0
        prev_states = None
        for rho in M.RHO_SWEEP:
            row = {"rho": rho}
            t0 = time.time()
            cs = cpsat(inst, rho, canonical=True, time_limit=tl,
                       hints_states=prev_states)
            row["cpsat_runtime_s"] = round(time.time() - t0, 3)
            row["cpsat_status"] = cs["status"]
            row["cpsat_cost"] = cs["cost"]
            row["cpsat_bound"] = cs["bound"]
            if cs["cost"] is not None:
                row["cpsat_gap"] = cs["cost"] - cs["bound"]
            if cs["states"]:
                row["cpsat_P"] = cs["P"]
                row["cpsat_Q"] = cs["Q"]
                row["cpsat_V"] = [s[0] for s in cs["states"]]
                prev_states = cs["states"]
            region.append(row)
            print("%s rho=%-7g cpsat=%s status=%s gap=%s (%.1fs)" % (
                name, rho, cs["cost"], cs["status"], row.get("cpsat_gap"),
                row["cpsat_runtime_s"]))
        out["region"][name] = region
        changes = []
        for i in range(1, len(region)):
            a, b = region[i - 1], region[i]
            Va = a.get("cpsat_V")
            Vb = b.get("cpsat_V")
            if Va is None or Vb is None or len(Va) != len(Vb):
                continue
            dV = sum(1 for t in range(inst.N) if Va[t] != Vb[t])
            changes.append({"rho_from": region[i - 1]["rho"],
                            "rho_to": b["rho"], "accesses_with_V_change": dV})
        out["region"][name + "_changes"] = changes
        rows = []
        for row in region:
            P, Q = row.get("cpsat_P"), row.get("cpsat_Q")
            if P is None:
                continue
            rows.append((row["rho"], P, Q))
        cross = []
        for i in range(1, len(rows)):
            r0, P0, Q0 = rows[i - 1]
            r1, P1, Q1 = rows[i]
            if Q0 == Q1:
                continue
            cross.append({"between_rho": [r0, r1],
                          "rho_star": (P1 - P0) / (Q0 - Q1),
                          "P0": P0, "Q0": Q0, "P1": P1, "Q1": Q1})
        out["region"][name + "_crossover"] = cross

    # X1: DP vs CP-SAT agreement on 160-step (16-token) real prefixes
    # (the full 640-step DP exceeds the state cap; the prefix keeps the same
    # K and capacities)
    checks = {}
    for name, inst in (("TA", ta), ("TB", tb)):
        pre = M.Instance(inst.demand[:160], inst.sizes, inst.C_V, inst.C_R,
                         name + "-prefix160")
        rows = {}
        for rho in (1.0, 75.0, 2500.0):
            t0 = time.time()
            dp = dp_canonical(pre, rho, cap=DP_CAP)
            dpt = time.time() - t0
            t0 = time.time()
            cs = cpsat(pre, rho, canonical=True, time_limit=300.0)
            cst = time.time() - t0
            rows["rho_%g" % rho] = {
                "dp_cost": dp["cost"] if dp else None,
                "dp_states_max": dp["n_states_max"] if dp else None,
                "dp_runtime_s": round(dpt, 2),
                "cpsat_cost": cs["cost"],
                "cpsat_status": cs["status"],
                "cpsat_runtime_s": round(cst, 2),
                "agree": bool(dp is not None and close(dp["cost"], cs["cost"])),
            }
            print(name, "prefix160 rho=%g:" % rho, rows["rho_%g" % rho])
        checks["X1_dp_vs_cpsat_%s_prefix160" % name] = rows

    # X3: P5 Belady MIN at rho = 0 (fetch-free limit; unit sizes on both
    # real instances -> tiers collapse to a single tier of capacity C_V)
    for name, inst in (("TA", ta), ("TB", tb)):
        r0 = out["region"][name][0]  # rho = 0 row from the sweep
        min_c = belady_min(inst.demand, int(inst.C_V))
        c = {
            "cpsat": r0.get("cpsat_cost"),
            "cpsat_status": r0.get("cpsat_status"),
            "belady_min": min_c,
            "agree": bool(close(r0.get("cpsat_cost"), min_c)),
        }
        checks["X3_belady_min_%s_rho0" % name] = c
        print(name, "X3 rho=0:", c)
    out["checks"] = checks

    out["total_runtime_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(RES, "e1_results.json"), "w") as fp:
        json.dump(out, fp, indent=1, default=str)
    print("wrote results/e1_results.json, total %.1f s" % out["total_runtime_s"])


if __name__ == "__main__":
    main()
