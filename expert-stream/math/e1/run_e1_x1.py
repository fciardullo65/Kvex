# E1 X1: DP vs CP-SAT agreement on real prefixes (auto-scaled: the largest
# of 80/60/40 steps whose DP frontier stays under the cap), plus X3:
# Belady MIN reference on the full instances (from the region file).
# Writes results/e1_x1.json.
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
DP_CAP = 300000
PREFIXES = (20, 10)


def close(a, b):
    return a is not None and b is not None and abs(a - b) <= EPS * max(1.0, abs(a), abs(b))


def main():
    out = {}
    t_start = time.time()
    ta = M.make_ta()
    tb = M.make_tb()

    for name, inst in (("TA", ta), ("TB", tb)):
        rows = {}
        L_used = None
        for L in PREFIXES:
            pre = M.Instance(inst.demand[:L], inst.sizes, inst.C_V, inst.C_R,
                             "%s-prefix%d" % (name, L))
            ok = True
            for rho in (1.0, 75.0, 2500.0):
                t0 = time.time()
                dp = dp_canonical(pre, rho, cap=DP_CAP)
                dpt = time.time() - t0
                if dp is None:
                    ok = False
                    break
                t0 = time.time()
                cs = cpsat(pre, rho, canonical=True, time_limit=300.0)
                cst = time.time() - t0
                rows["rho_%g" % rho] = {
                    "dp_cost": dp["cost"],
                    "dp_states_max": dp["n_states_max"],
                    "dp_runtime_s": round(dpt, 2),
                    "cpsat_cost": cs["cost"],
                    "cpsat_status": cs["status"],
                    "cpsat_runtime_s": round(cst, 2),
                    "agree": bool(close(dp["cost"], cs["cost"])),
                }
                print(name, "prefix%d rho=%g: %s" % (L, rho, rows["rho_%g" % rho]),
                      flush=True)
            if ok:
                L_used = L
                break
        out["X1_%s" % name] = {"prefix_steps": L_used, "rows": rows}

    # X3: Belady MIN on the full instances at rho = 0 (from the region file)
    x3 = {}
    region = {}
    rf = os.path.join(RES, "e1_region.json")
    if os.path.exists(rf):
        region = json.load(open(rf))
    for name, inst in (("TA", ta), ("TB", tb)):
        min_c = belady_min(inst.demand, int(inst.C_V))
        c = {"belady_min": min_c}
        r0 = (region.get(name) or [{}])[0]
        c["cpsat_rho0"] = r0.get("cost")
        c["cpsat_status_rho0"] = r0.get("status")
        c["agree"] = bool(close(r0.get("cost"), min_c))
        x3[name] = c
        print(name, "X3 rho=0:", c)
    out["X3_belady_min_full"] = x3

    out["runtime_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(RES, "e1_x1.json"), "w") as fp:
        json.dump(out, fp, indent=1)
    print("wrote results/e1_x1.json in %.1f s" % out["runtime_s"])


if __name__ == "__main__":
    main()
