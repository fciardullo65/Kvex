# E1 region sweep (CP-SAT only): TA/TB, rho in RHO_SWEEP, hints from the
# previous rho. Writes results/e1_region.json.
import json
import os
import sys
import time

import model as M
from cpsat import cpsat

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")


def main():
    ta = M.make_ta()
    tb = M.make_tb()
    out = {}
    t_start = time.time()
    for name, inst, tl in (("TB", tb, 300.0), ("TA", ta, 900.0)):
        region = []
        prev_states = None
        for rho in M.RHO_SWEEP:
            t0 = time.time()
            cs = cpsat(inst, rho, canonical=True, time_limit=tl,
                       hints_states=prev_states)
            row = {
                "rho": rho,
                "status": cs["status"],
                "cost": cs["cost"],
                "bound": cs["bound"],
                "runtime_s": round(time.time() - t0, 2),
            }
            if cs["cost"] is not None:
                row["gap"] = cs["cost"] - cs["bound"]
            if cs["states"]:
                row["P"] = cs["P"]
                row["Q"] = cs["Q"]
                row["V"] = [s[0] for s in cs["states"]]
                prev_states = cs["states"]
            region.append(row)
            out[name] = region
            with open(os.path.join(RES, "e1_region.json"), "w") as fp:
                json.dump(out, fp, indent=1, default=str)
            print("%s rho=%-7g status=%s cost=%s bound=%s (%.1f s)" % (
                name, rho, cs["status"], cs["cost"], cs["bound"],
                time.time() - t0), flush=True)
    out["total_runtime_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(RES, "e1_region.json"), "w") as fp:
        json.dump(out, fp, indent=1, default=str)
    print("wrote results/e1_region.json in %.1f s" % out["total_runtime_s"])


if __name__ == "__main__":
    main()
