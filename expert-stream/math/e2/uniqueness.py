# E2 requirement 9: uniqueness of the optimal (P, Q) cost vector vs the
# uniqueness of the memory-management policy. Solves M1 (exact), then re-
# solves with no-good cuts that forbid each previously found optimal policy,
# and records how many distinct optimal policies exist and whether the (P, Q)
# vector stays the same. Research only.
import argparse
import json
import os
import sys

import cpsat2
import model2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2_unique.json")


def run(n_layers, regime, rho, n_cuts):
    inst = model2.build(n_layers)
    j = cpsat2.build_joint(inst, regime, rho, 300.0, hints=None, nogood=None)
    if j["cost"] is None:
        return {"status": j["status"], "cost": None}
    z = j["cost"]
    P0, Q0 = j["P"], j["Q"]
    pols = [j["states"]]
    pq = {(P0, Q0)}
    same_pq = 0
    for k in range(n_cuts):
        j = cpsat2.build_joint(inst, regime, rho, 300.0, hints=None,
                               nogood=pols[-1])
        if j["cost"] is None or j["cost"] > z + 0.5:
            print("  cut %d: %s cost=%s (stopped)"
                  % (k + 1, j["status"], j["cost"]), flush=True)
            break
        same = (abs(j["P"] - P0) < 0.5 and abs(j["Q"] - Q0) < 0.5)
        if same:
            same_pq += 1
        pq.add((j["P"], j["Q"]))
        pols.append(j["states"])
        print("  cut %d: %s cost=%.0f P=%.0f Q=%.0f samePQ=%s"
              % (k + 1, j["status"], j["cost"], j["P"], j["Q"], same),
              flush=True)
    return {"status": j["status"], "z": z, "P": P0, "Q": Q0,
            "n_distinct_pq": len(pq), "n_policies_found": len(pols),
            "same_pq_repeats": same_pq,
            "pq_set": [[p, q] for (p, q) in pq]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--regime", default="B")
    ap.add_argument("--rho", type=int, default=317)
    ap.add_argument("--cuts", type=int, default=4)
    a = ap.parse_args()
    res = {}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
    key = "L%d_%s_%d" % (a.n, a.regime, a.rho)
    print("== uniqueness", key, flush=True)
    res[key] = run(a.n, a.regime, a.rho, a.cuts)
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res[key], indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
