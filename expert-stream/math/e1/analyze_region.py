# E1 X6 analysis: policy structure of the region sweep (e1_region.json).
# Per rho: (P, Q) of the optimum, lower-envelope crossovers, and how many
# accesses flip VRAM residency between adjacent rho. Plus X3: Belady MIN on
# the full instances at rho = 0. Writes results/e1_x6.json.
import json
import os
import sys

import model as M
from solvers import belady_min

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")


def main():
    region = json.load(open(os.path.join(RES, "e1_region.json")))
    out = {}
    for name in ("TA", "TB"):
        rows = region[name]
        lines = []
        for row in rows:
            lines.append((row["rho"], row["cost"], row.get("P"), row.get("Q")))
        # distinct (P, Q) lines and their envelope structure
        seen = []
        for rho, cost, P, Q in lines:
            if not any(P == p and Q == q for _, p, q in seen):
                seen.append((rho, P, Q))
        # pairwise crossovers of consecutive envelope lines
        cross = []
        for i in range(1, len(seen)):
            r0, P0, Q0 = seen[i - 1]
            r1, P1, Q1 = seen[i]
            if Q0 == Q1:
                continue
            cross.append({
                "rho_star": (P1 - P0) / (Q0 - Q1),
                "line_below": (P0, Q0), "line_above": (P1, Q1),
                "between_rho": (r0, r1),
            })
        # V-mask flips between adjacent rho (same N)
        flips = []
        for i in range(1, len(rows)):
            a, b = rows[i - 1], rows[i]
            Va, Vb = a.get("V"), b.get("V")
            if Va is None or Vb is None:
                continue
            nflip = sum(1 for x, y in zip(Va, Vb) if x != y)
            flips.append({"rho_from": a["rho"], "rho_to": b["rho"],
                          "accesses_with_V_change": nflip})
        out[name] = {
            "rows": [{"rho": r, "cost": c, "P": p, "Q": q, "status": s}
                     for r, c, p, q, s in
                     [(x["rho"], x["cost"], x.get("P"), x.get("Q"),
                       x["status"]) for x in rows]],
            "pq_lines": [{"first_rho_at_or_below": r, "P": p, "Q": q}
                         for r, p, q in seen],
            "crossovers": cross,
            "V_flips": flips,
        }
        print("%s:" % name)
        for r, c, p, q in lines:
            print("  rho=%-7g cost=%-9g P=%-7g Q=%-7g" % (r, c, p, q))
        for cr in cross:
            print("  crossover rho* = %g between %s" %
                  (cr["rho_star"], cr["between_rho"]))
        for f in flips:
            print("  V flips %g -> %g: %d accesses" %
                  (f["rho_from"], f["rho_to"], f["accesses_with_V_change"]))

    # X3: Belady MIN at rho = 0 vs the proven optimum
    x3 = {}
    for name, factory in (("TA", M.make_ta), ("TB", M.make_tb)):
        inst = factory()
        min_c = belady_min(inst.demand, int(inst.C_V))
        cost0 = region[name][0]["cost"]
        x3[name] = {"belady_min_misses": min_c, "optimal_cost_rho0": cost0,
                    "agree": int(min_c) == int(cost0)}
        print("X3 %s rho=0: belady_min=%d optimal_cost=%g agree=%s" %
              (name, min_c, cost0, x3[name]["agree"]))
    out["X3_belady_min_rho0"] = x3

    with open(os.path.join(RES, "e1_x6.json"), "w") as fp:
        json.dump(out, fp, indent=1)
    print("wrote results/e1_x6.json")


if __name__ == "__main__":
    main()
