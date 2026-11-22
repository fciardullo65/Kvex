# M1 joint CP-SAT on L8 regime C with hints from the M2a repaired primal,
# to find a better feasible upper bound than the M2a repaired cost.
# Research only.
import json
import os
import sys

import cpsat2
import dual2
import model2
import sim2

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    n = 8
    regime = "C"
    rho = 317
    tlim = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
    inst = model2.build(n)
    m = dual2.run_m2a(inst, regime, rho, variant="td", max_iter=600)
    src = m["first_ok_subs"] if m["first_ok_it"] >= 0 else m["subs"]
    rep = dual2.repair(inst, regime, rho, src)
    hints_pol = None
    base_z = None
    if rep["ok"]:
        hints_pol = dual2.policy_from_items(inst, rep["items"])
        ver = sim2.verify(inst, hints_pol, regime, rho)
        base_z = ver["cost"]
    j = cpsat2.build_joint(inst, regime, rho, tlim, hints_pol)
    out = {"m2a_g": m["best_g"], "m2a_base_z": base_z,
           "m1_status": j["status"], "m1_cost": j["cost"],
           "m1_P": j.get("P"), "m1_Q": j.get("Q"),
           "m1_runtime_s": round(j["runtime_s"], 1)}
    if j["cost"] is not None and m["best_g"] is not None:
        out["gap_vs_m2b_dual"] = None  # filled by caller
    print(json.dumps(out, indent=1), flush=True)
    # save the improved policy for later use as z_ub / hints
    if j["status"] in ("OPTIMAL", "FEASIBLE") and j["states"]:
        pol = {}
        for li, layer in enumerate(inst.layers):
            pol[li] = {e: (list(v), list(p)) for e, (v, p) in j["states"][li].items()}
        json.dump({"cost": j["cost"], "policy": pol},
                  open(os.path.join(HERE, "m1_L8C_policy.json"), "w"))
        print("saved m1_L8C_policy.json", flush=True)
    json.dump(out, open(os.path.join(HERE, "m1_L8C.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
