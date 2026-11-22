# E2 driver: for each ladder size, capacity regime and rho:
#   M2a dual (time-dependent and constant prices) -> repaired primal,
#   verified independently (sim2); optional M1 joint CP-SAT (best-effort
#   OPTIMAL proof); per-layer subproblem cross-validation DP vs CP-SAT at
#   fixed prices (requirement 1: established solver, custom DP only for
#   cross-checking).
# Research only.
import argparse
import json
import os
import random
import sys

import cpsat2
import dual2
import model2
import sim2
from dp2 import LayerSub

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2.json")
SCALE = 1000  # price scaling for the integer CP-SAT cross-check


def gap(z, g):
    if z is None or g is None:
        return None
    return (z - g) / z


def m2a_pipeline(inst, regime, rho, max_iter=600):
    # returns (entries, runs) where runs[variant] is the full run_m2a
    # result (kept for M1 hints and the xcheck prices, no re-run)
    out = {}
    runs = {}
    for variant in ("td", "const"):
        m = dual2.run_m2a(inst, regime, rho, variant=variant,
                          max_iter=max_iter)
        runs[variant] = m
        # primal source: the first feasible iterate (cheapest), fallback to
        # the best-g iterate
        use_first = m["first_ok_it"] >= 0
        src = m["first_ok_subs"] if use_first else m["subs"]
        pol = dual2.policy_from_sub(inst, src)
        ver0 = None
        try:
            ver0 = sim2.verify(inst, pol, regime, rho)
        except sim2.Violation as e:
            ver0 = {"error": str(e)}
        rep = dual2.repair(inst, regime, rho, src)
        polr = dual2.policy_from_items(inst, rep["items"])
        entry = {
            "best_g": m["best_g"],
            "best_it": m["best_it"],
            "first_ok_it": m["first_ok_it"],
            "primal_src": "first_ok" if use_first else "best",
            "iters": len(m["record"]),
            "maxviol_end": m["maxviol"],
            "converged": m["converged"],
            "dual_runtime_s": round(m["runtime_s"], 2),
            "raw_feasible": "error" not in (ver0 or {}),
            "raw_cost": ver0["cost"] if ver0 and "cost" in ver0 else None,
            "n_evict": rep["n_evict"],
            "repair_ok": rep["ok"],
            "zU": m["zU"],
            "record": m["record"][::max(1, len(m["record"]) // 40)],
        }
        if rep["ok"]:
            ver = sim2.verify(inst, polr, regime, rho)
            entry.update({
                "z_repaired": ver["cost"],
                "P": ver["P"],
                "Q": ver["Q"],
                "gap": gap(ver["cost"], m["best_g"]),
                "worst": ver["worst"],
            })
        else:
            entry["error"] = "repair stuck: %s" % (rep["stuck"],)
        out[variant] = entry
    return out, runs


def m1_joint(inst, regime, rho, time_limit, hints_pol=None):
    hints = None
    if hints_pol:
        hints = {}
        for li, layer in enumerate(inst.layers):
            hints[li] = {e: (list(v), list(p))
                         for e, (v, p) in hints_pol[li].items()
                         if e in layer.state}
    return cpsat2.build_joint(inst, regime, rho, time_limit, hints)


def xcheck_layer(inst, li, lam, mu, rho, time_limit=120.0):
    # DP value vs CP-SAT per-layer subproblem at the same integer prices
    layer = inst.layers[li]
    dpv = LayerSub(layer, list(lam), list(mu), rho).value
    cp = cpsat2.subproblem(layer, lam, mu, rho, time_limit=time_limit)
    return {"dp": dpv, "cpsat": cp["value"], "status": cp["status"],
            "runtime_s": round(cp["runtime_s"], 2),
            "match": cp["value"] is not None
            and abs(dpv - cp["value"]) < 0.51}


def xcheck_synth(seed, N=24, K=30, rho=317):
    # small random instance, DP vs CP-SAT (requirement 1)
    rng = random.Random(seed)
    rows = [rng.sample(range(K), 10) for _ in range(N)]
    layer = model2.Layer(99, rows, 100, 0)
    lam = [rng.randint(0, 50) for _ in range(N)]
    mu = [rng.randint(0, 50) for _ in range(N)]
    return xcheck_layer_dummy(layer, lam, mu, rho)


def xcheck_layer_dummy(layer, lam, mu, rho):
    dpv = LayerSub(layer, list(lam), list(mu), rho).value
    cp = cpsat2.subproblem(layer, lam, mu, rho, time_limit=60.0)
    return {"dp": dpv, "cpsat": cp["value"], "status": cp["status"],
            "runtime_s": round(cp["runtime_s"], 2),
            "match": cp["value"] is not None
            and abs(dpv - cp["value"]) < 0.51}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--regimes", default="ABC")
    ap.add_argument("--rho", type=int, default=317)
    ap.add_argument("--m1", action="store_true")
    ap.add_argument("--m1-time", type=float, default=120.0)
    ap.add_argument("--xcheck", action="store_true")
    ap.add_argument("--xcheck-synth", type=int, default=0)
    ap.add_argument("--maxiter", type=int, default=600)
    a = ap.parse_args()
    res = {}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
    inst = model2.build(a.n)
    print(inst.info())
    for regime in a.regimes:
        key = "L%d_%s_%d" % (a.n, regime, a.rho)
        d = res.setdefault(key, {})
        print("==", key, flush=True)
        d["m2a"], runs = m2a_pipeline(inst, regime, a.rho, a.maxiter)
        for v in ("td", "const"):
            e = d["m2a"][v]
            print("  M2a %-5s g*=%.0f it=%d evict=%s z=%s gap=%s"
                  % (v, e["best_g"], e["iters"], e["n_evict"],
                     e.get("z_repaired"),
                     None if e.get("gap") is None else "%.4f" % e["gap"]))
        if a.m1:
            polr = None
            src = runs["td"]["first_ok_subs"]
            if src is None:
                src = runs["td"]["subs"]
            rep = dual2.repair(inst, regime, a.rho, src)
            if rep["ok"]:
                polr = dual2.policy_from_items(inst, rep["items"])
            d["m1"] = m1_joint(inst, regime, a.rho, a.m1_time, polr)
            j = d["m1"]
            print("  M1 joint %s cost=%s runtime=%.0fs"
                  % (j["status"], j["cost"], j["runtime_s"]))
        if a.xcheck:
            # at the best dual prices (scaled to integers) and at zero
            d["xcheck"] = {}
            for li, layer in enumerate(inst.layers):
                lamz = [0] * inst.N
                muz = [0] * inst.N
                d["xcheck"]["L%d_zero" % layer.layer] = xcheck_layer(
                    inst, li, lamz, muz, a.rho)
            plam, pmu = runs["td"]["prices"]
            for li, layer in enumerate(inst.layers):
                lam = [round(v * SCALE) for v in plam[layer.group]]
                mu = [round(v * SCALE) for v in pmu]
                d["xcheck"]["L%d_dual" % layer.layer] = xcheck_layer(
                    inst, li, lam, mu, a.rho)
            for k, v in d["xcheck"].items():
                print("  xcheck %s dp=%.0f cpsat=%s match=%s (%.0fs)"
                      % (k, v["dp"], v["cpsat"], v["match"], v["runtime_s"]))
        if a.xcheck_synth:
            d.setdefault("xcheck_synth", [])
            for s in range(len(d["xcheck_synth"]), a.xcheck_synth):
                r = xcheck_synth(s)
                d["xcheck_synth"].append(r)
                print("  synth seed=%d dp=%.0f cpsat=%s match=%s"
                      % (s, r["dp"], r["cpsat"], r["match"]))
        json.dump(res, open(OUT, "w"), indent=1)
        print("saved", OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
