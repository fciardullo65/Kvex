# E2 requirement 6: scalability of the decomposition (M2a) to 16/24/48
# layers. M1 joint ground truth is not feasible there (L4 C already takes
# 600s without an OPTIMAL proof), so the certified gap is the dual value
# vs the independently verified repaired primal (sim2). Research only.
#
# Per cell (n, regime) the driver records:
#   - dual lower bound best_g + full convergence record (g, maxviol, nv)
#   - solver runtimes: dual, repair, verify
#   - peak process RSS (sampler thread)
#   - pre-repair violations: maxviol/nv at the primal source iterate,
#     at the end, and peak over the run
#   - cost of the reconstructed primal before repair (raw_cost, cost only)
#     and the cost increase introduced by the repair (z_repaired - raw_cost)
#   - independently verified feasible primal z_repaired (sim2) -> certified
#     gap (z_repaired - best_g) / z_repaired
import argparse
import json
import os
import sys
import threading
import time

import psutil
import dual2
import model2
import sim2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2_scal.json")


class PeakRSS:
    def __init__(self, interval=0.5):
        self._pid = os.getpid()
        self._stop = False
        self.peak = 0
        self._th = threading.Thread(target=self._loop, args=(interval,),
                                    daemon=True)
        self._th.start()

    def _loop(self, interval):
        while not self._stop:
            try:
                rss = psutil.Process(self._pid).memory_info().rss
            except Exception:
                break
            if rss > self.peak:
                self.peak = rss
            time.sleep(interval)

    def mb(self):
        self._stop = True
        return self.peak / 1048576


def raw_cost(inst, pol, rho):
    # cost of a policy ignoring capacities (invariants hold by
    # construction of the DP subproblems); same P/Q accounting as sim2
    P = 0.0
    Q = 0.0
    for li, layer in enumerate(inst.layers):
        pol_l = pol[li]
        acc_rows = [set(layer.demand[r]) for r in range(inst.N)]
        for e in range(layer.K):
            v, p = pol_l[e]
            for r in range(inst.N):
                if e in acc_rows[r]:
                    pre_v = v[r - 1] if r > 0 else False
                    pre_p = p[r - 1] if r > 0 else False
                    if not pre_v:
                        P += layer.size
                    if not pre_v and not pre_p:
                        Q += layer.size
    return P + rho * Q


def run(n, regimes, rho, max_iter):
    inst = model2.build(n)
    n_state = sum(len(l.state) for l in inst.layers)
    n_single = sum(len(l.single) for l in inst.layers)
    out = {"info": {"n_layers": n, "N": inst.N,
                    "n_state_experts": n_state,
                    "n_single_experts": n_single,
                    "regs": {r: {"K_g": inst.reg[r]["K_g"],
                                 "K_ram": inst.reg[r]["K_ram"]}
                             for r in regimes}}}
    for reg in regimes:
        peak = PeakRSS()
        t0 = time.time()
        m = dual2.run_m2a(inst, reg, rho, variant="td", max_iter=max_iter)
        dual_rt = time.time() - t0
        # primal source: the first feasible iterate (cheapest), fallback to
        # the best-g iterate
        use_first = m["first_ok_it"] >= 0
        src = m["first_ok_subs"] if use_first else m["subs"]
        pol = dual2.policy_from_sub(inst, src)
        rec = m["record"]
        src_it = m["first_ok_it"] if use_first else m["best_it"]
        src_rec = rec[src_it] if 0 <= src_it < len(rec) else None
        t1 = time.time()
        rc = raw_cost(inst, pol, rho)
        rep = dual2.repair(inst, reg, rho, src)
        rep_rt = time.time() - t1
        e = {"best_g": m["best_g"], "best_it": m["best_it"],
             "first_ok_it": m["first_ok_it"],
             "primal_src": "first_ok" if use_first else "best",
             "iters": len(m["record"]),
             "converged": m["converged"],
             "maxviol_source": src_rec["maxviol"] if src_rec else None,
             "nv_source": src_rec["nv"] if src_rec else None,
             "maxviol_peak": max(r["maxviol"] for r in rec),
             "maxviol_end": m["maxviol"],
             "nv_end": rec[-1]["nv"],
             "dual_runtime_s": round(dual_rt, 1),
             "raw_feasible": bool(src_rec and src_rec["maxviol"] <= 1.0),
             "raw_cost": rc,
             "repair_runtime_s": round(rep_rt, 1),
             "n_evict": rep["n_evict"]}
        if rep["ok"]:
            polr = dual2.policy_from_items(inst, rep["items"])
            t2 = time.time()
            ver = sim2.verify(inst, polr, reg, rho)
            e["verify_runtime_s"] = round(time.time() - t2, 1)
            z = ver["cost"]
            e.update(z=z, P=ver["P"], Q=ver["Q"], worst=ver["worst"],
                     repair_cost_increase=z - rc,
                     gap=(z - m["best_g"]) / z)
        else:
            e.update(z=None, error="repair stuck: %s" % rep["stuck"])
        e["peak_rss_mb"] = round(peak.mb(), 0)
        out[reg] = e
        print("L%d %s g*=%.4e z=%s gap=%s evict=%d iters=%d "
              "dual=%.0fs rep=%.0fs rss=%.0fMB"
              % (n, reg, m["best_g"], e.get("z"),
                 None if e.get("gap") is None else "%.4f" % e["gap"],
                 e["n_evict"], e["iters"], e["dual_runtime_s"],
                 e["repair_runtime_s"], e["peak_rss_mb"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="16,24,48")
    ap.add_argument("--regimes", default="ABC")
    ap.add_argument("--rho", type=int, default=317)
    ap.add_argument("--maxiter", type=int, default=600)
    a = ap.parse_args()
    res = {}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
    for n in [int(x) for x in a.sizes.split(",")]:
        res["L%d" % n] = run(n, a.regimes, a.rho, a.maxiter)
        json.dump(res, open(OUT, "w"), indent=1)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
