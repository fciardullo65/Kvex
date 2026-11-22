# E2 requirement 10: parametric lower envelope in rho and hardware-regime
# boundaries. Runs the exact M1 (joint CP-SAT) over the calibrated rho
# values on a fixed ladder size, records the optimal (P, Q) at each rho, and
# reports where the (P, Q) vector changes (crossover) and which capacity
# family is binding (complementary slackness from the optimal policy).
# Research only.
import argparse
import json
import os
import sys

import cpsat2
import model2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2_rho.json")


def run(n_layers, regimes, rhos):
    inst = model2.build(n_layers)
    res = {}
    for regime in regimes:
        reg = inst.reg[regime]
        K_g, K_ram = reg["K_g"], reg["K_ram"]
        rows = {}
        for rho in rhos:
            j = cpsat2.build_joint(inst, regime, rho, 300.0, hints=None)
            if j["cost"] is None:
                rows[str(rho)] = {"status": j["status"], "cost": None,
                                  "runtime_s": round(j["runtime_s"], 1)}
                continue
            # binding check from the optimal policy occupancy
            worst_v, worst_r = 0.0, 0.0
            N = inst.N
            pol = j["states"]
            vram = {g: [0.0] * N for g in inst.groups}
            ram = [0.0] * N
            sv = [l.single_row_counts() for l in inst.layers]
            for li, layer in enumerate(inst.layers):
                for e in layer.state:
                    v, p = pol[li][e]
                    for r in range(N):
                        if v[r]:
                            vram[layer.group][r] += layer.size
                        if p[r]:
                            ram[r] += layer.size
                for r in range(N):
                    vram[layer.group][r] += layer.size * sv[li][r]
                    ram[r] += layer.size * sv[li][r]
            vbind = rbind = False
            for g in inst.groups:
                for r in range(N):
                    if vram[g][r] > K_g[g] - layer.size:  # within 1 expert
                        vbind = True
                    worst_v = max(worst_v, vram[g][r] / K_g[g])
            for r in range(N):
                if ram[r] > K_ram - inst.layers[0].size:
                    rbind = True
                worst_r = max(worst_r, ram[r] / K_ram)
            rows[str(rho)] = {
                "status": j["status"], "cost": j["cost"], "P": j["P"],
                "Q": j["Q"], "runtime_s": round(j["runtime_s"], 1),
                "vram_binding": vbind, "ram_binding": rbind,
                "worst_vram": round(worst_v, 4), "worst_ram": round(worst_r, 4),
            }
            print("  rho=%-5d %-8s cost=%.0f P=%.0f Q=%.0f vbind=%s rbind=%s (%.0fs)"
                  % (rho, j["status"], j["cost"], j["P"], j["Q"],
                     vbind, rbind, j["runtime_s"]), flush=True)
        res[regime] = rows
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--regimes", default="AB")
    ap.add_argument("--rhos", default="75,317,1000,2500")
    a = ap.parse_args()
    rhos = [int(x) for x in a.rhos.split(",")]
    res = {}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
    print("== rho sweep L%d regimes=%s" % (a.n, a.regimes), flush=True)
    res["L%d" % a.n] = run(a.n, a.regimes, rhos)
    json.dump(res, open(OUT, "w"), indent=1)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
