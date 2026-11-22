# E2 smoke test: instance build, zero-price subproblem, trivial feasible
# policy verification, one synthetic DP vs CP-SAT cross-check.
import sys

import cpsat2
import model2
import sim2
from dp2 import LayerSub, S


def all_s_policy(inst):
    # every expert evicted right after its access: always feasible
    pol = {}
    for li, layer in enumerate(inst.layers):
        d = {}
        for e in range(layer.K):
            v = [False] * layer.N
            p = [False] * layer.N
            for r in layer.acc[e]:
                v[r] = True
                p[r] = True
            d[e] = (v, p)
        pol[li] = d
    return pol


def main():
    inst = model2.build(4)
    print(inst.info())
    rho = 317
    # zero prices: all experts stay in VRAM (free holding), value = first
    # access fault only
    for li, layer in enumerate(inst.layers):
        sub = LayerSub(layer, [0.0] * inst.N, [0.0] * inst.N, rho)
        exp = sum((1 + rho) * layer.size for _ in layer.state)
        ok = abs(sub.value - exp) < 1.0
        print("L%d zero-price value %.0f expect %.0f %s"
              % (layer.layer, sub.value, exp, "OK" if ok else "MISMATCH"))
        # occupancy: everything in V all the time
        if not all(sub.inV):
            print("  WARN: not all V at zero prices")
    # trivial all-S policy: feasible, cost = the exact all-S cost
    # (consecutive accesses are free, the expert is still in VRAM)
    import dual2
    pol = all_s_policy(inst)
    zU = dual2._all_s_cost(inst, rho)
    for regime in "ABC":
        v = sim2.verify(inst, pol, regime, rho)
        print("regime %s all-S: cost=%.0f zU=%.0f %s"
              % (regime, v["cost"], zU,
                 "OK" if abs(v["cost"] - zU) < 1.0 else "MISMATCH"))
    # synthetic cross-check
    r = None
    for seed in range(3):
        r = None
        import random
        rng = random.Random(seed)
        N, K = 24, 30
        rows = [rng.sample(range(K), 10) for _ in range(N)]
        layer = model2.Layer(99, rows, 100, 0)
        lam = [rng.randint(0, 50) for _ in range(N)]
        mu = [rng.randint(0, 50) for _ in range(N)]
        dpv = LayerSub(layer, lam, mu, rho).value
        cp = cpsat2.subproblem(layer, lam, mu, rho, time_limit=60.0)
        ok = cp["value"] is not None and abs(dpv - cp["value"]) < 0.51
        print("synth seed=%d dp=%.0f cpsat=%s %s (%.1fs)"
              % (seed, dpv, cp["value"],
                 "OK" if ok else "MISMATCH", cp["runtime_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
