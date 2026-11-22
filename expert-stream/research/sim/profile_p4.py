# Microbench + cProfile on 200 rows of P4 to locate the m3 hotspot.
import cProfile
import io
import pstats
import time

import numpy as np

import simulator as S


def main():
    t0 = time.time()
    exp, reqs, dom_of_row = S.load_trace()
    n = exp.shape[0]
    n_train = n // 2
    z = np.load(S.os.path.join(S.HERE, "precompute.npz"))
    ctx = {"exp": exp, "reqs": reqs, "dom_of_row": dom_of_row,
           "n_train": n_train, "g_counts": z["g_counts"],
           "d_counts": z["d_counts"], "ma_preds": z["ma_preds"],
           "ma_scores": z["ma_scores"], "use_lists": S.build_use_lists(exp)}
    print("ctx ready in %.1f s" % (time.time() - t0))

    # microbench of the per-op suspects
    a = np.random.rand(512)
    t1 = time.time()
    for _ in range(20000):
        float(np.quantile(a, 0.95))
    t2 = time.time()
    print("quantile(512): %.1f us" % ((t2 - t1) * 1e5 / 20000))
    m = np.zeros(512)
    idx = np.random.randint(0, 512, 10)
    t1 = time.time()
    for _ in range(20000):
        np.add.at(m, idx, 1)
    t2 = time.time()
    print("add.at(10): %.1f us" % ((t2 - t1) * 1e5 / 20000))
    t1 = time.time()
    for row in range(20000):
        x = exp[row, 5, :]
    t2 = time.time()
    print("exp[row,li,:]: %.2f us" % ((t2 - t1) * 1e2 / 20000))
    key = np.arange(20000, dtype=np.int32)
    t1 = time.time()
    for s in range(0, 20000, 7):
        int(key[s])
    t2 = time.time()
    print("int(npy scalar): %.2f us" % ((t2 - t1) * 1e2 / 2858))

    tr = []
    for (s, e, di) in reqs:
        if s >= 200:
            break
        tr.append((s, min(e, 200), di))

    for name, ev, prior in [("P1", "slru", None), ("P4", "m3", "global")]:
        sim = S.Sim(name, ev, None, prior, None, ctx)
        sim.c_ssd = 35.0
        sim.reqs = tr
        t1 = time.time()
        pr = cProfile.Profile()
        pr.enable()
        sim.run()
        pr.disable()
        dt = time.time() - t1
        print("\n=== %s 200 rows: %.1f s (%.0f us/row) ===" %
              (name, dt, dt * 1e6 / 200))
        sio = io.StringIO()
        ps = pstats.Stats(pr, stream=sio).sort_stats("tottime")
        ps.print_stats(15)
        print(sio.getvalue())


if __name__ == "__main__":
    main()
