# Time P4 (m3) on 500 rows without the profiler to estimate the full run.
import time

import numpy as np

import simulator as S


def main():
    t0 = time.time()
    exp, reqs, dom_of_row = S.load_trace()
    n_train = exp.shape[0] // 2
    z = np.load(S.os.path.join(S.HERE, "precompute.npz"))
    ctx = {"exp": exp, "reqs": reqs, "dom_of_row": dom_of_row,
           "n_train": n_train, "g_counts": z["g_counts"],
           "d_counts": z["d_counts"], "ma_preds": z["ma_preds"],
           "ma_scores": z["ma_scores"], "use_lists": S.build_use_lists(exp)}
    print("ctx ready in %.1f s" % (time.time() - t0))

    N = 500
    lo = 41892  # test region: hits are counted there
    for name, ev, prior, pf in [("P4", "m3", "global", None),
                               ("P5", "m3", "global", "ma"),
                               ("P8", "slru", None, "oracle")]:
        sim = S.Sim(name, ev, None, prior, pf, ctx)
        sim.c_ssd = 35.0
        sim.reqs = [(lo, lo + N, 0)]  # fresh cache at the slice start
        t1 = time.time()
        sim.run()
        dt = time.time() - t1
        st = sim.stats
        tot = st["hits"] + st["misses"]
        est = dt / N * exp.shape[0] / 60.0
        print("%s %d rows: %.1f s (%.0f us/row) hit=%5.1f%% "
              "-> est full run %.1f min"
              % (name, N, dt, dt * 1e6 / N,
                 100.0 * st["hits"] / max(tot, 1), est))


if __name__ == "__main__":
    main()
