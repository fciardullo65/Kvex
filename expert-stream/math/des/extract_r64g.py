# Extract the R64_G ground truth (anchors, curves, groups, working-set
# trajectory) into r64g.json for the DES validation. Research only.
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\AI\llama.cpp\expert-stream\matrix\results\R64_G"
OUT = os.path.join(HERE, "r64g.json")


def main():
    m = json.load(open(os.path.join(RES, "metrics.json")))
    reqs = {}
    for r in ("req1", "req2", "req3"):
        q = m["requests"][r]
        c = q["curve"]
        dts = [c[i]["t_s"] - c[i - 1]["t_s"] for i in range(1, len(c))]
        n = len(dts)
        reqs[r] = {
            "prompt_file": q["prompt_file"],
            "max_tokens": q["max_tokens"],
            "n_deltas": q["n_deltas"],
            "ttft_s": q["ttft_s"],
            "total_s": q["total_s"],
            "decode_s": q["total_s"] - q["ttft_s"],
            "mean_s_tok": (q["total_s"] - q["ttft_s"]) / max(q["n_deltas"] - 1, 1),
            "mean_tps": (q["n_deltas"] - 1) / max(q["total_s"] - q["ttft_s"], 1e-9),
            "spacing_first20": sum(dts[:20]) / min(20, n),
            "spacing_last20": sum(dts[-20:]) / min(20, n),
            "dts": dts,
        }

    # MoE cache groups from the server log
    log = open(os.path.join(RES, "server.err.log")).read()
    groups = []
    for line in log.splitlines():
        mm = re.search(r"impl:\s+(\d+) layers, (\w+):\s+(\d+) slots \((\d+\.\d+)%\)", line)
        if mm:
            groups.append({"n_layers": int(mm.group(1)), "type": mm.group(2),
                           "n_slots": int(mm.group(3)), "pct": float(mm.group(4))})
    sizes = re.findall(r"CUDA(\d) MoE cache size =\s*([\d.]+) MiB for\s*([\d.]+) MiB of host experts", log)
    dev_sizes = [{"dev": int(d), "cache_mib": float(cm), "host_mib": float(hm)}
                 for d, cm, hm in sizes]

    # working-set trajectory: net SSD->RAM load rate during the prefill
    rows = list(csv.reader(open(os.path.join(RES, "sample.csv"))))
    data = rows[1:]
    import datetime as dt
    def ts(s):
        return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")
    ws = [(ts(r[0]), float(r[2]), float(r[3]), float(r[4])) for r in data]
    # active load phase: from the post-model-load plateau to the first sample
    # at 99% of the final working set (the load tail is sparse)
    from datetime import timedelta
    t0 = ts("2026-11-17 16:18:14.693")  # req1 start
    t1 = t0 + timedelta(seconds=reqs["req1"]["ttft_s"])  # first delta
    plateau = min(w for t, w, _, _ in ws if t < t0)
    wmax = max(w for _, w, _, _ in ws)
    act0 = act1 = None
    for t, w, f, d in ws:
        if act0 is None and t >= t0 and w > plateau + 0.5:
            act0 = (t, w)
        if act0 is not None and act1 is None and w >= 0.99 * wmax:
            act1 = (t, w)
    dt_s = (act1[0] - act0[0]).total_seconds()
    net_load = (act1[1] - act0[1]) * 1e9 / max(dt_s, 1e-9)  # B/s
    # plateau-based variant: growth starts when the prefill starts
    dt_p = (act1[0] - t0).total_seconds()
    net_load_p = (act1[1] - plateau) * 1e9 / max(dt_p, 1e-9)
    disk_rows = [r for r in data if float(r[4]) > 0]

    out = {
        "row": m["row_id"],
        "moe_cache_mib": m["moe_cache_mib"],
        "evict": m["evict"],
        "requests": reqs,
        "groups": groups,
        "dev_sizes": dev_sizes,
        "ws_pre": {"plateau_gb": plateau, "max_gb": wmax,
                   "active_start": "%s" % act0[0], "active_99pct": "%s" % act1[0],
                   "span_s": dt_s, "net_load_bytes_s": net_load,
                   "net_load_plateau_based_bytes_s": net_load_p},
        "disk_counter_rows_positive": len(disk_rows),
    }
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)
    for r in ("req1", "req2", "req3"):
        q = reqs[r]
        print("%s: %s decode_s=%.2f mean=%.4f s/tok (%.2f t/s) first20=%.4f last20=%.4f"
              % (r, q["prompt_file"], q["decode_s"], q["mean_s_tok"], q["mean_tps"],
                 q["spacing_first20"], q["spacing_last20"]))
    print("prefill net SSD->RAM load (active phase): %.1f MB/s over %.0f s (%.1f -> %.1f GB)"
          % (net_load / 1e6, dt_s, act0[1], act1[1]))
    print("prefill net SSD->RAM load (plateau-based): %.1f MB/s"
          % (net_load_p / 1e6))
    print("groups:", groups)
    print("disk counter positive rows:", len(disk_rows))


if __name__ == "__main__":
    main()
