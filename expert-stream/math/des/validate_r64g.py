# E0: DES performance-model validation against the R64_G anchors. Research only.
#
# Model (production SLRU port, S2 off; fill path = per-layer D2H of the router
# ids + full sync + plan + merged H2D DMAs, src/llama-moe-cache.cpp copy()):
#
#   repeat request (host resident):  T_t = C + M_t / bw
#   novel request (misses partly fault): T_t = C + M_t / bw + F_t / c_ssd
#
# M_t from the SLRU port, independent of (C, bw). c_ssd = measured prefill
# fault-in rate; q_max = (expert file - working-set plateau) / expert file,
# the measured non-resident expert-page fraction.
#
# Identifiability (two anchors, three unknowns (C, bw, q)):
#   warm anchor (req2 mean):    C + M2/bw = b
#   cold anchor (req1 first20): a - C - M1/bw = q(bw) * M1 / c_ssd
# -> one-parameter family; the pooled cold slope (A1+B) gives the hard lower
#    bound 1/bw <= s_hat (fault dilution >= 0); q(bw) is monotone and the
#    bound q <= q_max cuts it only if q_inf > q_max. Point estimate at bw_lo.
import json
import os

import numpy as np

from des_core import DES, load_trace

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.join(r"D:\AI\llama.cpp", "expert-stream", "research", "data",
                  "traces", "compact", "batch-002b")
OUT_DIR = os.path.join(os.path.dirname(HERE), "results")

A = (70719, 71003)  # 284 rows p01-doc-grounded-qa: req1 (cold) / req2 (warm) analog
B = (58027, 58593)  # 566 rows p10-rfc-summarise: req3 analog (runs after A2)

N_R1 = 254  # req1/req2 window (255 tokens -> 254 spacings)
N_R3 = 509  # req3 window (510 tokens -> 509 spacings)
W_F20 = (1, 21)     # first-20 spacings -> tokens 2..21
W_R1 = (1, N_R1 + 1)
W_R3 = (1, N_R3 + 1)
W_L20 = (N_R1 - 19, N_R1 + 1)  # last-20 spacings -> tokens 236..255

EXPERT_GB = 59.52  # 56762.5 MiB host experts (group table sum)


def run_sequence(exp, slot_scale=1.0):
    d = DES(1e10, 0.04, slot_scale=slot_scale)
    return d.run_rows(exp, *A), d.run_rows(exp, *A), d.run_rows(exp, *B)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    s2 = float(resid @ resid) / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), float(np.sqrt(s2))


def analyze(m1, m2, m3, a, b, t1, t3, c_ssd, q_max):
    M1 = float(np.mean(m1[W_F20[0]:W_F20[1]]))   # cold first-20 miss bytes
    M2 = float(np.mean(m2[W_R1[0]:W_R1[1]]))     # warm (repeat) miss bytes
    M3 = float(np.mean(m3[W_R3[0]:W_R3[1]]))     # novel (B) miss bytes
    M1w = float(np.mean(m1[W_R1[0]:W_R1[1]]))    # req1 analog full-window miss

    # pooled cold slope: T = a_w + s*M + a_B*1_B on A1 (tok 2..255) + B
    # s_hat = 1/bw + p_bar/c_ssd, p_bar >= 0  ->  bw >= 1/s_hat
    mc = np.concatenate([m1[W_R1[0]:W_R1[1]], m3[W_R3[0]:W_R3[1]]]).astype(np.float64)
    tc = np.concatenate([t1, t3])
    gB = np.concatenate([np.zeros(len(t1)), np.ones(len(t3))])
    cc_beta, cc_se, cold_resid_std = ols(np.column_stack([np.ones_like(mc), mc, gB]), tc)
    s_hat, se_s = float(cc_beta[1]), float(cc_se[1])
    bw_lo = 1.0 / s_hat

    def q_of(bw):
        return (a - (b - M2 / bw) - M1 / bw) * c_ssd / M1

    def C_of(bw):
        return b - M2 / bw

    q_lo, q_inf = q_of(bw_lo), (a - b) * c_ssd / M1
    bw_max_q = None
    if q_lo >= q_max:
        bw_max_q = bw_lo  # band empty
    elif q_inf > q_max:
        lo, hi = bw_lo, 1e6
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if q_of(mid) < q_max:
                lo = mid
            else:
                hi = mid
        bw_max_q = 0.5 * (lo + hi)
    lo_b = max(bw_lo, 3e9)
    hi_b = min(25e9, bw_max_q) if bw_max_q else 25e9
    in_band = lo_b <= hi_b and q_of(lo_b) >= 0

    # point estimate at the data-driven lower bound
    bw0, C0, q0 = bw_lo, C_of(bw_lo), q_of(bw_lo)

    out = {
        "M1_MiB": M1 / 2 ** 20, "M2_MiB": M2 / 2 ** 20,
        "M3_MiB": M3 / 2 ** 20, "M1w_MiB": M1w / 2 ** 20,
        "cold_slope": {"s_hat_s_B": s_hat, "se_s_B": se_s,
                       "bw_lower_GB_s": bw_lo / 1e9,
                       "se_bw_lower_GB_s": se_s / s_hat ** 2 / 1e9,
                       "n_tok": len(mc), "resid_std_ms": cold_resid_std * 1e3},
        "band": {"bw_GB_s": [lo_b / 1e9, hi_b / 1e9],
                 "C_ms": [C_of(lo_b) * 1e3, C_of(hi_b) * 1e3],
                 "q_pct": [q_of(lo_b) * 100, q_of(hi_b) * 100],
                 "q_inf_pct": q_inf * 100, "in_band": bool(in_band)},
        "point": {"bw_GB_s": bw0 / 1e9, "C_ms": C0 * 1e3, "q_pct": q0 * 100},
        # out-of-sample predictions at the point estimate (band range noted)
        "p2_warm_ms": (C0 + M2 / bw0) * 1e3,  # = b by construction
        "p3_warm_ms": (C0 + M3 / bw0) * 1e3,
        "p3_hi_ms": (C_of(hi_b) + M3 / hi_b + q_of(hi_b) * M3 / c_ssd) * 1e3,
        "p1_warm_ms": (C0 + M1w / bw0) * 1e3,
        "p1l_warm_ms": (C0 + float(np.mean(m1[W_L20[0]:W_L20[1]])) / bw0) * 1e3,
        "fault_pen_max_ms": q_max * M1w / c_ssd * 1e3,
    }
    # fault margin: measured minus the warm model (point estimate)
    margin = t1 - (C0 + m1[W_R1[0]:W_R1[1]] / bw0)
    out["margin"] = {
        "mean_ms": float(np.mean(margin)) * 1e3,
        "first20_ms": float(np.mean(margin[:20])) * 1e3,
        "last20_ms": float(np.mean(margin[-20:])) * 1e3,
        "implied_q_mean_pct": float(np.mean(margin)) * c_ssd / M1w * 100,
        "bins20_ms": [round(float(np.mean(margin[i:i + 20])) * 1e3, 1)
                      for i in range(0, 254, 20)],
        "profile_ms": [round(float(x) * 1e3, 1) for x in margin[:100]],
    }
    return out


def main():
    gt = json.load(open(os.path.join(HERE, "r64g.json")))
    R = gt["requests"]
    c_ssd = gt["ws_pre"]["net_load_bytes_s"]
    a = R["req1"]["spacing_first20"]
    b = R["req2"]["mean_s_tok"]
    t_r1, t_r1l = R["req1"]["mean_s_tok"], R["req1"]["spacing_last20"]
    t_r3 = R["req3"]["mean_s_tok"]
    t1 = np.array(R["req1"]["dts"])[:N_R1]
    t3 = np.array(R["req3"]["dts"])[:N_R3]

    W = gt["ws_pre"]["max_gb"]
    q_max = max(0.0, (EXPERT_GB - W) / EXPERT_GB)

    exp, _ = load_trace(TR)
    res = {}
    for s in (1.0, 0.9, 1.1):
        r1, r2, r3 = run_sequence(exp, slot_scale=s)
        res[s] = analyze(r1["mcb"], r2["mcb"], r3["mcb"], a, b, t1, t3,
                         c_ssd, q_max)
        res[s]["slru"] = {k: {kk: r[kk] for kk in ("hits", "misses", "evictions")}
                          for k, r in (("A1", r1), ("A2", r2), ("B", r3))}
    z = res[1.0]

    # gates (envelope form: the two-regime model claims the measured time is
    # inside [warm, warm + fault bound] with a physical fault fraction)
    def implied_q3(r):
        return max(0.0, (t_r3 - r["p3_warm_ms"] / 1e3) * c_ssd / (r["M3_MiB"] * 2 ** 20))

    gates = {
        "G1_band_physical": z["band"]["in_band"]
        and 30.0 <= z["band"]["C_ms"][0] and z["band"]["C_ms"][1] <= 80.0,
        "G2_req3_envelope": (z["p3_warm_ms"] <= t_r3 * 1e3 <= z["p3_hi_ms"])
        and implied_q3(z) <= q_max + 1e-9,
        "G3_req1_envelope": (z["p1_warm_ms"] <= t_r1 * 1e3 <= z["p1_warm_ms"] + z["fault_pen_max_ms"])
        and 0 <= z["margin"]["implied_q_mean_pct"] / 100 <= q_max,
        "G4_cold_q_within_qmax": 0 <= z["point"]["q_pct"] / 100 <= q_max + 1e-9,
    }
    # G5 sensitivity: slot +-10% keeps both envelopes
    for s in (0.9, 1.1):
        r = res[s]
        gates["G5_sensitivity_slots_%s" % s] = (
            r["p3_warm_ms"] <= t_r3 * 1e3 <= r["p3_hi_ms"]
            and implied_q3(r) <= q_max + 1e-9
            and r["p1_warm_ms"] <= t_r1 * 1e3 <= r["p1_warm_ms"] + r["fault_pen_max_ms"]
            and 0 <= r["margin"]["implied_q_mean_pct"] / 100 <= q_max)
    for k in gates:
        gates[k] = bool(gates[k])

    out = {
        "anchors": {"a_first20_s": a, "b_req2_s": b},
        "targets_s": {"req1_mean": t_r1, "req1_last20": t_r1l,
                      "req2_mean": b, "req3_mean": t_r3},
        "c_ssd_B_s": c_ssd, "q_max_pct": q_max * 100, "ws_max_gb": W,
        "diagnostics": {
            "req3_warm_only_rel_pct": (z["p3_warm_ms"] - t_r3 * 1e3) / (t_r3 * 1e3) * 100,
            "req3_implied_q_pct": implied_q3(z) * 100,
            "req1_warm_only_rel_pct": (z["p1_warm_ms"] - t_r1 * 1e3) / (t_r1 * 1e3) * 100,
            "req1l_warm_only_rel_pct": (z["p1l_warm_ms"] - t_r1l * 1e3) / (t_r1l * 1e3) * 100,
        },
        "results": {str(k): v for k, v in res.items()},
        "gates": gates,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(OUT_DIR, "e0_fit.json"), "w"), indent=1)

    print("== E0 DES validation (two-regime, solution band) ==")
    print("c_ssd = %.1f MB/s  q_max = %.2f%%  W = %.1f GB" % (c_ssd / 1e6, q_max * 100, W))
    for s in (1.0, 0.9, 1.1):
        r = res[s]
        print("-- slot_scale %.1f --" % s)
        print("  miss bytes: M1=%.0f M2=%.0f M3=%.0f M1w=%.0f MiB/tok"
              % (r["M1_MiB"], r["M2_MiB"], r["M3_MiB"], r["M1w_MiB"]))
        cs = r["cold_slope"]
        print("  cold slope: bw >= %.2f GB/s (SE %.2f)  resid %.1f ms  (n=%d)"
              % (cs["bw_lower_GB_s"], cs["se_bw_lower_GB_s"],
                 cs["resid_std_ms"], cs["n_tok"]))
        bd = r["band"]
        print("  band: bw [%.2f, %.2f] GB/s  C [%.1f, %.1f] ms  q [%.2f, %.2f]%%  q_inf %.2f%%"
              % (bd["bw_GB_s"][0], bd["bw_GB_s"][1], bd["C_ms"][0], bd["C_ms"][1],
                 bd["q_pct"][0], bd["q_pct"][1], bd["q_inf_pct"]))
        pt = r["point"]
        print("  point: bw=%.2f GB/s  C=%.1f ms  q=%.2f%%" % (pt["bw_GB_s"], pt["C_ms"], pt["q_pct"]))
        print("  preds: req2 warm %.1f (meas %.1f)  req3 warm [%.1f, %.1f] (meas %.1f)  "
              "req1 warm %.1f + fault [0, %.1f] (meas %.1f)  req1 l20 warm %.1f (meas %.1f) ms"
              % (r["p2_warm_ms"], b * 1e3, r["p3_warm_ms"], r["p3_hi_ms"], t_r3 * 1e3,
                 r["p1_warm_ms"], r["fault_pen_max_ms"], t_r1 * 1e3,
                 r["p1l_warm_ms"], t_r1l * 1e3))
        m = r["margin"]
        print("  margin (meas - warm): mean %+.1f  first20 %+.1f  last20 %+.1f ms  "
              "implied q %.2f%%" % (m["mean_ms"], m["first20_ms"], m["last20_ms"],
                                    m["implied_q_mean_pct"]))
        print("  margin bins (20 tok): " + " ".join("%.0f" % x for x in m["bins20_ms"]))
    print("gates:")
    for k, v in gates.items():
        print("  %-34s %s" % (k, "PASS" if v else "FAIL"))
    print("wrote", os.path.join(OUT_DIR, "e0_fit.json"))


if __name__ == "__main__":
    main()
