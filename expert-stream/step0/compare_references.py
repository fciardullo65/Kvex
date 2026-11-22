"""Compare the recorded step 0 baseline references (section 20.2).

Reads references/{s2,upstream}/<run>/manifest.json + pos_*.bin and writes
references/comparison.json and references/comparison.txt:

- determinism:    warm vs warm_rerun, per baseline (per-position sha256)
- internal (S2):  greedy vs warm (the warm run is teacher-forced with the
                  greedy sequence, so the logits must match)
- cross-baseline: upstream/warm vs s2/warm (full logits: max/mean abs diff,
                  argmax agreement)

Usage: py -3 compare_references.py <references_dir> <n_gen>
"""
import json
import os
import sys


def load_manifest(run_dir):
    with open(os.path.join(run_dir, "manifest.json")) as f:
        return json.load(f)


def load_positions(run_dir, n_pos, n_vocab):
    """yield (pos, vector) pairs; the vector is numpy or array('f')"""
    import array
    for i in range(n_pos):
        p = os.path.join(run_dir, "pos_%06d.bin" % i)
        if not os.path.exists(p):
            raise RuntimeError("missing %s" % p)
        with open(p, "rb") as f:
            raw = f.read()
        if len(raw) != n_vocab * 4:
            raise RuntimeError("bad size in %s: %d" % (p, len(raw)))
        if HAS_NP:
            import numpy as np
            yield i, np.frombuffer(raw, dtype="<f4")
        else:
            a = array.array("f")
            a.frombytes(raw)
            yield i, a


def compare_runs(ref, a_name, b_name, n_pos, n_vocab, full=True):
    """compare two runs; returns a dict with sha lists + optional logit stats"""
    da = os.path.join(ref, a_name)
    db = os.path.join(ref, b_name)
    ma = load_manifest(da)
    mb = load_manifest(db)

    out = {
        "a": a_name,
        "b": b_name,
        "a_sha256_all": ma["sha256_all"],
        "b_sha256_all": mb["sha256_all"],
        "a_ttft_ms": ma.get("ttft_ms"),
        "a_decode_tps": ma.get("decode_tps"),
        "b_ttft_ms": mb.get("ttft_ms"),
        "b_decode_tps": mb.get("decode_tps"),
        "a_token_seq_sha256": ma.get("token_seq_sha256"),
        "b_token_seq_sha256": mb.get("token_seq_sha256"),
    }

    pa = [p["sha256"] for p in ma["positions"]]
    pb = [p["sha256"] for p in mb["positions"]]
    out["sha_identical"] = pa == pb
    out["n_sha_mismatch"] = sum(1 for x, y in zip(pa, pb) if x != y)

    if not full:
        return out

    max_d = 0.0
    sum_d = 0.0
    n_argmax_ok = 0
    worst = None
    for i, (va, vb) in zip(
            load_positions(da, n_pos, n_vocab), load_positions(db, n_pos, n_vocab)):
        if HAS_NP:
            d = float((va - vb).max()) if len(va) else 0.0
            s = float(abs(va - vb).sum())
            ia = int(va.argmax())
            ib = int(vb.argmax())
        else:
            dd = [abs(x - y) for x, y in zip(va, vb)]
            d = max(dd)
            s = sum(dd)
            ia = max(range(len(va)), key=lambda j: va[j])
            ib = max(range(len(vb)), key=lambda j: vb[j])
        if d > max_d:
            max_d = d
            worst = (i, ia, ib, va[ia], vb[ib])
        sum_d += s
        n_argmax_ok += (ia == ib)

    out["max_abs_logit_diff"] = max_d
    out["mean_abs_logit_diff"] = sum_d / (n_pos * n_vocab) if n_pos else 0.0
    out["argmax_agreement"] = n_argmax_ok / n_pos if n_pos else 0.0
    if worst and max_d > 0:
        out["worst_pos"] = {
            "pos": worst[0],
            "a_argmax": worst[1], "b_argmax": worst[2],
            "a_logit": worst[3], "b_logit": worst[4],
        }
    return out


def main():
    global HAS_NP
    try:
        import numpy  # noqa: F401
        HAS_NP = True
    except ImportError:
        HAS_NP = False

    ref = sys.argv[1] if len(sys.argv) > 1 else "references"
    n_gen = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n_pos = n_gen + 1

    runs = {}
    for b in ("s2", "upstream"):
        for r in ("greedy", "cold", "warm", "warm_rerun"):
            d = os.path.join(ref, b, r)
            if os.path.exists(os.path.join(d, "manifest.json")):
                m = load_manifest(d)
                runs["%s/%s" % (b, r)] = {
                    "ttft_ms": m.get("ttft_ms"),
                    "decode_tps": m.get("decode_tps"),
                    "sha256_all": m["sha256_all"],
                    "mode": m.get("mode"),
                    "n_vocab": m.get("n_vocab"),
                }

    n_vocab = None
    for v in runs.values():
        if v.get("n_vocab"):
            n_vocab = v["n_vocab"]
            break
    if n_vocab is None:
        print("compare: no completed runs found")
        return 1

    cmp = {"runs": runs, "n_gen": n_gen, "n_vocab": n_vocab, "numpy": HAS_NP}
    lines = []
    lines.append("step 0 baseline comparison (n_gen=%d, n_vocab=%d, numpy=%s)"
                 % (n_gen, n_vocab, HAS_NP))
    lines.append("")
    lines.append("performance (warm = after in-process warmup, cold = evicted page cache):")
    for k in sorted(runs):
        v = runs[k]
        lines.append("  %-18s ttft=%9.1f ms  decode=%7.2f t/s  sha=%s"
                     % (k, v["ttft_ms"] or 0.0, v["decode_tps"] or 0.0,
                        (v["sha256_all"] or "")[:16]))
    lines.append("")

    # determinism: warm vs warm_rerun, per baseline
    for b in ("s2", "upstream"):
        a, c = "%s/warm" % b, "%s/warm_rerun" % b
        if a in runs and c in runs:
            r = compare_runs(ref, a, c, n_pos, n_vocab, full=True)
            cmp["determinism_%s" % b] = r
            lines.append("determinism %s: %s (%d positions, max_abs_diff=%g)"
                         % (a, "IDENTICAL" if r["sha_identical"] else "DIFFER",
                            n_pos, r.get("max_abs_logit_diff", 0.0)))
        else:
            lines.append("determinism %s: skipped (missing run)" % a)
    lines.append("")

    # internal S2 check: greedy vs warm (same input sequence)
    if "s2/greedy" in runs and "s2/warm" in runs:
        r = compare_runs(ref, "s2/greedy", "s2/warm", n_pos, n_vocab, full=True)
        cmp["internal_s2_greedy_vs_warm"] = r
        lines.append("internal s2 (greedy vs warm, same input): %s (max_abs_diff=%g)"
                     % ("IDENTICAL" if r["sha_identical"] else "DIFFER",
                        r.get("max_abs_logit_diff", 0.0)))
        lines.append("")

    # cross-baseline: upstream/warm vs s2/warm
    if "upstream/warm" in runs and "s2/warm" in runs:
        r = compare_runs(ref, "upstream/warm", "s2/warm", n_pos, n_vocab, full=True)
        cmp["cross_upstream_vs_s2"] = r
        lines.append("cross-baseline upstream/warm vs s2/warm:")
        lines.append("  sha_identical:        %s (%d positions differ)"
                     % (r["sha_identical"], r["n_sha_mismatch"]))
        lines.append("  max_abs_logit_diff:   %g" % r["max_abs_logit_diff"])
        lines.append("  mean_abs_logit_diff:  %g" % r["mean_abs_logit_diff"])
        lines.append("  argmax agreement:     %.3f%%" % (100.0 * r["argmax_agreement"]))
        if r.get("worst_pos"):
            w = r["worst_pos"]
            lines.append("  worst: pos=%d a_tok=%d b_tok=%d a_logit=%g b_logit=%g"
                         % (w["pos"], w["a_argmax"], w["b_argmax"],
                            w["a_logit"], w["b_logit"]))
    else:
        lines.append("cross-baseline: skipped (missing warm run)")

    with open(os.path.join(ref, "comparison.json"), "w") as f:
        json.dump(cmp, f, indent=2)
    with open(os.path.join(ref, "comparison.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
