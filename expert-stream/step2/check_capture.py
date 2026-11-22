# Step 2 capture validation (section 19, step 2 gate).
#
# Checks a capture_dump output directory:
#   1. manifest consistency (moe_predict state, row count, tap layers)
#   2. file sizes + SHA256 against the manifest
#   3. payload sanity: no NaN/Inf, token ids in range, the token chain is
#      self-consistent (sampled_id[r] == input_id[r+1], last -1)
#   4. self-consistency: the L2 norm of each captured tap equals the
#      router-input norm statistic of the same layer (both come from the
#      same forward, same tensor)
#   5. distribution comparison against the reference trace batch-002b
#      (soft: the workloads differ, this verifies the values are of the
#      same kind and scale as the reference pipeline's recorded inputs)
#
# Usage:
#   py -3 check_capture.py <capture_dir> [--expect on|off]
#                          [--ref-batch <batch-002b dir>]
#                          [--off-manifest <flag-off manifest.json>]
#                          [--out checks.json]
import hashlib
import json
import os
import sys

import numpy as np

TAP_LAYERS = [0, 12, 24, 36, 47]
N_LAYER = 48
N_STAT = 5
STAT_NAMES = ["entropy_bits", "top10_mass", "norm_router_in", "norm_routed_out", "norm_shared_out"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    capture_dir = sys.argv[1]
    expect = "on"
    ref_batch = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact\batch-002b"
    off_manifest = None
    out_path = os.path.join(capture_dir, "checks.json")
    i = 2
    while i < len(sys.argv):
        a = sys.argv[i]
        if a == "--expect":
            expect = sys.argv[i + 1]
            i += 2
        elif a == "--ref-batch":
            ref_batch = sys.argv[i + 1]
            i += 2
        elif a == "--off-manifest":
            off_manifest = sys.argv[i + 1]
            i += 2
        elif a == "--out":
            out_path = sys.argv[i + 1]
            i += 2
        else:
            print("unknown arg %s" % a)
            return 1

    errors = []
    warnings = []
    report = {"capture_dir": capture_dir, "expect": expect, "errors": errors, "warnings": warnings}

    mf_path = os.path.join(capture_dir, "manifest.json")
    if not os.path.isfile(mf_path):
        print("missing %s" % mf_path)
        return 1
    with open(mf_path) as f:
        mf = json.load(f)
    report["n_rows"] = mf["n_rows"]
    report["n_prompt_tokens"] = mf["n_prompt_tokens"]
    report["n_gen"] = mf["n_gen"]
    report["node_counts"] = mf["node_counts"]
    report["decode_tps"] = mf["decode_tps"]

    if mf["moe_predict"] != (expect == "on"):
        errors.append("moe_predict=%s but expect=%s" % (mf["moe_predict"], expect))
    if mf["n_rows"] != mf["n_prompt_tokens"] + mf["n_gen"]:
        errors.append("n_rows %d != n_prompt %d + n_gen %d" % (mf["n_rows"], mf["n_prompt_tokens"], mf["n_gen"]))
    if list(mf["tap_layers"]) != TAP_LAYERS:
        errors.append("tap_layers %s != %s" % (mf["tap_layers"], TAP_LAYERS))

    # expected files + size + SHA256
    expected = ["manifest.json"]
    if expect == "on":
        expected = ["taps.bin", "stats.bin", "token_ids.bin", "manifest.json"]
    report["files"] = {}
    for name in expected:
        p = os.path.join(capture_dir, name)
        if not os.path.isfile(p):
            errors.append("missing file %s" % name)
            continue
        size = os.path.getsize(p)
        entry = {"size": size}
        if name != "manifest.json":
            entry["sha256"] = sha256_file(p)
        report["files"][name] = entry
    for e in mf.get("files", []):
        name = e["name"]
        if name not in report["files"]:
            errors.append("manifest lists a file that is not expected: %s" % name)
            continue
        if e["size"] != report["files"][name]["size"]:
            errors.append("%s size mismatch: manifest %d != disk %d" % (name, e["size"], report["files"][name]["size"]))
        if e["sha256"] != report["files"][name].get("sha256"):
            errors.append("%s SHA256 mismatch: manifest %s != disk %s" % (name, e["sha256"], report["files"][name].get("sha256")))
    for name in report["files"]:
        if name != "manifest.json" and not any(e["name"] == name for e in mf.get("files", [])):
            errors.append("file %s is not listed in the manifest" % name)

    if expect == "on":
        n = mf["n_rows"]
        taps = np.fromfile(os.path.join(capture_dir, "taps.bin"), dtype=np.float32).reshape(n, 5, mf["n_embd"])
        stats = np.fromfile(os.path.join(capture_dir, "stats.bin"), dtype=np.float32).reshape(n, N_STAT * N_LAYER)
        ids = np.fromfile(os.path.join(capture_dir, "token_ids.bin"), dtype=np.int32).reshape(n, 2)

        # 3. payload sanity
        for name, arr in (("taps", taps), ("stats", stats)):
            nnan = int(np.isnan(arr).sum())
            ninf = int(np.isinf(arr).sum())
            if nnan or ninf:
                warnings.append("%s: %d NaN, %d Inf values" % (name, nnan, ninf))
        bad_id = int(((ids < 0) | (ids >= mf["n_vocab"])).sum()) - 1  # the last sampled is -1
        if bad_id > 0:
            errors.append("%d token ids out of [0, %d)" % (bad_id, mf["n_vocab"]))
        if ids[-1, 1] != -1:
            errors.append("last sampled_id is %d, expected -1" % ids[-1, 1])
        chain = int((ids[:-1, 1] != ids[1:, 0]).sum())
        if chain:
            errors.append("token chain broken in %d rows" % chain)
        report["id_range"] = [int(ids.min()), int(ids.max())]

        # 4. self-consistency: ||tap[r, q]||_2 vs the router-input norm stat
        max_rel = 0.0
        worst = (-1, -1)
        for q in range(5):
            l = TAP_LAYERS[q]
            ref = stats[:, 2 * N_LAYER + l]  # stat row 2 of layer l
            norm = np.sqrt((taps[:, q, :] * taps[:, q, :]).sum(axis=1, dtype=np.float64)).astype(np.float32)
            rel = np.abs(norm - ref) / np.maximum(np.abs(ref), 1e-6)
            k = int(rel.argmax())
            if rel[k] > max_rel:
                max_rel = float(rel[k])
                worst = (k, l)
        report["tap_norm_selfcheck"] = {"max_rel_diff": max_rel, "worst": {"row": worst[0], "layer": worst[1]}}
        if max_rel > 5e-4:
            errors.append("tap L2 vs router-input norm stat: max rel diff %.3g (row %d layer %d) > 5e-4" % (max_rel, *worst))

        # 5. distribution comparison against the reference trace (soft)
        dist = {}
        ref_stats = np.load(os.path.join(ref_batch, "stats.npy")).astype(np.float64)  # [R, 5, 48]
        ours = stats.astype(np.float64).reshape(n, N_STAT, N_LAYER)
        ref_mean = ref_stats.mean(axis=0)  # [5, 48]
        our_mean = ours.mean(axis=0)
        ref_std = ref_stats.std(axis=0)
        our_std = ours.std(axis=0)
        rel = np.abs(our_mean - ref_mean) / np.maximum(np.abs(ref_mean), 1e-6)
        flat = {}
        for q in range(N_STAT):
            for l in range(N_LAYER):
                flat["%s/l%d" % (STAT_NAMES[q], l)] = {
                    "our_mean": float(our_mean[q, l]), "ref_mean": float(ref_mean[q, l]),
                    "our_std": float(our_std[q, l]), "ref_std": float(ref_std[q, l]),
                    "rel_mean_diff": float(rel[q, l]),
                }
        worst5 = sorted(flat.items(), key=lambda kv: -kv[1]["rel_mean_diff"])[:5]
        n_flag = int((rel > 0.5).sum())
        dist["stats"] = {"all": flat, "worst5": {k: v for k, v in worst5},
                         "n_layers_rel_mean_diff_gt_0.5": n_flag,
                         "note": "soft check: the workloads differ (p1_tech vs the corpus); "
                                 "large differences indicate a semantic mismatch, not a workload difference"}
        # tap RMS, rows sampled every 8th (the reference taps are 2.1 GB f16)
        ref_taps = np.load(os.path.join(ref_batch, "taps.npy"), mmap_mode="r")
        ref_rms = np.array([np.sqrt((ref_taps[::8, q].astype(np.float64) ** 2).mean()) for q in range(5)])
        our_rms = np.array([np.sqrt((taps[:, q, :].astype(np.float64) ** 2).mean()) for q in range(5)])
        dist["tap_rms"] = {
            "our": [float(v) for v in our_rms], "ref": [float(v) for v in ref_rms],
            "rel_diff": [float(abs(a - b) / max(abs(b), 1e-6)) for a, b in zip(our_rms, ref_rms)],
        }
        report["distribution_vs_ref"] = dist
        if n_flag:
            warnings.append("distribution: %d of 240 (stat, layer) means differ from the reference by > 50%%" % n_flag)

    # node-count delta vs the flag-off run, when provided
    if off_manifest and os.path.isfile(off_manifest):
        with open(off_manifest) as f:
            off = json.load(f)
        d = off["node_counts"]
        o = mf["node_counts"]
        report["node_delta_vs_flag_off"] = {
            "prefill": o["prefill"] - d["prefill"],
            "decode_min": o["decode_min"] - d["decode_min"],
            "decode_max": o["decode_max"] - d["decode_max"],
            "off_decode_min": d["decode_min"], "on_decode_min": o["decode_min"],
            "off_tps": d and off["decode_tps"], "on_tps": mf["decode_tps"],
        }

    ok = not errors
    report["ok"] = ok
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1)

    print("capture: %s (%d rows, %d prompt + %d gen)" % (capture_dir, n if expect == "on" else 0,
                                                          mf["n_prompt_tokens"], mf["n_gen"]))
    if "node_delta_vs_flag_off" in report:
        nd = report["node_delta_vs_flag_off"]
        print("node delta (on - off): prefill %d  decode %d..%d   (off decode %d, on %d)" % (
            nd["prefill"], nd["decode_min"], nd["decode_max"], nd["off_decode_min"], nd["on_decode_min"]))
        print("decode tps: off %.2f  on %.2f" % (nd["off_tps"], nd["on_tps"]))
    if expect == "on":
        t = report.get("tap_norm_selfcheck", {})
        print("tap L2 self-check: max rel diff %.3g" % t.get("max_rel_diff", -1))
        d = report.get("distribution_vs_ref", {})
        if "stats" in d:
            print("distribution vs batch-002b: %d/240 stat-layer means differ by > 50%%" % d["stats"]["n_layers_rel_mean_diff_gt_0.5"])
    for w in warnings:
        print("WARNING: %s" % w)
    for e in errors:
        print("ERROR: %s" % e)
    print("RESULT: %s (details in %s)" % ("PASS" if ok else "FAIL", out_path))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
