#!/usr/bin/env python3
#
# check_20_6.py - section 20.6 numerical-correctness check (step 4)
#
# Compares two step4_dump run directories: the baseline (flag off) and the
# streaming run. Stdlib only (no numpy): the logits are streamed row by row
# as raw F32 bytes.
#
# Row convention (see step4_dump.cpp): row r is the forward that consumes
# token r; the logits of row r predict token r+1.
#
# Checks:
#   1. config identity from the two manifests (model, n_vocab, n_rows,
#      prompt, n_gen, warmup) - a mismatch aborts the comparison;
#   2. teacher-forced input chain: the input_id of every row must be the
#      same in both runs (from the first divergence the rows compare
#      different contexts);
#   3. logits per row: byte-identical (bit-exact) or not; for the
#      non-identical rows, every --row-stride rows, the max absolute
#      difference and the cosine similarity;
#   4. the longest BIT-IDENTICAL suffix (the acceptance of the all-
#      resident path: once the expert window is filled, the rows are
#      bit-identical to the baseline);
#   5. generated-token agreement (argmax chain identity, first
#      divergence, agreement ratio);
#   6. NaN scan: any measured row with a NaN logit fails the check
#      (the metrics above skip NaN, so without it they could pass
#      vacuously).
#
# Usage:
#   py -3 check_20_6.py --base <off-dir> --test <on-dir>
#        [--expect-bit-suffix N] [--max-abs F] [--min-cosine F]
#        [--row-stride N] [--allow-token-divergence] [--out FILE]
#
# Exit code: 0 all criteria pass, 1 otherwise.
#
# The criteria flags are the section 20.6 acceptance knobs:
#   --expect-bit-suffix N : the longest bit-identical suffix must be >= N
#                           (0 = report only). The all-resident run expects
#                           N = n_gen (the window fills over the prefix).
#   --max-abs F           : max abs logit diff over the measured non-
#                           identical rows <= F (inf = report only).
#   --min-cosine F        : per-row cosine of the measured non-identical
#                           rows >= F (0 = report only).
#   --allow-token-divergence : the token chain may diverge (the mixed
#                           run); without the flag the chain must be
#                           identical (the all-resident run).

import argparse
import json
import math
import os
import struct
import sys

FLOAT = struct.Struct("<f")
INT32 = struct.Struct("<i")


def read_manifest(run_dir):
    path = os.path.join(run_dir, "manifest.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def config_identity(base, test):
    # the fields that must be identical for the rows to be comparable
    fields = [
        ("n_vocab", lambda m: m.get("n_vocab")),
        ("n_rows", lambda m: m.get("n_rows")),
        ("n_prompt_tokens", lambda m: m.get("n_prompt_tokens")),
        ("n_gen", lambda m: m.get("n_gen")),
        ("warmup", lambda m: m.get("warmup")),
        ("model", lambda m: os.path.basename(str(m.get("model", "")))),
        ("prompt", lambda m: os.path.basename(str(m.get("prompt_file", "")))),
    ]
    mismatches = []
    for name, get in fields:
        vb = get(base)
        vt = get(test)
        if vb != vt:
            mismatches.append({"field": name, "base": vb, "test": vt})
    return mismatches


def read_token_ids(run_dir, n_rows):
    path = os.path.join(run_dir, "token_ids.bin")
    ids = [None] * (n_rows * 2)
    with open(path, "rb") as f:
        for r in range(n_rows):
            ids[r * 2 + 0] = INT32.unpack(f.read(4))[0]
            ids[r * 2 + 1] = INT32.unpack(f.read(4))[0]
    return ids


def compare_tokens(base_ids, test_ids, n_rows):
    # the input chain is teacher-forced: a divergence there means the rows
    # after it compare different contexts
    n_agree = 0
    first_input_div = None
    first_output_div = None
    for r in range(n_rows):
        bi, bs = base_ids[r * 2 + 0], base_ids[r * 2 + 1]
        ti, ts = test_ids[r * 2 + 0], test_ids[r * 2 + 1]
        if bi != ti and first_input_div is None:
            first_input_div = {"row": r, "kind": "input", "base": bi, "test": ti}
        if bs != ts:
            if first_output_div is None:
                first_output_div = {"row": r, "kind": "output", "base": bs, "test": ts}
        else:
            n_agree += 1
    cands = [d for d in (first_input_div, first_output_div) if d is not None]
    first_div = min(cands, key=lambda d: d["row"]) if cands else None
    return {
        "identical": first_div is None,
        "first_divergence": first_div,
        "agreement_ratio": n_agree / float(n_rows),
        "n_sampled_rows": n_rows,
    }


def compare_logits(run_base, run_test, n_rows, n_vocab, stride):
    row_bytes = n_vocab * 4
    path_b = os.path.join(run_base, "logits.bin")
    path_t = os.path.join(run_test, "logits.bin")

    bit_identical = 0
    first_non_identical = None
    suffix = 0
    n_measured = 0
    max_abs = 0.0
    max_abs_row = None
    min_cosine = math.inf
    min_cosine_row = None
    nan_rows = 0
    first_nan_row = None

    with open(path_b, "rb") as fb, open(path_t, "rb") as ft:
        for r in range(n_rows):
            rb = fb.read(row_bytes)
            rt = ft.read(row_bytes)
            if len(rb) != row_bytes or len(rt) != row_bytes:
                raise RuntimeError("logits.bin is truncated (row %d)" % r)
            if rb == rt:
                bit_identical += 1
                suffix += 1
                continue
            if first_non_identical is None:
                first_non_identical = r
            suffix = 0
            if r % stride != 0:
                continue
            # metrics on this row
            ab = struct.unpack("<%df" % n_vocab, rb)
            at = struct.unpack("<%df" % n_vocab, rt)
            n_measured += 1
            m = 0.0
            nan = False
            for i in range(n_vocab):
                d = ab[i] - at[i]
                if math.isnan(d):
                    nan = True
                    continue
                if d < 0:
                    d = -d
                if d > m:
                    m = d
            if nan:
                nan_rows += 1
                if first_nan_row is None:
                    first_nan_row = r
            if m > max_abs:
                max_abs = m
                max_abs_row = r
            dot = 0.0
            nb = 0.0
            nt = 0.0
            for i in range(n_vocab):
                x = ab[i]
                y = at[i]
                dot += x * y
                nb += x * x
                nt += y * y
            c = dot / math.sqrt(nb * nt) if nb > 0.0 and nt > 0.0 else 0.0
            if c < min_cosine:
                min_cosine = c
                min_cosine_row = r

    return {
        "n_rows": n_rows,
        "bit_identical_rows": bit_identical,
        "first_non_identical_row": first_non_identical,
        "longest_bit_identical_suffix": suffix,
        "measured_rows": n_measured,
        "max_abs_diff": max_abs if n_measured else 0.0,
        "max_abs_diff_row": max_abs_row,
        "min_cosine": min_cosine if n_measured else 1.0,
        "min_cosine_row": min_cosine_row,
        "nan_rows": nan_rows,
        "first_nan_row": first_nan_row,
    }


def main():
    ap = argparse.ArgumentParser(
        description="section 20.6 check: compare two step4_dump run dirs (baseline vs streaming)")
    ap.add_argument("--base", required=True, help="the baseline run dir (flag off)")
    ap.add_argument("--test", required=True, help="the streaming run dir (--moe-stream)")
    ap.add_argument("--expect-bit-suffix", type=int, default=0,
                    help="pass requires the longest bit-identical suffix >= N (0: report only)")
    ap.add_argument("--max-abs", type=float, default=math.inf,
                    help="pass requires the max abs logit diff <= F (inf: report only)")
    ap.add_argument("--min-cosine", type=float, default=0.0,
                    help="pass requires the per-row cosine >= F on all measured rows (0: report only)")
    ap.add_argument("--row-stride", type=int, default=1,
                    help="measure the metrics on every Nth non-identical row (default 1)")
    ap.add_argument("--allow-token-divergence", action="store_true",
                    help="the token chain may diverge (the mixed run)")
    ap.add_argument("--out", default=None, help="write the JSON result to this file")
    args = ap.parse_args()

    base = read_manifest(args.base)
    test = read_manifest(args.test)

    mismatches = config_identity(base, test)
    if mismatches:
        print("FAIL config identity (the runs are not comparable):")
        for m in mismatches:
            print("  %s: base=%r test=%r" % (m["field"], m["base"], m["test"]))
        result = {"pass": False, "reason": "config identity failed", "mismatches": mismatches,
                  "base": {"model": base.get("model"), "n_vocab": base.get("n_vocab"),
                           "n_rows": base.get("n_rows")},
                  "test": {"model": test.get("model"), "n_vocab": test.get("n_vocab"),
                           "n_rows": test.get("n_rows")}}
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
        return 1

    n_rows = base["n_rows"]
    n_vocab = base["n_vocab"]

    base_ids = read_token_ids(args.base, n_rows)
    test_ids = read_token_ids(args.test, n_rows)
    tokens = compare_tokens(base_ids, test_ids, n_rows)
    logits = compare_logits(args.base, args.test, n_rows, n_vocab, args.row_stride)

    crit = {}
    crit["config_identity"] = True
    crit["token_chain"] = tokens["identical"] or args.allow_token_divergence
    crit["bit_suffix"] = logits["longest_bit_identical_suffix"] >= args.expect_bit_suffix
    crit["max_abs"] = logits["max_abs_diff"] <= args.max_abs
    crit["min_cosine"] = logits["min_cosine"] >= args.min_cosine
    crit["no_nan"] = logits["nan_rows"] == 0
    ok = all(crit.values())

    result = {
        "pass": ok,
        "base": {"dir": args.base, "model": base.get("model"), "n_vocab": n_vocab,
                 "n_rows": n_rows, "moe_stream": base.get("moe_stream"),
                 "moe_vram_mib": base.get("moe_vram_mib")},
        "test": {"dir": args.test, "model": test.get("model"), "n_vocab": n_vocab,
                 "n_rows": n_rows, "moe_stream": test.get("moe_stream"),
                 "moe_vram_mib": test.get("moe_vram_mib")},
        "tokens": tokens,
        "logits": logits,
        "criteria": crit,
        "thresholds": {"expect_bit_suffix": args.expect_bit_suffix,
                       "max_abs": args.max_abs, "min_cosine": args.min_cosine,
                       "row_stride": args.row_stride,
                       "allow_token_divergence": args.allow_token_divergence},
    }

    # human summary
    print("== 20.6 check: %s (base) vs %s (test) ==" % (os.path.basename(args.base.rstrip("/\\")),
                                                        os.path.basename(args.test.rstrip("/\\"))))
    print("rows=%d n_vocab=%d" % (n_rows, n_vocab))
    print("tokens: identical=%s agree=%.3f first_div=%s"
          % (tokens["identical"], tokens["agreement_ratio"], tokens["first_divergence"]))
    print("logits: bit-identical=%d/%d first_non_identical=%s suffix=%d"
          % (logits["bit_identical_rows"], n_rows, logits["first_non_identical_row"],
             logits["longest_bit_identical_suffix"]))
    if logits["measured_rows"]:
        print("metrics: max_abs=%.6g (row %s) min_cosine=%.8f (row %s) measured=%d "
              "nan_rows=%d (first %s)"
              % (logits["max_abs_diff"], logits["max_abs_diff_row"],
                 logits["min_cosine"], logits["min_cosine_row"], logits["measured_rows"],
                 logits["nan_rows"], logits["first_nan_row"]))
    for name, v in crit.items():
        print("  [%s] %s" % ("PASS" if v else "FAIL", name))
    print("RESULT: %s" % ("PASS" if ok else "FAIL"))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print("wrote %s" % args.out)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
