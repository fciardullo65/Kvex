# Step 2 pipeline test data (development tool).
#
# Builds a capture_dump-format directory without running the model:
#   mode "trace": converts a row slice of the reference trace batch-002b
#       into the capture layout (taps f32, stats f32 stat-major, token
#       chain). With the right slice, gen_replay_ref.py must reproduce
#       the step 1 reference bit-for-bit (same rows, same head, same
#       PyTorch), which validates the capture layout, the row semantics
#       and the replay tooling.
#   mode "synthetic": random data with a self-consistent router-input
#       norm statistic (to exercise check_capture.py end to end).
#
# Usage:
#   py -3 make_test_capture.py <out_dir> trace   [trace_start] [n_rows]
#   py -3 make_test_capture.py <out_dir> synthetic [n_rows] [seed]
import hashlib
import json
import os
import sys

import numpy as np

BASE = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact\batch-002b"
TAP_LAYERS = [0, 12, 24, 36, 47]
N_LAYER = 48
N_STAT = 5
N_EMBD = 2560
N_VOCAB = 248320


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(out_dir, n_rows, n_prompt, n_gen):
    files = []
    for name in ("taps.bin", "stats.bin", "token_ids.bin"):
        p = os.path.join(out_dir, name)
        files.append({"name": name, "size": os.path.getsize(p), "sha256": sha256_file(p)})
    mf = {
        "tool": "make_test_capture", "date": "1970-01-01T00:00:00", "run_tag": "test",
        "argv": [], "model": "test", "n_vocab": N_VOCAB, "n_ctx": 8192,
        "n_layer": N_LAYER, "n_embd": N_EMBD, "moe_predict": True,
        "tap_layers": TAP_LAYERS, "prompt_file": "test", "n_prompt_tokens": n_prompt,
        "n_gen": n_gen, "n_rows": n_rows, "warmup": False,
        "ttft_ms": 0.0, "decode_ms": 0.0, "decode_tps": 0.0,
        "node_counts": {"prefill": 0, "decode_first": 0, "decode_last": 0,
                        "decode_min": 0, "decode_max": 0},
        "files": files,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(mf, f, indent=1)


def from_trace(out_dir, trace_start, n_rows):
    taps_ref = np.load(os.path.join(BASE, "taps.npy"), mmap_mode="r")  # [R, 5, 2560] f16
    stats_ref = np.load(os.path.join(BASE, "stats.npy"), mmap_mode="r")  # [R, 5, 48] f16
    tok_ref = np.load(os.path.join(BASE, "token_id.npy"))  # [R] i32
    total = tok_ref.shape[0]
    if trace_start < 0 or trace_start + n_rows >= total:
        print("slice out of bounds: start=%d n=%d total=%d" % (trace_start, n_rows, total))
        return 1

    taps = taps_ref[trace_start:trace_start + n_rows].astype(np.float32)  # [N, 5, 2560]
    # stats: trace [N, 5, 48] q-major == capture [N, 5*48] q*48+l, same order
    stats = stats_ref[trace_start:trace_start + n_rows].astype(np.float32).reshape(n_rows, N_STAT * N_LAYER)
    ids = np.zeros((n_rows, 2), dtype=np.int32)
    ids[:, 0] = tok_ref[trace_start:trace_start + n_rows]
    ids[:, 1] = tok_ref[trace_start + 1:trace_start + n_rows + 1]
    ids[-1, 1] = -1

    os.makedirs(out_dir, exist_ok=True)
    taps.tofile(os.path.join(out_dir, "taps.bin"))
    stats.tofile(os.path.join(out_dir, "stats.bin"))
    ids.tofile(os.path.join(out_dir, "token_ids.bin"))
    write_manifest(out_dir, n_rows, 100, n_rows - 100)
    print("trace slice rows %d..%d -> %s" % (trace_start, trace_start + n_rows - 1, out_dir))
    return 0


def synthetic(out_dir, n_rows, seed):
    rng = np.random.default_rng(seed)
    taps = rng.standard_normal((n_rows, 5, N_EMBD), dtype=np.float32) * 0.1
    stats = rng.standard_normal((n_rows, N_STAT * N_LAYER), dtype=np.float32)
    # self-consistency: the router-input norm stat (row 2) of the tap layers
    # equals the L2 of the corresponding tap (float64 math, stored f32)
    for q in range(5):
        l = TAP_LAYERS[q]
        norm = np.sqrt((taps[:, q, :] * taps[:, q, :]).sum(axis=1, dtype=np.float64))
        stats[:, 2 * N_LAYER + l] = norm.astype(np.float32)
    ids = rng.integers(0, N_VOCAB, size=(n_rows, 2), dtype=np.int32)
    ids[:-1, 1] = ids[1:, 0]  # sampled_id[r] == input_id[r+1], self-consistent chain
    ids[-1, 1] = -1

    os.makedirs(out_dir, exist_ok=True)
    taps.tofile(os.path.join(out_dir, "taps.bin"))
    stats.tofile(os.path.join(out_dir, "stats.bin"))
    ids.tofile(os.path.join(out_dir, "token_ids.bin"))
    write_manifest(out_dir, n_rows, 100, n_rows - 100)
    print("synthetic capture: %d rows -> %s" % (n_rows, out_dir))
    return 0


def main():
    out_dir = sys.argv[1]
    mode = sys.argv[2]
    if mode == "trace":
        trace_start = int(sys.argv[3]) if len(sys.argv) > 3 else 999
        n_rows = int(sys.argv[4]) if len(sys.argv) > 4 else 257
        return from_trace(out_dir, trace_start, n_rows)
    if mode == "synthetic":
        n_rows = int(sys.argv[3]) if len(sys.argv) > 3 else 257
        seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
        return synthetic(out_dir, n_rows, seed)
    print("unknown mode %s" % mode)
    return 1


if __name__ == "__main__":
    sys.exit(main())
