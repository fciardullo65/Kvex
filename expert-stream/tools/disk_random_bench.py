"""Random read benchmark for the expert-stream I/O planning (PLE rows, expert pages).

Reads random, 4K-aligned blocks from a file with N worker threads
(queue depth = N, one OS handle per thread so the OS can pipeline the reads).
For each block size and queue depth it runs two passes over the SAME random
offsets:
  cold : first touch of those pages (may come from disk)
  warm : pages already in the file cache
and reports throughput (IOPS, MB/s) and per-read latency percentiles in ms.

Note: the cold pass is only "cold" if the pages were not resident before; on a
live system the file cache is not purged. The cold/warm delta on the same
offsets is still the meaningful signal for the engine design.

Usage:
  py -3 disk_random_bench.py <file> [--block 4096,65536] [--qd 1,4,8,16]
                             [--bytes 134217728] [--seed 1]
"""
import argparse
import os
import random
import threading
import time

PAGE = 4096


def pct(vals, p):
    k = (len(vals) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def run_pass(path, size, block, qd, n_blocks, seed):
    rng = random.Random(seed)
    off_max = (size - block) // PAGE * PAGE
    offs = [rng.randrange(0, off_max + 1, PAGE) for _ in range(n_blocks)]
    chunks = [offs[i::qd] for i in range(qd)]
    lats = [[] for _ in range(qd)]
    errors = []
    barrier = threading.Barrier(qd)

    # unbuffered file object: one OS handle per thread, reads via ReadFile
    # (os.open/os.read is broken on this machine: the ucrt read() returns
    # short reads on every file, see the baseline report)
    def worker(w):
        f = open(path, "rb", buffering=0)
        lat = lats[w]
        try:
            barrier.wait()
            for off in chunks[w]:
                t0 = time.perf_counter()
                f.seek(off)
                buf = f.read(block)
                if len(buf) != block:
                    raise RuntimeError("short read at %d (got %d)" % (off, len(buf)))
                lat.append(time.perf_counter() - t0)
        except Exception as e:
            errors.append("worker %d: %s" % (w, e))
        finally:
            f.close()

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(qd)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    if errors:
        raise RuntimeError("; ".join(errors))
    all_lats = sorted(v for l in lats for v in l)
    return {
        "iops": n_blocks / wall,
        "mbps": n_blocks * block / wall / 1e6,
        "mean": sum(all_lats) / len(all_lats) * 1e3,
        "p50": pct(all_lats, 50) * 1e3,
        "p90": pct(all_lats, 90) * 1e3,
        "p99": pct(all_lats, 99) * 1e3,
        "max": all_lats[-1] * 1e3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--block", default="4096,65536")
    ap.add_argument("--qd", default="1,4,8,16")
    ap.add_argument("--bytes", type=int, default=128 * 1024 * 1024,
                    help="total bytes read per pass (default 128 MiB)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    size = os.path.getsize(args.file)
    print("file: %s (%.2f GB), bytes/pass: %d MiB" % (args.file, size / 1e9, args.bytes // 1048576))
    print("%8s %4s %4s | %10s %9s | %8s %8s %8s %8s %9s" %
          ("block", "QD", "pass", "IOPS", "MB/s", "mean", "p50", "p90", "p99", "max(ms)"))
    for block in (int(b) for b in args.block.split(",")):
        n = args.bytes // block
        for qd in (int(q) for q in args.qd.split(",")):
            seed = args.seed * 1000003 + qd * 131 + block
            for tag, r in (("cold", run_pass(args.file, size, block, qd, n, seed)),
                           ("warm", run_pass(args.file, size, block, qd, n, seed))):
                print("%8d %4d %4s | %10.0f %9.2f | %8.3f %8.3f %8.3f %8.3f %9.3f" %
                      (block, qd, tag, r["iops"], r["mbps"],
                       r["mean"], r["p50"], r["p90"], r["p99"], r["max"]))


if __name__ == "__main__":
    main()
