"""Evict the OS file cache by creating (once) and fully reading a large scratch file.

The scratch file is real (non-sparse) data, sized above the available file
cache, so reading it pushes the model pages out of the cache (true cold state).
It is created once and reused by every run.

Usage:
  py -3 evict_cache.py <scratch_path> [size_gb]
"""
import os
import sys
import time

CHUNK = 16 * 1024 * 1024


def main():
    path = sys.argv[1]
    size = int(sys.argv[2]) * 10**9 if len(sys.argv) > 2 else 70 * 10**9

    if not os.path.exists(path) or os.path.getsize(path) < size:
        print("creating scratch file (%d GB, one-time) ..." % (size // 10**9))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            zeros = b"\0" * CHUNK
            written = 0
            while written < size:
                f.write(zeros)
                written += CHUNK
            f.truncate(size)
        print("scratch file ready")

    t0 = time.perf_counter()
    total = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            total += len(b)
    dt = time.perf_counter() - t0
    print("evicted: %.2f GB in %.1f s (%.0f MB/s)" % (total / 1e9, dt, total / 1e6 / dt))


if __name__ == "__main__":
    main()
