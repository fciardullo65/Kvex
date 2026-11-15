# Measure sequential read throughput of the D: drive on the model file (cold-ish)
import time, os, sys

path = r"D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf"
CHUNK = 64 * 1024 * 1024
TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 4 * 1024 * 1024 * 1024

for trial in range(2):
    off = (trial * 8) * 1024 * 1024 * 1024  # start at 0 then 8 GB
    n_read = 0
    t0 = time.perf_counter()
    with open(path, "rb", buffering=0) as f:
        f.seek(off)
        while n_read < TOTAL:
            b = f.read(CHUNK)
            if not b:
                break
            n_read += len(b)
    dt = time.perf_counter() - t0
    print("trial %d: %.1f MB in %.2f s -> %.0f MB/s" % (trial, n_read/1e6, dt, n_read/1e6/dt))
