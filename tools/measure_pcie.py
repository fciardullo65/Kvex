#!/usr/bin/env python3
"""
Misura canonica bandwidth PCIe per GPU CUDA.
Verifica che le GPU siano libere prima di eseguire.
Output: JSON con misure H2D, D2H, pinned vs pageable, P2P.
"""

import json
import os
import subprocess
import sys
import time
import numpy as np
from pathlib import Path

CUDA_CODE = r"""
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

void measure_bandwidth(int dev, size_t size, int pinned, int direction, int n_runs) {
    // direction: 0=H2D, 1=D2H
    char *host_ptr;
    char *dev_ptr;

    if (pinned) {
        CHECK_CUDA(cudaMallocHost(&host_ptr, size));
    } else {
        host_ptr = (char*)malloc(size);
    }
    CHECK_CUDA(cudaMalloc(&dev_ptr, size));

    // Initialize
    memset(host_ptr, 0xAB, size);
    CHECK_CUDA(cudaMemcpy(dev_ptr, host_ptr, size, cudaMemcpyHostToDevice));

    // Warmup
    for (int i = 0; i < 5; i++) {
        if (direction == 0) {
            CHECK_CUDA(cudaMemcpy(dev_ptr, host_ptr, size, cudaMemcpyHostToDevice));
        } else {
            CHECK_CUDA(cudaMemcpy(host_ptr, dev_ptr, size, cudaMemcpyDeviceToHost));
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Measure
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    double total_ms = 0.0;
    for (int run = 0; run < n_runs; run++) {
        CHECK_CUDA(cudaEventRecord(start));
        if (direction == 0) {
            CHECK_CUDA(cudaMemcpy(dev_ptr, host_ptr, size, cudaMemcpyHostToDevice));
        } else {
            CHECK_CUDA(cudaMemcpy(host_ptr, dev_ptr, size, cudaMemcpyDeviceToHost));
        }
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        total_ms += ms;
    }

    double avg_ms = total_ms / n_runs;
    double gb_s = (size / 1e9) / (avg_ms / 1000.0);

    printf("%.6f,%.6f\n", avg_ms, gb_s);

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(dev_ptr));
    if (pinned) {
        CHECK_CUDA(cudaFreeHost(host_ptr));
    } else {
        free(host_ptr);
    }
}

void measure_p2p(int dev0, int dev1, size_t size, int n_runs) {
    char *dev0_ptr, *dev1_ptr;

    CHECK_CUDA(cudaSetDevice(dev0));
    CHECK_CUDA(cudaMalloc(&dev0_ptr, size));

    CHECK_CUDA(cudaSetDevice(dev1));
    CHECK_CUDA(cudaMalloc(&dev1_ptr, size));

    // The measured copy makes dev1 read dev0's memory, so the peer access is
    // enabled from the reading device's context (dev1) toward dev0. Consumer
    // GeForce cards have no NVLink: expect an error and p2p_enabled = 0
    CHECK_CUDA(cudaSetDevice(dev1));
    cudaError_t err = cudaDeviceEnablePeerAccess(dev0, 0);
    int p2p_enabled = (err == cudaSuccess) ? 1 : 0;

    if (p2p_enabled) {
        // Warmup
        for (int i = 0; i < 5; i++) {
            CHECK_CUDA(cudaMemcpy(dev1_ptr, dev0_ptr, size, cudaMemcpyDeviceToDevice));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Measure
        cudaEvent_t start, stop;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));

        double total_ms = 0.0;
        for (int run = 0; run < n_runs; run++) {
            CHECK_CUDA(cudaEventRecord(start));
            CHECK_CUDA(cudaMemcpy(dev1_ptr, dev0_ptr, size, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));

            float ms;
            CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
            total_ms += ms;
        }

        double avg_ms = total_ms / n_runs;
        double gb_s = (size / 1e9) / (avg_ms / 1000.0);
        printf("%d,%.6f,%.6f\n", p2p_enabled, avg_ms, gb_s);

        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
    } else {
        printf("%d,0.0,0.0\n", p2p_enabled);
    }

    CHECK_CUDA(cudaFree(dev0_ptr));
    CHECK_CUDA(cudaFree(dev1_ptr));
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <mode>\n", argv[0]);
        fprintf(stderr, "  mode: h2d <dev> <size> <pinned> <n_runs>\n");
        fprintf(stderr, "        d2h <dev> <size> <pinned> <n_runs>\n");
        fprintf(stderr, "        p2p <dev0> <dev1> <size> <n_runs>\n");
        return 1;
    }

    if (strcmp(argv[1], "h2d") == 0 || strcmp(argv[1], "d2h") == 0) {
        int dev = atoi(argv[2]);
        size_t size = atoll(argv[3]);
        int pinned = atoi(argv[4]);
        int n_runs = atoi(argv[5]);

        CHECK_CUDA(cudaSetDevice(dev));
        int direction = (strcmp(argv[1], "h2d") == 0) ? 0 : 1;
        measure_bandwidth(dev, size, pinned, direction, n_runs);
    } else if (strcmp(argv[1], "p2p") == 0) {
        int dev0 = atoi(argv[2]);
        int dev1 = atoi(argv[3]);
        size_t size = atoll(argv[4]);
        int n_runs = atoi(argv[5]);
        measure_p2p(dev0, dev1, size, n_runs);
    }

    return 0;
}
"""

def check_gpu_free(min_free_gb=2.0):
    """Verifica che tutte le GPU abbiano almeno min_free_gb liberi.

    Nota: la misura serve solo 1 GB di buffer device + 1 GB pinned per GPU,
    quindi 2 GB distinguono una GPU libera (12/16 GB liberi) da una occupata
    dal server di inferenza (~1.2 GB liberi). Una soglia per-GPU di 27 GB e'
    irraggiungibile sulla 3060 (12 GB totali): quella soglia vale per i run
    del modello completo, non per questo script.
    """
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,memory.used", "--format=csv,noheader,nounits"]
    )

    free_gpus = []
    for line in result.decode().strip().split("\n"):
        parts = [x.strip() for x in line.split(",")]
        idx = int(parts[0])
        free_mb = float(parts[1])
        used_mb = float(parts[2])
        free_gb = free_mb / 1024.0

        if free_gb >= min_free_gb:
            free_gpus.append(idx)
            print(f"GPU {idx}: {free_gb:.1f} GB liberi OK", file=sys.stderr)
        else:
            print(f"GPU {idx}: solo {free_gb:.1f} GB liberi (usati {used_mb:.0f} MB) KO", file=sys.stderr)

    return free_gpus

def find_vcvars():
    """Trova vcvars64.bat di Visual Studio via vswhere (nvcc ha bisogno di cl.exe nel PATH)."""
    vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if not os.path.exists(vswhere):
        return None
    out = subprocess.check_output(
        [vswhere, "-latest", "-products", "*", "-find", r"VC\Auxiliary\Build\vcvars64.bat"],
        text=True
    ).strip()
    return out or None

def vs_env():
    """Esegue vcvars64.bat in un cmd e cattura l'ambiente risultante (cl.exe nel PATH)."""
    vcvars = find_vcvars()
    if not vcvars:
        print("Warning: vcvars64.bat non trovato: nvcc potra' fallire per cl.exe mancante nel PATH", file=sys.stderr)
        return None
    # '&' (non '&&'): vcvarsall termina con errorlevel != 0 e '&&' salterebbe il set
    batch = subprocess.run(["cmd", "/c", f'"{vcvars}" >nul 2>&1 & set'], capture_output=True, text=True, check=True)
    env = os.environ.copy()
    for line in batch.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    return env

def compile_cuda():
    """Compila il codice CUDA e ritorna il path dell'eseguibile."""
    build_dir = Path(__file__).parent / "build"
    build_dir.mkdir(exist_ok=True)

    cuda_src = build_dir / "measure_pcie.cu"
    cuda_src.write_text(CUDA_CODE)

    exe = build_dir / ("measure_pcie.exe" if os.name == "nt" else "measure_pcie")
    env = vs_env()
    result = subprocess.run(
        ["nvcc", "-O3", "-o", str(exe), str(cuda_src)],
        capture_output=True,
        text=True,
        env=env
    )

    if result.returncode != 0:
        print(f"Errore compilazione:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)

    if not exe.exists():
        print(f"Errore: eseguibile non creato: {exe}", file=sys.stderr)
        sys.exit(1)

    return exe

def run_measure(exe, args, n_repeats=3):
    """Esegue una misura n_repeats volte e ritorna la media."""
    results = []
    for _ in range(n_repeats):
        result = subprocess.run(
            [str(exe)] + args,
            capture_output=True,
            text=True,
            check=True
        )
        ms, gb_s = map(float, result.stdout.strip().split(","))
        results.append({"ms": ms, "gb_s": gb_s})

    # Media e deviazione standard
    ms_vals = [r["ms"] for r in results]
    gb_s_vals = [r["gb_s"] for r in results]

    return {
        "ms_mean": float(np.mean(ms_vals)),
        "ms_std": float(np.std(ms_vals)),
        "gb_s_mean": float(np.mean(gb_s_vals)),
        "gb_s_std": float(np.std(gb_s_vals))
    }

def measure_all(exe, n_gpus, n_runs=10, n_repeats=3):
    """Esegue tutte le misure."""
    sizes = [4*1024, 64*1024, 4*1024*1024, 256*1024*1024, 1024*1024*1024]
    results = {
        "n_gpus": n_gpus,
        "unit": "GB/s (1e9)",
        "h2d": {},
        "d2h": {},
        "p2p": {}
    }

    for dev in range(n_gpus):
        results["h2d"][dev] = {"pinned": {}, "pageable": {}}
        results["d2h"][dev] = {"pinned": {}, "pageable": {}}

        for size in sizes:
            for pinned in [0, 1]:
                # H2D
                stats = run_measure(exe, ["h2d", str(dev), str(size), str(pinned), str(n_runs)], n_repeats)
                key = "pinned" if pinned else "pageable"
                results["h2d"][dev][key][size] = stats

                # D2H
                stats = run_measure(exe, ["d2h", str(dev), str(size), str(pinned), str(n_runs)], n_repeats)
                results["d2h"][dev][key][size] = stats

    # P2P
    if n_gpus >= 2:
        for size in sizes:
            result = subprocess.run(
                [str(exe), "p2p", "0", "1", str(size), str(n_runs)],
                capture_output=True,
                text=True,
                check=True
            )
            parts = result.stdout.strip().split(",")
            enabled = int(parts[0])
            if enabled:
                # Ripeti n_repeats volte
                p2p_results = []
                for _ in range(n_repeats):
                    result = subprocess.run(
                        [str(exe), "p2p", "0", "1", str(size), str(n_runs)],
                        capture_output=True,
                        text=True,
                        check=True
                    )
                    parts = result.stdout.strip().split(",")
                    ms, gb_s = map(float, parts[1:])
                    p2p_results.append({"ms": ms, "gb_s": gb_s})

                ms_vals = [r["ms"] for r in p2p_results]
                gb_s_vals = [r["gb_s"] for r in p2p_results]

                results["p2p"][size] = {
                    "enabled": True,
                    "ms_mean": float(np.mean(ms_vals)),
                    "ms_std": float(np.std(ms_vals)),
                    "gb_s_mean": float(np.mean(gb_s_vals)),
                    "gb_s_std": float(np.std(gb_s_vals))
                }
            else:
                results["p2p"][size] = {"enabled": False}

    return results

def main():
    # Check GPU libere
    print("Verifica GPU libere...", file=sys.stderr)
    free_gpus = check_gpu_free(min_free_gb=2.0)

    n_gpus = len(free_gpus)
    if n_gpus == 0:
        print("Errore: nessuna GPU con >= 2 GB liberi. Attendi che le GPU si liberino.", file=sys.stderr)
        sys.exit(1)

    if n_gpus < 2:
        print(f"Warning: solo {n_gpus} GPU libere. Misure P2P saltate.", file=sys.stderr)

    print("Compilazione CUDA...", file=sys.stderr)
    exe = compile_cuda()

    print("Esecuzione misure (3 ripetizioni per punto)...", file=sys.stderr)
    results = measure_all(exe, n_gpus, n_runs=10, n_repeats=3)

    # Timestamp
    results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    results["free_gpus"] = free_gpus

    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
