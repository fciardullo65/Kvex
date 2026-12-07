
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
