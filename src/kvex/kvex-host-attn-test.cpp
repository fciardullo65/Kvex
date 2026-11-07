// Kvex Module B standalone test: manager streaming attention vs a CPU reference.
//
// cases:
//   decode:      n_q=1 over n_kv = 4097, 32768, 131072
//   prefill:     n_q=64 over n_kv = 512
//   sd:          n_q=4 candidates inside the cache (n_kv = 4096 + 4)
//   multistream: n_stream=2, n_kv per stream {4097, 2048}, n_q=1
//
// K/V live in pinned host RAM and are streamed to VRAM in blocks. Q is F32 on
// the device in the FA q layout. The output is F32 in the FA output layout and
// is compared against a naive F32 CPU reference (F16 K/V, F32 Q).

#include "kvex-api.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// deterministic PRNG in [-1, 1)
static uint32_t rng_state = 0x12345678u;
static float rand_f32() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / (float) 0x1000000 - 1.0f;
}

// naive F32 reference.
// Q:   [n_stream, n_q, n_head, head_dim],  (s,i,h,d) at s*n_q*n_head*head_dim + i*n_head*head_dim + h*head_dim + d
// K/V: [n_stream, n_kv_max, n_head_kv, head_dim], (s,p,kv_h,d) at s*kv_stride + p*n_head_kv*head_dim + kv_h*head_dim + d
// out: [n_stream, head_dim, n_head, n_q] (FA layout), (s,d,h,i) at s*head_dim*n_head*n_q + d + head_dim*(h + n_head*i)
// row i sees positions <= (n_kv_s - n_q) + i
static void reference_attn(const float * Q, const half * K, const half * V,
        float * out, int n_stream, const int * n_kv,
        int n_q, int n_head, int n_head_kv, int head_dim, int64_t kv_stride,
        float scale)
{
    std::vector<float> P;
    for (int s = 0; s < n_stream; ++s) {
        const int n_kv_s = n_kv[s];
        const float * Qs    = Q + (size_t) s * n_q * n_head * head_dim;
        const half  * Ks    = K + (size_t) s * kv_stride;
        const half  * Vs    = V + (size_t) s * kv_stride;
        float       * out_s = out + (size_t) s * head_dim * n_head * n_q;
        const int row_limit_base = n_kv_s - n_q;

        for (int i = 0; i < n_q; ++i) {
            const int lim = std::min(row_limit_base + i + 1, n_kv_s);
            P.assign(lim, 0.0f);

            for (int h = 0; h < n_head; ++h) {
                const int kv_h = h / (n_head / n_head_kv);
                const float * q = Qs + (size_t) i * n_head * head_dim + (size_t) h * head_dim;

                float m = -INFINITY;
                for (int p = 0; p < lim; ++p) {
                    const half * k = Ks + (size_t) p * n_head_kv * head_dim + (size_t) kv_h * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += q[d] * __half2float(k[d]);
                    }
                    const float sc = dot * scale;
                    P[p] = sc;
                    m = fmaxf(m, sc);
                }

                float L = 0.0f;
                for (int p = 0; p < lim; ++p) {
                    P[p] = expf(P[p] - m);
                    L += P[p];
                }

                for (int d = 0; d < head_dim; ++d) {
                    float acc = 0.0f;
                    for (int p = 0; p < lim; ++p) {
                        const half * v = Vs + (size_t) p * n_head_kv * head_dim + (size_t) kv_h * head_dim;
                        acc += P[p] * __half2float(v[d]);
                    }
                    out_s[d + head_dim * (h + n_head * i)] = (L > 0.0f) ? acc / L : 0.0f;
                }
            }
        }
    }
}

int main(int argc, char ** argv) {
    int   device     = 0;
    int   block_size = 1024;
    int   n_head     = 16;
    int   n_head_kv  = 8;
    int   head_dim   = 128;
    float tol        = 1e-2f;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "-d")   && i + 1 < argc) { device     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-b")   && i + 1 < argc) { block_size = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-nh")  && i + 1 < argc) { n_head     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-nhk") && i + 1 < argc) { n_head_kv  = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-hd")  && i + 1 < argc) { head_dim   = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-tol") && i + 1 < argc) { tol        = (float) atof(argv[++i]); }
    }

    if (head_dim != 128) {
        fprintf(stderr, "TEST FAIL: head_dim must be 128\n");
        return 1;
    }
    const float scale = 1.0f / sqrtf((float) head_dim);

    // the test links its own static cudart; point it at the same device the
    // manager (inside llama-kvex) will use
    if (cudaSetDevice(device) != cudaSuccess) {
        fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed\n", device);
        return 1;
    }

    if (!kvex_kv_host_attn_init(device, block_size, n_head, n_head_kv, head_dim, false)) {
        fprintf(stderr, "TEST FAIL: manager init failed\n");
        return 1;
    }

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    int n_pass = 0, n_fail = 0;

    auto run_case = [&](const char * name, int n_stream, const std::vector<int> & n_kv, int n_q) {
        const int    n_kv_max = *std::max_element(n_kv.begin(), n_kv.end());
        const int64_t kv_stride = (int64_t) n_kv_max * n_head_kv * head_dim; // elements
        const size_t  kv_elems  = (size_t) n_stream * kv_stride;
        const size_t  kv_bytes  = kv_elems * sizeof(half);

        half * K = nullptr, * V = nullptr;
        cudaMallocHost(&K, kv_bytes);
        cudaMallocHost(&V, kv_bytes);
        for (size_t i = 0; i < kv_elems; ++i) {
            K[i] = __float2half(rand_f32());
            V[i] = __float2half(rand_f32());
        }

        const size_t q_elems = (size_t) n_stream * n_q * n_head * head_dim;
        float * Q = (float *) malloc(q_elems * sizeof(float));
        for (size_t i = 0; i < q_elems; ++i) {
            Q[i] = rand_f32();
        }

        float * q_dev   = nullptr, * out_dev = nullptr;
        cudaMalloc(&q_dev, q_elems * sizeof(float));
        cudaMalloc(&out_dev, q_elems * sizeof(float));
        cudaMemcpy(q_dev, Q, q_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(out_dev, 0, q_elems * sizeof(float));

        const int64_t k_stream_stride_bytes = (int64_t) kv_stride * sizeof(half);
        int32_t cache_id = kvex_kv_host_attn_register_cache(n_stream, k_stream_stride_bytes, k_stream_stride_bytes);
        int32_t handle   = kvex_kv_host_attn_register_layer(K, V, cache_id);

        bool pass = false;
        float max_err = -1.0f;

        if (cache_id < 0 || handle < 0) {
            fprintf(stderr, "TEST FAIL: register failed for %s\n", name);
        } else {
            kvex_kv_host_attn_update_state(cache_id, n_kv.data(), n_stream);

            // q strides (bytes) for the FA q layout [head_dim, n_q, n_head, n_stream]
            const int64_t q_nb1 = (int64_t) head_dim * n_head * sizeof(float);
            const int64_t q_nb2 = (int64_t) head_dim * sizeof(float);
            const int64_t q_nb3 = (int64_t) head_dim * n_head * n_q * sizeof(float);

            const bool ok = kvex_kv_host_attn_attn(handle, (void *) stream, q_dev, out_dev,
                    n_q, n_stream, q_nb1, q_nb2, q_nb3, scale);
            cudaStreamSynchronize(stream);

            float * out_host = (float *) malloc(q_elems * sizeof(float));
            cudaMemcpy(out_host, out_dev, q_elems * sizeof(float), cudaMemcpyDeviceToHost);

            float * ref = (float *) malloc(q_elems * sizeof(float));
            reference_attn(Q, K, V, ref, n_stream, n_kv.data(), n_q, n_head, n_head_kv, head_dim, kv_stride, scale);

            max_err = 0.0f;
            for (size_t i = 0; i < q_elems; ++i) {
                const float e = fabsf(out_host[i] - ref[i]);
                if (e > max_err) {
                    max_err = e;
                }
            }
            pass = ok && max_err < tol;

            free(out_host);
            free(ref);
        }

        printf("%-24s %s  max_err=%.6f (tol %.6f)\n", name, pass ? "PASS" : "FAIL", max_err, tol);
        if (pass) {
            n_pass++;
        } else {
            n_fail++;
        }

        free(Q);
        cudaFreeHost(K);
        cudaFreeHost(V);
        cudaFree(q_dev);
        cudaFree(out_dev);
    };

    run_case("decode n_kv=4097",   1, { 4097 },        1);
    run_case("decode n_kv=32768",  1, { 32768 },       1);
    run_case("decode n_kv=131072", 1, { 131072 },      1);
    run_case("prefill n_kv=512",   1, { 512 },         64);
    run_case("sd n_kv=4100",       1, { 4096 + 4 },    4);
    run_case("multistream",        2, { 4097, 2048 },  1);

    cudaStreamDestroy(stream);

    printf("\n%d/%d cases passed\n", n_pass, n_pass + n_fail);
    return n_fail == 0 ? 0 : 1;
}
