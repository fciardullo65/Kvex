// Kvex Module B standalone test: manager streaming attention vs a CPU reference.
//
// cases:
//   decode:      n_q=1 over n_kv = 4097, 32768, 131072
//   prefill:     n_q=64 over n_kv = 512
//   sd:          n_q=4 candidates inside the cache (n_kv = 4096 + 4)
//   multistream: n_stream=2, n_kv per stream {4097, 2048}, n_q=1
//   multislot:   cache with 4 streams, ubatch on streams s0=2, ns=2:
//                the manager must read the KV of streams 2-3, not 0-1
//   dual device: one case per CUDA device, Q on that device; the manager must
//                stream to whichever device the op runs on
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
#include <string>
#include <vector>

// deterministic PRNG in [-1, 1)
static uint32_t rng_state = 0x12345678u;
static float rand_f32() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / (float) 0x1000000 - 1.0f;
}

// q8_0 block, layout identical to ggml's block_q8_0 (a half delta + 32 int8)
struct q8_0_block {
    half   d;
    int8_t qs[32];
};
static_assert(sizeof(q8_0_block) == 34, "q8_0 block must be 34 bytes");

// quantize 32 floats to one q8_0 block (matches ggml's q8_0 row quantization)
static void quantize_q8_0_block(const float * x, q8_0_block & y) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    y.d = __float2half(d);
    for (int i = 0; i < 32; ++i) {
        y.qs[i] = (int8_t) llroundf(x[i] * id);
    }
}

// dequantize one q8_0 element to F16 (same math as the manager's kernel)
static inline half dequant_q8_0(const q8_0_block * b, int i) {
    return __float2half(__half2float(b->d) * (float) b->qs[i & 31]);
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
    float  tol       = 1e-2f;
    bool   q8        = false;
    bool   comp      = false;
    double comp_vram = 0.0;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "-d")    && i + 1 < argc) { device     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-b")    && i + 1 < argc) { block_size = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-nh")   && i + 1 < argc) { n_head     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-nhk")  && i + 1 < argc) { n_head_kv  = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-hd")   && i + 1 < argc) { head_dim   = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-tol")  && i + 1 < argc) { tol        = (float) atof(argv[++i]); }
        else if (!strcmp(argv[i], "--q8"))    { q8        = true; }
        else if (!strcmp(argv[i], "--comp"))  { comp      = true; }
        else if (!strcmp(argv[i], "--comp-vram") && i + 1 < argc) { comp_vram = std::string(argv[++i]) == "auto" ? -1.0 : atof(argv[i]); }
    }

    if (head_dim != 128 && head_dim != 256) {
        fprintf(stderr, "TEST FAIL: head_dim must be 128 or 256\n");
        return 1;
    }
    const float scale = 1.0f / sqrtf((float) head_dim);

    if (!kvex_kv_host_attn_init(block_size, comp, comp_vram)) {
        fprintf(stderr, "TEST FAIL: manager init failed\n");
        return 1;
    }

    int n_pass = 0, n_fail = 0;

    // n_stream_cache: streams of the cache; s0/ns: stream range of the ubatch.
    // the K/V buffer covers all cache streams; only the ubatch streams are attended.
    auto run_case = [&](const char * name, int n_stream_cache, int s0, int ns, const std::vector<int> & n_kv, int n_q, int dev, bool q8) {
        const int     n_kv_max = *std::max_element(n_kv.begin(), n_kv.end());
        const int64_t kv_stride = (int64_t) n_kv_max * n_head_kv * head_dim; // elements
        const size_t  kv_elems  = (size_t) n_stream_cache * kv_stride;

        // host store the manager reads: F16 or q8_0
        void * K = nullptr, * V = nullptr;
        // F16 copy of the store for the CPU reference (== the store when F16)
        half * K_ref = nullptr, * V_ref = nullptr;

        if (q8) {
            const size_t kv_blocks = kv_elems / 32;
            q8_0_block * Kq = nullptr;
            q8_0_block * Vq = nullptr;
            cudaMallocHost(&Kq, kv_blocks * sizeof(q8_0_block));
            cudaMallocHost(&Vq, kv_blocks * sizeof(q8_0_block));
            cudaMallocHost(&K_ref, kv_elems * sizeof(half));
            cudaMallocHost(&V_ref, kv_elems * sizeof(half));
            K = Kq;
            V = Vq;
            for (size_t i = 0; i < kv_blocks; ++i) {
                float xk[32], xv[32];
                for (int j = 0; j < 32; ++j) {
                    xk[j] = rand_f32();
                    xv[j] = rand_f32();
                }
                quantize_q8_0_block(xk, Kq[i]);
                quantize_q8_0_block(xv, Vq[i]);
                for (int j = 0; j < 32; ++j) {
                    K_ref[i * 32 + j] = dequant_q8_0(&Kq[i], j);
                    V_ref[i * 32 + j] = dequant_q8_0(&Vq[i], j);
                }
            }
        } else {
            cudaMallocHost(&K, kv_elems * sizeof(half));
            cudaMallocHost(&V, kv_elems * sizeof(half));
            K_ref = (half *) K;
            V_ref = (half *) V;
            for (size_t i = 0; i < kv_elems; ++i) {
                K_ref[i] = __float2half(rand_f32());
                V_ref[i] = __float2half(rand_f32());
            }
        }

        const size_t q_elems = (size_t) ns * n_q * n_head * head_dim;
        float * Q = (float *) malloc(q_elems * sizeof(float));
        for (size_t i = 0; i < q_elems; ++i) {
            Q[i] = rand_f32();
        }

        // the manager streams to the device current at the call, same as the
        // backend hook does for the real op
        if (cudaSetDevice(dev) != cudaSuccess) {
            fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed for %s\n", dev, name);
            n_fail++;
            return;
        }

        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);

        float * q_dev   = nullptr, * out_dev = nullptr;
        cudaMalloc(&q_dev, q_elems * sizeof(float));
        cudaMalloc(&out_dev, q_elems * sizeof(float));
        cudaMemcpy(q_dev, Q, q_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(out_dev, 0, q_elems * sizeof(float));

        const int64_t k_stream_stride_bytes = q8 ? (kv_stride / 32) * (int64_t) sizeof(q8_0_block) : kv_stride * (int64_t) sizeof(half);
        int32_t cache_id = kvex_kv_host_attn_register_cache(n_stream_cache, 1, k_stream_stride_bytes, k_stream_stride_bytes,
                                                            n_head, n_head_kv, head_dim, q8, q8,
                                                            0, (uint32_t) n_kv_max);
        int32_t handle   = kvex_kv_host_attn_register_layer(K, V, cache_id);

        bool pass = false;
        float max_err = -1.0f;

        if (cache_id < 0 || handle < 0) {
            fprintf(stderr, "TEST FAIL: register failed for %s\n", name);
        } else {
            kvex_kv_host_attn_update_state(cache_id, s0, n_kv.data(), ns);

            // q strides (bytes) for the FA q layout [head_dim, n_q, n_head, n_stream]
            const int64_t q_nb1 = (int64_t) head_dim * n_head * sizeof(float);
            const int64_t q_nb2 = (int64_t) head_dim * sizeof(float);
            const int64_t q_nb3 = (int64_t) head_dim * n_head * n_q * sizeof(float);

            const bool ok = kvex_kv_host_attn_attn(handle, (void *) stream, q_dev, out_dev,
                    n_q, ns, q_nb1, q_nb2, q_nb3, scale);
            cudaStreamSynchronize(stream);

            float * out_host = (float *) malloc(q_elems * sizeof(float));
            cudaMemcpy(out_host, out_dev, q_elems * sizeof(float), cudaMemcpyDeviceToHost);

            // the reference reads the ubatch streams s0..s0+ns-1 of the cache
            float * ref = (float *) malloc(q_elems * sizeof(float));
            reference_attn(Q, K_ref + (size_t) s0 * kv_stride, V_ref + (size_t) s0 * kv_stride,
                    ref, ns, n_kv.data(), n_q, n_head, n_head_kv, head_dim, kv_stride, scale);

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

        cudaStreamDestroy(stream);
        free(Q);
        cudaFreeHost(K);
        cudaFreeHost(V);
        if (q8) {
            cudaFreeHost(K_ref);
            cudaFreeHost(V_ref);
        }
        cudaFree(q_dev);
        cudaFree(out_dev);
    };

    run_case("decode n_kv=4097",   1, 0, 1, { 4097 },        1, device, q8);
    run_case("decode n_kv=32768",  1, 0, 1, { 32768 },       1, device, q8);
    run_case("decode n_kv=131072", 1, 0, 1, { 131072 },      1, device, q8);
    run_case("prefill n_kv=512",   1, 0, 1, { 512 },         64, device, q8);
    run_case("sd n_kv=4100",       1, 0, 1, { 4096 + 4 },    4, device, q8);
    run_case("multistream",        2, 0, 2, { 4097, 2048 },  1, device, q8);
    run_case("multislot s0=2",     4, 2, 2, { 4097, 2048 },  1, device, q8);

    // rewind: a truncation (spec rollback) leaves the store prefix untouched,
    // the manager must keep the prefix chunks; a full reset is notified via
    // kvex_kv_host_attn_reset and drops all chunks
    auto run_rewind_case = [&](const char * name, int dev, bool q8) {
        const int n_kv_max = 512;
        const int64_t kv_stride = (int64_t) n_kv_max * n_head_kv * head_dim; // elements
        const size_t kv_elems  = (size_t) kv_stride;

        void * K = nullptr, * V = nullptr;
        half * K_ref = nullptr, * V_ref = nullptr;

        auto fill_store = [&]() {
            if (q8) {
                q8_0_block * Kq = (q8_0_block *) K;
                q8_0_block * Vq = (q8_0_block *) V;
                const size_t kv_blocks = kv_elems / 32;
                for (size_t i = 0; i < kv_blocks; ++i) {
                    float xk[32], xv[32];
                    for (int j = 0; j < 32; ++j) {
                        xk[j] = rand_f32();
                        xv[j] = rand_f32();
                    }
                    quantize_q8_0_block(xk, Kq[i]);
                    quantize_q8_0_block(xv, Vq[i]);
                    for (int j = 0; j < 32; ++j) {
                        K_ref[i * 32 + j] = dequant_q8_0(&Kq[i], j);
                        V_ref[i * 32 + j] = dequant_q8_0(&Vq[i], j);
                    }
                }
            } else {
                for (size_t i = 0; i < kv_elems; ++i) {
                    K_ref[i] = __float2half(rand_f32());
                    V_ref[i] = __float2half(rand_f32());
                }
            }
        };

        if (q8) {
            const size_t kv_blocks = kv_elems / 32;
            cudaMallocHost(&K, kv_blocks * sizeof(q8_0_block));
            cudaMallocHost(&V, kv_blocks * sizeof(q8_0_block));
            cudaMallocHost(&K_ref, kv_elems * sizeof(half));
            cudaMallocHost(&V_ref, kv_elems * sizeof(half));
        } else {
            cudaMallocHost(&K, kv_elems * sizeof(half));
            cudaMallocHost(&V, kv_elems * sizeof(half));
            K_ref = (half *) K;
            V_ref = (half *) V;
        }
        fill_store();

        const size_t q_elems = (size_t) n_head * head_dim;
        float * Q = (float *) malloc(q_elems * sizeof(float));

        if (cudaSetDevice(dev) != cudaSuccess) {
            fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed for %s\n", dev, name);
            n_fail++;
            return;
        }

        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);

        float * q_dev   = nullptr, * out_dev = nullptr;
        cudaMalloc(&q_dev, q_elems * sizeof(float));
        cudaMalloc(&out_dev, q_elems * sizeof(float));

        const int64_t k_stream_stride_bytes = q8 ? (kv_stride / 32) * (int64_t) sizeof(q8_0_block) : kv_stride * (int64_t) sizeof(half);
        int32_t cache_id = kvex_kv_host_attn_register_cache(1, 1, k_stream_stride_bytes, k_stream_stride_bytes,
                                                            n_head, n_head_kv, head_dim, q8, q8,
                                                            0, (uint32_t) n_kv_max);
        int32_t handle   = kvex_kv_host_attn_register_layer(K, V, cache_id);

        const int64_t q_nb1 = (int64_t) head_dim * n_head * sizeof(float);
        const int64_t q_nb2 = (int64_t) head_dim * sizeof(float);
        const int64_t q_nb3 = (int64_t) head_dim * n_head * sizeof(float);

        bool pass = cache_id >= 0 && handle >= 0;
        float max_err = 0.0f;

        // one phase: (re)fill the store, run attn for n_kv_new, compare to the
        // reference computed from the same store
        auto phase = [&](int n_kv_new, bool refill) -> bool {
            if (refill) {
                fill_store();
            }
            for (size_t i = 0; i < q_elems; ++i) {
                Q[i] = rand_f32();
            }
            cudaMemcpy(q_dev, Q, q_elems * sizeof(float), cudaMemcpyHostToDevice);

            const int n_kv1 = n_kv_new;
            kvex_kv_host_attn_update_state(cache_id, 0, &n_kv1, 1);

            const bool ok = kvex_kv_host_attn_attn(handle, (void *) stream, q_dev, out_dev,
                    1, 1, q_nb1, q_nb2, q_nb3, scale);
            cudaStreamSynchronize(stream);

            float * out_host = (float *) malloc(q_elems * sizeof(float));
            float * ref      = (float *) malloc(q_elems * sizeof(float));
            cudaMemcpy(out_host, out_dev, q_elems * sizeof(float), cudaMemcpyDeviceToHost);
            reference_attn(Q, K_ref, V_ref, ref, 1, &n_kv1, 1, n_head, n_head_kv, head_dim, kv_stride, scale);

            for (size_t i = 0; i < q_elems; ++i) {
                const float e = fabsf(out_host[i] - ref[i]);
                if (e > max_err) {
                    max_err = e;
                }
            }
            free(out_host);
            free(ref);
            return ok;
        };

        if (pass) {
            // phase 2: truncation (spec rollback), the store prefix is
            // untouched, the manager must keep the prefix chunks
            // phase 3: full reset, the store is refilled with new data and the
            // manager is told to drop everything; n_kv does not decrease, so
            // without the reset the old chunks would be kept
            pass = phase(n_kv_max, false)
                    && phase(n_kv_max / 2, false)
                    && (kvex_kv_host_attn_reset(cache_id), true)
                    && phase(n_kv_max, true);
        }
        pass = pass && max_err < tol;

        printf("%-24s %s  max_err=%.6f (tol %.6f)\n", name, pass ? "PASS" : "FAIL", max_err, tol);
        if (pass) {
            n_pass++;
        } else {
            n_fail++;
        }

        cudaStreamDestroy(stream);
        free(Q);
        cudaFreeHost(K);
        cudaFreeHost(V);
        if (q8) {
            cudaFreeHost(K_ref);
            cudaFreeHost(V_ref);
        }
        cudaFree(q_dev);
        cudaFree(out_dev);
    };

    run_rewind_case("rewind + reset", device, q8);

    // multilayer: one cache with several layers, each with its own K/V store.
    // every layer must attend to its own KV, not to another layer's. the n_kv
    // phases grow over the same store, so the per-layer compressed state is
    // exercised incrementally (each layer compresses its own new chunks)
    auto run_multilayer_case = [&](const char * name, int n_layers, const std::vector<int> & n_kv_phases, int dev, bool q8) {
        const int n_kv = *std::max_element(n_kv_phases.begin(), n_kv_phases.end());
        const int64_t kv_stride = (int64_t) n_kv * n_head_kv * head_dim; // elements
        const size_t  kv_elems  = (size_t) kv_stride;

        std::vector<void *>  K(n_layers), V(n_layers);
        std::vector<half *>  K_ref(n_layers), V_ref(n_layers);

        for (int l = 0; l < n_layers; ++l) {
            if (q8) {
                const size_t kv_blocks = kv_elems / 32;
                q8_0_block * Kq = nullptr, * Vq = nullptr;
                cudaMallocHost(&Kq, kv_blocks * sizeof(q8_0_block));
                cudaMallocHost(&Vq, kv_blocks * sizeof(q8_0_block));
                cudaMallocHost(&K_ref[l], kv_elems * sizeof(half));
                cudaMallocHost(&V_ref[l], kv_elems * sizeof(half));
                K[l] = Kq;
                V[l] = Vq;
                for (size_t i = 0; i < kv_blocks; ++i) {
                    float xk[32], xv[32];
                    for (int j = 0; j < 32; ++j) {
                        xk[j] = rand_f32();
                        xv[j] = rand_f32();
                    }
                    quantize_q8_0_block(xk, Kq[i]);
                    quantize_q8_0_block(xv, Vq[i]);
                    for (int j = 0; j < 32; ++j) {
                        K_ref[l][i * 32 + j] = dequant_q8_0(&Kq[i], j);
                        V_ref[l][i * 32 + j] = dequant_q8_0(&Vq[i], j);
                    }
                }
            } else {
                cudaMallocHost(&K[l], kv_elems * sizeof(half));
                cudaMallocHost(&V[l], kv_elems * sizeof(half));
                K_ref[l] = (half *) K[l];
                V_ref[l] = (half *) V[l];
                for (size_t i = 0; i < kv_elems; ++i) {
                    K_ref[l][i] = __float2half(rand_f32());
                    V_ref[l][i] = __float2half(rand_f32());
                }
            }
        }

        const size_t q_elems = (size_t) n_head * head_dim;
        float * Q = (float *) malloc(q_elems * sizeof(float));

        if (cudaSetDevice(dev) != cudaSuccess) {
            fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed for %s\n", dev, name);
            n_fail++;
            return;
        }

        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);

        float * q_dev   = nullptr, * out_dev = nullptr;
        cudaMalloc(&q_dev, q_elems * sizeof(float));
        cudaMalloc(&out_dev, q_elems * sizeof(float));
        for (size_t i = 0; i < q_elems; ++i) {
            Q[i] = rand_f32();
        }
        cudaMemcpy(q_dev, Q, q_elems * sizeof(float), cudaMemcpyHostToDevice);

        const int64_t k_stream_stride_bytes = q8 ? (kv_stride / 32) * (int64_t) sizeof(q8_0_block) : kv_stride * (int64_t) sizeof(half);
        int32_t cache_id = kvex_kv_host_attn_register_cache(1, n_layers, k_stream_stride_bytes, k_stream_stride_bytes,
                                                            n_head, n_head_kv, head_dim, q8, q8,
                                                            0, (uint32_t) n_kv);
        std::vector<int32_t> handle(n_layers, -1);
        for (int l = 0; l < n_layers; ++l) {
            handle[l] = kvex_kv_host_attn_register_layer(K[l], V[l], cache_id);
        }

        const int64_t q_nb1 = (int64_t) head_dim * n_head * sizeof(float);
        const int64_t q_nb2 = (int64_t) head_dim * sizeof(float);
        const int64_t q_nb3 = (int64_t) head_dim * n_head * sizeof(float);

        bool pass = cache_id >= 0;
        float max_err = 0.0f;

        if (pass) {
            for (int l = 0; l < n_layers; ++l) {
                if (handle[l] < 0) {
                    pass = false;
                    break;
                }
            }
        }

        if (pass) {
            for (int ph = 0; ph < (int) n_kv_phases.size(); ++ph) {
                const int n_kv1 = n_kv_phases[ph];
                kvex_kv_host_attn_update_state(cache_id, 0, &n_kv1, 1);

                for (int l = 0; l < n_layers; ++l) {
                    float layer_err = 0.0f;
                    const bool ok = kvex_kv_host_attn_attn(handle[l], (void *) stream, q_dev, out_dev,
                            1, 1, q_nb1, q_nb2, q_nb3, scale);
                    cudaStreamSynchronize(stream);

                    float * out_host = (float *) malloc(q_elems * sizeof(float));
                    float * ref      = (float *) malloc(q_elems * sizeof(float));
                    cudaMemcpy(out_host, out_dev, q_elems * sizeof(float), cudaMemcpyDeviceToHost);
                    reference_attn(Q, K_ref[l], V_ref[l], ref, 1, &n_kv1, 1, n_head, n_head_kv, head_dim, kv_stride, scale);

                    for (size_t i = 0; i < q_elems; ++i) {
                        const float e = fabsf(out_host[i] - ref[i]);
                        if (e > layer_err) {
                            layer_err = e;
                        }
                    }
                    printf("  phase %d layer %d: ok=%d max_err=%.6f\n", ph, l, ok, layer_err);
                    if (layer_err > max_err) {
                        max_err = layer_err;
                    }
                    pass = pass && ok && layer_err < tol;
                    free(out_host);
                    free(ref);
                }
            }
        }

        printf("%-24s %s  max_err=%.6f (tol %.6f)\n", name, pass ? "PASS" : "FAIL", max_err, tol);
        if (pass) {
            n_pass++;
        } else {
            n_fail++;
        }

        cudaStreamDestroy(stream);
        free(Q);
        for (int l = 0; l < n_layers; ++l) {
            cudaFreeHost(K[l]);
            cudaFreeHost(V[l]);
            if (q8) {
                cudaFreeHost(K_ref[l]);
                cudaFreeHost(V_ref[l]);
            }
        }
        cudaFree(q_dev);
        cudaFree(out_dev);
    };

    // n_kv well above the chunk size so several full chunks are compressed;
    // the second phase grows n_kv on the same store (per-layer incremental state)
    run_multilayer_case("multilayer 3", 3, { 1024, 2048 }, device, q8);

    // dual device: the same case on every CUDA device; the staging of each
    // device is allocated lazily on first use, exactly as in the real op
    int n_dev = 0;
    cudaGetDeviceCount(&n_dev);
    for (int d = 0; d < n_dev; ++d) {
        std::string name = (q8 ? "dual device q8 " : "dual device ") + std::to_string(d);
        run_case(name.c_str(), 1, 0, 1, { 2048 }, 1, d, q8);
    }

    printf("\n%d/%d cases passed\n", n_pass, n_pass + n_fail);
    return n_fail == 0 ? 0 : 1;
}
