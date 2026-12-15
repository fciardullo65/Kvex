// Kvex Module B standalone test: manager streaming attention vs a CPU reference.
//
// cases:
//   merge:       Inc 2 (T3) gate: the spec Part 5 merge math, pure host (no
//                CUDA): N=2/3 KV branches, n_q in {1, 4}, GQA 24/4, F16/q8_0.
//                --merge-only runs just these and needs no GPU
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
    bool   raw       = false;
    bool   merge_only = false;
    double comp_vram = 0.0;
    const int mat_streams = 2; // materialized buffer stream count (fill cases)

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "-d")    && i + 1 < argc) { device     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-b")    && i + 1 < argc) { block_size = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-nh")   && i + 1 < argc) { n_head     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-nhk")  && i + 1 < argc) { n_head_kv  = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-hd")   && i + 1 < argc) { head_dim   = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-tol")  && i + 1 < argc) { tol        = (float) atof(argv[++i]); }
        else if (!strcmp(argv[i], "--q8"))    { q8        = true; }
        else if (!strcmp(argv[i], "--comp"))  { comp      = true; }
        else if (!strcmp(argv[i], "--raw"))   { raw       = true; }
        else if (!strcmp(argv[i], "--merge-only")) { merge_only = true; }
        else if (!strcmp(argv[i], "--comp-vram") && i + 1 < argc) { comp_vram = std::string(argv[++i]) == "auto" ? -1.0 : atof(argv[i]); }
    }

    if (comp && raw) {
        fprintf(stderr, "TEST FAIL: --comp and --raw are exclusive\n");
        return 1;
    }

    if (head_dim != 128 && head_dim != 256) {
        fprintf(stderr, "TEST FAIL: head_dim must be 128 or 256\n");
        return 1;
    }
    const float scale = 1.0f / sqrtf((float) head_dim);

    int n_pass = 0, n_fail = 0;

    // Inc 2 (T3) gate: the merge math of the spec Part 5, pure host (no CUDA).
    // N contiguous KV branches (the multi-tier split) each attend their own run
    // (causal, anchored to the query row) and produce a partial output (rounded
    // to F16 like the partial store) + an LSE (F32); the merge
    //   M = max_b lse_b; w_b = exp(lse_b - M); out = sum_b w_b o_b / sum_b w_b
    // must reconstruct the naive F32 attention within max-abs 3e-3 and
    // per-row cosine 0.9999. Model shapes: GQA 24/4, head_dim 256.
    const int m_n_head    = 24;
    const int m_n_head_kv = 4;
    const int m_head_dim  = 256;
    const float m_scale   = 1.0f / sqrtf((float) m_head_dim);
    const float m_tol_abs = 3e-3f;
    const float m_tol_cos = 0.9999f;

    auto run_merge_case = [&](const char * name, const std::vector<int> & branches, int n_q, bool q8) {
        int n_kv = 0;
        for (int n : branches) {
            n_kv += n;
        }
        const int64_t kv_elems = (int64_t) n_kv * m_n_head_kv * m_head_dim;

        // the store: F16, or q8_0 quantized and dequantized back (the branches
        // and the reference read the same dequantized values)
        std::vector<half> K(kv_elems), V(kv_elems);
        if (q8) {
            std::vector<q8_0_block> Kq((size_t) kv_elems / 32), Vq((size_t) kv_elems / 32);
            for (size_t i = 0; i < Kq.size(); ++i) {
                float xk[32], xv[32];
                for (int j = 0; j < 32; ++j) {
                    xk[j] = rand_f32();
                    xv[j] = rand_f32();
                }
                quantize_q8_0_block(xk, Kq[i]);
                quantize_q8_0_block(xv, Vq[i]);
            }
            for (int64_t i = 0; i < kv_elems; ++i) {
                K[i] = dequant_q8_0(&Kq[i / 32], (int) (i % 32));
                V[i] = dequant_q8_0(&Vq[i / 32], (int) (i % 32));
            }
        } else {
            for (int64_t i = 0; i < kv_elems; ++i) {
                K[i] = __float2half(rand_f32());
                V[i] = __float2half(rand_f32());
            }
        }

        std::vector<float> Q((size_t) n_q * m_n_head * m_head_dim);
        for (float & x : Q) {
            x = rand_f32();
        }

        // per-branch partials: the normalized output rounded to F16 (the
        // partial store type) + the LSE (F32). a branch past the causal limit
        // of a query row keeps the empty partial (lse = -inf, skipped at merge)
        const size_t n_branch = branches.size();
        std::vector<float> o_part(n_branch * n_q * m_n_head * m_head_dim, 0.0f);
        std::vector<float> lse(n_branch * n_q * m_n_head, -INFINITY);
        std::vector<float> logits;

        int start = 0;
        for (size_t b = 0; b < n_branch; ++b) {
            const int end = start + branches[b];
            for (int i = 0; i < n_q; ++i) {
                const int lim = std::min(end, n_kv - n_q + i + 1);
                if (start >= lim) {
                    continue;
                }
                for (int h = 0; h < m_n_head; ++h) {
                    const int kv_h = h / (m_n_head / m_n_head_kv);
                    const float * q = &Q[((size_t) i * m_n_head + h) * m_head_dim];
                    logits.assign(lim - start, 0.0f);
                    float m = -INFINITY;
                    for (int p = start; p < lim; ++p) {
                        const half * k = &K[((size_t) p * m_n_head_kv + kv_h) * m_head_dim];
                        float dot = 0.0f;
                        for (int d = 0; d < m_head_dim; ++d) {
                            dot += q[d] * __half2float(k[d]);
                        }
                        logits[p - start] = dot * m_scale;
                        m = fmaxf(m, logits[p - start]);
                    }
                    float S = 0.0f;
                    std::vector<float> acc(m_head_dim, 0.0f);
                    for (int j = 0; j < (int) logits.size(); ++j) {
                        const float e = expf(logits[j] - m);
                        S += e;
                        const half * v = &V[((size_t) (start + j) * m_n_head_kv + kv_h) * m_head_dim];
                        for (int d = 0; d < m_head_dim; ++d) {
                            acc[d] += e * __half2float(v[d]);
                        }
                    }
                    const size_t base = ((b * n_q + i) * m_n_head + h) * m_head_dim;
                    for (int d = 0; d < m_head_dim; ++d) {
                        o_part[base + d] = __half2float(__float2half(acc[d] / S));
                    }
                    lse[(b * n_q + i) * m_n_head + h] = m + logf(S);
                }
            }
            start = end;
        }

        // merge (spec Part 5, exact in F32) + naive reference + metrics
        std::vector<float> out((size_t) n_q * m_n_head * m_head_dim, 0.0f);
        float max_abs = 0.0f, min_cos = 1.0f;
        for (int i = 0; i < n_q; ++i) {
            for (int h = 0; h < m_n_head; ++h) {
                const int kv_h = h / (m_n_head / m_n_head_kv);
                const float * q = &Q[((size_t) i * m_n_head + h) * m_head_dim];

                float M = -INFINITY;
                for (size_t b = 0; b < n_branch; ++b) {
                    M = fmaxf(M, lse[(b * n_q + i) * m_n_head + h]);
                }
                float wsum = 0.0f;
                std::vector<float> o(m_head_dim, 0.0f);
                for (size_t b = 0; b < n_branch; ++b) {
                    const float lse_b = lse[(b * n_q + i) * m_n_head + h];
                    if (lse_b == -INFINITY) {
                        continue;
                    }
                    const float w = expf(lse_b - M);
                    wsum += w;
                    const float * ob = &o_part[((b * n_q + i) * m_n_head + h) * m_head_dim];
                    for (int d = 0; d < m_head_dim; ++d) {
                        o[d] += w * ob[d];
                    }
                }
                for (int d = 0; d < m_head_dim; ++d) {
                    out[((size_t) i * m_n_head + h) * m_head_dim + d] = o[d] / wsum;
                }

                // reference: full causal row, two-pass softmax in F32
                const int lim = n_kv - n_q + i + 1;
                std::vector<float> P(lim, 0.0f);
                float m = -INFINITY;
                for (int p = 0; p < lim; ++p) {
                    const half * k = &K[((size_t) p * m_n_head_kv + kv_h) * m_head_dim];
                    float dot = 0.0f;
                    for (int d = 0; d < m_head_dim; ++d) {
                        dot += q[d] * __half2float(k[d]);
                    }
                    P[p] = dot * m_scale;
                    m = fmaxf(m, P[p]);
                }
                float S = 0.0f;
                std::vector<float> r(m_head_dim, 0.0f);
                for (int p = 0; p < lim; ++p) {
                    P[p] = expf(P[p] - m);
                    S += P[p];
                    const half * v = &V[((size_t) p * m_n_head_kv + kv_h) * m_head_dim];
                    for (int d = 0; d < m_head_dim; ++d) {
                        r[d] += P[p] * __half2float(v[d]);
                    }
                }

                // metrics: max-abs over the row, cosine per row
                const size_t base = ((size_t) i * m_n_head + h) * m_head_dim;
                float dot = 0.0f, no = 0.0f, nr = 0.0f;
                for (int d = 0; d < m_head_dim; ++d) {
                    const float o_d = out[base + d];
                    const float r_d = r[d] / S;
                    max_abs = fmaxf(max_abs, fabsf(o_d - r_d));
                    dot  += o_d * r_d;
                    no   += o_d * o_d;
                    nr   += r_d * r_d;
                }
                min_cos = fminf(min_cos, dot / sqrtf(no * nr));
            }
        }

        const bool pass = max_abs <= m_tol_abs && min_cos >= m_tol_cos;
        printf("%-24s %s  max_abs=%.6f (tol %.6f)  min_cos=%.6f (tol %.6f)\n",
                name, pass ? "PASS" : "FAIL", max_abs, m_tol_abs, min_cos, m_tol_cos);
        if (pass) {
            n_pass++;
        } else {
            n_fail++;
        }
    };

    // N in {2, 3}, n_q in {1, 4}, F16 + q8_0 KV. the tail splits leave the
    // queries before the last branch with empty partials (n_q > 1)
    struct merge_test {
        const char * name;
        std::vector<int> branches;
        int n_q;
        bool q8;
    };
    const std::vector<merge_test> merge_tests = {
        { "merge N2 nq1 f16",      { 3584, 512       }, 1, false },
        { "merge N2 nq1 q8",       { 3584, 512       }, 1, true  },
        { "merge N2 nq4 f16",      { 3584, 512       }, 4, false },
        { "merge N2 nq4 tail f16", { 4094, 2         }, 4, false },
        { "merge N2 nq4 tail q8",  { 4094, 2         }, 4, true  },
        { "merge N3 nq1 f16",      { 2048, 1536, 512 }, 1, false },
        { "merge N3 nq4 f16",      { 2048, 1536, 512 }, 4, false },
        { "merge N3 nq4 tail f16", { 3584, 510, 2    }, 4, false },
        { "merge N3 nq4 tail q8",  { 3584, 510, 2    }, 4, true  },
    };
    for (const auto & t : merge_tests) {
        run_merge_case(t.name, t.branches, t.n_q, t.q8);
    }
    if (merge_only) {
        printf("\n%d/%d merge cases passed\n", n_pass, n_pass + n_fail);
        return n_fail == 0 ? 0 : 1;
    }

    if (!kvex_kv_host_attn_init(block_size, comp, comp_vram, (comp || raw) ? mat_streams : 0)) {
        fprintf(stderr, "TEST FAIL: manager init failed\n");
        return 1;
    }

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

    // materialized fill: the chunks + the partial tail of the ubatch streams
    // are written into the contiguous buffer (decompressed when compressed,
    // raw copy in raw pool mode); the buffer bytes must equal the store bytes
    // (the buffer holds the raw store type). only with the KV pool (comp or
    // raw). the phases grow n_kv so the chunks are written incrementally, as
    // in the real forwards
    if (comp || raw) {
        auto run_fill_case = [&](const char * name, int n_stream_cache, int s0, int ns,
                                 const std::vector<std::vector<int>> & phases, int dev, bool q8) {
            int n_kv_max = 0;
            for (const auto & ph : phases) {
                for (int n : ph) {
                    n_kv_max = std::max(n_kv_max, n);
                }
            }
            const int64_t kv_stride = (int64_t) n_kv_max * n_head_kv * head_dim; // elements
            const size_t  kv_elems  = (size_t) n_stream_cache * kv_stride;

            void * K = nullptr, * V = nullptr;
            if (q8) {
                const size_t kv_blocks = kv_elems / 32;
                q8_0_block * Kq = nullptr, * Vq = nullptr;
                cudaMallocHost(&Kq, kv_blocks * sizeof(q8_0_block));
                cudaMallocHost(&Vq, kv_blocks * sizeof(q8_0_block));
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
                }
            } else {
                cudaMallocHost(&K, kv_elems * sizeof(half));
                cudaMallocHost(&V, kv_elems * sizeof(half));
                for (size_t i = 0; i < kv_elems; ++i) {
                    ((half *) K)[i] = __float2half(rand_f32());
                    ((half *) V)[i] = __float2half(rand_f32());
                }
            }

            if (cudaSetDevice(dev) != cudaSuccess) {
                fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed for %s\n", dev, name);
                n_fail++;
                return;
            }

            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);

            const int64_t k_stream_stride_bytes = q8 ? (kv_stride / 32) * (int64_t) sizeof(q8_0_block) : kv_stride * (int64_t) sizeof(half);
            int32_t cache_id = kvex_kv_host_attn_register_cache(n_stream_cache, 1, k_stream_stride_bytes, k_stream_stride_bytes,
                                                                n_head, n_head_kv, head_dim, q8, q8,
                                                                0, (uint32_t) n_kv_max);
            int32_t handle = kvex_kv_host_attn_register_layer(K, V, cache_id);

            bool pass = cache_id >= 0 && handle >= 0;
            size_t n_bad = SIZE_MAX;

            if (pass) {
                // store bytes per token (the buffer holds the raw store type)
                const size_t bk = q8 ? (size_t) n_head_kv * head_dim / 32 * sizeof(q8_0_block)
                                     : (size_t) n_head_kv * head_dim * sizeof(half);
                std::vector<int> n_kv_now(ns, 0);
                for (const auto & ph : phases) {
                    for (int st = 0; st < ns; ++st) {
                        n_kv_now[st] = ph[st];
                    }
                    kvex_kv_host_attn_update_state(cache_id, s0, n_kv_now.data(), ns);
                    const bool ok = kvex_kv_host_attn_fill(handle, (void *) stream);
                    cudaStreamSynchronize(stream);
                    pass = pass && ok;
                }

                // steady-state refill: no metadata change, the manager skips
                // the status sync. the buffer must come out identical
                {
                    const bool ok = kvex_kv_host_attn_fill(handle, (void *) stream);
                    cudaStreamSynchronize(stream);
                    pass = pass && ok;
                }

                // verify the buffer bytes against the store of the ubatch streams
                void * mk = nullptr, * mv = nullptr;
                size_t ksb = 0, vsb = 0, bk2 = 0, bv = 0;
                if (kvex_kv_host_attn_mat_ptr(handle, dev, &mk, &mv, &ksb, &vsb, &bk2, &bv)) {
                    const size_t nb = (size_t) mat_streams * ksb; // the buffer holds mat_streams slices
                    char * hbuf  = (char *) malloc(nb);
                    char * hbufv = (char *) malloc((size_t) mat_streams * vsb);
                    cudaMemcpy(hbuf,  mk, nb, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hbufv, mv, (size_t) mat_streams * vsb, cudaMemcpyDeviceToHost);
                    n_bad = 0;
                    const char * k_bad_buf = nullptr, * k_bad_store = nullptr;
                    const char * v_bad_buf = nullptr, * v_bad_store = nullptr;
                    for (int st = 0; st < ns; ++st) {
                        const int s_abs  = s0 + st;
                        const int n_kv_s = n_kv_now[st];
                        const char * ks  = (const char *) K + (size_t) s_abs * k_stream_stride_bytes;
                        const char * vs  = (const char *) V + (size_t) s_abs * k_stream_stride_bytes;
                        for (int t = 0; t < n_kv_s; ++t) {
                            if (memcmp(hbuf  + ((size_t) st * ksb) + (size_t) t * bk, ks + (size_t) t * bk, bk) != 0) {
                                n_bad++;
                                if (!k_bad_buf) {
                                    k_bad_buf   = hbuf  + ((size_t) st * ksb) + (size_t) t * bk;
                                    k_bad_store = ks + (size_t) t * bk;
                                }
                            }
                            if (memcmp(hbufv + ((size_t) st * vsb) + (size_t) t * bv, vs + (size_t) t * bv, bv) != 0) {
                                n_bad++;
                                if (!v_bad_buf) {
                                    v_bad_buf   = hbufv + ((size_t) st * vsb) + (size_t) t * bv;
                                    v_bad_store = vs + (size_t) t * bv;
                                }
                            }
                        }
                    }
                    if (n_bad > 0) {
                        auto hexdump = [](const char * name, const char * buf, const char * store) {
                            if (!buf) {
                                return;
                            }
                            printf("  %s first bad token: buf  ", name);
                            for (int j = 0; j < 16; ++j) {
                                printf("%02x", (unsigned char) buf[j]);
                            }
                            printf("\n  %s                   store ", name);
                            for (int j = 0; j < 16; ++j) {
                                printf("%02x", (unsigned char) store[j]);
                            }
                            printf("\n");
                        };
                        hexdump("K", k_bad_buf, k_bad_store);
                        hexdump("V", v_bad_buf, v_bad_store);
                    }
                    free(hbuf);
                    free(hbufv);
                } else {
                    n_bad = 1;
                }
                pass = pass && n_bad == 0;
            }

            printf("%-24s %s  bad_tokens=%zu\n", name, pass ? "PASS" : "FAIL", n_bad);
            if (pass) {
                n_pass++;
            } else {
                n_fail++;
            }

            cudaStreamDestroy(stream);
            cudaFreeHost(K);
            cudaFreeHost(V);
        };

        // a few full chunks + a partial tail; cblk of these shapes divides the
        // block, so the chunks stay aligned with the FA block boundaries
        run_fill_case("fill n_kv=3099",     1, 0, 1, { { 3099 } },          device, q8);
        run_fill_case("fill multistream",   2, 0, 2, { { 3099, 2053 } },    device, q8);
        run_fill_case("fill multislot s0=1", 3, 1, 2, { { 2053, 3099 } },   device, q8);

        // 256 full chunks: the decompress spans two H2D batches (MAT_RAM_BATCH
        // = 128), so the batched array/status offsets are exercised
        run_fill_case("fill n_kv=8192",     1, 0, 1, { { 8192 } },          device, q8);

        // the fill on the device ring store: the store holds only the recent
        // tokens, the chunks are compressed incrementally from the ring. the
        // phase growth stays under ring_size - cblk so the ring still holds the
        // tokens of the chunks compressed in the phase; the final tail (n_full
        // mod 545 = 539) wraps the ring
        auto run_fill_ring_case = [&](const char * name, int ring_size, const std::vector<int> & phases, int dev, bool q8) {
            const int n_kv_max = phases.back();
            const size_t elems = (size_t) n_head_kv * (size_t) head_dim;
            const size_t bpt   = q8 ? elems / 32 * 34 : elems * 2;

            // the ring store (device) + the full context on the host (reference)
            char * Kring = nullptr, * Vring = nullptr;
            char * Kh = nullptr, * Vh = nullptr;
            cudaMalloc(&Kring, (size_t) ring_size * bpt);
            cudaMalloc(&Vring, (size_t) ring_size * bpt);
            Kh = (char *) malloc((size_t) n_kv_max * bpt);
            Vh = (char *) malloc((size_t) n_kv_max * bpt);
            for (size_t i = 0; i < (size_t) n_kv_max * bpt; ++i) {
                Kh[i] = (char) (rand_f32() * 256.0f);
                Vh[i] = (char) (rand_f32() * 256.0f);
            }

            if (cudaSetDevice(dev) != cudaSuccess) {
                fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed for %s\n", dev, name);
                n_fail++;
                return;
            }

            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);

            const int64_t stride = (int64_t) ring_size * (int64_t) bpt;
            int32_t cache_id = kvex_kv_host_attn_register_cache(1, 1, stride, stride,
                                                                n_head, n_head_kv, head_dim, q8, q8,
                                                                (uint32_t) ring_size, (uint32_t) n_kv_max);
            int32_t handle = kvex_kv_host_attn_register_layer(Kring, Vring, cache_id);

            bool pass = cache_id >= 0 && handle >= 0;
            size_t n_bad = SIZE_MAX;

            if (pass) {
                int n_prev = 0;
                for (int n_kv_new : phases) {
                    // write the new tokens to the ring at their absolute positions
                    for (int t = n_prev; t < n_kv_new; ++t) {
                        const int p = t % ring_size;
                        cudaMemcpy(Kring + (size_t) p * bpt, Kh + (size_t) t * bpt, bpt, cudaMemcpyHostToDevice);
                        cudaMemcpy(Vring + (size_t) p * bpt, Vh + (size_t) t * bpt, bpt, cudaMemcpyHostToDevice);
                    }
                    n_prev = n_kv_new;
                    kvex_kv_host_attn_update_state(cache_id, 0, &n_kv_new, 1);
                    const bool ok = kvex_kv_host_attn_fill(handle, (void *) stream);
                    cudaStreamSynchronize(stream);
                    pass = pass && ok;
                }

                // steady-state refill: no metadata change, the manager skips
                // the status sync. the buffer must come out identical
                {
                    const bool ok = kvex_kv_host_attn_fill(handle, (void *) stream);
                    cudaStreamSynchronize(stream);
                    pass = pass && ok;
                }

                void * mk = nullptr, * mv = nullptr;
                size_t ksb = 0, vsb = 0, bk = 0, bv = 0;
                if (kvex_kv_host_attn_mat_ptr(handle, dev, &mk, &mv, &ksb, &vsb, &bk, &bv)) {
                    char * hbuf  = (char *) malloc(ksb);
                    char * hbufv = (char *) malloc(vsb);
                    cudaMemcpy(hbuf,  mk, ksb, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hbufv, mv, vsb, cudaMemcpyDeviceToHost);
                    n_bad = 0;
                    const char * k_bad_buf = nullptr, * k_bad_store = nullptr;
                    const char * v_bad_buf = nullptr, * v_bad_store = nullptr;
                    for (int t = 0; t < n_kv_max; ++t) {
                        if (memcmp(hbuf  + (size_t) t * bk, Kh + (size_t) t * bk, bk) != 0) {
                            n_bad++;
                            if (!k_bad_buf) {
                                k_bad_buf   = hbuf  + (size_t) t * bk;
                                k_bad_store = Kh + (size_t) t * bk;
                            }
                        }
                        if (memcmp(hbufv + (size_t) t * bv, Vh + (size_t) t * bv, bv) != 0) {
                            n_bad++;
                            if (!v_bad_buf) {
                                v_bad_buf   = hbufv + (size_t) t * bv;
                                v_bad_store = Vh + (size_t) t * bv;
                            }
                        }
                    }
                    if (n_bad > 0) {
                        auto hexdump = [](const char * name, const char * buf, const char * store) {
                            if (!buf) {
                                return;
                            }
                            printf("  %s first bad token: buf  ", name);
                            for (int j = 0; j < 16; ++j) {
                                printf("%02x", (unsigned char) buf[j]);
                            }
                            printf("\n  %s                   store ", name);
                            for (int j = 0; j < 16; ++j) {
                                printf("%02x", (unsigned char) store[j]);
                            }
                            printf("\n");
                        };
                        hexdump("K", k_bad_buf, k_bad_store);
                        hexdump("V", v_bad_buf, v_bad_store);
                    }
                    free(hbuf);
                    free(hbufv);
                } else {
                    n_bad = 1;
                }
                pass = pass && n_bad == 0;
            }

            printf("%-24s %s  bad_tokens=%zu\n", name, pass ? "PASS" : "FAIL", n_bad);
            if (pass) {
                n_pass++;
            } else {
                n_fail++;
            }

            cudaStreamDestroy(stream);
            cudaFree(Kring);
            cudaFree(Vring);
            free(Kh);
            free(Vh);
        };

        run_fill_ring_case("fill ring", 545, { 512, 1024, 1536, 2048, 2560, 3072, 3272 }, device, q8);

        // long-context fill at server scale: 64k ctx in one fill (2048 chunks,
        // 16 nvCOMP/H2D batches); ring 545 with 512-token phases, exactly the
        // prompt chunking, final tail wrapping the ring
        run_fill_case("fill 64k", 1, 0, 1, { { 65536 } }, device, q8);
        {
            std::vector<int> phases;
            for (int n = 512; n <= 65536; n += 512) {
                phases.push_back(n);
            }
            phases.push_back(65600);
            run_fill_ring_case("fill ring 64k", 545, phases, device, q8);
        }
    }

    // gather-FA fill: the dense raw pool (device buffer allocated by the test,
    // the same layout the cache allocates: token-major per stream,
    // [head_dim, n_head_kv, pool_ctx, streams]) receives the complete chunks at
    // their fixed offsets at the append time and the partial tail from the
    // fill (fill_ptrs targets the pool base); the pool bytes must equal the
    // store bytes. raw mode only
    if (raw) {
        // the pool chunk size mirrors the manager's selection: the largest
        // divisor of the block that keeps one chunk at or below 64 KiB
        auto pool_cblk = [&](size_t bpt) -> int {
            const int limit = (int) (65536 / bpt);
            for (int d = block_size; d >= 1; --d) {
                if (block_size % d == 0 && d <= limit) {
                    return d;
                }
            }
            return 1;
        };
        auto pool_ctx_of = [&](int n_kv_max, int cblk) -> uint32_t {
            return (uint32_t) (((n_kv_max + cblk - 1) / cblk) * cblk);
        };

        auto run_gather_case = [&](const char * name, int n_stream_cache, int s0, int ns,
                                   const std::vector<std::vector<int>> & phases, int dev, bool q8) {
            int n_kv_max = 0;
            for (const auto & ph : phases) {
                for (int n : ph) {
                    n_kv_max = std::max(n_kv_max, n);
                }
            }
            const size_t elems = (size_t) n_head_kv * (size_t) head_dim;
            const size_t bpt   = q8 ? elems / 32 * 34 : elems * 2;
            const int    cblk  = pool_cblk(bpt);
            const uint32_t pool_ctx = pool_ctx_of(n_kv_max, cblk);

            const int64_t kv_stride = (int64_t) n_kv_max * n_head_kv * head_dim; // elements
            const size_t  kv_elems  = (size_t) n_stream_cache * kv_stride;

            void * K = nullptr, * V = nullptr;
            if (q8) {
                const size_t kv_blocks = kv_elems / 32;
                q8_0_block * Kq = nullptr, * Vq = nullptr;
                cudaMallocHost(&Kq, kv_blocks * sizeof(q8_0_block));
                cudaMallocHost(&Vq, kv_blocks * sizeof(q8_0_block));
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
                }
            } else {
                cudaMallocHost(&K, kv_elems * sizeof(half));
                cudaMallocHost(&V, kv_elems * sizeof(half));
                for (size_t i = 0; i < kv_elems; ++i) {
                    ((half *) K)[i] = __float2half(rand_f32());
                    ((half *) V)[i] = __float2half(rand_f32());
                }
            }

            if (cudaSetDevice(dev) != cudaSuccess) {
                fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed for %s\n", dev, name);
                n_fail++;
                return;
            }

            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);

            const size_t pool_bytes = (size_t) n_stream_cache * pool_ctx * bpt;
            char * pk = nullptr, * pv = nullptr;
            cudaMalloc(&pk, pool_bytes);
            cudaMalloc(&pv, pool_bytes);
            cudaMemset(pk, 0, pool_bytes);
            cudaMemset(pv, 0, pool_bytes);

            const int64_t k_stream_stride_bytes = q8 ? (kv_stride / 32) * (int64_t) sizeof(q8_0_block) : kv_stride * (int64_t) sizeof(half);
            int32_t cache_id = kvex_kv_host_attn_register_cache(n_stream_cache, 1, k_stream_stride_bytes, k_stream_stride_bytes,
                                                                n_head, n_head_kv, head_dim, q8, q8,
                                                                0, (uint32_t) n_kv_max);
            int32_t handle = kvex_kv_host_attn_register_layer(K, V, cache_id);
            kvex_kv_host_attn_set_gather_pool(handle, nullptr, pk, nullptr, pv, pool_ctx, pool_ctx);

            bool pass = cache_id >= 0 && handle >= 0;
            size_t n_bad = SIZE_MAX;

            if (pass) {
                std::vector<int> n_kv_now(ns, 0);
                for (const auto & ph : phases) {
                    for (int st = 0; st < ns; ++st) {
                        n_kv_now[st] = ph[st];
                    }
                    kvex_kv_host_attn_update_state(cache_id, s0, n_kv_now.data(), ns);
                    const bool ok = kvex_kv_host_attn_fill_ptrs(handle, (void *) stream, pk, pv);
                    cudaStreamSynchronize(stream);
                    pass = pass && ok;
                }

                // steady-state refill: no metadata change, the pool must come out identical
                {
                    const bool ok = kvex_kv_host_attn_fill_ptrs(handle, (void *) stream, pk, pv);
                    cudaStreamSynchronize(stream);
                    pass = pass && ok;
                }

                char * hbuf  = (char *) malloc(pool_bytes);
                char * hbufv = (char *) malloc(pool_bytes);
                cudaMemcpy(hbuf,  pk, pool_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(hbufv, pv, pool_bytes, cudaMemcpyDeviceToHost);
                n_bad = 0;
                const char * k_bad_buf = nullptr, * k_bad_store = nullptr;
                const char * v_bad_buf = nullptr, * v_bad_store = nullptr;
                for (int st = 0; st < ns; ++st) {
                    const int s_abs  = s0 + st;
                    const int n_kv_s = n_kv_now[st];
                    const char * ks  = (const char *) K + (size_t) s_abs * k_stream_stride_bytes;
                    const char * vs  = (const char *) V + (size_t) s_abs * k_stream_stride_bytes;
                    for (int t = 0; t < n_kv_s; ++t) {
                        if (memcmp(hbuf  + ((size_t) s_abs * pool_ctx + (size_t) t) * bpt, ks + (size_t) t * bpt, bpt) != 0) {
                            n_bad++;
                            if (!k_bad_buf) {
                                k_bad_buf   = hbuf  + ((size_t) s_abs * pool_ctx + (size_t) t) * bpt;
                                k_bad_store = ks + (size_t) t * bpt;
                            }
                        }
                        if (memcmp(hbufv + ((size_t) s_abs * pool_ctx + (size_t) t) * bpt, vs + (size_t) t * bpt, bpt) != 0) {
                            n_bad++;
                            if (!v_bad_buf) {
                                v_bad_buf   = hbufv + ((size_t) s_abs * pool_ctx + (size_t) t) * bpt;
                                v_bad_store = vs + (size_t) t * bpt;
                            }
                        }
                    }
                }
                if (n_bad > 0) {
                    auto hexdump = [](const char * name, const char * buf, const char * store) {
                        if (!buf) {
                            return;
                        }
                        printf("  %s first bad token: pool ", name);
                        for (int j = 0; j < 16; ++j) {
                            printf("%02x", (unsigned char) buf[j]);
                        }
                        printf("\n  %s                   store ", name);
                        for (int j = 0; j < 16; ++j) {
                            printf("%02x", (unsigned char) store[j]);
                        }
                        printf("\n");
                    };
                    hexdump("K", k_bad_buf, k_bad_store);
                    hexdump("V", v_bad_buf, v_bad_store);
                }
                free(hbuf);
                free(hbufv);
                pass = pass && n_bad == 0;
            }

            printf("%-24s %s  bad_tokens=%zu\n", name, pass ? "PASS" : "FAIL", n_bad);
            if (pass) {
                n_pass++;
            } else {
                n_fail++;
            }

            cudaStreamDestroy(stream);
            cudaFree(pk);
            cudaFree(pv);
            cudaFreeHost(K);
            cudaFreeHost(V);
        };

        // a few full chunks + a partial tail
        run_gather_case("gather n_kv=3099",      1, 0, 1, { { 3099 } },                        device, q8);
        run_gather_case("gather multistream",    2, 0, 2, { { 3099, 2053 } },                 device, q8);
        // ubatch on streams 1-2 of a 3-stream cache: the pool slices are
        // indexed by the absolute stream
        run_gather_case("gather multislot s0=1", 3, 1, 2, { { 2053, 3099 } },                 device, q8);
        // the chunks are written incrementally over the phases
        run_gather_case("gather incremental",    1, 0, 1, { { 1025 }, { 4097 }, { 8193 } },   device, q8);

        // the gather on the device ring store: the chunks and the tail are
        // copied D2D from the ring at their fixed pool offsets
        auto run_gather_ring_case = [&](const char * name, int ring_size, const std::vector<int> & phases, int dev, bool q8) {
            const int n_kv_max = phases.back();
            const size_t elems = (size_t) n_head_kv * (size_t) head_dim;
            const size_t bpt   = q8 ? elems / 32 * 34 : elems * 2;
            const int    cblk  = pool_cblk(bpt);
            const uint32_t pool_ctx = pool_ctx_of(n_kv_max, cblk);

            // the ring store (device) + the full context on the host (reference)
            char * Kring = nullptr, * Vring = nullptr;
            char * Kh = nullptr, * Vh = nullptr;
            cudaMalloc(&Kring, (size_t) ring_size * bpt);
            cudaMalloc(&Vring, (size_t) ring_size * bpt);
            Kh = (char *) malloc((size_t) n_kv_max * bpt);
            Vh = (char *) malloc((size_t) n_kv_max * bpt);
            for (size_t i = 0; i < (size_t) n_kv_max * bpt; ++i) {
                Kh[i] = (char) (rand_f32() * 256.0f);
                Vh[i] = (char) (rand_f32() * 256.0f);
            }

            if (cudaSetDevice(dev) != cudaSuccess) {
                fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed for %s\n", dev, name);
                n_fail++;
                return;
            }

            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);

            const size_t pool_bytes = (size_t) pool_ctx * bpt;
            char * pk = nullptr, * pv = nullptr;
            cudaMalloc(&pk, pool_bytes);
            cudaMalloc(&pv, pool_bytes);
            cudaMemset(pk, 0, pool_bytes);
            cudaMemset(pv, 0, pool_bytes);

            const int64_t stride = (int64_t) ring_size * (int64_t) bpt;
            int32_t cache_id = kvex_kv_host_attn_register_cache(1, 1, stride, stride,
                                                                n_head, n_head_kv, head_dim, q8, q8,
                                                                (uint32_t) ring_size, (uint32_t) n_kv_max);
            int32_t handle = kvex_kv_host_attn_register_layer(Kring, Vring, cache_id);
            kvex_kv_host_attn_set_gather_pool(handle, nullptr, pk, nullptr, pv, pool_ctx, pool_ctx);

            bool pass = cache_id >= 0 && handle >= 0;
            size_t n_bad = SIZE_MAX;

            if (pass) {
                int n_prev = 0;
                for (int n_kv_new : phases) {
                    // write the new tokens to the ring at their absolute positions
                    for (int t = n_prev; t < n_kv_new; ++t) {
                        const int p = t % ring_size;
                        cudaMemcpy(Kring + (size_t) p * bpt, Kh + (size_t) t * bpt, bpt, cudaMemcpyHostToDevice);
                        cudaMemcpy(Vring + (size_t) p * bpt, Vh + (size_t) t * bpt, bpt, cudaMemcpyHostToDevice);
                    }
                    n_prev = n_kv_new;
                    kvex_kv_host_attn_update_state(cache_id, 0, &n_kv_new, 1);
                    const bool ok = kvex_kv_host_attn_fill_ptrs(handle, (void *) stream, pk, pv);
                    cudaStreamSynchronize(stream);
                    pass = pass && ok;
                }

                char * hbuf  = (char *) malloc(pool_bytes);
                char * hbufv = (char *) malloc(pool_bytes);
                cudaMemcpy(hbuf,  pk, pool_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(hbufv, pv, pool_bytes, cudaMemcpyDeviceToHost);
                n_bad = 0;
                const char * k_bad_buf = nullptr, * k_bad_store = nullptr;
                const char * v_bad_buf = nullptr, * v_bad_store = nullptr;
                for (int t = 0; t < n_kv_max; ++t) {
                    if (memcmp(hbuf  + (size_t) t * bpt, Kh + (size_t) t * bpt, bpt) != 0) {
                        n_bad++;
                        if (!k_bad_buf) {
                            k_bad_buf   = hbuf  + (size_t) t * bpt;
                            k_bad_store = Kh + (size_t) t * bpt;
                        }
                    }
                    if (memcmp(hbufv + (size_t) t * bpt, Vh + (size_t) t * bpt, bpt) != 0) {
                        n_bad++;
                        if (!v_bad_buf) {
                            v_bad_buf   = hbufv + (size_t) t * bpt;
                            v_bad_store = Vh + (size_t) t * bpt;
                        }
                    }
                }
                if (n_bad > 0) {
                    auto hexdump = [](const char * name, const char * buf, const char * store) {
                        if (!buf) {
                            return;
                        }
                        printf("  %s first bad token: pool ", name);
                        for (int j = 0; j < 16; ++j) {
                            printf("%02x", (unsigned char) buf[j]);
                        }
                        printf("\n  %s                   store ", name);
                        for (int j = 0; j < 16; ++j) {
                            printf("%02x", (unsigned char) store[j]);
                        }
                        printf("\n");
                    };
                    hexdump("K", k_bad_buf, k_bad_store);
                    hexdump("V", v_bad_buf, v_bad_store);
                }
                free(hbuf);
                free(hbufv);
                pass = pass && n_bad == 0;
            }

            printf("%-24s %s  bad_tokens=%zu\n", name, pass ? "PASS" : "FAIL", n_bad);
            if (pass) {
                n_pass++;
            } else {
                n_fail++;
            }

            cudaStreamDestroy(stream);
            cudaFree(pk);
            cudaFree(pv);
            cudaFree(Kring);
            cudaFree(Vring);
            free(Kh);
            free(Vh);
        };

        run_gather_ring_case("gather ring", 545, { 512, 1024, 1536, 2048, 2560, 3072, 3272 }, device, q8);
    }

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
