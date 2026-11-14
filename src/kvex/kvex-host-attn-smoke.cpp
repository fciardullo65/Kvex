// Kvex Module B smoke test.
// Forces GGML_OP_KV_HOST_ATTN through the CUDA backend and checks the full
// plumbing end to end: the builder stores {handle, scale}, the thin hook
// dispatches to the application-registered handler (registered by llama-kvex
// at load time), the handler reads the op params and runs the streaming
// attention in the kv_stream_manager. A small reference check confirms the
// FA-layout output is correct.

#include "kvex-api.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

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
static uint32_t rng_state = 0x4321abcd;
static float rand_f32() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / (float) 0x1000000 - 1.0f;
}

// naive F32 reference, same conventions as the standalone test.
// Q:   (s,i,h,d) at s*n_q*n_head*head_dim + i*n_head*head_dim + h*head_dim + d
// K/V: (s,p,kv_h,d) at s*kv_stride + p*n_head_kv*head_dim + kv_h*head_dim + d
// out: (s,d,h,i) at s*head_dim*n_head*n_q + d + head_dim*(h + n_head*i)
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

int main() {
    const int   device     = 0;
    const int   block_size = 1024;
    const int   n_head     = 8;
    const int   n_head_kv  = 4;
    const int   head_dim   = 128;
    const int   n_q        = 1;
    const int   n_kv       = 1024;
    const int   n_stream   = 1;
    const float scale      = 1.0f / sqrtf((float) head_dim);
    const float tol        = 1e-2f;

    ggml_backend_t backend = ggml_backend_cuda_init(device);
    if (!backend) {
        fprintf(stderr, "SMOKE: CUDA device 0 unavailable\n");
        return 1;
    }

    // the smoke test links its own static cudart; point it at the same device
    // the backend hook will set for the op
    if (cudaSetDevice(device) != cudaSuccess) {
        fprintf(stderr, "SMOKE FAIL: cudaSetDevice(%d) failed\n", device);
        return 1;
    }

    if (!kvex_kv_host_attn_init(block_size, false, 0, 0)) {
        fprintf(stderr, "SMOKE FAIL: manager init failed\n");
        return 1;
    }

    // host KV store (pinned), one layer
    const int64_t kv_stride = (int64_t) n_kv * n_head_kv * head_dim; // elements
    const size_t  kv_bytes  = (size_t) n_stream * kv_stride * sizeof(half);
    half * K = nullptr, * V = nullptr;
    if (cudaMallocHost(&K, kv_bytes) != cudaSuccess || cudaMallocHost(&V, kv_bytes) != cudaSuccess) {
        fprintf(stderr, "SMOKE FAIL: pinned KV alloc failed\n");
        return 1;
    }
    for (size_t i = 0; i < (size_t) n_stream * kv_stride; ++i) {
        K[i] = __float2half(rand_f32());
        V[i] = __float2half(rand_f32());
    }

    const int32_t cache_id = kvex_kv_host_attn_register_cache(n_stream, 1, kv_stride * sizeof(half), kv_stride * sizeof(half),
                                                              n_head, n_head_kv, head_dim, false, false,
                                                              0, (uint32_t) n_kv);
    const int32_t handle   = kvex_kv_host_attn_register_layer(K, V, cache_id);
    if (cache_id < 0 || handle < 0) {
        fprintf(stderr, "SMOKE FAIL: cache/layer registration failed\n");
        return 1;
    }
    const int n_kv_per_stream[1] = { n_kv };
    kvex_kv_host_attn_update_state(cache_id, 0, n_kv_per_stream, n_stream);

    // graph: q_in [head_dim, n_head, n_q, n_stream] contiguous, permuted to the
    // FA q layout [head_dim, n_q, n_head, n_stream], exactly as build_attn_mha does
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true
    };
    struct ggml_context * ctx = ggml_init(params);
    ggml_tensor * q_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_q, n_stream);
    ggml_set_name(q_in, "q_in");
    ggml_set_input(q_in);
    ggml_tensor * q   = ggml_permute(ctx, q_in, 0, 2, 1, 3);
    ggml_tensor * out = ggml_kv_host_attn(ctx, q, handle, scale);
    ggml_set_name(out, "kv_host_attn_out");
    ggml_set_output(out);

    std::vector<float> qdata((size_t) head_dim * n_head * n_q * n_stream);
    for (float & x : qdata) {
        x = rand_f32();
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "SMOKE FAIL: graph alloc failed\n");
        return 1;
    }
    ggml_build_forward_expand(gf, out);
    ggml_backend_tensor_set(q_in, qdata.data(), 0, ggml_nbytes(q_in));

    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "SMOKE FAIL: graph compute status %d\n", (int) status);
        return 1;
    }

    std::vector<float> out_host((size_t) head_dim * n_head * n_q * n_stream);
    ggml_backend_tensor_get(out, out_host.data(), 0, ggml_nbytes(out));

    std::vector<float> ref((size_t) head_dim * n_head * n_q * n_stream, 0.0f);
    reference_attn(qdata.data(), K, V, ref.data(), n_stream, n_kv_per_stream,
            n_q, n_head, n_head_kv, head_dim, kv_stride, scale);

    float max_err = 0.0f;
    for (size_t i = 0; i < out_host.size(); ++i) {
        max_err = fmaxf(max_err, fabsf(out_host[i] - ref[i]));
    }

    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    cudaFreeHost(K);
    cudaFreeHost(V);
    ggml_backend_free(backend);

    if (max_err >= tol) {
        fprintf(stderr, "SMOKE FAIL: max_err=%.6f >= tol %.6f\n", max_err, tol);
        return 1;
    }
    fprintf(stderr, "SMOKE OK (max_err=%.6f)\n", max_err);
    return 0;
}
