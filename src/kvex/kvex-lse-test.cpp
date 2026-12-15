// Kvex Inc 2 (T3) gate: ggml_flash_attn_ext LSE output (src[5]) on the CUDA
// backend. Model shape: DKQ = DV = 256, GQA 24/4, F32 Q, F16 K/V, no mask.
// n_kv is NOT a multiple of FATTN_KQ_STRIDE, so the mma_f16 kernel runs.
//
// Cases:
// - layout contract (host-only): the graph LSE view (contiguous [H, n_q, S, 1]
//   + permute, llama-graph.cpp 2-branch merge) must expose the flat order every
//   FA kernel writes: seq*(n_q*H) + row*H + head.
// - decode (n_q = 1): Test A full FA (n_kv = 4097) with LSE vs a host reference
//   logsumexp + the FA output vs the host reference output. Test B two-branch
//   split (KV rows [0, 2051) and [2051, 4097)), each branch with its own LSE,
//   merged with the spec Part 5 formula vs the full FA output.
// - prefill (n_q = 8): the same A/B checks. The LSE layout bug class this
//   guards against (graph view transposed vs the kernel flat order) is invisible
//   for n_q == 1: the two orders coincide only when n_q == 1 && S == 1.
// - merge -inf: the graph merge op sequence with l_r = -inf rows (query below
//   the pool boundary, no arena keys). Must give out = o_v, not NaN.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cpu.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// model shape shared by all cases (Qwen3.8 attn layers)
static const int   head_dim  = 256;              // DKQ = DV
static const int   n_head    = 24;
static const int   n_head_kv = 4;
static const float scale     = 1.0f / sqrtf((float) head_dim);

// deterministic PRNG in [-1, 1)
static uint32_t rng_state = 0x9e3779b9u;
static float rand_f32() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / (float) 0x1000000 - 1.0f;
}

// layout contract gate: the 2-branch graph builds the LSE tensors as contiguous
// [H, n_q, S, 1] and reads them through permute(1, 2, 3, 0) -> [1, H, n_q, S].
// The view byte offset of (head, row, seq) must equal the flat index the FA
// kernels write: (seq*n_q*H + row*H + head) * sizeof(float). A transposed
// layout (e.g. contiguous [S, n_q, H, 1] + permute(3, 2, 1, 0)) has the same
// view shape but coincides with the kernel order only for n_q == 1 && S == 1,
// silently corrupting the prefill merge.
static bool check_lse_layout_contract() {
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true
    };
    struct ggml_context * ctx = ggml_init(params);

    const int64_t H = n_head, n_q = 8, S = 2;
    ggml_tensor * lse  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, n_q, S, 1);
    ggml_tensor * view = ggml_permute(ctx, lse, 1, 2, 3, 0);

    bool ok = view->ne[0] == 1 && view->ne[1] == H && view->ne[2] == n_q && view->ne[3] == S;
    for (int64_t h = 0; h < H && ok; ++h) {
        for (int64_t r = 0; r < n_q && ok; ++r) {
            for (int64_t s = 0; s < S && ok; ++s) {
                const int64_t off  = h*(int64_t) view->nb[1] + r*(int64_t) view->nb[2] + s*(int64_t) view->nb[3];
                const int64_t want = (s*n_q*H + r*H + h) * (int64_t) sizeof(float);
                ok = (off == want);
            }
        }
    }

    ggml_free(ctx);
    printf("Layout contract (graph LSE view vs kernel flat order, H=%d n_q=%d S=%d): %s\n",
            (int) H, (int) n_q, (int) S, ok ? "PASS" : "FAIL");
    return ok;
}

// host reference for one KV token range [lo, hi), matching the kernel conventions:
// - Q is rounded to half and scaled (the mma kernel stores half2(scale*q))
// - K/V are half, the dot products accumulate in f32
// - lse = max + log(sum(exp(scale*q . k - max))), out = sum(p*v)/sum(p)
// layouts (all column-major, d fastest, as the ggml tensors are declared):
//   Q (d, i, h), K/V (d, p, kv_h), out (d, h). The head stride of K/V is
//   head_dim * n_kv_total, n_kv_total being the FULL pool size: the branch
//   tensors are separate allocations but the reference walks the full buffer.
static void reference_attn_range(const float * q, const half * K, const half * V,
        int lo, int hi, float * lse_out, float * out_out,
        int n_head, int n_head_kv, int head_dim, float scale, int64_t n_kv_total)
{
    const int gqa = n_head / n_head_kv;

    for (int h = 0; h < n_head; ++h) {
        const int kv_h = h / gqa;

        std::vector<float> qh(head_dim);
        for (int d = 0; d < head_dim; ++d) {
            qh[d] = __half2float(__float2half(scale * q[d + h*head_dim]));
        }

        std::vector<float> s(hi - lo);
        float m = -INFINITY;
        for (int p = lo; p < hi; ++p) {
            const half * k = K + ((size_t) kv_h * n_kv_total + p) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += qh[d] * __half2float(k[d]);
            }
            s[p - lo] = dot;
            m = fmaxf(m, dot);
        }

        float S = 0.0f;
        for (int p = lo; p < hi; ++p) {
            s[p - lo] = expf(s[p - lo] - m);
            S += s[p - lo];
        }

        lse_out[h] = m + logf(S);

        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (int p = lo; p < hi; ++p) {
                const half * v = V + ((size_t) kv_h * n_kv_total + p) * head_dim;
                acc += s[p - lo] * __half2float(v[d]);
            }
            out_out[d + h*head_dim] = acc / S;
        }
    }
}

// gather the token rows [lo, hi) of the full (d, p, kv_h) buffer into a packed
// (d, p', kv_h) buffer with p' = p - lo: the kernel layout of the branch tensors
static void gather_token_range(const half * src_full, half * dst,
        int lo, int hi, int n_head_kv, int head_dim, int64_t n_kv_total)
{
    for (int p = lo; p < hi; ++p) {
        for (int h = 0; h < n_head_kv; ++h) {
            memcpy(dst + ((size_t) h * (hi - lo) + (p - lo)) * head_dim,
                   src_full + ((size_t) h * n_kv_total + p) * head_dim,
                   head_dim * sizeof(half));
        }
    }
}

// host reference for one KV token range [lo, hi), generalized to n_q query rows.
// Same conventions as reference_attn_range (Q rounded to half and scaled, f16
// K/V, f32 accumulation). Layouts follow the ggml tensor declarations:
//   Q (d, i, h):    q[d + i*head_dim + h*head_dim*n_q]
//   lse flat:       lse_out[i*n_head + h]  (kernel order seq*n_q*H + row*H + head, seq = 0)
//   out (d, h, i):  out_out[d + h*head_dim + i*head_dim*n_head]
static void reference_attn_range_nq(const float * q, const half * K, const half * V,
        int lo, int hi, float * lse_out, float * out_out,
        int n_q, int n_head, int n_head_kv, int head_dim, float scale, int64_t n_kv_total)
{
    const int gqa = n_head / n_head_kv;

    for (int h = 0; h < n_head; ++h) {
        const int kv_h = h / gqa;

        for (int i = 0; i < n_q; ++i) {
            std::vector<float> qh(head_dim);
            for (int d = 0; d < head_dim; ++d) {
                qh[d] = __half2float(__float2half(scale * q[(size_t) d + (size_t) i*head_dim + (size_t) h*head_dim*n_q]));
            }

            std::vector<float> s(hi - lo);
            float m = -INFINITY;
            for (int p = lo; p < hi; ++p) {
                const half * k = K + ((size_t) kv_h * n_kv_total + p) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += qh[d] * __half2float(k[d]);
                }
                s[p - lo] = dot;
                m = fmaxf(m, dot);
            }

            float S = 0.0f;
            for (int p = lo; p < hi; ++p) {
                s[p - lo] = expf(s[p - lo] - m);
                S += s[p - lo];
            }

            lse_out[(size_t) i*n_head + h] = m + logf(S);

            for (int d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (int p = lo; p < hi; ++p) {
                    const half * v = V + ((size_t) kv_h * n_kv_total + p) * head_dim;
                    acc += s[p - lo] * __half2float(v[d]);
                }
                out_out[(size_t) d + (size_t) h*head_dim + (size_t) i*head_dim*n_head] = acc / S;
            }
        }
    }
}

// prefill case: n_q > 1 exercises the LSE paths the decode gate cannot reach.
// Same structure as the decode case (full FA + two-branch split + merge), with
// the n_q-generalized reference. Returns the number of failed checks.
static int run_prefill_case(ggml_backend_t backend) {
    const int   n_q       = 8;
    const int   n_kv_full = 1027;             // not a multiple of 256 -> mma_f16
    const int   n_kv_a    = 513;
    const int   n_kv_b    = n_kv_full - n_kv_a;

    const float tol_lse   = 1e-2f;
    const float tol_out   = 3e-3f;
    const float tol_cos   = 0.9999f;

    const size_t n_q_elems  = (size_t) head_dim * n_head * n_q;
    const size_t n_kv_elems = (size_t) n_kv_full * n_head_kv * head_dim;

    std::vector<float> qf(n_q_elems);
    std::vector<half>  Kf(n_kv_elems);
    std::vector<half>  Vf(n_kv_elems);
    for (float & x : qf) { x = rand_f32(); }
    for (half  & x : Kf) { x = __float2half(rand_f32()); }
    for (half  & x : Vf) { x = __float2half(rand_f32()); }

    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true
    };
    struct ggml_context * ctx = ggml_init(params);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_q, n_head, 1);
    ggml_set_input(q);

    ggml_tensor * K_full = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_full, n_head_kv, 1);
    ggml_tensor * V_full = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_full, n_head_kv, 1);
    ggml_tensor * K_a    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_a,    n_head_kv, 1);
    ggml_tensor * V_a    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_a,    n_head_kv, 1);
    ggml_tensor * K_b    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_b,    n_head_kv, 1);
    ggml_tensor * V_b    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_b,    n_head_kv, 1);
    ggml_set_input(K_full); ggml_set_input(V_full);
    ggml_set_input(K_a);    ggml_set_input(V_a);
    ggml_set_input(K_b);    ggml_set_input(V_b);

    struct ggml_tensor * out_full = ggml_flash_attn_ext(ctx, q, K_full, V_full, nullptr, scale, 0.0f, 0.0f);
    struct ggml_tensor * out_a    = ggml_flash_attn_ext(ctx, q, K_a,    V_a,    nullptr, scale, 0.0f, 0.0f);
    struct ggml_tensor * out_b    = ggml_flash_attn_ext(ctx, q, K_b,    V_b,    nullptr, scale, 0.0f, 0.0f);
    ggml_set_output(out_full);
    ggml_set_output(out_a);
    ggml_set_output(out_b);

    const int64_t n_lse = (int64_t) n_q * n_head;
    ggml_tensor * lse_full = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_tensor * lse_a    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_tensor * lse_b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_set_output(lse_full);
    ggml_set_output(lse_a);
    ggml_set_output(lse_b);
    ggml_flash_attn_ext_add_lse(out_full, lse_full);
    ggml_flash_attn_ext_add_lse(out_a,    lse_a);
    ggml_flash_attn_ext_add_lse(out_b,    lse_b);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "LSE-GATE FAIL: prefill graph alloc failed\n");
        ggml_free(ctx);
        return 1;
    }
    ggml_build_forward_expand(gf, out_full);
    ggml_build_forward_expand(gf, lse_full);
    ggml_build_forward_expand(gf, out_a);
    ggml_build_forward_expand(gf, lse_a);
    ggml_build_forward_expand(gf, out_b);
    ggml_build_forward_expand(gf, lse_b);

    std::vector<half> Ka((size_t) n_kv_a    * n_head_kv * head_dim);
    std::vector<half> Va((size_t) n_kv_a    * n_head_kv * head_dim);
    std::vector<half> Kb((size_t) n_kv_b    * n_head_kv * head_dim);
    std::vector<half> Vb((size_t) n_kv_b    * n_head_kv * head_dim);
    gather_token_range(Kf.data(), Ka.data(), 0,          n_kv_a,     n_head_kv, head_dim, n_kv_full);
    gather_token_range(Vf.data(), Va.data(), 0,          n_kv_a,     n_head_kv, head_dim, n_kv_full);
    gather_token_range(Kf.data(), Kb.data(), n_kv_a,     n_kv_full,  n_head_kv, head_dim, n_kv_full);
    gather_token_range(Vf.data(), Vb.data(), n_kv_a,     n_kv_full,  n_head_kv, head_dim, n_kv_full);

    ggml_backend_tensor_set(q,      qf.data(),  0, ggml_nbytes(q));
    ggml_backend_tensor_set(K_full, Kf.data(),  0, ggml_nbytes(K_full));
    ggml_backend_tensor_set(V_full, Vf.data(),  0, ggml_nbytes(V_full));
    ggml_backend_tensor_set(K_a,    Ka.data(),  0, ggml_nbytes(K_a));
    ggml_backend_tensor_set(V_a,    Va.data(),  0, ggml_nbytes(V_a));
    ggml_backend_tensor_set(K_b,    Kb.data(),  0, ggml_nbytes(K_b));
    ggml_backend_tensor_set(V_b,    Vb.data(),  0, ggml_nbytes(V_b));

    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "LSE-GATE FAIL: prefill graph compute status %d\n", (int) status);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return 1;
    }

    std::vector<float> out_full_h(n_q_elems), out_a_h(n_q_elems), out_b_h(n_q_elems);
    std::vector<float> lse_full_h(n_lse), lse_a_h(n_lse), lse_b_h(n_lse);
    ggml_backend_tensor_get(out_full, out_full_h.data(), 0, ggml_nbytes(out_full));
    ggml_backend_tensor_get(out_a,    out_a_h.data(),    0, ggml_nbytes(out_a));
    ggml_backend_tensor_get(out_b,    out_b_h.data(),    0, ggml_nbytes(out_b));
    ggml_backend_tensor_get(lse_full, lse_full_h.data(), 0, ggml_nbytes(lse_full));
    ggml_backend_tensor_get(lse_a,    lse_a_h.data(),    0, ggml_nbytes(lse_a));
    ggml_backend_tensor_get(lse_b,    lse_b_h.data(),    0, ggml_nbytes(lse_b));

    int failures = 0;

    // prefill Test A: full FA with LSE vs the n_q-generalized host reference
    {
        std::vector<float> lse_ref(n_lse), out_ref(n_q_elems);
        reference_attn_range_nq(qf.data(), Kf.data(), Vf.data(), 0, n_kv_full,
                lse_ref.data(), out_ref.data(), n_q, n_head, n_head_kv, head_dim, scale, n_kv_full);

        float max_lse_err = 0.0f;
        for (size_t i = 0; i < n_lse; ++i) {
            max_lse_err = fmaxf(max_lse_err, fabsf(lse_full_h[i] - lse_ref[i]));
        }

        float max_out_err = 0.0f;
        for (size_t i = 0; i < n_q_elems; ++i) {
            max_out_err = fmaxf(max_out_err, fabsf(out_full_h[i] - out_ref[i]));
        }

        const bool ok = max_lse_err < tol_lse && max_out_err < tol_out;
        printf("Prefill Test A (full FA + LSE vs host ref, n_q=%d): max_lse_err=%.6f (tol %.0e) max_out_err=%.6f (tol %.0e) -> %s\n",
                n_q, max_lse_err, tol_lse, max_out_err, tol_out, ok ? "PASS" : "FAIL");
        if (!ok) { ++failures; }
    }

    // prefill Test B: two-branch split + Part 5 merge vs the full FA output
    {
        std::vector<float> merged(n_q_elems);
        float max_err = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;

        for (int i = 0; i < n_q; ++i) {
            for (int h = 0; h < n_head; ++h) {
                const float l_a = lse_a_h[(size_t) i*n_head + h];
                const float l_b = lse_b_h[(size_t) i*n_head + h];
                const float M   = fmaxf(l_a, l_b);
                const float w_a = expf(l_a - M);
                const float w_b = expf(l_b - M);
                const float w_sum = w_a + w_b;

                for (int d = 0; d < head_dim; ++d) {
                    const size_t idx = (size_t) d + (size_t) h*head_dim + (size_t) i*head_dim*n_head;
                    const float v = (w_a * out_a_h[idx] + w_b * out_b_h[idx]) / w_sum;
                    merged[idx] = v;
                    max_err = fmaxf(max_err, fabsf(v - out_full_h[idx]));
                    dot   += (double) v * out_full_h[idx];
                    na    += (double) v * v;
                    nb    += (double) out_full_h[idx] * out_full_h[idx];
                }
            }
        }

        const double cos = dot / sqrt(na * nb);
        const bool ok = max_err < tol_out && (float) cos >= tol_cos;
        printf("Prefill Test B (2-branch split + Part 5 merge vs full FA, n_q=%d): max_abs_err=%.6f (tol %.0e) cosine=%.6f (tol %.4f) -> %s\n",
                n_q, max_err, tol_out, cos, tol_cos, ok ? "PASS" : "FAIL");
        if (!ok) { ++failures; }
    }

    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    return failures;
}

// merge -inf case: a query below the pool boundary has no arena keys (all mask
// rows -inf), the CPU FA writes l_r = -inf and o_r = 0 for it. The graph merge
// (llama-graph.cpp D2b) must return out = o_v for that row, not NaN. This pins
// the exact op sequence the graph uses, including the l_v-referenced max
// m = l_v + relu(l_r - l_v) that survives l_r = -inf (the symmetric
// l_r + relu(l_v - l_r) would give -inf + inf = NaN).
static int run_merge_inf_case(ggml_backend_t backend) {
    const int   n_q = 4;
    const int   S   = 2;
    const int64_t n_out = (int64_t) head_dim * n_head * n_q * S;
    const int64_t n_lse = (int64_t) n_head * n_q * S;

    // lse flat order (kernel order): idx = s*n_q*H + i*H + h
    auto lse_idx = [&](int h, int i, int s) { return (size_t) (s*n_q*n_head + i*n_head + h); };
    // FA out layout [DV, H, n_q, S]: idx = d + h*head_dim + i*head_dim*H + s*head_dim*H*n_q
    auto out_idx = [&](int d, int h, int i, int s) {
        return (size_t) d + (size_t) h*head_dim + (size_t) i*head_dim*n_head + (size_t) s*head_dim*n_head*n_q;
    };

    std::vector<float> l_v_h(n_lse), l_r_h(n_lse);
    std::vector<float> o_v_h(n_out), o_r_h(n_out);
    for (float & x : l_v_h) { x = rand_f32() * 4.0f; }   // finite GPU LSE
    for (float & x : l_r_h) { x = rand_f32() * 4.0f; }
    for (float & x : o_v_h) { x = rand_f32(); }
    for (float & x : o_r_h) { x = rand_f32(); }

    // query row i == 0: the arena branch is empty -> l_r = -inf, o_r = 0
    for (int h = 0; h < n_head; ++h) {
        for (int s = 0; s < S; ++s) {
            l_r_h[lse_idx(h, 0, s)] = -INFINITY;
            for (int d = 0; d < head_dim; ++d) {
                o_r_h[out_idx(d, h, 0, s)] = 0.0f;
            }
        }
    }

    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true
    };
    struct ggml_context * ctx = ggml_init(params);

    ggml_tensor * l_v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_head, n_q, S, 1);
    ggml_tensor * l_r = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_head, n_q, S, 1);
    ggml_tensor * o_v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_q, S);
    ggml_tensor * o_r = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_q, S);
    ggml_set_input(l_v); ggml_set_input(l_r); ggml_set_input(o_v); ggml_set_input(o_r);

    // mirror of the llama-graph.cpp D2b merge (l_v-referenced max)
    ggml_tensor * l_v_al = ggml_permute(ctx, l_v, 1, 2, 3, 0);   // [1, H, n_q, S]
    ggml_tensor * l_r_al = ggml_cont(ctx, ggml_permute(ctx, l_r, 1, 2, 3, 0));
    ggml_tensor * d      = ggml_sub(ctx, l_r_al, l_v_al);
    ggml_tensor * relu_d = ggml_relu(ctx, d);
    ggml_tensor * m      = ggml_add(ctx, l_v_al, relu_d);
    ggml_tensor * dv     = ggml_sub(ctx, l_v_al, m);
    ggml_tensor * w_v    = ggml_exp(ctx, dv);
    ggml_tensor * dr     = ggml_sub(ctx, l_r_al, m);
    ggml_tensor * w_r    = ggml_exp(ctx, dr);
    ggml_tensor * den    = ggml_add(ctx, w_v, w_r);
    ggml_tensor * nv     = ggml_mul(ctx, o_v, w_v);
    ggml_tensor * nr     = ggml_mul(ctx, o_r, w_r);
    ggml_tensor * num    = ggml_add(ctx, nv, nr);
    ggml_tensor * out    = ggml_div(ctx, num, den);
    ggml_set_output(out);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "LSE-GATE FAIL: merge graph alloc failed\n");
        ggml_free(ctx);
        return 1;
    }
    ggml_build_forward_expand(gf, out);

    ggml_backend_tensor_set(l_v, l_v_h.data(), 0, ggml_nbytes(l_v));
    ggml_backend_tensor_set(l_r, l_r_h.data(), 0, ggml_nbytes(l_r));
    ggml_backend_tensor_set(o_v, o_v_h.data(), 0, ggml_nbytes(o_v));
    ggml_backend_tensor_set(o_r, o_r_h.data(), 0, ggml_nbytes(o_r));

    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "LSE-GATE FAIL: merge graph compute status %d\n", (int) status);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return 1;
    }

    std::vector<float> out_h(n_out);
    ggml_backend_tensor_get(out, out_h.data(), 0, ggml_nbytes(out));

    // host reference: -inf rows must give o_v exactly, finite rows the weighted mean
    float max_err = 0.0f;
    for (int i = 0; i < n_q; ++i) {
        for (int s = 0; s < S; ++s) {
            for (int h = 0; h < n_head; ++h) {
                const float lv = l_v_h[lse_idx(h, i, s)];
                const float lr = l_r_h[lse_idx(h, i, s)];
                for (int d = 0; d < head_dim; ++d) {
                    const size_t idx = out_idx(d, h, i, s);
                    float want;
                    if (lr == -INFINITY) {
                        want = o_v_h[idx];
                    } else {
                        const float M  = fmaxf(lv, lr);
                        const float wv = expf(lv - M);
                        const float wr = expf(lr - M);
                        want = (wv * o_v_h[idx] + wr * o_r_h[idx]) / (wv + wr);
                    }
                    if (std::isnan(out_h[idx])) { max_err = INFINITY; }
                    max_err = fmaxf(max_err, fabsf(out_h[idx] - want));
                }
            }
        }
    }

    const float tol = 1e-4f;
    const bool ok = max_err < tol;
    printf("Merge -inf case (l_r = -inf rows -> out = o_v, no NaN): max_abs_err=%.6f (tol %.0e) -> %s\n",
            max_err, tol, ok ? "PASS" : "FAIL");

    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    return ok ? 0 : 1;
}

// q8_0 VEC decode case: the E3 configuration that the F16/mma_f16 cases above
// never covered. n_q=1 + n_kv a multiple of FATTN_KQ_STRIDE(256) + quantized
// KV -> the VEC kernel on cc < 89 (fattn.cu dispatch). The 2-branch decode
// scores the pool with the GPU VEC kernel (q8_1(Q) x q8_0(K),
// vec_dot_fattn_vec_KQ_q8_0) and the arena with the CPU FA (q8_0(Q) x q8_0(K),
// ops.cpp q_to_vec_dot): two different int8 grids for Q. This case measures
// the two on the same bytes:
//  (1) GPU VEC FA over the arena range vs the CPU FA over the same bytes:
//      per-head LSE difference + output difference (score agreement);
//  (2) host merge of (GPU pool partial + CPU arena partial) vs the full GPU
//      VEC FA: the end-to-end 2-branch error on the VEC path;
//  (3) context: full GPU VEC FA + LSE vs an f32 reference on the dequantized
//      data (the intrinsic q8_0/q8_1 error of a single branch).
// The intrinsic asymmetry is what is being measured, so there is no clean
// tolerance: the case fails only on NaN/inf.
static int run_q8_vec_case(ggml_backend_t cuda_be) {
    const int n_q       = 1;
    const int n_kv_full = 2560;   // multiple of 256 -> VEC dispatch (n_q = 1)
    const int n_kv_a    = 2048;   // pool range  [0, n_kv_a)
    // arena range, 512 tokens: the E3 arena is 1..45 tokens (CPU one_chunk
    // regime; q8_0 never takes the CPU split path, ops.cpp use_split_kv_path
    // requires f32/f16 KV). The GPU branch needs n_kv > 256 because the VEC
    // kernel has nbatch_fa = 256: with a single KV tile the LSE split forcing
    // (fattn-common.cuh) cannot fire and the launch aborts on the LSE request.
    const int n_kv_b    = n_kv_full - n_kv_a;

    const size_t n_q_elems  = (size_t) head_dim * n_head * n_q;
    const size_t n_col      = (size_t) head_dim;                    // one (kv_h, p) column
    const size_t n_col_b    = (size_t) (head_dim / 32 * 34);        // q8_0 bytes per column
    const size_t n_kv_f32   = (size_t) n_kv_full * n_head_kv * head_dim;

    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    if (!cpu_be) {
        fprintf(stderr, "LSE-Q8 FAIL: cpu backend unavailable\n");
        return 1;
    }

    // host q8_0 quantization: block = f16 d + 32 int8, d = amax/127 stored as
    // f16, qs = round(x/d16); contiguous along the column (8 blocks per 256)
    auto quantize_q8_0 = [](const float * src, size_t n, std::vector<unsigned char> & dst) {
        dst.resize(n / 32 * 34);
        for (size_t i = 0; i < n; i += 32) {
            unsigned char * b = &dst[i / 32 * 34];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = fmaxf(amax, fabsf(src[i + j]));
            }
            const half d16 = __float2half(amax / 127.0f);
            memcpy(b, &d16, sizeof(half));
            const float d = __half2float(d16);
            for (int j = 0; j < 32; ++j) {
                float v = 0.0f;
                if (d != 0.0f) {
                    v = lrintf(src[i + j] / d);
                    v = fminf(fmaxf(v, -127.0f), 127.0f);
                }
                b[2 + j] = (unsigned char) (int8_t) v;
            }
        }
    };

    auto dequant_q8_0 = [&](const unsigned char * src, size_t n_cols, std::vector<float> & dst) {
        dst.resize(n_cols * n_col);
        for (size_t c = 0; c < n_cols; c++) {
            const unsigned char * b = src + c * n_col_b;
            for (int blk = 0; blk < 8; ++blk) {
                const unsigned char * blk_b = b + blk * 34;   // 34 B per block: f16 d + 32 int8
                const float d = __half2float(*(const half *) blk_b);
                for (int j = 0; j < 32; ++j) {
                    dst[c * n_col + blk * 32 + j] = (float) (int8_t) blk_b[2 + j] * d;
                }
            }
        }
    };

    // gather the columns [lo, hi) of the full q8_0 (d, p, kv_h) buffer into a
    // packed q8_0 buffer (same layout, p' = p - lo)
    auto gather_q8_range = [&](const unsigned char * src_full, unsigned char * dst,
            int lo, int hi, int n_head_kv) {
        for (int h = 0; h < n_head_kv; ++h) {
            for (int p = lo; p < hi; ++p) {
                memcpy(dst + ((size_t) h * (hi - lo) + (p - lo)) * n_col_b,
                       src_full + ((size_t) h * n_kv_full + p) * n_col_b, n_col_b);
            }
        }
    };

    // f32 K/V data (tensor order: d fastest, then p, then kv_h), quantized once
    std::vector<float> Kf(n_kv_f32), Vf(n_kv_f32);
    for (float & x : Kf) { x = rand_f32(); }
    for (float & x : Vf) { x = rand_f32(); }
    std::vector<unsigned char> K8, V8;
    quantize_q8_0(Kf.data(), n_kv_f32, K8);
    quantize_q8_0(Vf.data(), n_kv_f32, V8);

    std::vector<unsigned char> Ka8((size_t) n_kv_a    * n_head_kv * n_col_b);
    std::vector<unsigned char> Kb8((size_t) n_kv_b    * n_head_kv * n_col_b);
    std::vector<unsigned char> Va8((size_t) n_kv_a    * n_head_kv * n_col_b);
    std::vector<unsigned char> Vb8((size_t) n_kv_b    * n_head_kv * n_col_b);
    gather_q8_range(K8.data(), Ka8.data(), 0,          n_kv_a,     n_head_kv);
    gather_q8_range(K8.data(), Kb8.data(), n_kv_a,     n_kv_full,  n_head_kv);
    gather_q8_range(V8.data(), Va8.data(), 0,          n_kv_a,     n_head_kv);
    gather_q8_range(V8.data(), Vb8.data(), n_kv_a,     n_kv_full,  n_head_kv);

    // dequantized f16 copy for the host reference (context only)
    std::vector<float> Kdec, Vdec;
    dequant_q8_0(K8.data(), (size_t) n_kv_full * n_head_kv, Kdec);
    dequant_q8_0(V8.data(), (size_t) n_kv_full * n_head_kv, Vdec);
    std::vector<half> Kh(n_kv_f32), Vh(n_kv_f32);
    for (size_t i = 0; i < n_kv_f32; ++i) {
        Kh[i] = __float2half(Kdec[i]);
        Vh[i] = __float2half(Vdec[i]);
    }

    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true
    };
    struct ggml_context * ctx = ggml_init(params);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_q, n_head, 1);
    ggml_set_input(q);

    ggml_tensor * K_full = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, head_dim, n_kv_full, n_head_kv, 1);
    ggml_tensor * V_full = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, head_dim, n_kv_full, n_head_kv, 1);
    ggml_tensor * K_a    = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, head_dim, n_kv_a,    n_head_kv, 1);
    ggml_tensor * V_a    = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, head_dim, n_kv_a,    n_head_kv, 1);
    ggml_tensor * K_b    = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, head_dim, n_kv_b,    n_head_kv, 1);
    ggml_tensor * V_b    = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, head_dim, n_kv_b,    n_head_kv, 1);
    ggml_set_input(K_full); ggml_set_input(V_full);
    ggml_set_input(K_a);    ggml_set_input(V_a);
    ggml_set_input(K_b);    ggml_set_input(V_b);

    ggml_tensor * out_full = ggml_flash_attn_ext(ctx, q, K_full, V_full, nullptr, scale, 0.0f, 0.0f);
    ggml_tensor * out_a    = ggml_flash_attn_ext(ctx, q, K_a,    V_a,    nullptr, scale, 0.0f, 0.0f);
    ggml_tensor * out_b    = ggml_flash_attn_ext(ctx, q, K_b,    V_b,    nullptr, scale, 0.0f, 0.0f);
    ggml_set_output(out_full); ggml_set_output(out_a); ggml_set_output(out_b);

    const int64_t n_lse = (int64_t) n_head * n_q;
    ggml_tensor * lse_full = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_tensor * lse_a    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_tensor * lse_b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_set_output(lse_full); ggml_set_output(lse_a); ggml_set_output(lse_b);
    ggml_flash_attn_ext_add_lse(out_full, lse_full);
    ggml_flash_attn_ext_add_lse(out_a,    lse_a);
    ggml_flash_attn_ext_add_lse(out_b,    lse_b);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_be);
    if (!buf) {
        fprintf(stderr, "LSE-Q8 FAIL: graph alloc failed\n");
        ggml_free(ctx);
        ggml_backend_free(cpu_be);
        return 1;
    }
    ggml_build_forward_expand(gf, out_full);
    ggml_build_forward_expand(gf, lse_full);
    ggml_build_forward_expand(gf, out_a);
    ggml_build_forward_expand(gf, lse_a);
    ggml_build_forward_expand(gf, out_b);
    ggml_build_forward_expand(gf, lse_b);

    ggml_backend_tensor_set(K_full, K8.data(), 0, ggml_nbytes(K_full));
    ggml_backend_tensor_set(V_full, V8.data(), 0, ggml_nbytes(V_full));
    ggml_backend_tensor_set(K_a,    Ka8.data(), 0, ggml_nbytes(K_a));
    ggml_backend_tensor_set(V_a,    Va8.data(), 0, ggml_nbytes(V_a));
    ggml_backend_tensor_set(K_b,    Kb8.data(), 0, ggml_nbytes(K_b));
    ggml_backend_tensor_set(V_b,    Vb8.data(), 0, ggml_nbytes(V_b));

    // CPU FA over the arena range: the same bytes, the CPU kernel family
    struct ggml_context * ctx2 = ggml_init(params);
    ggml_tensor * q2      = ggml_new_tensor_4d(ctx2, GGML_TYPE_F32,  head_dim, n_q, n_head, 1);
    ggml_tensor * K_b2    = ggml_new_tensor_4d(ctx2, GGML_TYPE_Q8_0, head_dim, n_kv_b, n_head_kv, 1);
    ggml_tensor * V_b2    = ggml_new_tensor_4d(ctx2, GGML_TYPE_Q8_0, head_dim, n_kv_b, n_head_kv, 1);
    ggml_set_input(q2); ggml_set_input(K_b2); ggml_set_input(V_b2);
    ggml_tensor * out_b2  = ggml_flash_attn_ext(ctx2, q2, K_b2, V_b2, nullptr, scale, 0.0f, 0.0f);
    ggml_set_output(out_b2);
    ggml_tensor * lse_b2  = ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, n_lse);
    ggml_set_output(lse_b2);
    ggml_flash_attn_ext_add_lse(out_b2, lse_b2);
    struct ggml_cgraph * gf2 = ggml_new_graph(ctx2);
    ggml_build_forward_expand(gf2, out_b2);
    ggml_build_forward_expand(gf2, lse_b2);
    ggml_backend_buffer_t buf2 = ggml_backend_alloc_ctx_tensors(ctx2, cpu_be);
    if (!buf2) {
        fprintf(stderr, "LSE-Q8 FAIL: cpu graph alloc failed\n");
        ggml_free(ctx); ggml_free(ctx2);
        ggml_backend_buffer_free(buf); ggml_backend_free(cpu_be);
        return 1;
    }
    // the CPU branch must see the SAME arena bytes as the GPU branch
    ggml_backend_tensor_set(K_b2, Kb8.data(), 0, ggml_nbytes(K_b2));
    ggml_backend_tensor_set(V_b2, Vb8.data(), 0, ggml_nbytes(V_b2));

    std::vector<float> out_full_h(n_q_elems), out_a_h(n_q_elems), out_b_h(n_q_elems);
    std::vector<float> lse_full_h(n_lse), lse_a_h(n_lse), lse_b_h(n_lse);
    std::vector<float> out_b2_h(n_q_elems), lse_b2_h(n_lse);

    int failures = 0;

    // Q distributions: symmetric uniform and asymmetric uniform. The q8_1 (GPU)
    // and q8_0 (CPU) grids differ by the distribution shape, not the scale.
    const char * dist_names[2] = { "sym-uniform", "asym-uniform" };
    for (int dist = 0; dist < 2; ++dist) {
        std::vector<float> qf(n_q_elems);
        for (float & x : qf) {
            x = dist == 0 ? rand_f32() : rand_f32() + 0.75f;
        }
        ggml_backend_tensor_set(q,  qf.data(),  0, ggml_nbytes(q));
        ggml_backend_tensor_set(q2, qf.data(),  0, ggml_nbytes(q2));

        const enum ggml_status st = ggml_backend_graph_compute(cuda_be, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "LSE-Q8 FAIL: gpu compute status %d\n", (int) st);
            failures++;
            break;
        }
        const enum ggml_status st2 = ggml_backend_graph_compute(cpu_be, gf2);
        if (st2 != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "LSE-Q8 FAIL: cpu compute status %d\n", (int) st2);
            failures++;
            break;
        }

        ggml_backend_tensor_get(out_full, out_full_h.data(), 0, ggml_nbytes(out_full));
        ggml_backend_tensor_get(out_a,    out_a_h.data(),    0, ggml_nbytes(out_a));
        ggml_backend_tensor_get(out_b,    out_b_h.data(),    0, ggml_nbytes(out_b));
        ggml_backend_tensor_get(lse_full, lse_full_h.data(), 0, ggml_nbytes(lse_full));
        ggml_backend_tensor_get(lse_a,    lse_a_h.data(),    0, ggml_nbytes(lse_a));
        ggml_backend_tensor_get(lse_b,    lse_b_h.data(),    0, ggml_nbytes(lse_b));
        ggml_backend_tensor_get(out_b2,   out_b2_h.data(),   0, ggml_nbytes(out_b2));
        ggml_backend_tensor_get(lse_b2,   lse_b2_h.data(),   0, ggml_nbytes(lse_b2));

        // NaN/inf check on every produced tensor
        bool bad = false;
        for (float v : lse_full_h) bad = bad || !std::isfinite(v);
        for (float v : lse_a_h)    bad = bad || !std::isfinite(v);
        for (float v : lse_b_h)    bad = bad || !std::isfinite(v);
        for (float v : lse_b2_h)   bad = bad || !std::isfinite(v);
        for (float v : out_full_h) bad = bad || !std::isfinite(v);
        for (float v : out_b2_h)   bad = bad || !std::isfinite(v);
        if (bad) {
            printf("Q8-VEC (%s): NaN/inf in the outputs -> FAIL\n", dist_names[dist]);
            failures++;
            continue;
        }

        // (1) GPU VEC vs CPU on the same arena bytes
        float max_dl = 0.0f, max_do = 0.0f;
        for (int h = 0; h < n_head; ++h) {
            max_dl = fmaxf(max_dl, fabsf(lse_b_h[h] - lse_b2_h[h]));
        }
        for (size_t i = 0; i < n_q_elems; ++i) {
            max_do = fmaxf(max_do, fabsf(out_b_h[i] - out_b2_h[i]));
        }

        // (2) end-to-end: merge(GPU pool partial, CPU arena partial) vs full GPU FA
        float max_merge = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int h = 0; h < n_head; ++h) {
            const float M   = fmaxf(lse_a_h[h], lse_b2_h[h]);
            const float w_a = expf(lse_a_h[h] - M);
            const float w_b = expf(lse_b2_h[h] - M);
            for (int d = 0; d < head_dim; ++d) {
                const size_t idx = (size_t) d + (size_t) h * head_dim;
                const float v = (w_a * out_a_h[idx] + w_b * out_b2_h[idx]) / (w_a + w_b);
                max_merge = fmaxf(max_merge, fabsf(v - out_full_h[idx]));
                dot += (double) v * out_full_h[idx];
                na  += (double) v * v;
                nb  += (double) out_full_h[idx] * out_full_h[idx];
            }
        }
        const double cos = dot / sqrt(na * nb);

        // (3) context: full GPU FA + LSE vs the f32 reference on dequantized data
        std::vector<float> lse_ref(n_head), out_ref(n_q_elems);
        reference_attn_range(qf.data(), Kh.data(), Vh.data(), 0, n_kv_full,
                lse_ref.data(), out_ref.data(), n_head, n_head_kv, head_dim, scale, n_kv_full);
        float max_lse_ref = 0.0f, max_out_ref = 0.0f;
        for (int h = 0; h < n_head; ++h) {
            max_lse_ref = fmaxf(max_lse_ref, fabsf(lse_full_h[h] - lse_ref[h]));
        }
        for (size_t i = 0; i < n_q_elems; ++i) {
            max_out_ref = fmaxf(max_out_ref, fabsf(out_full_h[i] - out_ref[i]));
        }

        printf("Q8-VEC (%s): GPU-VEC-vs-CPU max_dLSE=%.6f max_dOut=%.6f | merge-vs-full max_abs=%.6f cos=%.6f | full-vs-ref max_lse=%.6f max_out=%.6f\n",
                dist_names[dist], max_dl, max_do, max_merge, cos, max_lse_ref, max_out_ref);
    }

    ggml_free(ctx);
    ggml_free(ctx2);
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf2);
    ggml_backend_free(cpu_be);
    return failures;
}

int main(int argc, char ** argv) {
    // layout contract first: host-only, pins the graph LSE view against the
    // kernel flat order before any device access
    if (!check_lse_layout_contract()) {
        fprintf(stderr, "LSE-GATE FAIL: LSE layout contract violated\n");
        return 1;
    }

    const int   n_q       = 1;
    const int   n_kv_full = 4097;             // not a multiple of 256 -> mma_f16, split path
    const int   n_kv_a    = 2051;
    const int   n_kv_b    = n_kv_full - n_kv_a;

    const float tol_lse   = 1e-2f;            // [IPOTESI DA VALIDARE] first gate run
    const float tol_out   = 3e-3f;            // frozen spec tolerance (f16 partials)
    const float tol_cos   = 0.9999f;

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "LSE-GATE FAIL: CUDA device 0 unavailable\n");
        return 1;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        fprintf(stderr, "LSE-GATE FAIL: cudaSetDevice(0) failed\n");
        return 1;
    }

    // host data
    const size_t n_q_elems  = (size_t) head_dim * n_head * n_q;
    const size_t n_kv_elems = (size_t) n_kv_full * n_head_kv * head_dim;

    std::vector<float> qf(n_q_elems);
    std::vector<half>  Kf(n_kv_elems);
    std::vector<half>  Vf(n_kv_elems);
    for (float & x : qf) { x = rand_f32(); }
    for (half  & x : Kf) { x = __float2half(rand_f32()); }
    for (half  & x : Vf) { x = __float2half(rand_f32()); }

    // graph: one Q input, three FA ops (full + two branches), each with LSE
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true
    };
    struct ggml_context * ctx = ggml_init(params);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_q, n_head, 1);
    ggml_set_name(q, "q");
    ggml_set_input(q);

    ggml_tensor * K_full = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_full, n_head_kv, 1);
    ggml_tensor * V_full = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_full, n_head_kv, 1);
    ggml_tensor * K_a    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_a,    n_head_kv, 1);
    ggml_tensor * V_a    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_a,    n_head_kv, 1);
    ggml_tensor * K_b    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_b,    n_head_kv, 1);
    ggml_tensor * V_b    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv_b,    n_head_kv, 1);
    ggml_set_input(K_full); ggml_set_input(V_full);
    ggml_set_input(K_a);    ggml_set_input(V_a);
    ggml_set_input(K_b);    ggml_set_input(V_b);

    struct ggml_tensor * out_full = ggml_flash_attn_ext(ctx, q, K_full, V_full, nullptr, scale, 0.0f, 0.0f);
    struct ggml_tensor * out_a    = ggml_flash_attn_ext(ctx, q, K_a,    V_a,    nullptr, scale, 0.0f, 0.0f);
    struct ggml_tensor * out_b    = ggml_flash_attn_ext(ctx, q, K_b,    V_b,    nullptr, scale, 0.0f, 0.0f);
    ggml_set_name(out_full, "out_full");
    ggml_set_name(out_a,    "out_a");
    ggml_set_name(out_b,    "out_b");
    ggml_set_output(out_full);
    ggml_set_output(out_a);
    ggml_set_output(out_b);

    const int64_t n_lse = (int64_t) n_head * n_q;
    ggml_tensor * lse_full = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_tensor * lse_a    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_tensor * lse_b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_set_name(lse_full, "lse_full");
    ggml_set_name(lse_a,    "lse_a");
    ggml_set_name(lse_b,    "lse_b");
    ggml_set_output(lse_full);
    ggml_set_output(lse_a);
    ggml_set_output(lse_b);
    ggml_flash_attn_ext_add_lse(out_full, lse_full);
    ggml_flash_attn_ext_add_lse(out_a,    lse_a);
    ggml_flash_attn_ext_add_lse(out_b,    lse_b);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "LSE-GATE FAIL: graph alloc failed\n");
        return 1;
    }
    ggml_build_forward_expand(gf, out_full);
    ggml_build_forward_expand(gf, lse_full);
    ggml_build_forward_expand(gf, out_a);
    ggml_build_forward_expand(gf, lse_a);
    ggml_build_forward_expand(gf, out_b);
    ggml_build_forward_expand(gf, lse_b);

    // branch buffers: the token ranges [0, n_kv_a) and [n_kv_a, n_kv_full) of the
    // full (d, p, kv_h) buffer, re-packed in the same layout (the branch tensors
    // have their own head stride, n_kv_a / n_kv_b)
    std::vector<half> Ka((size_t) n_kv_a    * n_head_kv * head_dim);
    std::vector<half> Va((size_t) n_kv_a    * n_head_kv * head_dim);
    std::vector<half> Kb((size_t) n_kv_b    * n_head_kv * head_dim);
    std::vector<half> Vb((size_t) n_kv_b    * n_head_kv * head_dim);
    gather_token_range(Kf.data(), Ka.data(), 0,          n_kv_a,     n_head_kv, head_dim, n_kv_full);
    gather_token_range(Vf.data(), Va.data(), 0,          n_kv_a,     n_head_kv, head_dim, n_kv_full);
    gather_token_range(Kf.data(), Kb.data(), n_kv_a,     n_kv_full,  n_head_kv, head_dim, n_kv_full);
    gather_token_range(Vf.data(), Vb.data(), n_kv_a,     n_kv_full,  n_head_kv, head_dim, n_kv_full);

    ggml_backend_tensor_set(q,      qf.data(),  0, ggml_nbytes(q));
    ggml_backend_tensor_set(K_full, Kf.data(),  0, ggml_nbytes(K_full));
    ggml_backend_tensor_set(V_full, Vf.data(),  0, ggml_nbytes(V_full));
    ggml_backend_tensor_set(K_a,    Ka.data(),  0, ggml_nbytes(K_a));
    ggml_backend_tensor_set(V_a,    Va.data(),  0, ggml_nbytes(V_a));
    ggml_backend_tensor_set(K_b,    Kb.data(),  0, ggml_nbytes(K_b));
    ggml_backend_tensor_set(V_b,    Vb.data(),  0, ggml_nbytes(V_b));

    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "LSE-GATE FAIL: graph compute status %d\n", (int) status);
        return 1;
    }

    std::vector<float> out_full_h(n_q_elems), out_a_h(n_q_elems), out_b_h(n_q_elems);
    std::vector<float> lse_full_h(n_lse), lse_a_h(n_lse), lse_b_h(n_lse);
    ggml_backend_tensor_get(out_full, out_full_h.data(), 0, ggml_nbytes(out_full));
    ggml_backend_tensor_get(out_a,    out_a_h.data(),    0, ggml_nbytes(out_a));
    ggml_backend_tensor_get(out_b,    out_b_h.data(),    0, ggml_nbytes(out_b));
    ggml_backend_tensor_get(lse_full, lse_full_h.data(), 0, ggml_nbytes(lse_full));
    ggml_backend_tensor_get(lse_a,    lse_a_h.data(),    0, ggml_nbytes(lse_a));
    ggml_backend_tensor_get(lse_b,    lse_b_h.data(),    0, ggml_nbytes(lse_b));

    int failures = 0;

    // Test A: full FA with LSE vs host reference over [0, n_kv_full)
    {
        std::vector<float> lse_ref(n_head), out_ref(n_q_elems);
        reference_attn_range(qf.data(), Kf.data(), Vf.data(), 0, n_kv_full,
                lse_ref.data(), out_ref.data(), n_head, n_head_kv, head_dim, scale, n_kv_full);

        float max_lse_err = 0.0f;
        for (int h = 0; h < n_head; ++h) {
            max_lse_err = fmaxf(max_lse_err, fabsf(lse_full_h[h] - lse_ref[h]));
        }

        float max_out_err = 0.0f;
        for (size_t i = 0; i < n_q_elems; ++i) {
            max_out_err = fmaxf(max_out_err, fabsf(out_full_h[i] - out_ref[i]));
        }

        const bool ok = max_lse_err < tol_lse && max_out_err < tol_out;
        printf("Test A (full FA + LSE vs host ref): max_lse_err=%.6f (tol %.0e) max_out_err=%.6f (tol %.0e) -> %s\n",
                max_lse_err, tol_lse, max_out_err, tol_out, ok ? "PASS" : "FAIL");
        if (!ok) { ++failures; }
    }

    // Test B: two-branch split + spec Part 5 merge vs the full FA output
    {
        std::vector<float> merged(n_q_elems);
        float max_err = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;

        for (int h = 0; h < n_head; ++h) {
            const float M = fmaxf(lse_a_h[h], lse_b_h[h]);
            const float w_a = expf(lse_a_h[h] - M);
            const float w_b = expf(lse_b_h[h] - M);
            const float w_sum = w_a + w_b;

            for (int d = 0; d < head_dim; ++d) {
                const size_t idx = (size_t) d + (size_t) h * head_dim;
                const float v = (w_a * out_a_h[idx] + w_b * out_b_h[idx]) / w_sum;
                merged[idx] = v;
                max_err = fmaxf(max_err, fabsf(v - out_full_h[idx]));
                dot   += (double) v * out_full_h[idx];
                na    += (double) v * v;
                nb    += (double) out_full_h[idx] * out_full_h[idx];
            }
        }

        const double cos = dot / sqrt(na * nb);
        const bool ok = max_err < tol_out && (float) cos >= tol_cos;
        printf("Test B (2-branch split + Part 5 merge vs full FA): max_abs_err=%.6f (tol %.0e) cosine=%.6f (tol %.4f) -> %s\n",
                max_err, tol_out, cos, tol_cos, ok ? "PASS" : "FAIL");
        if (!ok) { ++failures; }
    }

    // Test P (diagnostic, argv[1] = flat half offset of the spike): one K half
    // spiked to 1000, Q = 1 everywhere, V = 0. The Q heads whose K view contains
    // the spike get LSE ~ scale*1000 = 62.5, the rest ~ log(n_kv) = 8.3. Which
    // heads spike identifies the layout the kernel actually reads:
    //   tensor (d, p, h) coords: offset = d + 256*p + 256*n_kv*h
    //   (p, kv_h, d) coords:     offset = 1024*p + 256*kv_h + d
    {
        const int64_t o0 = argc > 1 ? atoll(argv[1]) : 1048832;
        std::vector<half> Ks(n_kv_elems, __float2half(0.0f));
        std::vector<half> Vs(n_kv_elems, __float2half(0.0f));
        std::vector<float> q1(n_q_elems, 1.0f);
        Ks[o0] = __float2half(1000.0f);
        ggml_backend_tensor_set(q, q1.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(K_full, Ks.data(), 0, ggml_nbytes(K_full));
        ggml_backend_tensor_set(V_full, Vs.data(), 0, ggml_nbytes(V_full));
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "LSE-PROBE FAIL: recompute status %d\n", (int) st);
            return 1;
        }
        ggml_backend_tensor_get(lse_full, lse_full_h.data(), 0, ggml_nbytes(lse_full));
        printf("Probe (spike at half offset %lld):", (long long) o0);
        for (int h = 0; h < n_head; ++h) {
            if (lse_full_h[h] > 30.0f) {
                printf(" head %d (lse %.2f)", h, lse_full_h[h]);
            }
        }
        printf("\n");
    }

    ggml_free(ctx);
    ggml_backend_buffer_free(buf);

    failures += run_prefill_case(backend);
    failures += run_merge_inf_case(backend);
    failures += run_q8_vec_case(backend);

    ggml_backend_free(backend);

    if (failures > 0) {
        fprintf(stderr, "LSE-GATE FAIL: %d check(s) failed\n", failures);
        return 1;
    }
    printf("LSE-GATE OK (%d checks passed)\n", 6);
    return 0;
}
