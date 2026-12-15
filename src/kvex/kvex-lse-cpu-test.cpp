// KVEX Inc 3 Passo A gate: ggml_flash_attn_ext LSE output (src[5]) on the CPU
// backend. Same model shape as the CUDA gate (kvex-lse-test): DKQ = DV = 256,
// GQA 24/4, n_q = 1, F32 Q, no mask, scale = 1/sqrt(256).
//
// K/V are F32 here on purpose: the gate isolates the LSE wiring (the M + log(S)
// formula and the flat index convention), not the dot-product precision (the
// f16 / q8_0 vec_dot paths are pre-existing, separately tested code). With F32
// K/V the host reference is pure f32 and matches ggml_vec_dot_f32 closely.
//
// Two configs exercise the two CPU decode paths that the Inc 3 RAM branch can
// take (decode n_q = 1):
//   - one_chunk:       n_kv = 256  (< 512: no split, N = 1 < tile -> scalar path)
//   - reduce_partials: n_kv = 1024 (>= 512, f32 -> split path, LSE in reduce)
// The tiled path (prefill, N >= tile) is wired but not gated here (Inc 3 is
// decode-only); it is covered by the same M + log(S) formula and index rule.
//
// Each config compares the CPU LSE and output against the host reference.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// deterministic PRNG in [-1, 1)
static uint32_t rng_state = 0x9e3779b9u;
static float rand_f32() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / (float) 0x1000000 - 1.0f;
}

// host reference for one KV token range [lo, hi), F32 K/V. The CPU kernel scales
// the dot product by `scale` (not Q), so the reference does the same; the only
// difference vs the kernel is f32 summation order (negligible vs the tolerance).
// layouts column-major, d fastest, as the ggml tensors are declared:
//   Q (d, i, h), K/V (d, p, kv_h), out (d, h)
static void reference_attn_range(const float * q, const float * K, const float * V,
        int lo, int hi, float * lse_out, float * out_out,
        int n_head, int n_head_kv, int head_dim, float scale, int64_t n_kv_total)
{
    const int gqa = n_head / n_head_kv;

    for (int h = 0; h < n_head; ++h) {
        const int kv_h = h / gqa;

        std::vector<float> s(hi - lo);
        float m = -INFINITY;
        for (int p = lo; p < hi; ++p) {
            const float * k = K + ((size_t) kv_h * n_kv_total + p) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += q[d + h*head_dim] * k[d];
            }
            s[p - lo] = dot * scale;
            m = fmaxf(m, s[p - lo]);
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
                const float * v = V + ((size_t) kv_h * n_kv_total + p) * head_dim;
                acc += s[p - lo] * v[d];
            }
            out_out[d + h*head_dim] = acc / S;
        }
    }
}

ggml_backend_t backend = nullptr;

// run one decode config (n_kv tokens, F32 K/V) on the CPU backend and compare
// LSE + output against the host reference. returns the number of failures.
static int run_config(const char * label, int n_kv,
        int head_dim, int n_head, int n_head_kv, float scale,
        float tol_lse, float tol_out)
{
    const int n_q = 1;
    const size_t n_q_elems  = (size_t) head_dim * n_head * n_q;
    const size_t n_kv_elems = (size_t) n_kv * n_head_kv * head_dim;

    std::vector<float> qf(n_q_elems);
    std::vector<float> Kf(n_kv_elems);
    std::vector<float> Vf(n_kv_elems);
    for (float & x : qf) { x = rand_f32(); }
    for (float & x : Kf) { x = rand_f32(); }
    for (float & x : Vf) { x = rand_f32(); }

    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true
    };
    struct ggml_context * ctx = ggml_init(params);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_q, n_head, 1);
    ggml_set_name(q, "q");
    ggml_set_input(q);

    ggml_tensor * K = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_kv, n_head_kv, 1);
    ggml_tensor * V = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_kv, n_head_kv, 1);
    ggml_set_input(K); ggml_set_input(V);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, K, V, nullptr, scale, 0.0f, 0.0f);
    ggml_set_name(out, "out");
    ggml_set_output(out);

    const int64_t n_lse = (int64_t) n_head * n_q;
    ggml_tensor * lse = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lse);
    ggml_set_name(lse, "lse");
    ggml_set_output(lse);
    ggml_flash_attn_ext_add_lse(out, lse);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "LSE-CPU-GATE FAIL [%s]: graph alloc failed\n", label);
        ggml_free(ctx);
        return 1;
    }
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, lse);

    ggml_backend_tensor_set(q, qf.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(K, Kf.data(), 0, ggml_nbytes(K));
    ggml_backend_tensor_set(V, Vf.data(), 0, ggml_nbytes(V));

    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "LSE-CPU-GATE FAIL [%s]: graph compute status %d\n", label, (int) status);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return 1;
    }

    std::vector<float> out_h(n_q_elems), lse_h(n_lse);
    ggml_backend_tensor_get(out, out_h.data(), 0, ggml_nbytes(out));
    ggml_backend_tensor_get(lse, lse_h.data(), 0, ggml_nbytes(lse));

    std::vector<float> lse_ref(n_head), out_ref(n_q_elems);
    reference_attn_range(qf.data(), Kf.data(), Vf.data(), 0, n_kv,
            lse_ref.data(), out_ref.data(), n_head, n_head_kv, head_dim, scale, n_kv);

    float max_lse_err = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        max_lse_err = fmaxf(max_lse_err, fabsf(lse_h[h] - lse_ref[h]));
    }
    float max_out_err = 0.0f;
    for (size_t i = 0; i < n_q_elems; ++i) {
        max_out_err = fmaxf(max_out_err, fabsf(out_h[i] - out_ref[i]));
    }

    const bool ok = max_lse_err < tol_lse && max_out_err < tol_out;
    printf("Test %s (n_kv=%d, %s): max_lse_err=%.6f (tol %.0e) max_out_err=%.6f (tol %.0e) -> %s\n",
            label, n_kv,
            n_kv >= 512 ? "reduce_partials path" : "one_chunk path",
            max_lse_err, tol_lse, max_out_err, tol_out, ok ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    return ok ? 0 : 1;
}

int main() {
    const int head_dim  = 256;              // DKQ = DV, like the Qwen3.8 attn layers
    const int n_head    = 24;
    const int n_head_kv = 4;
    const float scale   = 1.0f / sqrtf((float) head_dim);

    const float tol_lse = 1e-2f;            // frozen spec tolerance (catches wiring bugs)
    const float tol_out = 3e-3f;

    backend = ggml_backend_cpu_init();
    if (!backend) {
        fprintf(stderr, "LSE-CPU-GATE FAIL: CPU backend unavailable\n");
        return 1;
    }

    int failures = 0;
    failures += run_config("A", 256,  head_dim, n_head, n_head_kv, scale, tol_lse, tol_out);
    failures += run_config("B", 1024, head_dim, n_head, n_head_kv, scale, tol_lse, tol_out);

    if (failures == 0) {
        printf("LSE-CPU-GATE OK (2 checks passed)\n");
    } else {
        printf("LSE-CPU-GATE FAIL (%d checks failed)\n", failures);
    }

    ggml_backend_free(backend);
    return failures == 0 ? 0 : 1;
}
