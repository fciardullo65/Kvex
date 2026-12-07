// CPU-only differential test of the off standard MoE subgraph vs the engine
// per-expert loop (llama_moe_stream::cpu_moe_standard):
//
//   OFF side: one grouped mul_mat_id per projection over the full expert
//             tensor, swiglu_split, the down mul_mat_id, the weighted
//             rank-order add chain (ggml ops).
//   ON  side: the (token,rank) pairs grouped by expert, one single-expert
//             mul_mat_id per projection, the manual weighted terms and the
//             manual rank-order add chain.
//
// Same bytes, same x, same ids, same CPU backend and thread count. The final
// MoE outputs must be BIT-IDENTICAL. On divergence the intermediates
// (gate, hidden, down-out, terms) are compared to localize the first
// differing op. Both sides keep the intermediates in the off order
// (element (f, r, t) at f + (r + t*k)*n_ff).
//
// modes:
//   moetest.exe                          random synthetic bytes
//   moetest.exe extract <gguf> <tensor> <n_expert> <out.bin>
//   moetest.exe real <gate.bin> <up.bin> <down.bin> <t_gate> <t_up> <t_down> <n_expert> [T]

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <stdlib.h>
#endif

// deterministic PRNG so runs are comparable
static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static uint32_t rnd32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) g_rng;
}
static float rndf(void) {
    return ((float) (rnd32() >> 8)) * (1.0f / 16777216.0f) - 0.5f; // [-0.5, 0.5)
}

static void fill_bytes(void * p, size_t n) {
    uint8_t * b = (uint8_t *) p;
    for (size_t i = 0; i < n; ++i) {
        b[i] = (uint8_t) (rnd32() & 0xff);
    }
}

struct shape {
    int64_t n_embd, n_ff, n_expert, k, T;
    enum ggml_type t_gate, t_up, t_down;
};

struct side_out {
    std::vector<float> gate;  // [n_ff * k * T]
    std::vector<float> hid;   // [n_ff * k * T]
    std::vector<float> down;  // [n_embd * k * T]
    std::vector<float> terms; // [n_embd * k * T] weighted
    std::vector<float> out;   // [n_embd * T]
};

struct cmp_stats {
    size_t finite_diff = 0;     // both finite, different bits
    size_t finite_mis  = 0;     // one finite, the other inf/NaN (a real bug)
    size_t nf_payload  = 0;     // both non-finite, different sign/payload
    double max_finite  = 0.0;   // max abs diff over the finite_diff set
    size_t first       = (size_t) -1; // first finite_diff or finite_mis
};

// the random weight bytes can produce inf values in the dot products; the inf
// arithmetic is order sensitive, so the non-finite elements are tracked
// separately from the real (finite) differences
static cmp_stats cmp(const float * a, const float * b, size_t n) {
    cmp_stats s;
    for (size_t i = 0; i < n; ++i) {
        const bool fa = std::isfinite(a[i]), fb = std::isfinite(b[i]);
        if (fa && fb) {
            if (a[i] != b[i]) {
                if (s.first == (size_t) -1) s.first = i;
                s.finite_diff++;
                const double d = std::fabs((double) a[i] - (double) b[i]);
                if (d > s.max_finite) s.max_finite = d;
            }
        } else if (fa != fb) {
            if (s.first == (size_t) -1) s.first = i;
            s.finite_mis++;
        } else {
            if (a[i] != b[i] || std::signbit(a[i]) != std::signbit(b[i])) {
                s.nf_payload++;
            }
        }
    }
    return s;
}

// the arrays are [rows, k, T] flat (row-major: row + (r + t*k)*rows)
static void report(const char * label, const float * a, const float * b, size_t n,
                   int64_t rows, int64_t k, int64_t T) {
    const cmp_stats s = cmp(a, b, n);
    if (s.finite_diff == 0 && s.finite_mis == 0) {
        std::printf("  %-8s identical (finite); nf_payload_mismatch=%zu\n", label, s.nf_payload);
        return;
    }
    const int64_t row = (int64_t) (s.first % (size_t) rows);
    const int64_t rem = (size_t) (s.first / (size_t) rows);
    const int64_t r   = (int64_t) (rem % (size_t) k);
    const int64_t tok = (int64_t) (rem / (size_t) k);
    std::printf("  %-8s DIVERGES: first at (row %ld, rank %ld, tok %ld): finite_diff=%zu "
                "(max_abs=%.6g), finite_mismatch=%zu, nf_payload_mismatch=%zu\n",
                label, (long) row, (long) r, (long) tok, s.finite_diff, s.max_finite,
                s.finite_mis, s.nf_payload);
}

// ---------------------------------------------------------------------------
// the GGUF extract mode: read the first n_expert slabs of a tensor
// ---------------------------------------------------------------------------

static int do_extract(const char * path, const char * tname, uint32_t n_exp, const char * out_path) {
    // the gguf API resolves the tensor offset, which is relative to the
    // tensor data blob (gguf.h), not to the file start
    struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * gctx = gguf_init_from_file(path, gp);
    if (!gctx) {
        std::printf("cannot open gguf %s\n", path);
        return 1;
    }
    const int64_t tid = gguf_find_tensor(gctx, tname);
    if (tid < 0) {
        std::printf("tensor %s not found\n", tname);
        gguf_free(gctx);
        return 1;
    }
    const int64_t * ne = gguf_get_tensor_ne(gctx, tid);
    if (ne[2] < (int64_t) n_exp) {
        std::printf("tensor %s has only %lld experts\n", tname, (long long) ne[2]);
        gguf_free(gctx);
        return 1;
    }
    const enum ggml_type type = gguf_get_tensor_type(gctx, tid);
    const uint64_t file_off = (uint64_t) gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, tid);
    gguf_free(gctx);

    const size_t rs = ggml_row_size(type, ne[0]);
    const size_t slab = rs * (size_t) ne[1];
    const size_t total = slab * (size_t) n_exp;
    std::printf("tensor %s: type=%d dims=[%lld,%lld,%lld] row=%zu slab=%zu total=%zu file_off=%llu\n",
                tname, (int) type, (long long) ne[0], (long long) ne[1], (long long) ne[2],
                rs, slab, total, (unsigned long long) file_off);

    FILE * f = fopen(path, "rb");
    if (!f) {
        std::printf("cannot open %s\n", path);
        return 1;
    }
#ifdef _WIN32
    if (_fseeki64(f, (long long) file_off, SEEK_SET) != 0) return 1;
#else
    if (fseeko(f, (off_t) file_off, SEEK_SET) != 0) return 1;
#endif
    std::vector<uint8_t> buf(total);
    if (fread(buf.data(), 1, total, f) != total) {
        std::printf("short read of %s\n", tname);
        fclose(f);
        return 1;
    }
    FILE * o = fopen(out_path, "wb");
    if (!o || fwrite(buf.data(), 1, buf.size(), o) != buf.size()) {
        std::printf("cannot write %s\n", out_path);
        fclose(f);
        return 1;
    }
    fclose(o);
    std::printf("wrote %s (%zu bytes, %u experts)\n", out_path, total, n_exp);
    fclose(f);
    return 0;
}

static int load_bytes(const char * path, std::vector<uint8_t> & out) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        std::printf("cannot open %s\n", path);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize((size_t) n);
    if (fread(out.data(), 1, (size_t) n, f) != (size_t) n) {
        std::printf("short read of %s\n", path);
        return 1;
    }
    fclose(f);
    return 0;
}

// ---------------------------------------------------------------------------
// the differential run
// ---------------------------------------------------------------------------

static int run_diff(const char * label, const shape & cf, int id_mode,
                    const uint8_t * wg, const uint8_t * wu, const uint8_t * wd,
                    size_t rs_gate, size_t rs_up, size_t rs_down) {
    std::printf("== %s (id_mode=%d, T=%lld) ==\n", label, id_mode, (long long) cf.T);
    std::fflush(stdout);

    g_rng = 0x9e3779b97f4a7c15ULL; // reset per config

    const size_t n_pairs = (size_t) cf.k * (size_t) cf.T;
    std::vector<int32_t> ids(n_pairs);
    for (size_t i = 0; i < n_pairs; ++i) {
        if (id_mode == 1) {
            // every token on the same expert (beyond the production max,
            // one expert takes at most 1 pair per token)
            ids[i] = 17;
        } else if (id_mode == 2) {
            ids[i] = (int32_t) ((i % 8) * (cf.n_expert / 8) + 3);
        } else if (id_mode == 3) {
            // production worst case: every token picks the same 10 experts,
            // cne1 = T per expert
            ids[i] = (int32_t) ((i % (size_t) cf.k) * (cf.n_expert / 10));
        } else {
            ids[i] = (int32_t) (rnd32() % (uint32_t) cf.n_expert);
        }
    }
    std::vector<float> weights(n_pairs);
    for (auto & w : weights) {
        w = 0.05f + std::fabs(rndf()) * 0.5f;
    }
    std::vector<float> x((size_t) cf.n_embd * (size_t) cf.T);
    for (auto & v : x) {
        v = rndf();
    }

    ggml_backend_t be = ggml_backend_cpu_init();
    if (!be) {
        std::printf("cpu backend init failed\n");
        return 1;
    }

    side_out off, on;
    off.gate.resize((size_t) cf.n_ff * n_pairs);
    off.hid.resize((size_t) cf.n_ff * n_pairs);
    off.down.resize((size_t) cf.n_embd * n_pairs);
    off.terms.resize((size_t) cf.n_embd * n_pairs);
    off.out.resize((size_t) cf.n_embd * (size_t) cf.T);
    on.gate.resize(off.gate.size());
    on.hid.resize(off.hid.size());
    on.down.resize(off.down.size());
    on.terms.resize(off.terms.size());
    on.out.resize(off.out.size());

    // ---------------------------------------------------------- the OFF side
    {
        ggml_init_params p = { /*.mem_size =*/ 1 << 28, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w_gate = ggml_new_tensor_3d(ctx, cf.t_gate, cf.n_embd, cf.n_ff, cf.n_expert);
        w_gate->data = (void *) wg;
        ggml_tensor * w_up = ggml_new_tensor_3d(ctx, cf.t_up, cf.n_embd, cf.n_ff, cf.n_expert);
        w_up->data = (void *) wu;
        ggml_tensor * w_down = ggml_new_tensor_3d(ctx, cf.t_down, cf.n_ff, cf.n_embd, cf.n_expert);
        w_down->data = (void *) wd;
        ggml_tensor * x3d = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cf.n_embd, 1, cf.T);
        x3d->data = x.data();
        ggml_tensor * ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cf.k, cf.T);
        ids_t->data = ids.data();
        ggml_tensor * wts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, cf.k, cf.T);
        wts->data = weights.data();

        // the standard subgraph (the mirror of llama-graph.cpp)
        std::vector<float> up_scratch(off.gate.size());
        ggml_tensor * gate = ggml_mul_mat_id(ctx, w_gate, x3d, ids_t); // [n_ff, k, T]
        gate->data = off.gate.data();
        ggml_tensor * up = ggml_mul_mat_id(ctx, w_up, x3d, ids_t);
        up->data = up_scratch.data();
        ggml_tensor * hid = ggml_swiglu_split(ctx, gate, up);         // [n_ff, k, T]
        hid->data = off.hid.data();
        ggml_tensor * down = ggml_mul_mat_id(ctx, w_down, hid, ids_t); // [n_embd, k, T]
        down->data = off.down.data();
        ggml_tensor * wtd = ggml_mul(ctx, down, wts);                 // [n_embd, k, T]
        wtd->data = off.terms.data();

        // the add chain (one scratch buffer per add)
        std::vector<std::vector<float>> adds((size_t) cf.k - 1);
        for (size_t r = 1; r < (size_t) cf.k; ++r) {
            adds[r - 1].resize(off.out.size());
        }
        ggml_tensor * moe_out = ggml_view_2d(ctx, wtd, cf.n_embd, cf.T, wtd->nb[2], 0);
        for (int64_t r = 1; r < cf.k; ++r) {
            ggml_tensor * view = ggml_view_2d(ctx, wtd, cf.n_embd, cf.T, wtd->nb[2], (size_t) r * wtd->nb[1]);
            moe_out = ggml_add(ctx, moe_out, view);
            moe_out->data = adds[r - 1].data();
            if (r == cf.k - 1) {
                moe_out->data = off.out.data();
            }
        }

        std::printf("  off: compute\n");
        std::fflush(stdout);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32 + cf.k, false);
        ggml_build_forward_expand(gf, moe_out);
        ggml_backend_graph_compute(be, gf);
        ggml_free(ctx);
    }

    // ---------------------------------------------------------- the ON side
    {
        ggml_init_params p = { /*.mem_size =*/ 1 << 28, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(p);

        const size_t Pm = n_pairs; // the max pairs of one expert
        std::vector<float> sx((size_t) cf.n_embd * Pm);
        std::vector<float> sgu(2 * (size_t) cf.n_ff * Pm);
        std::vector<float> shid((size_t) cf.n_ff * Pm);
        std::vector<float> sout((size_t) cf.n_embd * Pm);
        std::vector<int32_t> sids(Pm, 0);
        std::fill(on.out.begin(), on.out.end(), 0.0f);

        // group the pairs by expert (the engine order: token-major, rank-inner)
        std::vector<std::vector<std::pair<uint32_t, int32_t>>> by_key((size_t) cf.n_expert);
        for (uint32_t t = 0; t < (uint32_t) cf.T; ++t) {
            for (int32_t r = 0; r < cf.k; ++r) {
                by_key[(size_t) ids[(size_t) t * cf.k + r]].emplace_back(t, r);
            }
        }

        for (uint32_t e = 0; e < (uint32_t) cf.n_expert; ++e) {
            const auto & plist = by_key[e];
            const uint32_t P = (uint32_t) plist.size();
            if (P == 0) {
                continue;
            }
            float * xs = sx.data();
            for (uint32_t j = 0; j < P; ++j) {
                std::copy_n(x.data() + (size_t) plist[j].first * (size_t) cf.n_embd, (size_t) cf.n_embd, xs + (size_t) j * (size_t) cf.n_embd);
            }

            ggml_reset(ctx);
            ggml_tensor * x_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cf.n_embd, (int64_t) P);
            x_t->data = xs;
            ggml_tensor * ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, (int64_t) P, 1);
            ids_t->data = sids.data();

            ggml_tensor * w_gate = ggml_new_tensor_3d(ctx, cf.t_gate, cf.n_embd, cf.n_ff, 1);
            w_gate->data = (void *) (wg + (size_t) e * rs_gate * (size_t) cf.n_ff);
            ggml_tensor * gate_g = ggml_mul_mat_id(ctx, w_gate, x_t, ids_t); // [n_ff, P, 1]
            gate_g->data = sgu.data();
            ggml_tensor * w_up = ggml_new_tensor_3d(ctx, cf.t_up, cf.n_embd, cf.n_ff, 1);
            w_up->data = (void *) (wu + (size_t) e * rs_up * (size_t) cf.n_ff);
            ggml_tensor * up_g = ggml_mul_mat_id(ctx, w_up, x_t, ids_t);
            up_g->data = sgu.data() + (size_t) cf.n_ff * (size_t) P * sizeof(float);
            ggml_tensor * hid = ggml_swiglu_split(ctx, gate_g, up_g);
            hid->data = shid.data();
            ggml_tensor * w_dn = ggml_new_tensor_3d(ctx, cf.t_down, cf.n_ff, cf.n_embd, 1);
            w_dn->data = (void *) (wd + (size_t) e * rs_down * (size_t) cf.n_embd);
            ggml_tensor * out = ggml_mul_mat_id(ctx, w_dn, hid, ids_t); // [n_embd, P, 1]
            out->data = sout.data();
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32, false);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(be, gf);

            // the intermediates into the off order + the weighted terms
            for (uint32_t j = 0; j < P; ++j) {
                const uint32_t t = plist[j].first;
                const int32_t r = plist[j].second;
                const size_t off_g = ((size_t) r + (size_t) t * (size_t) cf.k) * (size_t) cf.n_ff;
                std::copy_n(sgu.data(), (size_t) cf.n_ff, on.gate.data() + off_g);
                std::copy_n(shid.data(), (size_t) cf.n_ff, on.hid.data() + off_g);
                const size_t off_d = ((size_t) r + (size_t) t * (size_t) cf.k) * (size_t) cf.n_embd;
                std::copy_n(sout.data(), (size_t) cf.n_embd, on.down.data() + off_d);

                const float wgt = weights[(size_t) t * cf.k + r];
                float * dst = on.terms.data() + off_d;
                const float * src = (const float *) out->data + (size_t) j * (size_t) cf.n_embd;
                for (int64_t i = 0; i < cf.n_embd; ++i) {
                    dst[i] = src[i] * wgt;
                }
            }
        }

        // the rank-order add chain (the engine combine)
        for (uint32_t t = 0; t < (uint32_t) cf.T; ++t) {
            const float * t0 = on.terms.data() + (size_t) t * (size_t) cf.k * (size_t) cf.n_embd;
            float * acc = on.out.data() + (size_t) t * (size_t) cf.n_embd;
            std::copy_n(t0, (size_t) cf.n_embd, acc);
            for (int32_t r = 1; r < cf.k; ++r) {
                const float * v = t0 + (size_t) r * (size_t) cf.n_embd;
                for (int64_t i = 0; i < cf.n_embd; ++i) {
                    acc[i] += v[i];
                }
            }
        }
        ggml_free(ctx);
    }

    // ---------------------------------------------------------- the comparison
    const cmp_stats s = cmp(off.out.data(), on.out.data(), off.out.size());
    if (s.finite_diff == 0 && s.finite_mis == 0) {
        std::printf("  FINAL    bit-identical where finite (%zu elements); nf_payload_mismatch=%zu\n",
                    off.out.size(), s.nf_payload);
    } else {
        const int64_t tok = (int64_t) (s.first / (size_t) cf.n_embd);
        const int64_t row = (int64_t) (s.first % (size_t) cf.n_embd);
        std::printf("  FINAL    DIVERGES: first at (row %ld, tok %ld): finite_diff=%zu "
                    "(max_abs=%.6g), finite_mismatch=%zu, nf_payload_mismatch=%zu\n",
                    (long) row, (long) tok, s.finite_diff, s.max_finite, s.finite_mis, s.nf_payload);
        report("gate",  off.gate.data(),  on.gate.data(),  off.gate.size(),  cf.n_ff,   cf.k, cf.T);
        report("hid",   off.hid.data(),   on.hid.data(),   off.hid.size(),   cf.n_ff,   cf.k, cf.T);
        report("down",  off.down.data(),  on.down.data(),  off.down.size(),  cf.n_embd, cf.k, cf.T);
        report("terms", off.terms.data(), on.terms.data(), off.terms.size(), cf.n_embd, cf.k, cf.T);
    }
    std::printf("\n");
    std::fflush(stdout);

    ggml_backend_free(be);
    return 0;
}

int main(int argc, char ** argv) {
#ifdef _WIN32
    _putenv_s("GGML_NTHREADS", "6"); // the same thread count as the runs
#else
    setenv("GGML_NTHREADS", "6", 1);
#endif

    // the extract mode
    if (argc >= 5 && std::strcmp(argv[1], "extract") == 0) {
        return do_extract(argv[2], argv[3], (uint32_t) std::atoi(argv[4]),
                          argc >= 6 ? argv[5] : "expert.bin");
    }

    const int64_t n_embd = 2560, n_ff = 640, k = 10;
    const int64_t T = 250; // the prompt length of the acceptance run

    if (argc >= 9 && std::strcmp(argv[1], "real") == 0) {
        // real expert bytes from the GGUF (the extract mode):
        //   real <gate.bin> <up.bin> <down.bin> <t_gate> <t_up> <t_down> <n_expert> [T]
        std::vector<uint8_t> bg, bu, bd;
        if (load_bytes(argv[2], bg) || load_bytes(argv[3], bu) || load_bytes(argv[4], bd)) {
            return 1;
        }
        const enum ggml_type tg = (enum ggml_type) std::atoi(argv[5]);
        const enum ggml_type tu = (enum ggml_type) std::atoi(argv[6]);
        const enum ggml_type td = (enum ggml_type) std::atoi(argv[7]);
        const int64_t n_exp = std::atoll(argv[8]);
        const int64_t T_r   = argc >= 10 ? std::atoll(argv[9]) : T;
        const shape cf { n_embd, n_ff, n_exp, k, T_r, tg, tu, td };
        const size_t rs_g = ggml_row_size(tg, n_embd);
        const size_t rs_u = ggml_row_size(tu, n_embd);
        const size_t rs_d = ggml_row_size(td, n_ff);
        std::printf("real: n_expert=%lld T=%lld types gate=%d up=%d down=%d\n",
                    (long long) n_exp, (long long) T_r, tg, tu, td);
        if (run_diff("REAL BYTES, random ids", cf, 0, bg.data(), bu.data(), bd.data(), rs_g, rs_u, rs_d)) {
            return 1;
        }
        if (run_diff("REAL BYTES, 10 experts at cne1 = T (production worst case)", cf, 3, bg.data(), bu.data(), bd.data(), rs_g, rs_u, rs_d)) {
            return 1;
        }
        if (run_diff("REAL BYTES, all pairs on expert 17 (cne1 = k*T)", cf, 1, bg.data(), bu.data(), bd.data(), rs_g, rs_u, rs_d)) {
            return 1;
        }
        return 0;
    }

    const int64_t n_expert = 512;

    struct { const char * name; shape s; int id_mode; } cfgs[] = {
        { "IQ3_S gate/up + IQ4_NL down (the model mix)",
          { n_embd, n_ff, n_expert, k, T, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL }, 0 },
        { "IQ4_XS gate/up + Q8_0 down (the blk.2 mix)",
          { n_embd, n_ff, n_expert, k, T, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0 }, 0 },
        { "IQ3_S + IQ4_NL, 10 experts at cne1 = T (production worst case)",
          { n_embd, n_ff, n_expert, k, T, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL }, 3 },
        { "IQ3_S + IQ4_NL, all pairs on 8 experts (cne1 ~ 313)",
          { n_embd, n_ff, n_expert, k, T, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL }, 2 },
        { "IQ3_S + IQ4_NL, all pairs on 1 expert (cne1 = k*T, beyond production)",
          { n_embd, n_ff, n_expert, k, T, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL }, 1 },
    };
    const int n_cfg = (int) (sizeof(cfgs) / sizeof(cfgs[0]));

    // optional: run a single config by index (crash isolation)
    const int only = (argc >= 2) ? std::atoi(argv[1]) : -1;

    for (int c = 0; c < n_cfg; ++c) {
        if (only >= 0 && only != c) {
            continue;
        }
        const shape & cf = cfgs[c].s;
        // the expert weight bytes (the model layout: one tensor per
        // projection, the experts along ne[2]); the same bytes feed both sides
        const size_t rs_gate = ggml_row_size(cf.t_gate, cf.n_embd);
        const size_t rs_up   = ggml_row_size(cf.t_up,   cf.n_embd);
        const size_t rs_down = ggml_row_size(cf.t_down, cf.n_ff);
        const size_t sz_gate = rs_gate * (size_t) cf.n_ff * (size_t) cf.n_expert;
        const size_t sz_up   = rs_up   * (size_t) cf.n_ff * (size_t) cf.n_expert;
        const size_t sz_down = rs_down * (size_t) cf.n_embd * (size_t) cf.n_expert;
        std::vector<uint8_t> wgate(sz_gate), wup(sz_up), wdown(sz_down);
        fill_bytes(wgate.data(), sz_gate);
        fill_bytes(wup.data(), sz_up);
        fill_bytes(wdown.data(), sz_down);

        if (run_diff(cfgs[c].name, cf, cfgs[c].id_mode,
                     wgate.data(), wup.data(), wdown.data(), rs_gate, rs_up, rs_down)) {
            return 1;
        }
    }
    return 0;
}
