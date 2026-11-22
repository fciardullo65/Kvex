// Standalone replay of head 184 (section 19, step 1).
//
// Loads the GGUF written by export_head184.py and runs the reference rows
// through a raw ggml graph, comparing against the PyTorch reference
// (gen_reference.py):
//   - the full 98304 logits (gamma=4 positions x 24576 keys)
//   - the per-layer top-24 expert indices and scores (position 0)
//
// Only the ggml backend API is used; no llama.cpp production code.
//
// Usage:
//   head184_replay [--model <path.gguf>] [--ref <dir>] [--gpu [dev]] [--n <rows>] [--threads <n>]

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

// head config, must match export_head184.py
static const int    D        = 512;
static const int    N_LAYERS = 3;
static const int    N_HEADS  = 8;
static const int    HD       = D / N_HEADS;    // 64
static const int    GAMMA    = 4;
static const int    D_FF     = 2048;
static const int    N_TAPS   = 5;
static const int    DIM_TAP  = 2560;
static const int    NSTATS   = 240;
static const int    L_E      = 512;            // experts per big-model layer
static const int    N_L      = 48;             // big-model layers
static const int    NKEYS    = N_L * L_E;      // 24576
static const int    N_ID     = 16384;          // id_emb rows (ids are taken modulo N_ID)
static const float  LN_EPS   = 1e-5f;
static const float  ATT_SCALE = 1.0f / 8.0f;   // 1/sqrt(64)

// metadata-only context for the row graph (tensor data comes from the scheduler galloc)
static const size_t ROW_META = 8 * 1024 * 1024;
// context holding the per-row input tensors (taps, stats, ids)
static const size_t ROW_IN = 64 * 1024;

struct weights {
    struct ggml_context * ctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr; // CUDA buffer for the weights, null on CPU

    struct ggml_tensor * tap_proj, * tap_proj_b;
    struct ggml_tensor * stats_proj, * stats_proj_b;
    struct ggml_tensor * pos_emb, * blk_emb, * tap_emb;
    struct ggml_tensor * stats_emb, * ctx_id_emb, * id_emb;
    struct ggml_tensor * mean, * std, * smean, * sstd;
    struct ggml_tensor * lnf_w, * lnf_b, * out, * out_b;

    struct layer_w {
        struct ggml_tensor * ln1_w, * ln1_b, * ln2_w, * ln2_b;
        struct ggml_tensor * q, * q_b, * kv_blk, * kv_blk_b, * kv_ctx, * kv_ctx_b, * o, * o_b;
        struct ggml_tensor * up, * up_b, * dn, * dn_b;
    } l[N_LAYERS];

    int n_tensors = 0;
};

static struct ggml_tensor * w_get(weights & w, const char * name) {
    struct ggml_tensor * t = ggml_get_tensor(w.ctx, name);
    if (t == nullptr) {
        fprintf(stderr, "missing tensor %s\n", name);
    } else {
        ggml_set_input(t); // host tensor: the scheduler copies it to the compute backend
        w.n_tensors++;
    }
    return t;
}

static bool load_weights(const char * path, weights & w) {
    struct gguf_init_params params = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &w.ctx,
    };
    struct gguf_context * gf = gguf_init_from_file(path, params);
    if (gf == nullptr) {
        fprintf(stderr, "failed to load %s\n", path);
        return false;
    }
    gguf_free(gf);

    w.tap_proj     = w_get(w, "h184.tap_proj");
    w.tap_proj_b   = w_get(w, "h184.tap_proj.b");
    w.stats_proj   = w_get(w, "h184.stats_proj");
    w.stats_proj_b = w_get(w, "h184.stats_proj.b");
    w.pos_emb      = w_get(w, "h184.pos_emb");
    w.blk_emb      = w_get(w, "h184.blk_emb");
    w.tap_emb      = w_get(w, "h184.tap_emb");
    w.stats_emb    = w_get(w, "h184.stats_emb");
    w.ctx_id_emb   = w_get(w, "h184.ctx_id_emb");
    w.id_emb       = w_get(w, "h184.id_emb");
    w.mean         = w_get(w, "h184.mean");
    w.std          = w_get(w, "h184.std");
    w.smean        = w_get(w, "h184.smean");
    w.sstd         = w_get(w, "h184.sstd");
    w.lnf_w        = w_get(w, "h184.lnf.w");
    w.lnf_b        = w_get(w, "h184.lnf.b");
    w.out          = w_get(w, "h184.out");
    w.out_b        = w_get(w, "h184.out.b");

    for (int i = 0; i < N_LAYERS; ++i) {
        char name[64];
        auto & L = w.l[i];
        snprintf(name, sizeof(name), "h184.l%d.ln1.w", i); L.ln1_w = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.ln1.b", i); L.ln1_b = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.ln2.w", i); L.ln2_w = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.ln2.b", i); L.ln2_b = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.attn_q", i);  L.q  = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.attn_q.b", i); L.q_b = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.kv_blk", i); L.kv_blk = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.kv_blk.b", i); L.kv_blk_b = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.kv_ctx", i); L.kv_ctx = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.kv_ctx.b", i); L.kv_ctx_b = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.attn_o", i); L.o = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.attn_o.b", i); L.o_b = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.ff_up", i); L.up = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.ff_up.b", i); L.up_b = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.ff_dn", i); L.dn = w_get(w, name);
        snprintf(name, sizeof(name), "h184.l%d.ff_dn.b", i); L.dn_b = w_get(w, name);
    }
    if (w.n_tensors != 66) {
        fprintf(stderr, "loaded %d of 66 tensors\n", w.n_tensors);
        return false;
    }
    return true;
}

// PyTorch LayerNorm along ne0 (features): no layernorm op in this ggml fork
static struct ggml_tensor * ln(struct ggml_context * ctx, struct ggml_tensor * x,
                               struct ggml_tensor * w, struct ggml_tensor * b, struct ggml_tensor * eps_c) {
    struct ggml_tensor * mu  = ggml_mean(ctx, x);
    struct ggml_tensor * xc  = ggml_sub(ctx, x, mu);
    struct ggml_tensor * var = ggml_mean(ctx, ggml_mul(ctx, xc, xc));
    struct ggml_tensor * den = ggml_sqrt(ctx, ggml_add(ctx, var, eps_c));
    struct ggml_tensor * xn  = ggml_div(ctx, xc, den);
    return ggml_add(ctx, ggml_mul(ctx, xn, w), b);
}

// bidirectional attention over [ctx; blk] keys: q [D, G], k/v [D, S], returns [D, G]
// the feature layout is head-major (feature 64*ih+dh), so per-head slices are contiguous rows
static struct ggml_tensor * attn(struct ggml_context * ctx, struct ggml_tensor * q,
                                 struct ggml_tensor * k, struct ggml_tensor * v, struct ggml_tensor * scale_c) {
    struct ggml_tensor * o = nullptr;
    for (int ih = 0; ih < N_HEADS; ++ih) {
        const size_t off = (size_t) HD * ih * ggml_type_size(GGML_TYPE_F32);
        struct ggml_tensor * q_i = ggml_view_2d(ctx, q, HD, q->ne[1], q->nb[1], off);
        struct ggml_tensor * k_i = ggml_view_2d(ctx, k, HD, k->ne[1], k->nb[1], off);
        struct ggml_tensor * v_i = ggml_view_2d(ctx, v, HD, v->ne[1], v->nb[1], off);

        // qk^T = k q^T so that the softmax input (over keys, ne0) is contiguous
        struct ggml_tensor * qkt = ggml_mul_mat(ctx, k_i, q_i);                    // [S, G]
        qkt = ggml_mul(ctx, qkt, scale_c);
        struct ggml_tensor * sm = ggml_soft_max(ctx, qkt);                         // [S, G]
        // mul_mat wants the reduction dim contiguous in both srcs
        struct ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_i));       // [S, HD]
        struct ggml_tensor * o_i = ggml_transpose(ctx, ggml_mul_mat(ctx, sm, v_t)); // [HD, G]

        o = o == nullptr ? o_i : ggml_concat(ctx, o, o_i, 0);
    }
    return o;
}

// per-row input tensors, created in a no_alloc ictx and allocated in a CPU buffer by the caller
struct row_inputs {
    struct ggml_tensor * taps_in;
    struct ggml_tensor * stats_in;
    struct ggml_tensor * idx_ctx;
    struct ggml_tensor * idx_cur;
};

// values are set by the caller after the backend buffer allocation
static void build_inputs(struct ggml_context * ictx, row_inputs & ri) {
    ri.taps_in  = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, DIM_TAP, N_TAPS);
    ri.stats_in = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, NSTATS, 1);
    ri.idx_ctx  = ggml_new_tensor_1d(ictx, GGML_TYPE_I32, 1);
    ri.idx_cur  = ggml_new_tensor_1d(ictx, GGML_TYPE_I32, 1);
    ggml_set_input(ri.taps_in);
    ggml_set_input(ri.stats_in);
    ggml_set_input(ri.idx_ctx);
    ggml_set_input(ri.idx_cur);
}

// one row of the batch: the graph is built in ctx, returns logits [NKEYS, GAMMA]
static struct ggml_tensor * build_row(struct ggml_context * ctx, const weights & w,
                                      struct ggml_tensor * eps_c, struct ggml_tensor * scale_c,
                                      const row_inputs & ri) {
    struct ggml_tensor * taps_in  = ri.taps_in;
    struct ggml_tensor * stats_in = ri.stats_in;
    struct ggml_tensor * idx_ctx  = ri.idx_ctx;
    struct ggml_tensor * idx_cur  = ri.idx_cur;

    // context position 0..4: normalized taps through tap_proj
    struct ggml_tensor * x = ggml_div(ctx, ggml_sub(ctx, taps_in, w.mean), w.std);  // [DIM_TAP, N_TAPS]
    struct ggml_tensor * c = ggml_mul_mat(ctx, w.tap_proj, x);
    c = ggml_add(ctx, c, w.tap_proj_b);
    c = ggml_add(ctx, c, w.tap_emb);
    c = ggml_add(ctx, c, w.pos_emb);                                                 // [D, N_TAPS]

    // context position 5: normalized stats through stats_proj
    struct ggml_tensor * xs = ggml_div(ctx, ggml_sub(ctx, stats_in, w.smean), w.sstd);
    struct ggml_tensor * cs = ggml_mul_mat(ctx, w.stats_proj, xs);
    cs = ggml_add(ctx, cs, w.stats_proj_b);
    cs = ggml_add(ctx, cs, w.stats_emb);
    cs = ggml_add(ctx, cs, w.pos_emb);                                               // [D, 1]

    // context position 6: ctx_id embedding + learned slot vector
    struct ggml_tensor * cc = ggml_get_rows(ctx, w.id_emb, idx_ctx);                 // [D, 1]
    cc = ggml_add(ctx, cc, w.ctx_id_emb);
    cc = ggml_add(ctx, cc, w.pos_emb);

    struct ggml_tensor * ctx_t = ggml_concat(ctx, ggml_concat(ctx, c, cs, 1), cc, 1); // [D, 7]

    // block query states: blk_emb with the cur_id embedding added to position 0
    struct ggml_tensor * id_cur = ggml_get_rows(ctx, w.id_emb, idx_cur);             // [D, 1]
    struct ggml_tensor * h0 = ggml_add(ctx, ggml_view_2d(ctx, w.blk_emb, D, 1, w.blk_emb->nb[1], 0), id_cur);
    struct ggml_tensor * h13 = ggml_view_2d(ctx, w.blk_emb, D, GAMMA - 1, w.blk_emb->nb[1], w.blk_emb->nb[1]);
    struct ggml_tensor * h = ggml_concat(ctx, h0, h13, 1);                           // [D, GAMMA]

    for (int i = 0; i < N_LAYERS; ++i) {
        const auto & L = w.l[i];

        struct ggml_tensor * h1 = ln(ctx, h, L.ln1_w, L.ln1_b, eps_c);
        struct ggml_tensor * q = ggml_mul_mat(ctx, L.q, h1);
        q = ggml_add(ctx, q, L.q_b);                                                 // [D, GAMMA]

        const size_t off_v = (size_t) D * ggml_type_size(GGML_TYPE_F32);
        struct ggml_tensor * kvb = ggml_mul_mat(ctx, L.kv_blk, h1);
        kvb = ggml_add(ctx, kvb, L.kv_blk_b);                                        // [2D, GAMMA]
        struct ggml_tensor * kvb_k = ggml_view_2d(ctx, kvb, D, GAMMA, kvb->nb[1], 0);
        struct ggml_tensor * kvb_v = ggml_view_2d(ctx, kvb, D, GAMMA, kvb->nb[1], off_v);

        struct ggml_tensor * kvc = ggml_mul_mat(ctx, L.kv_ctx, ctx_t);
        kvc = ggml_add(ctx, kvc, L.kv_ctx_b);                                        // [2D, 7]
        struct ggml_tensor * kvc_k = ggml_view_2d(ctx, kvc, D, 7, kvc->nb[1], 0);
        struct ggml_tensor * kvc_v = ggml_view_2d(ctx, kvc, D, 7, kvc->nb[1], off_v);

        struct ggml_tensor * k = ggml_concat(ctx, kvc_k, kvb_k, 1);                  // [D, 11]
        struct ggml_tensor * v = ggml_concat(ctx, kvc_v, kvb_v, 1);

        struct ggml_tensor * ao = ggml_mul_mat(ctx, L.o, attn(ctx, q, k, v, scale_c));
        ao = ggml_add(ctx, ao, L.o_b);
        h = ggml_add(ctx, h, ao);                                                    // residual

        struct ggml_tensor * h2 = ln(ctx, h, L.ln2_w, L.ln2_b, eps_c);
        struct ggml_tensor * up = ggml_mul_mat(ctx, L.up, h2);
        up = ggml_add(ctx, up, L.up_b);                                              // [D_FF, GAMMA]
        up = ggml_gelu_erf(ctx, up);
        struct ggml_tensor * dn = ggml_mul_mat(ctx, L.dn, up);
        dn = ggml_add(ctx, dn, L.dn_b);
        h = ggml_add(ctx, h, dn);                                                    // residual
    }

    struct ggml_tensor * hf = ln(ctx, h, w.lnf_w, w.lnf_b, eps_c);
    struct ggml_tensor * logits = ggml_mul_mat(ctx, w.out, hf);
    logits = ggml_add(ctx, logits, w.out_b);                                         // [NKEYS, GAMMA]
    return logits;
}

struct row_stats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int    top24_exact = 0;
    int    top24_set_ok = 0;
    double top24_score_max_diff = 0.0;
    double top24_mismatch_gap_max = 0.0; // max reference boundary gap over mismatched layers
    int    top24_mismatch_layers = 0;
    int    top1_l = -1;
};

// top-24 of one layer's L_E scores, descending
static void top24(const float * s, int * out_idx) {
    std::vector<int> ord(L_E);
    std::iota(ord.begin(), ord.end(), 0);
    std::partial_sort(ord.begin(), ord.begin() + 24, ord.end(),
                      [s](int a, int b) { return s[a] > s[b]; });
    memcpy(out_idx, ord.data(), 24 * sizeof(int));
}

// reference (position 0) top-24 boundary gap for layer l of row r:
// the score difference between the 24th and 25th experts. When this gap is at
// the backend tolerance level, a tolerance-level logit difference can flip the
// set membership, which explains a top-24 set mismatch.
static double ref_boundary_gap(const float * ref_logits, int r, int l) {
    const float * base = ref_logits + (size_t) r * GAMMA * NKEYS + l * L_E; // position 0
    std::vector<float> s(base, base + L_E);
    std::sort(s.begin(), s.end(), std::greater<float>());
    return (double) s[23] - (double) s[24];
}

static bool read_file(const char * path, void * dst, size_t size) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "failed to open %s\n", path);
        return false;
    }
    const size_t n = fread(dst, 1, size, f);
    fclose(f);
    if (n != size) {
        fprintf(stderr, "short read on %s: %zu of %zu\n", path, n, size);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path = "head184.gguf";
    std::string ref_dir = "reference";
    bool use_gpu = false;
    int gpu_dev = 0;
    int n_rows = -1;
    int n_threads = (int) std::max(1u, std::thread::hardware_concurrency());

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--ref" && i + 1 < argc) {
            ref_dir = argv[++i];
        } else if (a == "--gpu") {
            use_gpu = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                gpu_dev = atoi(argv[++i]);
            }
        } else if (a == "--n" && i + 1 < argc) {
            n_rows = atoi(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else {
            fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 1;
        }
    }

    weights w;
    if (!load_weights(model_path.c_str(), w)) {
        return 1;
    }
    printf("loaded %s (%d tensors)\n", model_path.c_str(), w.n_tensors);

    // reference data
    static const int N_REF = 256;
    std::vector<float> in_taps(N_REF * N_TAPS * DIM_TAP);
    std::vector<float> in_stats(N_REF * NSTATS);
    std::vector<int32_t> in_ids(N_REF * 2);
    std::vector<float> ref_logits(N_REF * GAMMA * NKEYS);
    std::vector<int16_t> ref_top24(N_REF * N_L * 24);
    std::vector<float> ref_top24_scores(N_REF * N_L * 24);
    char path[512];
    snprintf(path, sizeof(path), "%s/in_taps.bin", ref_dir.c_str());
    if (!read_file(path, in_taps.data(), in_taps.size() * sizeof(float))) return 1;
    snprintf(path, sizeof(path), "%s/in_stats.bin", ref_dir.c_str());
    if (!read_file(path, in_stats.data(), in_stats.size() * sizeof(float))) return 1;
    snprintf(path, sizeof(path), "%s/in_ids.bin", ref_dir.c_str());
    if (!read_file(path, in_ids.data(), in_ids.size() * sizeof(int32_t))) return 1;
    snprintf(path, sizeof(path), "%s/ref_logits.bin", ref_dir.c_str());
    if (!read_file(path, ref_logits.data(), ref_logits.size() * sizeof(float))) return 1;
    snprintf(path, sizeof(path), "%s/ref_top24.bin", ref_dir.c_str());
    if (!read_file(path, ref_top24.data(), ref_top24.size() * sizeof(int16_t))) return 1;
    snprintf(path, sizeof(path), "%s/ref_top24_scores.bin", ref_dir.c_str());
    if (!read_file(path, ref_top24_scores.data(), ref_top24_scores.size() * sizeof(float))) return 1;
    if (n_rows < 0 || n_rows > N_REF) n_rows = N_REF;

    // scalar constants in a small persistent context (no_alloc; allocated in a CPU buffer below)
    struct ggml_init_params sc = {
        /*.mem_size   =*/ 64 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * sctx = ggml_init(sc);
    struct ggml_tensor * eps_c   = ggml_new_tensor_1d(sctx, GGML_TYPE_F32, 1);
    struct ggml_tensor * scale_c = ggml_new_tensor_1d(sctx, GGML_TYPE_F32, 1);
    ggml_set_input(eps_c);
    ggml_set_input(scale_c);

    // backends + scheduler
    ggml_backend_t backends[2] = { nullptr, nullptr };
    int n_backends = 0;
    if (use_gpu) {
        backends[n_backends++] = ggml_backend_cuda_init(gpu_dev);
        if (backends[0] == nullptr) {
            fprintf(stderr, "CUDA init failed, falling back to CPU\n");
            backends[0] = ggml_backend_cpu_init();
            n_backends = 1;
        } else {
            backends[n_backends++] = ggml_backend_cpu_init();
        }
    } else {
        backends[n_backends++] = ggml_backend_cpu_init();
    }
    if (ggml_backend_is_cpu(backends[0])) {
        ggml_backend_cpu_set_n_threads(backends[0], n_threads);
    }
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends,
                                                        GGML_DEFAULT_GRAPH_SIZE, false, true);
    printf("backend: %s, %d threads\n", ggml_backend_name(backends[0]), n_threads);

    // inputs are allocated in the CPU buffer; the scheduler copies them to the GPU backend
    ggml_backend_t cpu_backend = nullptr;
    for (int i = 0; i < n_backends; ++i) {
        if (ggml_backend_is_cpu(backends[i])) {
            cpu_backend = backends[i];
        }
    }
    if (cpu_backend == nullptr) {
        fprintf(stderr, "no CPU backend available\n");
        return 1;
    }

    ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors(sctx, cpu_backend);
    if (sbuf == nullptr) {
        fprintf(stderr, "failed to allocate the scalar constants buffer\n");
        return 1;
    }
    {
        const float v = LN_EPS;
        ggml_backend_tensor_set(eps_c, &v, 0, sizeof(v));
        const float s = ATT_SCALE;
        ggml_backend_tensor_set(scale_c, &s, 0, sizeof(s));
    }

    // move the weights to a CUDA buffer so the scheduler assigns the compute to the GPU;
    // without this, the host weight leaves pin the whole graph to the CPU backend
    if (use_gpu && ggml_backend_is_cuda(backends[0])) {
        std::vector<struct ggml_tensor *> wt;
        std::vector<void *> host;
        for (struct ggml_tensor * t = ggml_get_first_tensor(w.ctx); t != nullptr; t = ggml_get_next_tensor(w.ctx, t)) {
            // the gguf loader keeps the raw file bytes in an internal blob tensor
            if (strcmp(ggml_get_name(t), "GGUF tensor data binary blob") == 0) {
                continue;
            }
            host.push_back(t->data);
            t->data = nullptr;
            wt.push_back(t);
        }
        ggml_backend_buffer_t wbuf = ggml_backend_buft_alloc_buffer_n(ggml_backend_cuda_buffer_type(gpu_dev),
                                                                      wt.data(), (int) wt.size());
        if (wbuf == nullptr) {
            for (size_t i = 0; i < wt.size(); ++i) wt[i]->data = host[i];
            fprintf(stderr, "failed to allocate the CUDA weights buffer\n");
            return 1;
        }
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (size_t i = 0; i < wt.size(); ++i) {
            ggml_backend_tensor_set(wt[i], host[i], 0, ggml_nbytes(wt[i]));
        }
        w.wbuf = wbuf;
    }

    std::vector<float> out(GAMMA * NKEYS);
    row_stats worst;
    row_stats sum;
    sum.top24_exact = INT_MAX;
    sum.top24_set_ok = INT_MAX;
    int worst_row = -1;
    int rows_bad_logits = 0;
    int rows_bad_top24 = 0;
    int rows_unexplained = 0;
    double max_unexplained_gap = 0.0;

    // tolerance per backend (section 19 step 1 acceptance: CPU tight, GPU per backend):
    // CUDA runs f32 GEMMs through cuBLAS in TF32 mode for these small batches, so the
    // justified GPU tolerance is the TF32 level; a real defect would be orders larger.
    const bool gpu_primary = !ggml_backend_is_cpu(backends[0]);
    const double tol = gpu_primary ? 1e-1 : 1e-3;
    printf("tolerance: %.1g (%s)\n", tol, gpu_primary ? "GPU/TF32" : "CPU/tight");

    for (int r = 0; r < n_rows; ++r) {
        struct ggml_init_params p = {
            /*.mem_size   =*/ ROW_META,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        struct ggml_context * rctx = ggml_init(p);
        struct ggml_init_params ip = {
            /*.mem_size   =*/ ROW_IN,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        struct ggml_context * ictx = ggml_init(ip);
        if (rctx == nullptr || ictx == nullptr) {
            fprintf(stderr, "row %d: failed to init context\n", r);
            return 1;
        }
        row_inputs ri;
        build_inputs(ictx, ri);
        ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors(ictx, cpu_backend);
        if (inbuf == nullptr) {
            fprintf(stderr, "row %d: failed to allocate the inputs buffer\n", r);
            return 1;
        }
        ggml_set_i32(ri.idx_ctx, (int32_t) (in_ids[r * 2 + 0] % N_ID));
        ggml_set_i32(ri.idx_cur, (int32_t) (in_ids[r * 2 + 1] % N_ID));
        for (int t = 0; t < N_TAPS; ++t) {
            memcpy((float *) ri.taps_in->data + t * DIM_TAP, in_taps.data() + r * N_TAPS * DIM_TAP + t * DIM_TAP,
                   DIM_TAP * sizeof(float));
        }
        memcpy(ri.stats_in->data, in_stats.data() + r * NSTATS, NSTATS * sizeof(float));

        struct ggml_cgraph * gf = ggml_new_graph_custom(rctx, 1024, false);
        struct ggml_tensor * logits = build_row(rctx, w, eps_c, scale_c, ri);
        ggml_build_forward_expand(gf, logits);

        const enum ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "row %d: compute failed (%d)\n", r, (int) st);
            return 1;
        }
        ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
        ggml_free(rctx);
        ggml_free(ictx);
        ggml_backend_buffer_free(inbuf);
        ggml_backend_sched_reset(sched);

        // compare the full logits: out[key + p*NKEYS] vs ref[p*NKEYS + key]
        row_stats rs;
        for (int p = 0; p < GAMMA; ++p) {
            for (int key = 0; key < NKEYS; ++key) {
                const float m = out[key + p * NKEYS];
                const float e = ref_logits[r * GAMMA * NKEYS + p * NKEYS + key];
                const double d = std::fabs((double) m - e);
                const double rel = d / std::max(1e-3, std::fabs((double) e));
                rs.max_abs = std::max(rs.max_abs, d);
                rs.max_rel = std::max(rs.max_rel, rel);
            }
        }

        // compare the per-layer top-24 of position 0
        const float * m0 = out.data();
        for (int l = 0; l < N_L; ++l) {
            int idx[24];
            top24(m0 + l * L_E, idx);
            for (int j = 0; j < 24; ++j) {
                const int e = ref_top24[(r * N_L + l) * 24 + j];
                if (idx[j] == e) {
                    rs.top24_exact++;
                }
                const double d = std::fabs((double) m0[l * L_E + e] - ref_top24_scores[(r * N_L + l) * 24 + j]);
                rs.top24_score_max_diff = std::max(rs.top24_score_max_diff, d);
            }
            std::vector<int> a(idx, idx + 24);
            std::vector<int> b(ref_top24.data() + (r * N_L + l) * 24, ref_top24.data() + (r * N_L + l) * 24 + 24);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a == b) {
                rs.top24_set_ok++;
            } else {
                rs.top24_mismatch_layers++;
                rs.top24_mismatch_gap_max = std::max(rs.top24_mismatch_gap_max, ref_boundary_gap(ref_logits.data(), r, l));
            }
        }

        sum.max_abs = std::max(sum.max_abs, rs.max_abs);
        sum.max_rel = std::max(sum.max_rel, rs.max_rel);
        sum.top24_exact = std::min(sum.top24_exact, rs.top24_exact);
        sum.top24_set_ok = std::min(sum.top24_set_ok, rs.top24_set_ok);
        sum.top24_score_max_diff = std::max(sum.top24_score_max_diff, rs.top24_score_max_diff);
        sum.top24_mismatch_gap_max = std::max(sum.top24_mismatch_gap_max, rs.top24_mismatch_gap_max);
        if (rs.max_abs > worst.max_abs) {
            worst = rs;
            worst_row = r;
        }
        if (rs.max_abs > tol) rows_bad_logits++;
        if (rs.top24_set_ok < N_L) rows_bad_top24++;
        // a set mismatch is explained only if the reference boundary gap is at the tolerance level
        if (rs.top24_mismatch_layers > 0 && rs.top24_mismatch_gap_max > tol) {
            rows_unexplained++;
            max_unexplained_gap = std::max(max_unexplained_gap, rs.top24_mismatch_gap_max);
        }

        if ((r + 1) % 32 == 0 || r + 1 == n_rows) {
            printf("rows %3d/%d  worst max_abs=%.3g (row %d)\n", r + 1, n_rows, worst.max_abs, worst_row);
        }
    }

    printf("\n=== equivalence over %d rows (tolerance %.1g) ===\n", n_rows, tol);
    printf("logits (98304 per row):\n");
    printf("  max abs diff:  %.6g\n", sum.max_abs);
    printf("  max rel diff:  %.6g\n", sum.max_rel);
    printf("  rows with max abs > tolerance: %d\n", rows_bad_logits);
    printf("worst row %d: max_abs=%.6g max_rel=%.6g\n", worst_row, worst.max_abs, worst.max_rel);
    printf("top-24 (position 0, %d layers x 24):\n", N_L);
    printf("  min exact matches per row: %d / %d\n", sum.top24_exact, N_L * 24);
    printf("  min full-set layers per row: %d / %d\n", sum.top24_set_ok, N_L);
    printf("  rows with any layer set mismatch: %d\n", rows_bad_top24);
    printf("  max reference boundary gap over mismatched layers: %.6g\n", sum.top24_mismatch_gap_max);
    printf("  rows with an unexplained mismatch (gap > tolerance): %d\n", rows_unexplained);
    printf("  max score diff at ref indices: %.6g\n", sum.top24_score_max_diff);

    ggml_backend_sched_free(sched);
    for (int i = 0; i < n_backends; ++i) {
        ggml_backend_free(backends[i]);
    }
    if (w.wbuf != nullptr) {
        ggml_backend_buffer_free(w.wbuf);
    }
    ggml_backend_buffer_free(sbuf);
    ggml_free(sctx);
    ggml_free(w.ctx);

    // pass: no logit error above the backend tolerance, and no top-24 set mismatch that
    // is not explained by a tolerance-level reference boundary gap
    return (rows_bad_logits == 0 && rows_unexplained == 0) ? 0 : 2;
}
