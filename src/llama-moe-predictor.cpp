#include "llama-moe-predictor.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

llama_moe_pred_mode llama_moe_pred_mode_from_env() {
    if (const char * m = std::getenv("MOE_PREDICT_MODE")) {
        const std::string s(m);
        if (s == "neural") {
            return llama_moe_pred_mode::neural;
        }
        if (s == "lookahead") {
            return llama_moe_pred_mode::lookahead;
        }
        return llama_moe_pred_mode::off; // adaptive (and any unknown value)
    }
    if (const char * p = std::getenv("MOE_PREDICT")) {
        const std::string s(p);
        if (s == "1" || s == "on") {
            return llama_moe_pred_mode::neural; // back-compat alias
        }
    }
    return llama_moe_pred_mode::off;
}

// head 184 config, must match export_head184.py (step1)
namespace {

constexpr int32_t D        = 512;
constexpr int32_t N_LAYERS = 3;
constexpr int32_t N_HEADS  = 8;
constexpr int32_t HD       = D / N_HEADS;    // 64
constexpr int32_t D_FF     = 2048;
constexpr int32_t N_ID     = 16384;          // id_emb rows (ids taken modulo)
constexpr float   LN_EPS   = 1e-5f;
constexpr float   ATT_SCALE = 1.0f / 8.0f;   // 1/sqrt(64)

// metadata-only context for the graph (tensor data comes from the galloc)
constexpr size_t GRAPH_META = 8 * 1024 * 1024;
constexpr size_t INPUT_META = 64 * 1024;

struct layer_w {
    ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr;
    ggml_tensor * ln2_w = nullptr, * ln2_b = nullptr;
    ggml_tensor * q = nullptr, * q_b = nullptr;
    ggml_tensor * kv_blk = nullptr, * kv_blk_b = nullptr;
    ggml_tensor * kv_ctx = nullptr, * kv_ctx_b = nullptr;
    ggml_tensor * o = nullptr, * o_b = nullptr;
    ggml_tensor * up = nullptr, * up_b = nullptr;
    ggml_tensor * dn = nullptr, * dn_b = nullptr;
};

struct weights {
    ggml_context * ctx = nullptr;
    ggml_tensor * tap_proj = nullptr, * tap_proj_b = nullptr;
    ggml_tensor * stats_proj = nullptr, * stats_proj_b = nullptr;
    ggml_tensor * pos_emb = nullptr, * blk_emb = nullptr, * tap_emb = nullptr;
    ggml_tensor * stats_emb = nullptr, * ctx_id_emb = nullptr, * id_emb = nullptr;
    ggml_tensor * mean = nullptr, * std = nullptr, * smean = nullptr, * sstd = nullptr;
    ggml_tensor * lnf_w = nullptr, * lnf_b = nullptr, * out = nullptr, * out_b = nullptr;
    layer_w l[N_LAYERS];
    int n_tensors = 0;
};

ggml_tensor * w_get(weights & w, const char * name) {
    ggml_tensor * t = ggml_get_tensor(w.ctx, name);
    if (t == nullptr) {
        std::fprintf(stderr, "predictor: missing tensor %s\n", name);
    } else {
        ggml_set_input(t); // host tensor: the scheduler copies it to the compute backend
        w.n_tensors += 1;
    }
    return t;
}

bool load_weights(const char * path, weights & w) {
    gguf_init_params params = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &w.ctx,
    };
    gguf_context * gf = gguf_init_from_file(path, params);
    if (gf == nullptr) {
        std::fprintf(stderr, "predictor: failed to load %s\n", path);
        return false;
    }
    gguf_free(gf);

    w.tap_proj    = w_get(w, "h184.tap_proj");
    w.tap_proj_b  = w_get(w, "h184.tap_proj.b");
    w.stats_proj  = w_get(w, "h184.stats_proj");
    w.stats_proj_b = w_get(w, "h184.stats_proj.b");
    w.pos_emb     = w_get(w, "h184.pos_emb");
    w.blk_emb     = w_get(w, "h184.blk_emb");
    w.tap_emb     = w_get(w, "h184.tap_emb");
    w.stats_emb   = w_get(w, "h184.stats_emb");
    w.ctx_id_emb  = w_get(w, "h184.ctx_id_emb");
    w.id_emb      = w_get(w, "h184.id_emb");
    w.mean        = w_get(w, "h184.mean");
    w.std         = w_get(w, "h184.std");
    w.smean       = w_get(w, "h184.smean");
    w.sstd        = w_get(w, "h184.sstd");
    w.lnf_w       = w_get(w, "h184.lnf.w");
    w.lnf_b       = w_get(w, "h184.lnf.b");
    w.out         = w_get(w, "h184.out");
    w.out_b       = w_get(w, "h184.out.b");

    for (int32_t i = 0; i < N_LAYERS; ++i) {
        char name[64];
        auto & L = w.l[i];
        std::snprintf(name, sizeof(name), "h184.l%d.ln1.w", i); L.ln1_w = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.ln1.b", i); L.ln1_b = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.ln2.w", i); L.ln2_w = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.ln2.b", i); L.ln2_b = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.attn_q", i); L.q = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.attn_q.b", i); L.q_b = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.kv_blk", i); L.kv_blk = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.kv_blk.b", i); L.kv_blk_b = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.kv_ctx", i); L.kv_ctx = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.kv_ctx.b", i); L.kv_ctx_b = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.attn_o", i); L.o = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.attn_o.b", i); L.o_b = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.ff_up", i); L.up = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.ff_up.b", i); L.up_b = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.ff_dn", i); L.dn = w_get(w, name);
        std::snprintf(name, sizeof(name), "h184.l%d.ff_dn.b", i); L.dn_b = w_get(w, name);
    }
    if (w.n_tensors != 66) {
        std::fprintf(stderr, "predictor: loaded %d of 66 tensors\n", w.n_tensors);
        return false;
    }
    return true;
}

// PyTorch LayerNorm along ne0 (features): no layernorm op in this ggml fork
ggml_tensor * ln(ggml_context * ctx, ggml_tensor * x,
                 ggml_tensor * w, ggml_tensor * b, ggml_tensor * eps_c) {
    ggml_tensor * mu  = ggml_mean(ctx, x);
    ggml_tensor * xc  = ggml_sub(ctx, x, mu);
    ggml_tensor * var = ggml_mean(ctx, ggml_mul(ctx, xc, xc));
    ggml_tensor * den = ggml_sqrt(ctx, ggml_add(ctx, var, eps_c));
    ggml_tensor * xn  = ggml_div(ctx, xc, den);
    return ggml_add(ctx, ggml_mul(ctx, xn, w), b);
}

// bidirectional attention over [ctx; blk] keys: q [D, G], k/v [D, S], out [D, G]
// the feature layout is head-major (feature 64*ih+dh), per-head slices are rows
ggml_tensor * attn(ggml_context * ctx, ggml_tensor * q,
                   ggml_tensor * k, ggml_tensor * v, ggml_tensor * scale_c) {
    ggml_tensor * o = nullptr;
    for (int32_t ih = 0; ih < N_HEADS; ++ih) {
        const size_t off = (size_t) HD * ih * ggml_type_size(GGML_TYPE_F32);
        ggml_tensor * q_i = ggml_view_2d(ctx, q, HD, q->ne[1], q->nb[1], off);
        ggml_tensor * k_i = ggml_view_2d(ctx, k, HD, k->ne[1], k->nb[1], off);
        ggml_tensor * v_i = ggml_view_2d(ctx, v, HD, v->ne[1], v->nb[1], off);

        // qk^T = k q^T so that the softmax input (over keys, ne0) is contiguous
        ggml_tensor * qkt = ggml_mul_mat(ctx, k_i, q_i);                    // [S, G]
        qkt = ggml_mul(ctx, qkt, scale_c);
        ggml_tensor * sm = ggml_soft_max(ctx, qkt);                         // [S, G]
        // mul_mat wants the reduction dim contiguous in both srcs
        ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_i));       // [S, HD]
        ggml_tensor * o_i = ggml_transpose(ctx, ggml_mul_mat(ctx, sm, v_t)); // [HD, G]

        o = o == nullptr ? o_i : ggml_concat(ctx, o, o_i, 0);
    }
    return o;
}

// the static graph over the persistent input tensors, out [nkeys, gamma]
ggml_tensor * build_graph(ggml_context * ctx, const weights & w,
                          ggml_tensor * eps_c, ggml_tensor * scale_c,
                          ggml_tensor * taps_in, ggml_tensor * stats_in,
                          ggml_tensor * idx_ctx, ggml_tensor * idx_cur) {
    // context position 0..4: normalized taps through tap_proj
    ggml_tensor * x = ggml_div(ctx, ggml_sub(ctx, taps_in, w.mean), w.std); // [dim_tap, n_taps]
    ggml_tensor * c = ggml_mul_mat(ctx, w.tap_proj, x);
    c = ggml_add(ctx, c, w.tap_proj_b);
    c = ggml_add(ctx, c, w.tap_emb);
    c = ggml_add(ctx, c, w.pos_emb);                                        // [D, n_taps]

    // context position 5: normalized stats through stats_proj
    ggml_tensor * xs = ggml_div(ctx, ggml_sub(ctx, stats_in, w.smean), w.sstd);
    ggml_tensor * cs = ggml_mul_mat(ctx, w.stats_proj, xs);
    cs = ggml_add(ctx, cs, w.stats_proj_b);
    cs = ggml_add(ctx, cs, w.stats_emb);
    cs = ggml_add(ctx, cs, w.pos_emb);                                      // [D, 1]

    // context position 6: ctx_id embedding + learned slot vector
    ggml_tensor * cc = ggml_get_rows(ctx, w.id_emb, idx_ctx);              // [D, 1]
    cc = ggml_add(ctx, cc, w.ctx_id_emb);
    cc = ggml_add(ctx, cc, w.pos_emb);

    ggml_tensor * ctx_t = ggml_concat(ctx, ggml_concat(ctx, c, cs, 1), cc, 1); // [D, 7]

    // block query states: blk_emb with the cur_id embedding added to position 0
    ggml_tensor * id_cur = ggml_get_rows(ctx, w.id_emb, idx_cur);          // [D, 1]
    ggml_tensor * h0 = ggml_add(ctx, ggml_view_2d(ctx, w.blk_emb, D, 1, w.blk_emb->nb[1], 0), id_cur);
    ggml_tensor * h13 = ggml_view_2d(ctx, w.blk_emb, D, llama_moe_predictor::gamma - 1, w.blk_emb->nb[1], w.blk_emb->nb[1]);
    ggml_tensor * h = ggml_concat(ctx, h0, h13, 1);                        // [D, gamma]

    for (int32_t i = 0; i < N_LAYERS; ++i) {
        const auto & L = w.l[i];

        ggml_tensor * h1 = ln(ctx, h, L.ln1_w, L.ln1_b, eps_c);
        ggml_tensor * q = ggml_mul_mat(ctx, L.q, h1);
        q = ggml_add(ctx, q, L.q_b);                                        // [D, gamma]

        const size_t off_v = (size_t) D * ggml_type_size(GGML_TYPE_F32);
        ggml_tensor * kvb = ggml_mul_mat(ctx, L.kv_blk, h1);
        kvb = ggml_add(ctx, kvb, L.kv_blk_b);                               // [2D, gamma]
        ggml_tensor * kvb_k = ggml_view_2d(ctx, kvb, D, llama_moe_predictor::gamma, kvb->nb[1], 0);
        ggml_tensor * kvb_v = ggml_view_2d(ctx, kvb, D, llama_moe_predictor::gamma, kvb->nb[1], off_v);

        ggml_tensor * kvc = ggml_mul_mat(ctx, L.kv_ctx, ctx_t);
        kvc = ggml_add(ctx, kvc, L.kv_ctx_b);                               // [2D, 7]
        ggml_tensor * kvc_k = ggml_view_2d(ctx, kvc, D, 7, kvc->nb[1], 0);
        ggml_tensor * kvc_v = ggml_view_2d(ctx, kvc, D, 7, kvc->nb[1], off_v);

        ggml_tensor * k = ggml_concat(ctx, kvc_k, kvb_k, 1);               // [D, 11]
        ggml_tensor * v = ggml_concat(ctx, kvc_v, kvb_v, 1);

        ggml_tensor * ao = ggml_mul_mat(ctx, L.o, attn(ctx, q, k, v, scale_c));
        ao = ggml_add(ctx, ao, L.o_b);
        h = ggml_add(ctx, h, ao);                                           // residual

        ggml_tensor * h2 = ln(ctx, h, L.ln2_w, L.ln2_b, eps_c);
        ggml_tensor * up = ggml_mul_mat(ctx, L.up, h2);
        up = ggml_add(ctx, up, L.up_b);                                     // [D_FF, gamma]
        up = ggml_gelu_erf(ctx, up);
        ggml_tensor * dn = ggml_mul_mat(ctx, L.dn, up);
        dn = ggml_add(ctx, dn, L.dn_b);
        h = ggml_add(ctx, h, dn);                                           // residual
    }

    ggml_tensor * hf = ln(ctx, h, w.lnf_w, w.lnf_b, eps_c);
    ggml_tensor * logits = ggml_mul_mat(ctx, w.out, hf);
    logits = ggml_add(ctx, logits, w.out_b);                                // [nkeys, gamma]
    return logits;
}

} // namespace

struct llama_moe_predictor::impl {
    weights w;
    ggml_context * sctx = nullptr;   // the scalar constants (eps, scale)
    ggml_backend_buffer_t sbuf = nullptr;
    ggml_tensor * eps_c = nullptr, * scale_c = nullptr;

    ggml_backend_t backend = nullptr;
    ggml_backend_sched_t sched = nullptr;

    ggml_context * rctx = nullptr;   // the static graph
    ggml_cgraph * gf = nullptr;
    ggml_tensor * logits = nullptr;

    ggml_context * ictx = nullptr;   // the persistent input tensors
    ggml_backend_buffer_t inbuf = nullptr;
    ggml_tensor * taps_in = nullptr, * stats_in = nullptr;
    ggml_tensor * idx_ctx = nullptr, * idx_cur = nullptr;

    std::vector<float> out;          // the predict() scratch, [gamma * nkeys]

    ~impl() {
        deinit();
    }

    void deinit() {
        if (sched != nullptr) {
            ggml_backend_sched_free(sched);
            sched = nullptr;
        }
        if (inbuf != nullptr) {
            ggml_backend_buffer_free(inbuf);
            inbuf = nullptr;
        }
        if (backend != nullptr) {
            ggml_backend_free(backend);
            backend = nullptr;
        }
        if (sbuf != nullptr) {
            ggml_backend_buffer_free(sbuf);
            sbuf = nullptr;
        }
        if (ictx != nullptr) {
            ggml_free(ictx);
            ictx = nullptr;
        }
        if (rctx != nullptr) {
            ggml_free(rctx);
            rctx = nullptr;
        }
        if (sctx != nullptr) {
            ggml_free(sctx);
            sctx = nullptr;
        }
        if (w.ctx != nullptr) {
            ggml_free(w.ctx);
            w.ctx = nullptr;
        }
    }
};

bool llama_moe_predictor::init(const std::string & path, int n_threads) {
    if (ok_) {
        return true;
    }
    d = new impl();
    if (!load_weights(path.c_str(), d->w)) {
        delete d;
        d = nullptr;
        return false;
    }
    if (n_threads <= 0) {
        n_threads = (int) std::max(1u, std::thread::hardware_concurrency());
    }

    // the scalar constants: input tensors, values set once, never touched again
    ggml_init_params sc = { GRAPH_META, nullptr, /*.no_alloc =*/ true };
    d->sctx = ggml_init(sc);
    d->eps_c   = ggml_new_tensor_1d(d->sctx, GGML_TYPE_F32, 1);
    d->scale_c = ggml_new_tensor_1d(d->sctx, GGML_TYPE_F32, 1);
    ggml_set_input(d->eps_c);
    ggml_set_input(d->scale_c);

    d->backend = ggml_backend_cpu_init();
    if (d->backend == nullptr) {
        std::fprintf(stderr, "predictor: CPU backend init failed\n");
        delete d;
        d = nullptr;
        return false;
    }
    ggml_backend_cpu_set_n_threads(d->backend, n_threads);
    d->sched = ggml_backend_sched_new(&d->backend, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (d->sched == nullptr) {
        std::fprintf(stderr, "predictor: scheduler init failed\n");
        delete d;
        d = nullptr;
        return false;
    }

    d->sbuf = ggml_backend_alloc_ctx_tensors(d->sctx, d->backend);
    if (d->sbuf == nullptr) {
        std::fprintf(stderr, "predictor: scalar buffer alloc failed\n");
        delete d;
        d = nullptr;
        return false;
    }
    {
        const float v = LN_EPS;
        ggml_backend_tensor_set(d->eps_c, &v, 0, sizeof(v));
        const float s = ATT_SCALE;
        ggml_backend_tensor_set(d->scale_c, &s, 0, sizeof(s));
    }

    // the persistent input tensors, allocated in the CPU buffer; the scheduler
    // copies them to the compute backend when the graph runs
    ggml_init_params ip = { INPUT_META, nullptr, /*.no_alloc =*/ true };
    d->ictx = ggml_init(ip);
    d->taps_in  = ggml_new_tensor_2d(d->ictx, GGML_TYPE_F32, dim_tap, n_taps);
    d->stats_in = ggml_new_tensor_2d(d->ictx, GGML_TYPE_F32, nstats, 1);
    d->idx_ctx  = ggml_new_tensor_1d(d->ictx, GGML_TYPE_I32, 1);
    d->idx_cur  = ggml_new_tensor_1d(d->ictx, GGML_TYPE_I32, 1);
    ggml_set_input(d->taps_in);
    ggml_set_input(d->stats_in);
    ggml_set_input(d->idx_ctx);
    ggml_set_input(d->idx_cur);
    d->inbuf = ggml_backend_alloc_ctx_tensors(d->ictx, d->backend);
    if (d->inbuf == nullptr) {
        std::fprintf(stderr, "predictor: input buffer alloc failed\n");
        delete d;
        d = nullptr;
        return false;
    }

    // the static graph, built once, recomputed per predict()
    ggml_init_params p = { GRAPH_META, nullptr, /*.no_alloc =*/ true };
    d->rctx = ggml_init(p);
    d->gf = ggml_new_graph_custom(d->rctx, 1024, false);
    d->logits = build_graph(d->rctx, d->w, d->eps_c, d->scale_c,
                            d->taps_in, d->stats_in, d->idx_ctx, d->idx_cur);
    ggml_build_forward_expand(d->gf, d->logits);

    d->out.assign((size_t) gamma * nkeys, 0.0f);
    ok_ = true;
    return true;
}

bool llama_moe_predictor::predict(const float * taps, const float * stats,
                                  int32_t id_prev, int32_t id_cur, float * out) {
    if (!ok_) {
        return false;
    }
    std::memcpy(d->taps_in->data, taps, (size_t) n_taps * dim_tap * sizeof(float));
    std::memcpy(d->stats_in->data, stats, (size_t) nstats * sizeof(float));
    ggml_set_i32(d->idx_ctx, (int32_t) (((int64_t) id_prev % N_ID + N_ID) % N_ID));
    ggml_set_i32(d->idx_cur, (int32_t) (((int64_t) id_cur % N_ID + N_ID) % N_ID));

    const enum ggml_status st = ggml_backend_sched_graph_compute(d->sched, d->gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "predictor: compute failed (%d)\n", (int) st);
        return false;
    }
    ggml_backend_tensor_get(d->logits, d->out.data(), 0, d->out.size() * sizeof(float));
    if (out != nullptr) {
        std::memcpy(out, d->out.data(), d->out.size() * sizeof(float));
    }
    return true;
}

std::string llama_moe_predictor::find_next_to(const std::string & model_path, const std::string & fname) {
    if (model_path.empty()) {
        return {};
    }
    const size_t sep = model_path.find_last_of("\\/");
    if (sep == std::string::npos) {
        return {}; // no directory part: the CWD-relative name, not resolvable here
    }
    std::string path = model_path.substr(0, sep + 1) + fname;
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return {};
    }
    std::fclose(f);
    return path;
}

void llama_moe_predictor::topk_of(const float * scores, int32_t k, int32_t * out_idx) {
    std::vector<int> ord(n_expert);
    std::iota(ord.begin(), ord.end(), 0);
    std::partial_sort(ord.begin(), ord.begin() + k, ord.end(),
                      [scores](int a, int b) { return scores[a] > scores[b]; });
    std::memcpy(out_idx, ord.data(), (size_t) k * sizeof(int));
}

void llama_moe_predictor::deinit() {
    if (d != nullptr) {
        delete d;
        d = nullptr;
    }
    ok_ = false;
}

llama_moe_predictor::~llama_moe_predictor() {
    deinit();
}