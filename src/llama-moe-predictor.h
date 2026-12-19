#pragma once

#include <cstdint>
#include <string>

// the expert prefetch strategy selected for the tiered streaming engine
// (MOE_PREDICT_MODE, see llama_moe_pred_mode_from_env). adaptive = no
// prefetch (the score-driven tier only), neural = the head 184 drafter,
// lookahead = the training-free router lookahead (Strata RouterLookahead)
enum class llama_moe_pred_mode { off, neural, lookahead };

// the mode from the environment: MOE_PREDICT_MODE=adaptive|neural|lookahead,
// with MOE_PREDICT=1 kept as a back-compat alias for neural. Default off
// (adaptive), the safest mode
llama_moe_pred_mode llama_moe_pred_mode_from_env();

// Head 184 route drafter (DUAL_ASYNC_STREAMING_DESIGN, the predictive
// prefetch). One forward predicts the top experts of every big-model layer
// for the next gamma token positions. Self contained: only the ggml and
// gguf APIs, no llama internals. v1 runs on the CPU backend; the GPU
// backend comes later. Not thread safe: one owner thread drives predict().
class llama_moe_predictor {
public:
    static constexpr int32_t n_layer   = 48;             // big-model layers
    static constexpr int32_t n_expert  = 512;            // experts per layer
    static constexpr int32_t gamma     = 4;              // predicted positions
    static constexpr int32_t nkeys     = n_layer * n_expert; // 24576
    static constexpr int32_t n_taps    = 5;              // router input taps
    static constexpr int32_t dim_tap   = 2560;           // tap vector size
    static constexpr int32_t nstats    = 240;            // routing statistics
    static constexpr int32_t topk      = 24;             // candidates per layer

    // the router-input tap layers of the trained head (the training config);
    // the capture enables exactly these (n_taps of them)
    static constexpr int32_t tap_layers[n_taps] = {0, 12, 24, 36, 47};

    // the path of fname in the same directory as model_path; empty when the
    // model path is unknown or the file is absent (the design: absent = off)
    static std::string find_next_to(const std::string & model_path, const std::string & fname);

    // loads head184.gguf and builds the static graph; n_threads <= 0 uses
    // the hardware concurrency. false when the file is missing or invalid
    // (the caller then keeps the prediction disabled, as the design wants).
    bool init(const std::string & path, int n_threads = 0);
    bool ok() const { return ok_; }

    // one forward for one decode step. taps: [n_taps * dim_tap] f32,
    // stats: [nstats] f32, id_prev/id_cur: the token ids (taken modulo the
    // head vocab internally). out: [gamma * nkeys] f32 with the layout
    // out[key + p * nkeys], p the predicted position.
    bool predict(const float * taps, const float * stats,
                 int32_t id_prev, int32_t id_cur, float * out);

    // top-k indices of one layer's scores, descending (k = topk)
    static void topk_of(const float * scores, int32_t k, int32_t * out_idx);

    void deinit();
    ~llama_moe_predictor();

private:
    struct impl;
    impl * d = nullptr;
    bool ok_ = false;
};