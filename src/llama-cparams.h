#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool no_perf;
    bool warmup;             // TODO: remove [TAG_LLAMA_GRAPH_NO_WARMUP]
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()

    size_t moe_cache_size;
    bool moe_fill_op;        // expert-stream S2: fill the MoE cache with an explicit op (off: the scheduler copy callback)
    bool moe_predict;        // expert-stream step 2: capture the MoE router inputs and statistics (zero cost when off)
    bool moe_stream;         // dual async streaming MoE engine (off: the original execution path)
    size_t moe_ram_cap;      // RAM capacity limit in bytes for the resident expert population (0 = unset, dynamic)
    size_t moe_vram_cap;     // VRAM budget in bytes per device for the resident expert window (0 = auto from free VRAM)
    double moe_score_window; // the score decay window in seconds for the tiered expert ranking
    int32_t moe_hyst_ticks;  // the hysteresis in manager ticks for the tier boundary crossing
    double moe_cooldown_s;   // the cooldown in seconds between the moves of one expert between tiers
    // Strata adaptive tier (batch-decay alternative to EMA score)
    bool moe_use_strata;           // use Strata counts instead of EMA score
    int32_t moe_strata_adapt_every; // windows between adaptations (in 1.5s units)
    double moe_strata_decay_factor; // count decay per adaptation (0.3 = aggressive)
    double moe_strata_min_gain;     // minimum gain ratio for a swap
    bool moe_no_vram;        // the no-VRAM mode: the pool and the regions are off

    // Kvex Module B: host-resident KV streaming attention (off by default)
    int32_t kv_host_block_size; // KV block size (tokens) streamed per H2D copy
    bool    kv_host_attn;       // enable host-resident KV streaming attention
    bool    kvex_comp_kv;       // LZ4-compress the host KV cache in VRAM (requires kv_host_attn)
    double kvex_comp_vram_mib;    // VRAM budget per cache in MiB for the compressed arena (0 = worst case, negative = auto)
    int32_t kvex_mat_streams;    // streams of the materialized KV buffer for the native FA path (0 = off)
    int32_t kvex_mat_init;       // initial token count of the materialized KV buffer (0 = full ctx; the buffer grows on demand)
    bool    kvex_gather_fa;      // native FA over the dense raw pool: chunks land at fixed offsets, the fill writes the tail only (raw pool mode only)
    bool    kvex_fa_q8;          // in-kernel q8_0 dequant for the native FA: skips the F16 materialization buffer

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    std::vector<bool> moe_predict_layer;    // [n_layer()] capture the MoE router input for the layer (requires moe_predict)

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;
};
