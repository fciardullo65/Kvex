#pragma once

// Kvex Module B: host-resident KV streaming.
// The manager tracks the pinned host KV store owned by the llama KV cache
// and streams KV blocks to the GPU during attention. It lives above the
// llama.cpp core, which only provides the thin GGML_OP_KV_HOST_ATTN hook
// routed back into it.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kvex {

struct kv_host_params {
    int device     = 0;    // CUDA device index
    int block_size = 1024; // KV tokens per streaming block
    int n_head     = 0;    // model attention heads
    int n_head_kv  = 0;    // model KV heads (GQA)
    int head_dim   = 0;    // model head dim (streaming kernel requires 128)
    bool verbose   = false;
};

class kv_stream_manager {
public:
    kv_stream_manager() = default;
    ~kv_stream_manager();

    kv_stream_manager(const kv_stream_manager &)            = delete;
    kv_stream_manager & operator=(const kv_stream_manager &) = delete;

    // allocate the CUDA pipeline. returns false on error.
    bool init(const kv_host_params & params);

    // release all resources. safe to call when not initialized.
    void shutdown();

    bool is_initialized() const;

    // the host KV store is owned by the llama KV cache; the manager only
    // tracks base pointers, per-stream strides and valid KV counts
    int32_t register_cache(int n_stream, int64_t k_stream_stride, int64_t v_stream_stride);
    int32_t register_layer(const void * k, const void * v, int32_t cache_id);
    int32_t handle_for(const void * k) const;
    void    update_state(int32_t cache_id, const int * n_kv_per_stream, int n_stream);

    // stream-ordered streaming attention, called from the core hook.
    // q_dev: F32, FA q layout [head_dim, n_q, n_head, n_stream]
    // out_dev: F32, FA output layout [head_dim, n_head, n_q, n_stream]
    // q_nb1/nb2/nb3: q tensor strides in bytes (per query / per head / per stream)
    bool attn(int32_t handle, void * comp_stream,
              const float * q_dev, float * out_dev,
              int n_q, int n_stream,
              int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
              float scale) const;

private:
    struct cache_entry {
        int n_stream;
        int64_t k_stream_stride;  // bytes per stream (cache k tensor nb[2])
        int64_t v_stream_stride;  // bytes per stream (cache v tensor nb[2])
        std::vector<int> n_kv;    // valid KV count per stream, updated before each compute
        void * staging_k[2];      // device staging, 2 slots (double buffer)
        void * staging_v[2];
    };

    struct layer_entry {
        const void * k;
        const void * v;
        int32_t cache_id;
    };

    kv_host_params params;
    bool initialized = false;
    std::vector<cache_entry> caches;
    std::vector<layer_entry> layers;
};

} // namespace kvex
