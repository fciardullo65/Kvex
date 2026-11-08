#pragma once

// Kvex Module B: host-resident KV streaming.
// The manager tracks the pinned host KV store owned by the llama KV cache
// and streams KV blocks to the GPU during attention. It lives above the
// llama.cpp core, which only provides the thin GGML_OP_KV_HOST_ATTN hook
// routed back into it.
//
// The manager never selects a device. The ggml backend sets the current
// CUDA device before running an op (same as flash attention), and the
// manager streams to whatever device is current. The staging buffers are
// device memory, so they are allocated lazily per (cache, device).
//
// The caller serializes the ubatches of a cache (one ubatch at a time,
// same assumption as the llama KV cache itself), so no locking is needed.

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace kvex {

struct kv_host_params {
    int block_size = 1024; // KV tokens per streaming block
    bool verbose   = false;
};

class kv_stream_manager {
public:
    kv_stream_manager() = default;
    ~kv_stream_manager();

    kv_stream_manager(const kv_stream_manager &)            = delete;
    kv_stream_manager & operator=(const kv_stream_manager &) = delete;

    // enable the manager. returns false on error.
    bool init(const kv_host_params & params);

    // release all resources. safe to call when not initialized.
    void shutdown();

    bool is_initialized() const;

    // the host KV store is owned by the llama KV cache; the manager only
    // tracks base pointers, per-stream strides and valid KV counts
    // k_q8/v_q8: whether the host K/V store is q8_0 (else F16); only these two
    // types are supported by the streaming kernel
    int32_t register_cache(int n_stream, int64_t k_stream_stride, int64_t v_stream_stride,
                           int n_head, int n_head_kv, int head_dim,
                           bool k_q8, bool v_q8);
    int32_t register_layer(const void * k, const void * v, int32_t cache_id);
    int32_t handle_for(const void * k) const;
    // s0: first stream of the ubatch; the graph K/V view covers streams s0..s0+n_stream-1
    void    update_state(int32_t cache_id, int s0, const int * n_kv_per_stream, int n_stream);

    // stream-ordered streaming attention, called from the core hook.
    // runs on the current CUDA device, which the backend sets for the op
    // q_dev: F32, FA q layout [head_dim, n_q, n_head, n_stream]
    // out_dev: F32, FA output layout [head_dim, n_head, n_q, n_stream]
    // q_nb1/nb2/nb3: q tensor strides in bytes (per query / per head / per stream)
    bool attn(int32_t handle, void * comp_stream,
              const float * q_dev, float * out_dev,
              int n_q, int n_stream,
              int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
              float scale);

private:
    struct device_staging {
        // 2 slots per tensor so the copy of the next block overlaps the kernel
        // of the current block on the compute stream
        // _q8:  raw q8_0 H2D destination, null when that tensor is F16
        // _f16: F16 H2D destination (tensor is F16) or dequant output (q8_0)
        void * k_q8[2];
        void * v_q8[2];
        void * k_f16[2];
        void * v_f16[2];
    };

    struct cache_entry {
        int n_stream;             // stream count of the cache
        int64_t k_stream_stride;  // bytes per stream (cache k tensor nb[2])
        int64_t v_stream_stride;  // bytes per stream (cache v tensor nb[2])
        int n_head;
        int n_head_kv;
        int head_dim;
        bool k_q8;                // host K store is q8_0 (else F16)
        bool v_q8;                // host V store is q8_0 (else F16)
        int s0;                   // stream range of the current ubatch
        int ns;
        std::vector<int> n_kv;    // valid KV count per cache stream
        // 2 slots per device so the copy of the next block overlaps the
        // kernel of the current block on the compute stream
        std::unordered_map<int, device_staging> staging;
    };

    struct layer_entry {
        const void * k;
        const void * v;
        int32_t cache_id;
    };

    kv_host_params params;
    bool initialized = false;
    // dev-only: when the KVEX_DUMP_KV env var is set, the host store of every
    // layer is dumped to that directory on the first decode step
    char dump_dir[256];
    bool dump_pending = false;
    std::vector<cache_entry> caches;
    std::vector<layer_entry> layers;
};

} // namespace kvex
