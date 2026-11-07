#include "kv_stream_manager.h"

#include <cstdio>

namespace kvex {

kv_stream_manager::~kv_stream_manager() {
    shutdown();
}

bool kv_stream_manager::init(const kv_host_params & p) {
    if (initialized) {
        return true;
    }

    if (p.head_dim != 128) {
        fprintf(stderr, "[KVEX] unsupported head_dim %d (the streaming kernel requires 128)\n", p.head_dim);
        return false;
    }
    if (p.block_size < 256 || p.block_size > 4096) {
        fprintf(stderr, "[KVEX] unsupported block_size %d (required range 256..4096)\n", p.block_size);
        return false;
    }

    // TODO: allocate the CUDA staging buffer and workspace pool
    params      = p;
    initialized = true;

    fprintf(stderr, "[KVEX STUB] Manager initialized (device %d, block %d, %d/%d heads, head_dim %d)\n",
            p.device, p.block_size, p.n_head, p.n_head_kv, p.head_dim);
    return true;
}

void kv_stream_manager::shutdown() {
    if (!initialized) {
        return;
    }

    // TODO: free the CUDA staging buffer and workspace pool
    initialized = false;
    caches.clear();
    layers.clear();

    fprintf(stderr, "[KVEX STUB] Manager shut down\n");
}

bool kv_stream_manager::is_initialized() const {
    return initialized;
}

int32_t kv_stream_manager::register_cache(int n_stream, int64_t k_stream_stride, int64_t v_stream_stride) {
    if (!initialized || n_stream <= 0) {
        return -1;
    }

    cache_entry c;
    c.n_stream        = n_stream;
    c.k_stream_stride = k_stream_stride;
    c.v_stream_stride = v_stream_stride;
    c.n_kv.resize(n_stream, 0);
    caches.push_back(std::move(c));

    return (int32_t) caches.size() - 1;
}

int32_t kv_stream_manager::register_layer(const void * k, const void * v, int32_t cache_id) {
    if (!initialized || !k || !v || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return -1;
    }

    layers.push_back(layer_entry{k, v, cache_id});

    return (int32_t) layers.size() - 1;
}

int32_t kv_stream_manager::handle_for(const void * k) const {
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].k == k) {
            return (int32_t) i;
        }
    }

    return -1;
}

void kv_stream_manager::update_state(int32_t cache_id, const int * n_kv_per_stream, int n_stream) {
    if (!initialized || !n_kv_per_stream || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return;
    }

    cache_entry & c = caches[cache_id];
    const int n = n_stream < c.n_stream ? n_stream : c.n_stream;
    for (int s = 0; s < n; ++s) {
        c.n_kv[s] = n_kv_per_stream[s];
    }
}

bool kv_stream_manager::attn(int32_t handle, void * comp_stream, const float * q_dev, float * out_dev,
                             int n_q, int n_batch, float scale) const {
    (void) comp_stream;
    (void) q_dev;
    (void) out_dev;
    (void) n_q;
    (void) n_batch;
    (void) scale;

    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        fprintf(stderr, "[KVEX STUB] attn called with an invalid handle\n");
        return false;
    }

    // TODO: stream the host KV to the GPU and run the FA kernel, see docs/MODULO_B_SPEC.md
    fprintf(stderr, "[KVEX STUB] attn called but not implemented yet\n");
    return false;
}

} // namespace kvex
