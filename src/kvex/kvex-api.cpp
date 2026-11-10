// Kvex Module B: C API between the llama library and the kv_stream_manager.
// This translation unit also makes the library a mixed CXX/CUDA target, which
// the MSVC CUDA toolchain needs to resolve the host compile settings.

#include "kvex-api.h"

#include "kv_stream_manager.h"

namespace {

kvex::kv_stream_manager & manager() {
    static kvex::kv_stream_manager mgr;
    return mgr;
}

} // namespace

extern "C" {

bool kvex_kv_host_attn_init(int block_size, bool comp, double comp_vram_mib) {
    kvex::kv_host_params p;
    p.block_size      = block_size;
    p.comp            = comp;
    p.comp_vram_mib   = comp_vram_mib;
    return manager().init(p);
}

bool kvex_kv_host_attn_ring_supported(void) {
    // the manager reads the K/V store from the device ring (see kv_stream_manager)
    return false;
}

int32_t kvex_kv_host_attn_register_cache(int n_stream, int n_layer, int64_t k_stream_stride, int64_t v_stream_stride,
                                         int n_head, int n_head_kv, int head_dim,
                                          bool k_q8, bool v_q8,
                                           uint32_t ring_size, uint32_t ctx_size) {
    return manager().register_cache(n_stream, n_layer, k_stream_stride, v_stream_stride, n_head, n_head_kv, head_dim,
                                    k_q8, v_q8, ring_size, ctx_size);
}

int32_t kvex_kv_host_attn_register_layer(const void * k, const void * v, int32_t cache_id) {
    return manager().register_layer(k, v, cache_id);
}

void kvex_kv_host_attn_reset(int32_t cache_id) {
    manager().reset(cache_id);
}

int32_t kvex_kv_host_attn_handle(const void * k) {
    return manager().handle_for(k);
}

bool kvex_kv_host_attn_is_ring(int32_t handle) {
    return manager().is_ring(handle);
}

void kvex_kv_host_attn_update_state(int32_t cache_id, int s0, const int * n_kv_per_stream, int n_stream) {
    manager().update_state(cache_id, s0, n_kv_per_stream, n_stream);
}

bool kvex_kv_host_attn_attn(int32_t handle, void * comp_stream,
        const float * q_dev, float * out_dev, int n_q, int n_stream,
        int64_t q_nb1, int64_t q_nb2, int64_t q_nb3, float scale) {
    return manager().attn(handle, comp_stream, q_dev, out_dev, n_q, n_stream, q_nb1, q_nb2, q_nb3, scale);
}

} // extern "C"
