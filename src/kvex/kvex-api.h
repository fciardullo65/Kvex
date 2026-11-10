#pragma once

// Kvex Module B: C API between the llama library and the kv_stream_manager.

#include <stdbool.h>
#include <stdint.h>

#if defined(KVEX_SHARED)
#    if defined(KVEX_BUILD)
#        define KVEX_API __declspec(dllexport)
#    else
#        define KVEX_API __declspec(dllimport)
#    endif
#else
#    define KVEX_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// initialize the global manager. idempotent. called from the llama KV cache.
// comp: LZ4-compress the host KV cache in VRAM; the GPU decompresses it during
// attention. comp_vram_mib: VRAM budget per cache in MiB (> 0 caps the per-entry
// VRAM pool, 0 = no cap: the pool grows on demand via cudaMalloc and routes a
// chunk to the pinned RAM pool when a cudaMalloc fails). nothing is allocated
// up front: vram + ram covers the worst case of the full context
KVEX_API bool kvex_kv_host_attn_init(int block_size, bool comp, double comp_vram_mib);

// register a KV cache (one per llama_kv_cache) and return its id
// n_layer: number of attention layers of the cache; the compressed state is
// per (layer, stream, tensor)
// k_q8/v_q8: whether the K/V store is q8_0 (else F16)
// ring_size: physical token count of the k/v store per stream when it is the
// device ring (0 = full host store: the pointers are pinned host RAM)
// ctx_size: logical token count of the context (worst-case pool sizing)
KVEX_API int32_t kvex_kv_host_attn_register_cache(int n_stream, int n_layer, int64_t k_stream_stride, int64_t v_stream_stride,
                                                  int n_head, int n_head_kv, int head_dim,
                                                  bool k_q8, bool v_q8,
                                                  uint32_t ring_size, uint32_t ctx_size);

// does the manager read the K/V store from the device ring? the llama KV cache
// sizes its k/v tensors accordingly (small device ring vs full host store)
KVEX_API bool kvex_kv_host_attn_ring_supported(void);

// register an attention layer of a cache; returns the per-layer handle
// embedded in the GGML_OP_KV_HOST_ATTN op
KVEX_API int32_t kvex_kv_host_attn_register_layer(const void * k, const void * v, int32_t cache_id);

// invalidate all compressed state of a cache: the store data was rewritten in
// a way the manager cannot infer (cache clear, seq removal from position 0)
KVEX_API void kvex_kv_host_attn_reset(int32_t cache_id);

// resolve the per-layer handle from the cache k base pointer (graph build time)
KVEX_API int32_t kvex_kv_host_attn_handle(const void * k);

// true when the cache of this layer uses the device ring store
KVEX_API bool kvex_kv_host_attn_is_ring(int32_t handle);

// update the stream range and the valid KV count per stream of the ubatch.
// s0: first stream of the ubatch (the graph K/V view covers streams s0..s0+n_stream-1)
// called by the cache before each compute
KVEX_API void kvex_kv_host_attn_update_state(int32_t cache_id, int s0, const int * n_kv_per_stream, int n_stream);

// run streaming attention for a layer on the compute stream.
// runs on the current CUDA device, which the backend hook sets for the op.
// q/out are F32 in the FA q / FA output layouts; q_nb1/nb2/nb3 are the q
// tensor strides in bytes. called from the core hook and from the test.
KVEX_API bool kvex_kv_host_attn_attn(int32_t handle, void * comp_stream,
        const float * q_dev, float * out_dev, int n_q, int n_stream,
        int64_t q_nb1, int64_t q_nb2, int64_t q_nb3, float scale);

#ifdef __cplusplus
}
#endif
