#pragma once

// Kvex Module B: C API between the llama library and the kv_stream_manager.

#include <stdbool.h>
#include <stddef.h>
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
// mat_streams: stream count of the materialized KV buffer (0 = off): the
// native-FA path decompresses the whole context of each stream into one
// contiguous buffer per (cache, device) before the flash attention op
KVEX_API bool kvex_kv_host_attn_init(int block_size, bool comp, double comp_vram_mib, int mat_streams);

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

// materialized KV fill for the native FA op: the decompressed raw store of the
// ubatch streams of this layer (the state comes from the last update_state),
// in the buffer of the current CUDA device. the buffer is shared across layers,
// each layer overwrites it. false when the materialized path is off, the
// ubatch exceeds the buffer stream count, or on error
KVEX_API bool kvex_kv_host_attn_fill(int32_t handle, void * comp_stream);

// the materialized buffer of the layer's cache on the given device + the
// per-stream slice bytes and the store bytes per token (K and V can differ).
// false when the materialized path is off or the buffer is not allocated yet
// on that device (the buffer is created by the first fill)
KVEX_API bool kvex_kv_host_attn_mat_ptr(int32_t handle, int dev, void ** k, void ** v,
        size_t * k_stream_bytes, size_t * v_stream_bytes,
        size_t * bpt_k, size_t * bpt_v);

// materialized KV fill into caller-provided buffers (the native FA path): the
// buffers are graph tensors owned by the backend, not the manager. the manager
// only needs the nvCOMP scratch of the current device. same stream/count rules
// as kvex_kv_host_attn_fill
KVEX_API bool kvex_kv_host_attn_fill_ptrs(int32_t handle, void * comp_stream, void * k_out, void * v_out);

// layout of the materialized buffer of the layer's cache, no allocation needed.
// the graph sizes its k/v base tensors from it. false when the materialized
// path is off
KVEX_API bool kvex_kv_host_attn_mat_layout(int32_t handle,
        uint32_t * ctx_size, int * mat_streams,
        int * n_head_kv, int * head_dim,
        bool * k_q8, bool * v_q8);

// the materialized k/v base tensors of the layer (owned by the llama KV cache,
// shared across the layers of the same cache and device): the graph builds the
// fill op and the flash attention views from them. set at cache init, after the
// layer registration. null when the materialized path is off for the layer or
// its buffers could not be allocated
KVEX_API void kvex_kv_host_attn_set_mat_tensors(int32_t handle, const void * k_mat, const void * v_mat);
KVEX_API bool kvex_kv_host_attn_mat_tensors(int32_t handle, const void ** k_mat, const void ** v_mat);

// the gather-FA dense pool of the layer (raw pool mode only): the llama KV
// cache allocates one pool per layer, layout [head_dim, n_head_kv, pool_ctx,
// n_stream] store type. the manager writes the complete chunks at their fixed
// offsets (token t of stream s at (s*pool_ctx + t)*bpt) and the fill writes
// only the partial tail. tensor: the ggml tensor of the pool (graph path), may
// be null (tests); base: its device pointer. pool_ctx: token capacity of the
// pool (a multiple of the chunk size). the pool is VRAM-only: no tiering, no
// grow. set at cache init, after the layer registration
KVEX_API void kvex_kv_host_attn_set_gather_pool(int32_t handle,
        const void * k_tensor, const void * k_base,
        const void * v_tensor, const void * v_base,
        uint32_t pool_ctx_k, uint32_t pool_ctx_v);

// the gather-FA dense pool of the layer: the ggml tensors (graph path) and the
// device base pointers. false when the pool is not allocated for the layer
// (the scattered raw pool is used)
KVEX_API bool kvex_kv_host_attn_gather_pool(int32_t handle,
        const void ** k_tensor, const void ** v_tensor,
        const void ** k_base, const void ** v_base,
        uint32_t * pool_ctx_k, uint32_t * pool_ctx_v);

// D2D migrate a gather pool from an old buffer to a new (larger) one, for grow:
// copies the used region of each stream (old_pool_ctx tokens) and remaps the
// per-stream stride. the device is derived from old_k. counted as MIGRATION
// (D2D, not PCIe). synchronous: returns only when the copy is complete
KVEX_API bool kvex_kv_host_attn_gather_migrate(const void * old_k, const void * old_v,
        uint32_t old_pool_ctx_k, uint32_t old_pool_ctx_v,
        const void * new_k, const void * new_v,
        uint32_t new_pool_ctx_k, uint32_t new_pool_ctx_v,
        uint32_t n_stream, size_t bpt_k, size_t bpt_v);

// cumulative grow-event byte counters (immutability investigation): d2d =
// bytes moved old pool -> new pool, h2d = bytes moved arena -> new pool.
// either output may be null
KVEX_API void kvex_kv_host_attn_grow_bytes(uint64_t * d2d_out, uint64_t * h2d_out);

// the gather-FA tier split of the layer (raw pool mode): the tokens [0, n_vram)
// live in the VRAM pool (clamp per stream with the stream n_kv: the GPU branch
// attends over [0, min(n_kv, n_vram))), the tokens [n_vram, n_kv) in the pinned
// RAM arena (ram_base: its host pointer, ram_ctx: capacity in tokens per
// stream, the local index of token t is t - n_vram). the arena is null when no
// spill happened yet. false when the layer has no gather pool
KVEX_API bool kvex_kv_host_attn_gather_tiers(int32_t handle,
        uint32_t * n_vram_k, uint32_t * n_vram_v,
        const void ** ram_k_base, const void ** ram_v_base,
        uint32_t * ram_ctx_k, uint32_t * ram_ctx_v);

// make sure the pinned RAM arena of the layer can hold the tokens [n_vram,
// n_tok) per stream (n_vram = the pool capacity from gather_tiers). the graph
// calls this at build time, before the CPU attention views are created, so the
// arena cannot grow (and move) during the fill of the same step. false on
// error (the layer has no gather pool or the allocation failed)
KVEX_API bool kvex_kv_host_attn_arena_reserve(int32_t handle, uint32_t n_tok);

// state save/restore over the ring store (docs/KVEX_CROSS_SLOT_ISOLATION.md,
// 2026-12-18): the logical K/V rows of a stream live in the pool/arena/chunk/
// ring store, not in the k/v tensors (which hold only the ring window). export
// gathers the rows of the cell ranges of one (layer, stream, tensor) into a
// host buffer in wire order (store type bytes); import scatters them back and
// rebuilds the chunk metadata of the (layer, stream, tensor). handle: the layer
// handle (register_layer); s_abs: absolute stream; is_k: K or V. ranges:
// n_ranges ascending, non-overlapping cell ranges [from, to) within [0, n_kv);
// n_kv: used cell count of the stream (tail check on export, rebuild extent on
// import). out/in: n_rows * bpt bytes for this tensor (n_rows = sum of the
// range sizes, bpt from state_bpt), rows in range order. runs at a cache
// boundary (no compute in flight), synchronous
KVEX_API bool kvex_kv_host_attn_state_export(int32_t handle, int32_t s_abs, bool is_k,
        const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
        int32_t n_kv, void * out);
KVEX_API bool kvex_kv_host_attn_state_import(int32_t handle, int32_t s_abs, bool is_k,
        const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
        int32_t n_kv, const void * in);

// store bytes per token of the cache (K or V): the caller sizes the
// export/import buffers with it
KVEX_API bool kvex_kv_host_attn_state_bpt(int32_t cache_id, bool is_k, size_t * bpt);

// the llama_kv_cache object that owns this cache (registered by the cache
// itself at init): the graph uses it to grow the materialized buffer on
// demand. null when the cache did not register one (tests)
KVEX_API void kvex_kv_host_attn_set_cache_obj(int32_t cache_id, void * cache_obj);
KVEX_API void * kvex_kv_host_attn_cache_obj(int32_t handle);

// T1 byte accounting (kvex_byte_counter.h): reset the counters between the
// measurement phases and dump the per-class / per-direction bytes as JSON
KVEX_API void kvex_byte_counter_reset(void);
KVEX_API bool kvex_byte_counter_dump(const char * path);

// T1 token accounting: add n tokens to the counter (called once per decode
// batch from llama_decode, so the JSON carries the exact prompt + gen token
// count for the bytes/token ratios of the spec gates)
KVEX_API void kvex_byte_counter_add_tokens(uint64_t n);

#ifdef __cplusplus
}
#endif
