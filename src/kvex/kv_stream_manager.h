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
#include <utility>
#include <vector>

namespace kvex {

struct kv_host_params {
    int block_size = 1024; // KV tokens per streaming block
    bool verbose   = false;
    // LZ4 compressed KV in VRAM: the CPU compresses complete chunks at write
    // time, the GPU decompresses them at attention time. off by default
    bool    comp          = false;
    // VRAM budget per cache in MiB: > 0 caps the per-entry VRAM pool to the
    // budget split evenly over the entries. 0 (default) = no cap: the pool
    // grows on demand via cudaMalloc and routes a chunk to the pinned RAM pool
    // when a cudaMalloc fails (no free-VRAM query, no reserve). nothing is
    // allocated up front: the pools grow with the actual compressed chunks,
    // VRAM first then RAM (no eviction, no token drop)
    double  comp_vram_mib = 0;
    // materialized KV (the native-FA path): a contiguous raw (store-type)
    // buffer per (cache, device), sized mat_streams full contexts per tensor,
    // shared across the layers (each layer overwrites it). the fill writes the
    // chunks of one (layer, stream, tensor) into it (decompressed with one
    // nvCOMP call when compressed, raw copy otherwise), so the native flash
    // attention op can run on it directly. > 0 without compression = raw pool
    // mode: the pool holds the raw store bytes, same pool/tiering/fill
    // mechanism. 0 (default) = off
    int mat_streams = 0;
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

    // the K/V store is owned by the llama KV cache; the manager only
    // tracks base pointers, per-stream strides and valid KV counts
    // n_layer: number of attention layers of the cache; the compressed state
    // is per (layer, stream, tensor), since every layer has its own store
    // k_q8/v_q8: whether the K/V store is q8_0 (else F16); only these two
    // types are supported by the streaming kernel
    // ring_size: physical token count of the store per stream when the store
    // is the device ring (0 = full host store: the pointers are pinned host
    // RAM and the store holds the whole context)
    // ctx_size: logical token count of the context (worst-case pool sizing)
    int32_t register_cache(int n_stream, int n_layer, int64_t k_stream_stride, int64_t v_stream_stride,
                           int n_head, int n_head_kv, int head_dim,
                           bool k_q8, bool v_q8,
                           uint32_t ring_size, uint32_t ctx_size);
    int32_t register_layer(const void * k, const void * v, int32_t cache_id);
    int32_t handle_for(const void * k) const;
    // true when the cache of this layer uses the device ring store
    bool    is_ring(int32_t handle) const;
    // s0: first stream of the ubatch; the graph K/V view covers streams s0..s0+n_stream-1
    void    update_state(int32_t cache_id, int s0, const int * n_kv_per_stream, int n_stream);

    // invalidate all compressed state of a cache: the cache store was rewritten
    // in a way the manager cannot infer (full reset, seq removal from position 0)
    void    reset(int32_t cache_id);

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

    // materialized KV fill for the native FA op: the decompressed raw store of
    // the ubatch streams of this layer (the state comes from the last
    // update_state). the buffer is shared across layers, each layer overwrites
    // it. false when the materialized path is off, the ubatch exceeds the
    // buffer stream count, or on error
    bool fill_mat(int32_t handle, void * comp_stream);

    // the materialized buffer of the layer's cache on the given device + the
    // per-stream slice bytes and the store bytes per token (K and V can
    // differ). false when the materialized path is off or the buffer is not
    // allocated yet on that device (the buffer is created by the first fill)
    bool mat_ptr(int32_t handle, int dev, void ** k, void ** v,
                 size_t * k_stream_bytes, size_t * v_stream_bytes,
                 size_t * bpt_k, size_t * bpt_v);

    // materialized KV fill into caller-provided buffers (the native FA path):
    // the buffers are graph tensors owned by the backend, not the manager. the
    // manager only needs the nvCOMP scratch of the current device. same
    // stream/count rules as fill_mat
    bool fill_mat_ptrs(int32_t handle, void * comp_stream, void * k_out, void * v_out);

    // layout of the materialized buffer of the layer's cache, no allocation
    // needed (the graph sizes its k/v base tensors from it). false when the
    // materialized path is off
    bool mat_layout(int32_t handle,
                    uint32_t * ctx_size, int * mat_streams,
                    int * n_head_kv, int * head_dim,
                    bool * k_q8, bool * v_q8);
    // the materialized k/v base tensors of the layer (owned by the llama KV
    // cache, shared across the layers of the same cache and device): the graph
    // builds the fill op and the flash attention views from them. set at cache
    // init, after the layer registration
    void set_mat_tensors(int32_t handle, const void * k_mat, const void * v_mat);
    bool get_mat_tensors(int32_t handle, const void ** k_mat, const void ** v_mat) const;

    // the gather-FA dense pool of the layer (raw pool mode only): the llama KV
    // cache allocates one pool per layer, layout [head_dim, n_head_kv,
    // pool_ctx, n_stream] store type. the manager writes the complete chunks at
    // their fixed offsets (token t of stream s at (s*pool_ctx + t)*bpt) and the
    // fill writes only the partial tail. tensor: the ggml tensor of the pool
    // (graph path), may be null (tests); base: its device pointer. the pool is
    // VRAM-only: no tiering, no grow
    void set_gather_pool(int32_t handle, const void * k_tensor, const void * k_base,
                         const void * v_tensor, const void * v_base,
                         uint32_t pool_ctx_k, uint32_t pool_ctx_v);
    bool get_gather_pool(int32_t handle, const void ** k_tensor, const void ** v_tensor,
                         const void ** k_base, const void ** v_base,
                         uint32_t * pool_ctx_k, uint32_t * pool_ctx_v) const;

    // D2D migrate the contents of a gather pool from an old pool to a new (larger)
    // one, for grow. copies the used region of each stream (old_pool_ctx tokens)
    // from old_base to new_base, remapping the per-stream stride. the device is
    // derived from the old base pointer. counted as MIGRATION (D2D, not PCIe).
    // synchronous: returns only when the copy is complete and visible
    bool gather_migrate(const void * old_k, const void * old_v,
                        uint32_t old_pool_ctx_k, uint32_t old_pool_ctx_v,
                        const void * new_k, const void * new_v,
                        uint32_t new_pool_ctx_k, uint32_t new_pool_ctx_v,
                        uint32_t n_stream, size_t bpt_k, size_t bpt_v);

    // the gather-FA tier split of the layer (raw pool mode): the tokens [0,
    // n_vram) live in the VRAM pool (clamp per stream with the stream n_kv:
    // the GPU branch attends over [0, min(n_kv, n_vram))), the tokens
    // [n_vram, n_kv) in the pinned RAM arena (ram_base: its host pointer,
    // ram_ctx: capacity in tokens per stream, the local index of token t is
    // t - n_vram). the arena is null when no spill happened yet. false when
    // the layer has no gather pool
    bool get_gather_tiers(int32_t handle,
                          uint32_t * n_vram_k, uint32_t * n_vram_v,
                          const void ** ram_k_base, const void ** ram_v_base,
                          uint32_t * ram_ctx_k, uint32_t * ram_ctx_v) const;

    // make sure the pinned RAM arena of the layer can hold the tokens [bound,
    // n_tok) per stream (bound = the pool capacity, see get_gather_tiers): the
    // graph calls this at build time, before the CPU attention views are
    // created, so the arena cannot grow (and move) during the fill of the same
    // step. the fill-time ensure stays as a safety net. false on error
    bool arena_reserve(int32_t handle, uint32_t n_tok);

    // state save/restore over the ring store (docs/KVEX_CROSS_SLOT_ISOLATION.md,
    // 2026-12-18): the logical K/V rows of a stream live in the pool/arena/ring,
    // not in the k/v tensors (which hold only the ring window). export gathers
    // the rows of the cell ranges of one (layer, stream, tensor) into a host
    // buffer in wire order (store type bytes); import scatters them back into
    // the store and rebuilds the chunk metadata of the (layer, stream, tensor).
    // handle: the layer handle (register_layer); s_abs: absolute stream;
    // is_k: K or V. ranges: n_ranges ascending, non-overlapping cell ranges
    // [from, to) within [0, n_kv); n_kv: used cell count of the stream (tail
    // check on export, rebuild extent on import). out/in: n_rows * bpt bytes
    // for this tensor (n_rows = sum of the range sizes, bpt from state_bpt),
    // rows in range order. runs at a cache boundary (no compute in flight)
    bool state_export(int32_t handle, int32_t s_abs, bool is_k,
                      const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
                      int32_t n_kv, void * out);
    bool state_import(int32_t handle, int32_t s_abs, bool is_k,
                      const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
                      int32_t n_kv, const void * in);
    // store bytes per token of the cache (K or V): the caller sizes the
    // export/import buffers with it
    bool state_bpt(int32_t cache_id, bool is_k, size_t * bpt);

    // grow-event byte counters (immutability investigation, docs/KVEX_VRAM_
    // IMMUTABILITY.md section 7): cumulative bytes moved by gather pool grows.
    // d2d = old pool -> new pool (gather_migrate); h2d = arena -> new pool
    // (set_gather_pool phase 1). cheap increments, no env gate
    uint64_t grow_bytes_d2d = 0;
    uint64_t grow_bytes_h2d = 0;

    // the llama_kv_cache object that owns this cache (registered by the cache
    // itself at init): the graph uses it to grow the materialized buffer on
    // demand. null in the tests
    void set_cache_obj(int32_t cache_id, void * cache_obj);
    void * cache_obj(int32_t handle) const;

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

    // compressed KV: LZ4 chunk metadata of one (layer, stream) of one tensor
    // (K or V). the chunks are routed to the per-device CUDA memory pool first,
    // then to the pinned RAM pool when the VRAM is exhausted (vram + ram covers
    // the worst case, so a chunk always fits somewhere: no eviction, no token
    // drop). off holds the device pointer (tier 0) or the RAM pool offset
    // (tier 1); the per-tier byte usage is tracked in the pools themselves
    struct comp_stream {
        std::vector<uint64_t> off;      // tier 0: device pointer (CUDA pool); tier 1: RAM pool offset
        std::vector<uint32_t> n_comp;   // compressed size of each chunk
        std::vector<uint8_t> tier;      // 0 = VRAM (CUDA pool), 1 = pinned RAM pool
        int n_compressed = 0;           // tokens in complete chunks
        int n_seen = -1;                // last observed n_kv (reset detection)
        bool mat_dirty = true;          // the chunk metadata changed since the last fill
        // dense (gather-FA) tier 1: tokens written to the RAM arena, contiguous
        // from the pool capacity (the arena holds [bound, bound + arena_upto))
        uint32_t arena_upto = 0;
    };

    // per (layer, stream, tensor) VRAM usage: the chunks live in the per-device
    // CUDA memory pool, this tracks the byte usage for the cap and the free on
    // rewind/reset
    struct entry_vram {
        uint64_t used = 0;
        size_t   cap  = 0;   // SIZE_MAX = no cap
    };

    // pinned host pool (the RAM tier): on-demand growable slabs of shrinking
    // size, nothing is allocated until the first chunk, a slab alloc failure
    // shrinks the slab size (halved down to a floor) instead of giving up, up
    // to cap. each slab records its own base/size/offset (the sizes are not
    // uniform: they shrink on alloc failure). used is recomputed on
    // rewind/reset from the kept chunks
    struct ram_slab {
        char *   base;
        size_t   size;
        uint64_t off0;   // pool offset of base
    };
    struct ram_pool {
        std::vector<ram_slab> slabs;
        size_t slab_size = 0;   // size to try for the next slab (shrinks on alloc failure)
        uint64_t used = 0;
        size_t cap = 0;
    };

    // per (cache, device) workspace for the compressed KV
    struct device_comp {
        // one CUDA memory pool per device (void so the header stays CUDA-free,
        // it is a cudaMemPool_t): the VRAM-tier chunks of all the entries are
        // allocated from it, the per-entry usage and cap are in vram_k/vram_v
        void * mem_pool = nullptr;
        bool   pool_exhausted = false;   // a pool alloc failed (device OOM): route to RAM until a free/reset
        int    dev = -1;                 // device index (for logging)
        bool   pool_exhausted_logged = false;
        std::vector<entry_vram> vram_k;  // per (layer, stream, tensor) K
        std::vector<entry_vram> vram_v;
        int max_chunks = 0;              // max chunks of one FA block
        void * temp = nullptr;            // nvCOMP temp buffer
        size_t temp_bytes = 0;
        void * ram_scratch = nullptr;     // device scratch for the H2D of the RAM-tier
        size_t ram_scratch_bytes = 0;     // chunks of one FA block
        // nvCOMP per-call arrays, preallocated to max_chunks (shared by the
        // compress and the decompress paths, which run at different times)
        void ** d_cptrs = nullptr;        // device pointers to the input chunks
        void ** d_optrs = nullptr;        // device pointers to the output buffers
        size_t * d_csz = nullptr;         // input (compressed) sizes
        size_t * d_osz = nullptr;         // output (compressed) sizes
        size_t * d_asz = nullptr;         // actual decompressed sizes
        void * d_status = nullptr;        // nvcompStatus_t array
        // nvCOMP compress workspace for the VRAM-tier chunks of one FA block:
        // the raw chunks are H2D'd to d_comp_in, compressed on the GPU into the
        // d_comp_out scratch slots, and the actual sizes are appended to the pool
        void * d_comp_in = nullptr;       // H2D destination of the raw chunks
        size_t comp_in_bytes = 0;
        void * d_comp_out = nullptr;      // scratch for the GPU-compressed chunks
        size_t comp_out_bytes = 0;
        size_t comp_max_out = 0;          // max compressed size of the largest chunk (slot stride)
        void * comp_temp = nullptr;       // nvCOMP compress temp
        size_t comp_temp_bytes = 0;
        // materialized KV (params.mat_streams > 0): the fill writes the
        // decompressed raw store of one (layer, stream, tensor) into a slice of
        // the buffer (mat_streams full contexts per tensor, raw store type,
        // shared across the layers). allocated lazily on the first fill
        void * mat_k = nullptr;
        void * mat_v = nullptr;
        size_t mat_k_stream_bytes = 0;    // ctx_size * bpt_k, per stream slice
        size_t mat_v_stream_bytes = 0;
        // fill scratch: nvCOMP arrays of a batch of fill_n_max chunks (the
        // chunks of one stream over the full ctx), rebuilt on the host and H2D'd
        // when the metadata of the filled comp_stream changed
        int fill_n_max = 0;
        void ** h_fill_cptrs = nullptr;   // plain host memory (not pinned, see fill_scratch_ensure)
        size_t * h_fill_csz = nullptr;
        void ** h_fill_optrs = nullptr;
        size_t * h_fill_osz = nullptr;
        void ** d_fill_cptrs = nullptr;
        size_t * d_fill_csz = nullptr;
        void ** d_fill_optrs = nullptr;
        size_t * d_fill_osz = nullptr;
        size_t * d_fill_asz = nullptr;
        void * d_fill_status = nullptr;
        uint32_t * h_fill_status = nullptr;   // pinned D2H of the per-chunk decompress status
        void * fill_temp = nullptr;
        size_t fill_temp_bytes = 0;
        // device scratch for the H2D of the RAM-tier chunks of one fill:
        // fixed size (one H2D batch), the RAM range is staged batch by batch.
        // allocated once in fill_scratch_ensure, while the device still has
        // free VRAM (a grow-only realloc would OOM once the pool exhausts it)
        void * mat_ram_scratch = nullptr;
        size_t mat_ram_scratch_bytes = 0;
        // the comp_stream whose metadata is in the d_fill_* arrays
        comp_stream * fill_last = nullptr;
        // the fill scratch (d_fill_*, fill_temp) is ready; it is independent of
        // the mat_k/mat_v buffers, so the ptrs fill (native FA path) can use it
        // without the manager-owned buffer
        bool fill_ready = false;
    };

    struct cache_entry {
        int n_stream;             // stream count of the cache
        int n_layer;              // layer count of the cache; the compressed state
                                  // is per (layer, stream, tensor): every layer has
                                  // its own store, chunks, VRAM pool and RAM pool
        int64_t k_stream_stride;  // bytes per stream (cache k tensor nb[2])
        int64_t v_stream_stride;  // bytes per stream (cache v tensor nb[2])
        int n_head;
        int n_head_kv;
        int head_dim;
        bool k_q8;                // K store is q8_0 (else F16)
        bool v_q8;                // V store is q8_0 (else F16)
        uint32_t ring_size = 0;   // store tokens per stream (0 = full host store,
                                  // > 0 = device ring: the store pointers are device
                                  // memory and hold only the recent tokens)
        uint32_t ctx_size = 0;    // logical token count of the context
        void * cache_obj = nullptr; // owning llama_kv_cache (graph: mat buffer grow)
        int s0;                   // stream range of the current ubatch
        int ns;
        std::vector<int> n_kv;    // valid KV count per cache stream
        // 2 slots per device so the copy of the next block overlaps the
        // kernel of the current block on the compute stream
        std::unordered_map<int, device_staging> staging;
        // compressed KV (params.comp): chunking of the host store
        int    cblk_k = 0;            // tokens per compressed chunk (divides block_size)
        int    cblk_v = 0;
        size_t bpt_k = 0;              // host store bytes per token
        size_t bpt_v = 0;
        size_t chunk_raw_k = 0;        // raw bytes per chunk
        size_t chunk_raw_v = 0;
        size_t chunk_bound_k = 0;      // LZ4_compressBound of one chunk
        size_t chunk_bound_v = 0;
        int    max_chunks = 0;         // max chunks of one FA block (K or V)
        size_t worst_k = 0;            // worst case bytes per (layer, stream, tensor) over the full ctx
        size_t worst_v = 0;
        size_t vram_k = 0;             // per-entry VRAM cap (SIZE_MAX = no cap, the CUDA pool grows)
        size_t vram_v = 0;
        std::vector<ram_pool> ram_k;   // growable pinned RAM pool per (layer, stream, tensor) K (shared by all devices)
        std::vector<ram_pool> ram_v;
        std::vector<comp_stream> cs_k;  // compressed state per (layer, stream), K
        std::vector<comp_stream> cs_v;
        std::unordered_map<int, device_comp> comp_dev;
        std::vector<int32_t> layer_handles;  // lidx -> layer handle (the dense free-skip of the rewind)
        // host scratch for compression and the nvCOMP calls
        char * h_comp = nullptr;        // LZ4 output buffer (largest chunk bound)
        void ** h_cptrs = nullptr;
        void ** h_optrs = nullptr;
        size_t * h_csz = nullptr;
        size_t * h_osz = nullptr;
        uint32_t * h_status = nullptr;    // nvCOMP status of one compress sub-batch
        char * h_raw = nullptr;           // ring: host scratch for the D2H of a RAM-tier chunk before the CPU LZ4
    };

    struct layer_entry {
        const void * k;
        const void * v;
        int32_t cache_id;
        int lidx;               // index of the layer within its cache
        int seen_dev_mask = 0;  // devices this layer has been seen on (debug log)
        const void * k_mat = nullptr;  // materialized base tensor (graph path), shared per (cache, device)
        const void * v_mat = nullptr;
        // gather-FA dense pool (raw pool mode only): the llama KV cache allocates
        // one pool per layer, layout [head_dim, n_head_kv, pool_ctx, n_stream]
        // store type. k/v_gather: the ggml tensor (graph path), k/v_gather_base:
        // the pool device pointer (the write and the fill path). null when the
        // pool is not allocated (the scattered raw pool is used)
        const void * k_gather = nullptr;
        const void * v_gather = nullptr;
        const void * k_gather_base = nullptr;
        const void * v_gather_base = nullptr;
        uint32_t pool_ctx_k = 0;   // pool token capacity (a multiple of the chunk size)
        uint32_t pool_ctx_v = 0;
        // gather-FA RAM arena (tier 1): pinned host, same layout as the dense
        // pool ([head_dim, n_head_kv, ram_ctx, n_stream]), holds the tokens at
        // or above the pool capacity: token t of stream s at (s*ram_ctx + t -
        // pool_ctx)*bpt. lazily allocated on the first spill, grows on demand
        void * ram_k_base = nullptr;
        void * ram_v_base = nullptr;
        uint32_t ram_ctx_k = 0;   // arena capacity in tokens per stream (0 = not allocated)
        uint32_t ram_ctx_v = 0;
    };

    // pool helpers (defined in the .cu): allocate/free a VRAM chunk from the
    // per-device CUDA pool (cap-checked), append a RAM chunk growing the pinned
    // slabs on demand, resolve a RAM pool offset to a byte pointer
    static bool   vram_alloc(device_comp & dc, entry_vram & ev, size_t nb, void * stream, void ** out);
    static void   vram_free(device_comp & dc, entry_vram & ev, void * ptr, size_t nb, void * stream);
    static int64_t pool_append_ram(ram_pool & p, size_t nb);
    static char *  pool_at_ram(const ram_pool & p, uint64_t off);
    static uint64_t ram_slab_end(const ram_pool & p, uint64_t off);

    // dense tier-1 arena: make sure the pinned arena of one tensor of the layer
    // holds n_tok - bound tokens per stream (grow by doubling, capped at the
    // context size); bound = the pool capacity the arena follows. false on error
    bool arena_ensure(layer_entry & l, const cache_entry & c, bool is_k, uint32_t bound, uint32_t n_tok);
    // free the arenas of the layer (shutdown): untrack the byte usage with the
    // cache entry (bpt, n_stream)
    void arena_free(layer_entry & l);

    // state save/restore helpers (see state_export/state_import): the device of
    // the store/pool pointers must be set by the caller, the copies are on the
    // default stream and the host reads/writes sync it
    // gather the logical rows of the ranges of one (layer, stream, tensor) into
    // out (store type bytes). strict (export): a position with no source fails
    // (lost data = a manager bug elsewhere). tolerant (import old-state
    // materialization): the never-stored positions stay zero
    bool state_gather(cache_entry & c, layer_entry & le, int32_t lidx, int32_t s_abs, bool is_k,
                      const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
                      int32_t n_kv, char * out, bool tolerant);
    // scatter the logical rows of the ranges into the store of one
    // (layer, stream, tensor) and rebuild its chunk metadata. dense overwrites
    // the fixed pool/arena offsets in place and refills the ring tail; comp
    // materializes the old rows, frees the chunks and re-appends from the
    // position-ordered rows (in: the row buffer in range order)
    bool state_scatter(cache_entry & c, layer_entry & le, int32_t lidx, int32_t s_abs, bool is_k,
                       const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
                       int32_t n_kv, const char * in);

    // the KV pool is active: the full context lives in the per-device pools
    // (VRAM first, pinned RAM on overflow). compressed mode stores the LZ4
    // chunks; raw mode (mat_streams > 0 without compression) stores the raw
    // store bytes, same mechanism
    bool pool_mode() const { return params.comp || params.mat_streams > 0; }

    // compressed KV helpers. stream is the compute stream (void so the header
    // stays CUDA-free); return false on error
    void comp_rewind(cache_entry & c, int dev, int lidx, int s_abs, int n_kv_new, void * stream);
    bool comp_dev_ensure(cache_entry & c, int dev, void * stream);
    bool comp_stream_compress(cache_entry & c, device_comp & dc, int dev, const char * h_base, comp_stream & cs,
                              int cblk, size_t bpt, size_t chunk_raw, size_t chunk_bound,
                              entry_vram & ev, ram_pool & pool_ram,
                              const char * dense_base, uint32_t pool_ctx, int s_abs,
                              const char * arena_base, uint32_t arena_ctx,
                              int n_kv_new, void * stream,
                              int dbg_lidx = -1, char dbg_kv = '?');
    bool comp_compress_new(cache_entry & c, int dev, const char * k_s, const char * v_s,
                           int lidx, int s_abs, int n_kv_new, void * stream);
    bool load_block_comp(cache_entry & c, int dev, const device_staging & stg,
                         const char * k_s, const char * v_s, int lidx, int s_abs,
                         int b_idx, int n_kv_s, int slot, void * stream);

    // materialized KV helpers
    bool mat_ensure(cache_entry & c, device_comp & dc, int dev, void * stream);
    // allocate the fill scratch (the nvCOMP arrays + temp) of one (cache,
    // device), independent of the mat_k/mat_v buffers; idempotent
    bool fill_scratch_ensure(cache_entry & c, device_comp & dc, int dev, void * stream);
    // decompress the ubatch streams of one layer into the k/v buffers (the
    // per-stream slice stride comes from the buffer size)
    bool fill_core(cache_entry & c, device_comp & dc, int32_t handle, int dev,
                   void * k_out, void * v_out, bool dense, void * stream);
    static void mat_free(device_comp & dc);
    // decompress the complete chunks of one (layer, stream, tensor) into a slice
    // of the materialized buffer with one nvCOMP call, then copy the partial
    // tail raw from the store (host, or the device ring). dense: out points at
    // the stream slice of the gather pool; the tail tokens at or above bound go
    // to the RAM arena instead of the pool (arena_base null / bound 0 = no spill)
    bool mat_fill_tensor(cache_entry & c, device_comp & dc, char * out,
                         comp_stream & cs, ram_pool & pool_ram,
                         int cblk, size_t bpt, size_t chunk_raw,
                         int n_kv, const char * store, void * stream,
                         bool dense, int s_abs,
                         const char * arena_base, uint32_t arena_ctx, uint32_t bound);
    // dev-only anchor helpers, shared by the custom attn and the mat fill:
    // drain the complete event pairs, and print the 32-forward window with the
    // tier counts (resets the window)
    void anchor_drain();
    void anchor_print(int dev, const cache_entry & c, const layer_entry & l);

    // per device: whether the GPU (nvCOMP) compression is still usable. an nvCOMP
    // failure (device OOM, sticky CUDA error) disables it for the device: the
    // chunks are then compressed on the CPU, and the error is cleared so the
    // decompression path keeps working
    bool gpu_comp_enabled(int dev) const;
    void gpu_comp_disable(int dev);

    kv_host_params params;
    bool initialized = false;
    // dev-only: when the KVEX_DUMP_KV env var is set, the host store of every
    // layer is dumped to that directory on the first decode step
    char dump_dir[256];
    bool dump_pending = false;
    // dev-only: per-forward anchor timing at the first attn layer (cache 0,
    // lidx 0): the host wall time of the anchor attn() call and the GPU time of
    // the anchor attention (event pairs, drained on the next anchor call),
    // averaged over 32 forwards into one [KVEX] line with the tier counts
    int  anchor_count = 0;
    double anchor_t_host = 0;  // ms, sum over the current window
    double anchor_t_gpu  = 0;  // ms, sum of the drained event pairs
    std::vector<std::pair<void *, void *>> anchor_events; // pending (e0, e1) cudaEvent_t
    std::vector<cache_entry> caches;
    std::vector<layer_entry> layers;
    std::unordered_map<int, bool> gpu_comp_ok; // per device, absent = enabled
};

} // namespace kvex
