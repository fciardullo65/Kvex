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
    };

    // pool helpers (defined in the .cu): allocate/free a VRAM chunk from the
    // per-device CUDA pool (cap-checked), append a RAM chunk growing the pinned
    // slabs on demand, resolve a RAM pool offset to a byte pointer
    static bool   vram_alloc(device_comp & dc, entry_vram & ev, size_t nb, void * stream, void ** out);
    static void   vram_free(device_comp & dc, entry_vram & ev, void * ptr, size_t nb, void * stream);
    static int64_t pool_append_ram(ram_pool & p, size_t nb);
    static char *  pool_at_ram(const ram_pool & p, uint64_t off);
    static uint64_t ram_slab_end(const ram_pool & p, uint64_t off);

    // compressed KV helpers. stream is the compute stream (void so the header
    // stays CUDA-free); return false on error
    void comp_rewind(cache_entry & c, int dev, int lidx, int s_abs, int n_kv_new, void * stream);
    bool comp_dev_ensure(cache_entry & c, int dev, void * stream);
    bool comp_stream_compress(cache_entry & c, device_comp & dc, int dev, const char * h_base, comp_stream & cs,
                              int cblk, size_t bpt, size_t chunk_raw, size_t chunk_bound,
                              entry_vram & ev, ram_pool & pool_ram,
                              int n_kv_new, void * stream);
    bool comp_compress_new(cache_entry & c, int dev, const char * k_s, const char * v_s,
                           int lidx, int s_abs, int n_kv_new, void * stream);
    bool load_block_comp(cache_entry & c, int dev, const device_staging & stg,
                         const char * k_s, const char * v_s, int lidx, int s_abs,
                         int b_idx, int n_kv_s, int slot, void * stream);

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
    std::vector<cache_entry> caches;
    std::vector<layer_entry> layers;
    std::unordered_map<int, bool> gpu_comp_ok; // per device, absent = enabled
};

} // namespace kvex
