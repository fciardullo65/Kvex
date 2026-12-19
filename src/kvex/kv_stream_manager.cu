#include "kv_stream_manager.h"

#include "kvex_byte_counter.h"
#include "kvex_fa_kernel.cuh"

#include <cuda_runtime.h>

#include <lz4.h>
#include <nvcomp/lz4.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace kvex {

namespace {

// chunks staged per H2D batch for the RAM-tier fill (see mat_fill_tensor)
static const int MAT_RAM_BATCH = 128;

// debug instrumentation of the VRAM chunk immutability investigation
// (docs/KVEX_VRAM_IMMUTABILITY.md): KVEX_WRITE_LOG=1 logs the structural
// writes (dense chunk append, spec rewind, arena grow migration);
// KVEX_ANCHOR_DETAIL=1 extends the anchor line with a per (layer, stream)
// decomposition. both default off: no cost on the normal path
static const bool kvex_write_log     = [] { const char * e = std::getenv("KVEX_WRITE_LOG");     return e && e[0] == '1'; }();
static const bool kvex_anchor_detail = [] { const char * e = std::getenv("KVEX_ANCHOR_DETAIL"); return e && e[0] == '1'; }();

// cross-slot isolation investigation (docs/KVEX_CROSS_SLOT_ISOLATION.md):
// KVEX_ISOLATION_DEBUG=1 logs the per-operation cache metadata (cache_id,
// seq/stream, n_kv, allocated capacity, physical ranges, occupied memory)
// at every state transition: register, update_state, compress, rewind,
// fill, reset. default off: no cost on the normal path
static const bool kvex_isolation_debug = [] { const char * e = std::getenv("KVEX_ISOLATION_DEBUG"); return e && e[0] == '1'; }();

// T1 byte accounting: tag the copy with its class, then issue it
static inline bool kvex_counted_copy(TransferClass cls, void * dst, const void * src, size_t nb, cudaMemcpyKind kind, cudaStream_t s) {
    const TransferDir dir = kind == cudaMemcpyHostToDevice ? TransferDir::H2D
                                 : kind == cudaMemcpyDeviceToHost ? TransferDir::D2H
                                                                  : TransferDir::D2D;
    kvex::on_copy(cls, dir, (uint64_t) nb);
    return cudaMemcpyAsync(dst, src, nb, kind, s) == cudaSuccess;
}

// log a CUDA error and return the given value; the manager must not abort the host app
#define KVEX_CUDA_CHECK(expr, ret) \
    do { \
        cudaError_t err_ = (expr); \
        if (err_ != cudaSuccess) { \
            fprintf(stderr, "[KVEX] CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            return ret; \
        } \
    } while (0)

#define KVEX_NV_CHECK(expr, ret) \
    do { \
        nvcompStatus_t st_ = (expr); \
        if (st_ != nvcompSuccess) { \
            fprintf(stderr, "[KVEX] nvCOMP error %d at %s:%d\n", (int) st_, __FILE__, __LINE__); \
            return ret; \
        } \
    } while (0)

// raw pool fill: one block per chunk, copy the chunk from its pool slot to the
// contiguous buffer slice. the raw equivalent of the batched nvCOMP decompress
// (one launch, scattered inputs, contiguous outputs): srcs[i] is the source of
// chunk i, out is the start of the batch slice (chunk i lands at
// out + i*chunk_raw)
__global__ void kvex_raw_gather_kernel(const void * const * __restrict__ srcs,
                                       char * __restrict__ out, size_t chunk_raw) {
    const char * __restrict__ src = (const char *) srcs[blockIdx.x];
    char * __restrict__ dst = out + (size_t) blockIdx.x * chunk_raw;
    const size_t n16 = (chunk_raw / 16) * 16;
    for (size_t i = threadIdx.x; i * 16 < n16; i += blockDim.x) {
        ((uint4 *) dst)[i] = ((const uint4 *) src)[i];
    }
    for (size_t t = n16 + threadIdx.x; t < chunk_raw; t += blockDim.x) {
        dst[t] = src[t];
    }
}

// the device that owns a store/pool pointer: the state save/restore runs
// outside the graph, where the current device is not the layer device (same
// derivation as gather_migrate). -1 on error
static int state_dev_of(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return attr.device;
}

// validate the cell ranges of a state export/import: ascending, non-overlapping,
// within [0, n_kv). no range (n_ranges == 0) is valid (no rows to move)
static bool state_ranges_ok(const int32_t * range_from, const int32_t * range_to, int32_t n_ranges, int32_t n_kv) {
    int32_t prev_to = 0;
    for (int32_t i = 0; i < n_ranges; ++i) {
        if (range_from[i] < prev_to || range_to[i] <= range_from[i] || range_to[i] > n_kv) {
            return false;
        }
        prev_to = range_to[i];
    }
    return true;
}

} // namespace

// allocate a chunk of nb bytes from the per-device CUDA pool, cap-checked. on
// success set *out to the device pointer and bump the entry usage; on failure
// (cap or device OOM) leave *out null and flag the pool exhausted
bool kv_stream_manager::vram_alloc(device_comp & dc, entry_vram & ev, size_t nb, void * stream, void ** out) {
    *out = nullptr;
    if (dc.pool_exhausted || ev.used + nb > ev.cap) {
        return false;
    }
    if (cudaMallocFromPoolAsync(out, nb, (cudaMemPool_t) dc.mem_pool, (cudaStream_t) stream) != cudaSuccess) {
        dc.pool_exhausted = true;
        if (!dc.pool_exhausted_logged) {
            dc.pool_exhausted_logged = true;
            fprintf(stderr, "[KVEX] device %d: VRAM pool alloc failed (%zu bytes, %s): chunks route to the RAM tier until a free\n",
                    dc.dev, nb, cudaGetErrorString(cudaGetLastError()));
        }
        (void) cudaGetLastError();
        return false;
    }
    ev.used += nb;
    kvex::track_alloc(dc.dev == 0 ? AllocTier::VRAM0 : AllocTier::VRAM1, (int64_t) nb);
    return true;
}

// free a chunk of nb bytes to the per-device CUDA pool and drop the entry usage
void kv_stream_manager::vram_free(device_comp & dc, entry_vram & ev, void * ptr, size_t nb, void * stream) {
    if (!ptr) {
        return;
    }
    cudaFreeAsync(ptr, (cudaStream_t) stream);
    ev.used -= nb;
    kvex::track_alloc(dc.dev == 0 ? AllocTier::VRAM0 : AllocTier::VRAM1, -(int64_t) nb);
    dc.pool_exhausted = false; // a free made room: the pool may allocate again
    dc.pool_exhausted_logged = false;
}

// append a chunk of nb bytes at the next 16-byte-aligned pool offset, growing
// the pinned slabs as needed. a slab alloc failure shrinks the slab size (halved
// down to a floor of the chunk size / 1 MiB) and retries instead of giving up;
// return the offset, or -1 when the chunk does not fit the cap or the alloc
// fails down to the floor. a chunk must not cross a slab boundary: one that
// would cross is bumped to the next slab
int64_t kv_stream_manager::pool_append_ram(ram_pool & p, size_t nb) {
    if (p.cap == 0) {
        return -1;
    }
    if (p.slab_size == 0) {
        p.slab_size = std::min<size_t>(0x20000000, p.cap); // 512 MiB initial
    }
    uint64_t off = (p.used + 15) & ~(uint64_t) 15;
    while (!p.slabs.empty() && off + nb > p.slabs.back().off0 + p.slabs.back().size) {
        off = p.slabs.back().off0 + p.slabs.back().size;
    }
    if (off + nb > p.cap) {
        return -1;
    }
    while (p.slabs.empty() || off + nb > p.slabs.back().off0 + p.slabs.back().size) {
        size_t sz = p.slab_size;
        const size_t floor_ = std::max<size_t>(nb, 1u << 20); // at least the chunk, 1 MiB floor
        if (sz < floor_) {
            sz = floor_;
        }
        char * base = nullptr;
        for (;;) {
            if (cudaHostAlloc(&base, sz, cudaHostAllocDefault) == cudaSuccess) {
                break;
            }
            if (sz <= floor_) {
                break;
            }
            sz = std::max(sz / 2, floor_);
        }
        if (!base) {
            fprintf(stderr, "[KVEX] pinned RAM slab alloc failed (down to %zu bytes)\n", sz);
            return -1;
        }
        p.slab_size = sz;
        const uint64_t off0 = p.slabs.empty() ? 0 : p.slabs.back().off0 + p.slabs.back().size;
        p.slabs.push_back({ base, sz, off0 });
    }
    p.used = off + nb;
    kvex::track_alloc(AllocTier::RAM, (int64_t) nb);
    return (int64_t) off;
}

// resolve a RAM pool offset to a byte pointer (the slabs are not uniform: find
// the slab containing the offset by its base offset)
char * kv_stream_manager::pool_at_ram(const ram_pool & p, uint64_t off) {
    int lo = 0, hi = (int) p.slabs.size() - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (p.slabs[mid].off0 <= off) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const ram_slab & s = p.slabs[lo];
    return s.base + (off - s.off0);
}

// the pool offset just past the end of the slab containing off (for splitting a
// copy at the slab boundaries)
uint64_t kv_stream_manager::ram_slab_end(const ram_pool & p, uint64_t off) {
    int lo = 0, hi = (int) p.slabs.size() - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (p.slabs[mid].off0 <= off) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const ram_slab & s = p.slabs[lo];
    return s.off0 + s.size;
}

// dense tier-1 arena: pinned host memory with the dense pool layout (per-stream
// slices, token-major). the arena holds the tokens at or above the pool capacity,
// contiguous from bound: token t of stream s at (s*ram_ctx + t - bound)*bpt.
// grows by doubling (floor: one chunk), capped at the context size
bool kv_stream_manager::arena_ensure(layer_entry & l, const cache_entry & c, bool is_k, uint32_t bound, uint32_t n_tok) {
    const uint32_t need = n_tok - bound;   // tokens per stream the arena must hold
    if (need == 0) {
        return true;
    }
    const size_t bpt  = is_k ? c.bpt_k : c.bpt_v;
    const uint32_t floor_ = is_k ? (uint32_t) c.cblk_k : (uint32_t) c.cblk_v;
    void ** base = is_k ? &l.ram_k_base : &l.ram_v_base;
    uint32_t * ctx = is_k ? &l.ram_ctx_k : &l.ram_ctx_v;

    // called on every append: keep the arena when the capacity already covers
    // the range (otherwise it would realloc + move on every token)
    if (*ctx >= need) {
        return true;
    }

    if (c.ctx_size <= bound || need > c.ctx_size - bound) {
        fprintf(stderr, "[KVEX] RAM arena: %u tokens past the pool capacity exceed the context (%u)\n",
                need, c.ctx_size);
        return false;
    }
    uint32_t new_ctx = std::max(std::max(2u * *ctx, need), floor_);
    new_ctx = std::min(new_ctx, c.ctx_size - bound);

    const size_t nb = (size_t) c.n_stream * new_ctx * bpt;
    void * nb_base = nullptr;
    if (cudaHostAlloc(&nb_base, nb, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        fprintf(stderr, "[KVEX] RAM arena alloc failed (%zu bytes)\n", nb);
        return false;
    }
    // the per-stream slice stride changes with the capacity: remap the tokens
    // already in the arena (they stay contiguous from the same bound)
    if (*base && *ctx > 0) {
        for (uint32_t s = 0; s < (uint32_t) c.n_stream; ++s) {
            memcpy((char *) nb_base + (size_t) s * new_ctx * bpt,
                   (const char *) *base + (size_t) s * *ctx * bpt,
                   (size_t) *ctx * bpt);
        }
        kvex::track_alloc(AllocTier::RAM, -(int64_t) ((size_t) c.n_stream * *ctx * bpt));
        cudaFreeHost(*base);
    }
    kvex::track_alloc(AllocTier::RAM, (int64_t) nb);
    *base = nb_base;
    *ctx  = new_ctx;
    return true;
}

// free the arenas of the layer (shutdown): untrack the byte usage with the
// cache entry (bpt, n_stream)
void kv_stream_manager::arena_free(layer_entry & l) {
    if ((size_t) l.cache_id >= caches.size()) {
        return;
    }
    const cache_entry & c = caches[l.cache_id];
    for (int i = 0; i < 2; ++i) {
        void ** base = i == 0 ? &l.ram_k_base : &l.ram_v_base;
        uint32_t * ctx = i == 0 ? &l.ram_ctx_k : &l.ram_ctx_v;
        if (!*base || *ctx == 0) {
            continue;
        }
        const size_t bpt = i == 0 ? c.bpt_k : c.bpt_v;
        const size_t nb  = (size_t) c.n_stream * *ctx * bpt;
        kvex::track_alloc(AllocTier::RAM, -(int64_t) nb);
        cudaFreeHost(*base);
        *base = nullptr;
        *ctx  = 0;
    }
}

bool kv_stream_manager::gpu_comp_enabled(int dev) const {
    auto it = gpu_comp_ok.find(dev);
    return it == gpu_comp_ok.end() || it->second;
}

void kv_stream_manager::gpu_comp_disable(int dev) {
    gpu_comp_ok[dev] = false;
}

kv_stream_manager::~kv_stream_manager() {
    shutdown();
}

bool kv_stream_manager::init(const kv_host_params & p) {
    if (initialized) {
        return true;
    }

    if (p.block_size < 256 || p.block_size > 4096) {
        fprintf(stderr, "[KVEX] unsupported block_size %d (required range 256..4096)\n", p.block_size);
        return false;
    }

    params      = p;
    initialized = true;

    // dev-only: dump the host store on the first decode step
    dump_dir[0]   = 0;
    dump_pending  = false;
    if (const char * env = std::getenv("KVEX_DUMP_KV")) {
        snprintf(dump_dir, sizeof(dump_dir), "%s", env);
        dump_pending = true;
        fprintf(stderr, "[KVEX] KVEX_DUMP_KV set: the host store will be dumped to %s\n", dump_dir);
    }

    if (p.comp) {
        fprintf(stderr, "[KVEX] Manager initialized (block %d, LZ4 compressed KV)\n", p.block_size);
    } else if (p.mat_streams > 0) {
        fprintf(stderr, "[KVEX] Manager initialized (block %d, raw KV pool)\n", p.block_size);
    } else {
        fprintf(stderr, "[KVEX] Manager initialized (block %d)\n", p.block_size);
    }
    return true;
}

void kv_stream_manager::shutdown() {
    if (!initialized) {
        return;
    }

    // the staging is device memory: free each set on the device it was allocated on
    for (cache_entry & c : caches) {
        for (auto & entry : c.staging) {
            cudaSetDevice(entry.first);
            for (int i = 0; i < 2; ++i) {
                if (entry.second.k_q8[i]) {
                    cudaFree(entry.second.k_q8[i]);
                }
                if (entry.second.v_q8[i]) {
                    cudaFree(entry.second.v_q8[i]);
                }
                if (entry.second.k_f16[i]) {
                    cudaFree(entry.second.k_f16[i]);
                }
                if (entry.second.v_f16[i]) {
                    cudaFree(entry.second.v_f16[i]);
                }
            }
        }
        for (auto & entry : c.comp_dev) {
            cudaSetDevice(entry.first);
            // free the VRAM chunks (the default stream synchronizes with the
            // compute streams) before destroying the pool
            for (size_t idx = 0; idx < c.cs_k.size(); ++idx) {
                for (int i = 0; i < 2; ++i) {
                    entry_vram & ev = i == 0 ? entry.second.vram_k[idx] : entry.second.vram_v[idx];
                    if (ev.used == 0) {
                        continue;
                    }
                    comp_stream & cs = i == 0 ? c.cs_k[idx] : c.cs_v[idx];
                    for (size_t j = 0; j < cs.off.size(); ++j) {
                        if (cs.tier[j] == 0) {
                            cudaFreeAsync((void *) cs.off[j], (cudaStream_t) 0);
                        }
                    }
                }
            }
            if (entry.second.mem_pool) {
                cudaDeviceSynchronize();
                cudaMemPoolDestroy((cudaMemPool_t) entry.second.mem_pool);
                entry.second.mem_pool = nullptr;
            }
            if (entry.second.ram_scratch) { cudaFree(entry.second.ram_scratch); }
            if (entry.second.temp)     { cudaFree(entry.second.temp); }
            if (entry.second.d_cptrs)   { cudaFree(entry.second.d_cptrs); }
            if (entry.second.d_optrs)   { cudaFree(entry.second.d_optrs); }
            if (entry.second.d_csz)     { cudaFree(entry.second.d_csz); }
            if (entry.second.d_osz)     { cudaFree(entry.second.d_osz); }
            if (entry.second.d_asz)     { cudaFree(entry.second.d_asz); }
            if (entry.second.d_status)  { cudaFree(entry.second.d_status); }
            if (entry.second.d_comp_in) { cudaFree(entry.second.d_comp_in); }
            if (entry.second.d_comp_out) { cudaFree(entry.second.d_comp_out); }
            if (entry.second.comp_temp) { cudaFree(entry.second.comp_temp); }
            mat_free(entry.second);
        }
        for (ram_pool & p : c.ram_k) {
            for (ram_slab & slab : p.slabs) {
                if (slab.base) { cudaFreeHost(slab.base); }
            }
        }
        for (ram_pool & p : c.ram_v) {
            for (ram_slab & slab : p.slabs) {
                if (slab.base) { cudaFreeHost(slab.base); }
            }
        }
        free(c.h_comp);
        free(c.h_cptrs);
        free(c.h_optrs);
        free(c.h_csz);
        free(c.h_osz);
        free(c.h_status);
        free(c.h_raw);
    }
    for (const auto & e : anchor_events) {
        cudaEventDestroy((cudaEvent_t) e.first);
        cudaEventDestroy((cudaEvent_t) e.second);
    }
    anchor_events.clear();
    // the dense tier-1 arenas are pinned host memory: free them (untracking the
    // byte usage needs the cache entry, still alive here)
    for (auto & l : layers) {
        arena_free(l);
    }
    caches.clear();
    layers.clear();
    initialized = false;

    fprintf(stderr, "[KVEX] Manager shut down\n");
}

bool kv_stream_manager::is_initialized() const {
    return initialized;
}

int32_t kv_stream_manager::register_cache(int n_stream, int n_layer, int64_t k_stream_stride, int64_t v_stream_stride,
                                          int n_head, int n_head_kv, int head_dim,
                                          bool k_q8, bool v_q8,
                                          uint32_t ring_size, uint32_t ctx_size) {
    if (!initialized || n_stream <= 0 || n_layer <= 0 || k_stream_stride <= 0 || v_stream_stride <= 0) {
        return -1;
    }
    if (head_dim != 128 && head_dim != 256) {
        fprintf(stderr, "[KVEX] unsupported head_dim %d (the streaming kernel requires 128 or 256)\n", head_dim);
        return -1;
    }
    if (n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0) {
        fprintf(stderr, "[KVEX] invalid head counts (%d/%d)\n", n_head, n_head_kv);
        return -1;
    }
    // q8_0 quantizes in 32-element blocks, so the head_dim must be a multiple of 32
    if ((k_q8 || v_q8) && head_dim % 32 != 0) {
        fprintf(stderr, "[KVEX] q8_0 KV requires a head_dim that is a multiple of 32 (got %d)\n", head_dim);
        return -1;
    }

    cache_entry c;
    c.n_stream        = n_stream;
    c.n_layer         = n_layer;
    c.k_stream_stride = k_stream_stride;
    c.v_stream_stride = v_stream_stride;
    c.n_head          = n_head;
    c.n_head_kv       = n_head_kv;
    c.head_dim        = head_dim;
    c.k_q8            = k_q8;
    c.v_q8            = v_q8;
    c.ring_size       = ring_size;
    c.ctx_size        = ctx_size;
    c.s0              = 0;
    c.ns              = 0;
    c.n_kv.resize(n_stream, 0);

    const size_t elems = (size_t) n_head_kv * (size_t) head_dim;
    c.bpt_k = k_q8 ? elems / 32 * 34 : elems * 2;
    c.bpt_v = v_q8 ? elems / 32 * 34 : elems * 2;

    if (ring_size > 0) {
        // the ring stride must be exactly the ring tokens
        if ((uint32_t)(k_stream_stride / c.bpt_k) != ring_size || (uint32_t)(v_stream_stride / c.bpt_v) != ring_size) {
            fprintf(stderr, "[KVEX] ring_size %u does not match the store stride\n", ring_size);
            return -1;
        }
    }

    if (pool_mode()) {
        // chunk size: the largest divisor of the FA block size that keeps one
        // chunk at or below 64 KiB, so the chunk boundaries stay aligned with
        // the FA block boundaries
        auto pick_cblk = [&](size_t bpt) -> int {
            const int limit = (int) (65536 / bpt);
            for (int d = params.block_size; d >= 1; --d) {
                if (params.block_size % d == 0 && d <= limit) {
                    return d;
                }
            }
            return 1;
        };
        c.cblk_k = pick_cblk(c.bpt_k);
        c.cblk_v = pick_cblk(c.bpt_v);
        c.chunk_raw_k   = (size_t) c.cblk_k * c.bpt_k;
        c.chunk_raw_v   = (size_t) c.cblk_v * c.bpt_v;
        // raw mode: the chunk is the raw store bytes, no compression bound
        c.chunk_bound_k = params.comp ? (size_t) LZ4_compressBound((int) c.chunk_raw_k) : c.chunk_raw_k;
        c.chunk_bound_v = params.comp ? (size_t) LZ4_compressBound((int) c.chunk_raw_v) : c.chunk_raw_v;
        c.max_chunks    = std::max(params.block_size / c.cblk_k, params.block_size / c.cblk_v);
        c.cs_k.resize((size_t) n_layer * n_stream);
        c.cs_v.resize((size_t) n_layer * n_stream);

        // worst case per (layer, stream, tensor) over the full ctx:
        // incompressible chunks + the 16-byte alignment padding between chunks
        // the ring store stride holds only the ring tokens, so the worst case
        // comes from the context size
        const size_t n_max = c.ring_size > 0 ? (size_t) c.ctx_size : (size_t) k_stream_stride / c.bpt_k;
        c.worst_k = n_max * ((c.chunk_bound_k + c.cblk_k + 15) / c.cblk_k);
        c.worst_v = n_max * ((c.chunk_bound_v + c.cblk_v + 15) / c.cblk_v);
        // VRAM budget: > 0 caps the per-entry VRAM pool to the budget split
        // evenly over the entries; 0 (default) = no cap, the pool grows on
        // demand via cudaMalloc and routes a chunk to the pinned RAM pool when
        // a cudaMalloc fails (no free-VRAM query, no reserve)
        if (params.comp_vram_mib > 0.0) {
            size_t share = (size_t) (params.comp_vram_mib * 1048576.0) / (2 * (size_t) n_layer * (size_t) n_stream);
            c.vram_k = std::min(c.worst_k, share);
            c.vram_v = std::min(c.worst_v, share);
        } else {
            c.vram_k = SIZE_MAX;
            c.vram_v = SIZE_MAX;
        }

        // h_comp: the D2H destination of a chunk degraded to the RAM tier
        // (compressed bytes when comp, the raw chunk otherwise); h_raw: the D2H
        // of a ring chunk for the RAM-tier path. the nvCOMP host arrays are only
        // for the compressed mode
        c.h_comp   = (char *)    malloc(std::max(c.chunk_bound_k, c.chunk_bound_v));
        c.h_raw    = (char *)    malloc(std::max(c.chunk_raw_k, c.chunk_raw_v));
        if (params.comp) {
            c.h_cptrs  = (void **)   malloc(c.max_chunks * sizeof(void *));
            c.h_optrs  = (void **)   malloc(c.max_chunks * sizeof(void *));
            c.h_csz    = (size_t *)  malloc(c.max_chunks * sizeof(size_t));
            c.h_osz    = (size_t *)  malloc(c.max_chunks * sizeof(size_t));
            c.h_status = (uint32_t *) malloc(c.max_chunks * sizeof(uint32_t));
        }
        if (!c.h_comp || !c.h_raw ||
            (params.comp && (!c.h_cptrs || !c.h_optrs || !c.h_csz || !c.h_osz || !c.h_status))) {
            fprintf(stderr, "[KVEX] comp scratch alloc failed\n");
            free(c.h_comp);
            free(c.h_cptrs);
            free(c.h_optrs);
            free(c.h_csz);
            free(c.h_osz);
            free(c.h_status);
            free(c.h_raw);
            return -1;
        }
    }

    caches.push_back(std::move(c));
    return (int32_t) caches.size() - 1;
}

int32_t kv_stream_manager::register_layer(const void * k, const void * v, int32_t cache_id) {
    if (!initialized || !k || !v || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return -1;
    }

    // the layer index within its cache; shared layers (same k/v) each get their
    // own index, their compressed state is identical
    int lidx = 0;
    for (const auto & le : layers) {
        if (le.cache_id == cache_id) {
            ++lidx;
        }
    }
    layers.push_back(layer_entry{k, v, cache_id, lidx});
    // keep the reverse map: the rewind resolves the dense pool of a (cache,
    // layer) to skip the per-chunk free of the pool-resident chunks
    auto & ch = caches[cache_id].layer_handles;
    if ((size_t) lidx >= ch.size()) {
        ch.resize(lidx + 1, -1);
    }
    ch[lidx] = (int32_t) layers.size() - 1;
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

bool kv_stream_manager::is_ring(int32_t handle) const {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return false;
    }
    const layer_entry & le = layers[handle];
    if ((size_t) le.cache_id >= caches.size()) {
        return false;
    }
    return caches[le.cache_id].ring_size > 0;
}

void kv_stream_manager::update_state(int32_t cache_id, int s0, const int * n_kv_per_stream, int n_stream) {
    if (!initialized || !n_kv_per_stream || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return;
    }

    cache_entry & c = caches[cache_id];
    if (s0 < 0 || n_stream <= 0 || s0 + n_stream > c.n_stream) {
        return;
    }

    c.s0 = s0;
    c.ns = n_stream;
    for (int s = 0; s < n_stream; ++s) {
        c.n_kv[s0 + s] = n_kv_per_stream[s];
    }
    if (kvex_isolation_debug) {
        fprintf(stderr, "[KVEX][ISO] update_state cache=%d s0=%d ns=%d n_kv:",
                cache_id, s0, n_stream);
        for (int s = 0; s < n_stream; ++s) {
            fprintf(stderr, " s%d=%d", s0 + s, c.n_kv[s0 + s]);
        }
        fprintf(stderr, " ctx=%u\n", c.ctx_size);
    }
}

void kv_stream_manager::reset(int32_t cache_id) {
    if (!initialized || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return;
    }
    cache_entry & c = caches[cache_id];
    if (kvex_isolation_debug) {
        fprintf(stderr, "[KVEX][ISO] reset cache=%d n_stream=%d n_layer=%d: invalidating all streams\n",
                cache_id, c.n_stream, c.n_layer);
        // state BEFORE the invalidation: what the reset destroys
        for (int l = 0; l < c.n_layer; ++l) {
            for (int s = 0; s < c.n_stream; ++s) {
                const size_t idx = (size_t) l * c.n_stream + s;
                const comp_stream & csk = c.cs_k[idx];
                const comp_stream & csv = c.cs_v[idx];
                fprintf(stderr, "[KVEX][ISO] reset-pre cache=%d l%d s%d: K(ch=%d seen=%d ncomp=%zu) V(ch=%d seen=%d ncomp=%zu) arena K=%u V=%u ram_used K=%llu V=%llu\n",
                        cache_id, l, s,
                        csk.n_compressed, csk.n_seen, csk.off.size(),
                        csv.n_compressed, csv.n_seen, csv.off.size(),
                        csk.arena_upto, csv.arena_upto,
                        (unsigned long long) (idx < c.ram_k.size() ? c.ram_k[idx].used : 0),
                        (unsigned long long) (idx < c.ram_v.size() ? c.ram_v[idx].used : 0));
            }
        }
    }
    // the store data was rewritten (cache clear, seq removal from position 0):
    // every compressed chunk is stale. free the VRAM chunks on the device that
    // holds them (the entry usage is non-zero on that device only, stable
    // per-layer placement assumed); the free is on the default stream, which
    // synchronizes with the compute streams, and reset runs at a cache boundary
    int cur_dev = -1;
    (void) cudaGetDevice(&cur_dev);
    for (auto & e : c.comp_dev) {
        cudaSetDevice(e.first);
        for (size_t idx = 0; idx < c.cs_k.size(); ++idx) {
            for (int i = 0; i < 2; ++i) {
                entry_vram & ev = i == 0 ? e.second.vram_k[idx] : e.second.vram_v[idx];
                if (ev.used == 0) {
                    continue;
                }
                comp_stream & cs = i == 0 ? c.cs_k[idx] : c.cs_v[idx];
                for (size_t j = 0; j < cs.off.size(); ++j) {
                    if (cs.tier[j] == 0) {
                        cudaFreeAsync((void *) cs.off[j], (cudaStream_t) 0);
                    }
                }
                ev.used = 0;
            }
        }
        e.second.pool_exhausted = false;
        e.second.pool_exhausted_logged = false;
    }
    if (cur_dev >= 0) {
        cudaSetDevice(cur_dev);
    }
    for (size_t idx = 0; idx < c.cs_k.size(); ++idx) {
        for (int i = 0; i < 2; ++i) {
            comp_stream & cs = i == 0 ? c.cs_k[idx] : c.cs_v[idx];
            cs.off.clear();
            cs.n_comp.clear();
            cs.tier.clear();
            cs.n_compressed = 0;
            cs.n_seen = -1;
            cs.mat_dirty = true;
            cs.arena_upto = 0;   // the dense arenas stay allocated, reused from the bound
        }
    }
    // the RAM slabs stay allocated, reused from offset 0
    for (size_t i = 0; i < c.ram_k.size(); ++i) {
        c.ram_k[i].used = 0;
        c.ram_v[i].used = 0;
    }
    if (kvex_isolation_debug) {
        fprintf(stderr, "[KVEX][ISO] reset-post cache=%d: all %d streams invalidated (n_compressed=0, n_seen=-1, chunks freed)\n",
                cache_id, c.n_stream);
    }
}

void kv_stream_manager::comp_rewind(cache_entry & c, int dev, int lidx, int s_abs, int n_kv_new, void * stream) {
    const int idx = lidx * c.n_stream + s_abs;
    if (kvex_isolation_debug) {
        fprintf(stderr, "[KVEX][ISO] rewind l%d s%d: n_kv_new=%d n_compressed=%d seen=%d dev=%d\n",
                lidx, s_abs, n_kv_new, c.cs_k[idx].n_compressed, c.cs_k[idx].n_seen, dev);
    }
    auto dc_it = c.comp_dev.find(dev);
    // dense pool (gather-FA): the chunks are at their fixed offsets in the
    // pool, no per-chunk free
    const layer_entry * le = nullptr;
    if (lidx < (int) c.layer_handles.size() && c.layer_handles[lidx] >= 0 &&
        (size_t) c.layer_handles[lidx] < layers.size()) {
        le = &layers[c.layer_handles[lidx]];
    }
    const bool dense_k = le && le->k_gather_base;
    const bool dense_v = le && le->v_gather_base;
    for (int i = 0; i < 2; ++i) {
        comp_stream & cs = i == 0 ? c.cs_k[idx] : c.cs_v[idx];
        const int cblk = i == 0 ? c.cblk_k : c.cblk_v;
        // a truncation rewrites only the tail of the store (spec rollback), so
        // the chunks of the kept prefix are still valid and stay in their pool;
        // drop only the rest
        const int n_keep    = (n_kv_new / cblk) * cblk;
        const size_t n_keep_ch = (size_t) (n_keep / cblk);
        if (cs.off.size() > n_keep_ch) {
            if (kvex_write_log) {
                // spec rollback: the chunks past the truncation are dropped, the
                // re-append will rewrite that region (the immutability audit
                // exception (b) of the investigation)
                fprintf(stderr, "[KVEX] wlog rewind %c l%d s%d n_kv_new=%d keep=%d dropped=%zu\n",
                        i == 0 ? 'K' : 'V', lidx, s_abs, n_kv_new, n_keep, cs.off.size() - n_keep_ch);
            }
            // free the dropped VRAM chunks (the tail) to the pool, stream-ordered
            // so the free lands after the last kernel that read them
            entry_vram * ev = nullptr;
            if (dc_it != c.comp_dev.end()) {
                ev = i == 0 ? &dc_it->second.vram_k[idx] : &dc_it->second.vram_v[idx];
            }
            if (ev && (i == 0 ? !dense_k : !dense_v)) {
                for (size_t j = n_keep_ch; j < cs.off.size(); ++j) {
                    if (cs.tier[j] == 0) {
                        vram_free(dc_it->second, *ev, (void *) cs.off[j], cs.n_comp[j], stream);
                    }
                }
            }
            cs.off.resize(n_keep_ch);
            cs.n_comp.resize(n_keep_ch);
            cs.tier.resize(n_keep_ch);
        }
        // dense tier 1: the arena tokens past the truncation are dropped
        // logically (the pinned memory stays, reused from the bound). the comp
        // path recomputes the slab usage instead: its RAM chunks are appended
        // in order, so the last kept one holds the write position of the next
        // (dense chunks hold pool/arena pointers, not slab offsets)
        if (i == 0 ? dense_k : dense_v) {
            const uint32_t bound = i == 0 ? le->pool_ctx_k : le->pool_ctx_v;
            const uint32_t keep  = n_kv_new > (int) bound ? (uint32_t) (n_kv_new - bound) : 0u;
            cs.arena_upto = std::min(cs.arena_upto, keep);
        } else {
            uint64_t used_r = 0;
            for (size_t j = 0; j < n_keep_ch; ++j) {
                if (cs.tier[j] == 1) {
                    used_r = cs.off[j] + cs.n_comp[j];
                }
            }
            if (idx < (int) c.ram_k.size()) {
                (i == 0 ? c.ram_k[idx] : c.ram_v[idx]).used = used_r;
            }
        }
        cs.n_compressed = n_keep;
        cs.n_seen = n_kv_new;
        cs.mat_dirty = true;
    }
}

bool kv_stream_manager::comp_dev_ensure(cache_entry & c, int dev, void * stream) {
    if (c.comp_dev.find(dev) != c.comp_dev.end()) {
        return true;
    }
    cudaStream_t s = (cudaStream_t) stream;

    const int n_entry = c.n_layer * c.n_stream;

    // the RAM pools are pinned host memory shared by all devices: create them
    // once per cache (empty, grown on demand, no cap: the VRAM tier grows via
    // the per-device CUDA pool and routes a chunk here when it fails, so
    // together they hold the whole KV without a token drop)
    if (c.ram_k.empty()) {
        c.ram_k.resize(n_entry);
        c.ram_v.resize(n_entry);
        for (int i = 0; i < n_entry; ++i) {
            c.ram_k[i].cap = SIZE_MAX;
            c.ram_v[i].cap = SIZE_MAX;
        }
    }

    device_comp dc;
    dc.dev        = dev;
    dc.max_chunks = c.max_chunks;
    dc.vram_k.resize(n_entry);
    dc.vram_v.resize(n_entry);
    for (int i = 0; i < n_entry; ++i) {
        dc.vram_k[i].cap = c.vram_k;
        dc.vram_v[i].cap = c.vram_v;
    }

    auto dc_fail = [&]() {
        mat_free(dc);
        if (dc.mem_pool) {
            cudaMemPoolDestroy((cudaMemPool_t) dc.mem_pool);
            dc.mem_pool = nullptr;
        }
        if (dc.ram_scratch) { cudaFree(dc.ram_scratch); }
        if (dc.temp)     { cudaFree(dc.temp); }
        if (dc.d_cptrs)  { cudaFree(dc.d_cptrs); }
        if (dc.d_optrs)  { cudaFree(dc.d_optrs); }
        if (dc.d_csz)    { cudaFree(dc.d_csz); }
        if (dc.d_osz)    { cudaFree(dc.d_osz); }
        if (dc.d_asz)    { cudaFree(dc.d_asz); }
        if (dc.d_status) { cudaFree(dc.d_status); }
        if (dc.d_comp_in)  { cudaFree(dc.d_comp_in); }
        if (dc.d_comp_out) { cudaFree(dc.d_comp_out); }
        if (dc.comp_temp)  { cudaFree(dc.comp_temp); }
        return false;
    };

    // one CUDA memory pool for the device: the VRAM-tier chunks of all the
    // entries are allocated from it. hold the freed memory (release threshold
    // infinity) so a rewind free is reused by the next chunk, not released to
    // the OS
    {
        cudaMemPoolProps props = {};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = dev;
        if (cudaMemPoolCreate((cudaMemPool_t *) &dc.mem_pool, &props) != cudaSuccess) {
            fprintf(stderr, "[KVEX] CUDA memory pool create failed on device %d (err %s)\n",
                    dev, cudaGetErrorString(cudaGetLastError()));
            dc.mem_pool = nullptr;
            return dc_fail();
        }
        uint64_t thresh = UINT64_MAX;
        (void) cudaMemPoolSetAttribute((cudaMemPool_t) dc.mem_pool, cudaMemPoolAttrReleaseThreshold, &thresh);
    }

    const size_t max_chunk_raw = std::max(c.chunk_raw_k, c.chunk_raw_v);

    // the nvCOMP workspaces are only for the compressed mode. the custom
    // streaming path scratch (ram_scratch) is included: raw mode has no custom
    // path
    if (params.comp) {
        // device scratch for the H2D of the RAM-tier chunks of one FA block:
        // the worst case is a full block of incompressible chunks (+16 per
        // chunk for the 16-byte alignment padding between chunks in the RAM
        // pool)
        dc.ram_scratch_bytes = (size_t) dc.max_chunks * (std::max(c.chunk_bound_k, c.chunk_bound_v) + 16);
        if (cudaMalloc(&dc.ram_scratch, dc.ram_scratch_bytes) != cudaSuccess) {
            fprintf(stderr, "[KVEX] RAM-tier scratch alloc failed (%zu bytes)\n", dc.ram_scratch_bytes);
            return dc_fail();
        }

        // nvCOMP decompress workspace for the max chunks of one FA block
        const nvcompBatchedLZ4DecompressOpts_t opts = nvcompBatchedLZ4DecompressDefaultOpts;
        KVEX_NV_CHECK(nvcompBatchedLZ4DecompressGetTempSize(dc.max_chunks, max_chunk_raw, opts,
                                                            &dc.temp_bytes, dc.max_chunks * max_chunk_raw, s), dc_fail());
        if (dc.temp_bytes > 0 && cudaMalloc(&dc.temp, dc.temp_bytes) != cudaSuccess) {
            fprintf(stderr, "[KVEX] nvCOMP temp alloc failed\n");
            return dc_fail();
        }
        if (cudaMalloc(&dc.d_cptrs,  dc.max_chunks * sizeof(void *))  != cudaSuccess ||
            cudaMalloc(&dc.d_optrs,  dc.max_chunks * sizeof(void *))  != cudaSuccess ||
            cudaMalloc(&dc.d_csz,    dc.max_chunks * sizeof(size_t))  != cudaSuccess ||
            cudaMalloc(&dc.d_osz,    dc.max_chunks * sizeof(size_t))  != cudaSuccess ||
            cudaMalloc(&dc.d_asz,    dc.max_chunks * sizeof(size_t))  != cudaSuccess ||
            cudaMalloc(&dc.d_status, dc.max_chunks * sizeof(nvcompStatus_t)) != cudaSuccess) {
            fprintf(stderr, "[KVEX] nvCOMP scratch alloc failed\n");
            return dc_fail();
        }
    }

    // staging of the raw chunks of one FA block: the compress input when
    // compressed, the raw chunk staging in raw mode
    dc.comp_in_bytes = (size_t) dc.max_chunks * max_chunk_raw;
    if (cudaMalloc(&dc.d_comp_in, dc.comp_in_bytes) != cudaSuccess) {
        fprintf(stderr, "[KVEX] chunk staging alloc failed (%zu bytes)\n", dc.comp_in_bytes);
        return dc_fail();
    }
    if (params.comp) {
        // nvCOMP compress workspace for the VRAM-tier chunks of one FA block:
        // the raw chunks are H2D'd to d_comp_in, compressed on the GPU into
        // the d_comp_out scratch, and the actual sizes are appended to the
        // pool (the RAM-tier chunks are compressed on the CPU instead)
        const nvcompBatchedLZ4CompressOpts_t copts = nvcompBatchedLZ4CompressDefaultOpts;
        KVEX_NV_CHECK(nvcompBatchedLZ4CompressGetMaxOutputChunkSize(max_chunk_raw, copts, &dc.comp_max_out), dc_fail());
        dc.comp_max_out  = (dc.comp_max_out + 15) & ~(size_t) 15; // 16-byte aligned scratch slots
        dc.comp_out_bytes = (size_t) dc.max_chunks * dc.comp_max_out;
        if (cudaMalloc(&dc.d_comp_out, dc.comp_out_bytes) != cudaSuccess) {
            fprintf(stderr, "[KVEX] compress scratch alloc failed (%zu bytes)\n", dc.comp_out_bytes);
            return dc_fail();
        }
        KVEX_NV_CHECK(nvcompBatchedLZ4CompressGetTempSize(dc.max_chunks, max_chunk_raw, copts,
                                                          &dc.comp_temp_bytes, dc.max_chunks * max_chunk_raw, s), dc_fail());
        if (dc.comp_temp_bytes > 0 && cudaMalloc(&dc.comp_temp, dc.comp_temp_bytes) != cudaSuccess) {
            fprintf(stderr, "[KVEX] nvCOMP compress temp alloc failed\n");
            return dc_fail();
        }
    }

    c.comp_dev.emplace(dev, std::move(dc));
    if (c.vram_k == SIZE_MAX) {
        fprintf(stderr, "[KVEX] %s KV pool on device %d: no VRAM cap (CUDA pool, RAM on overflow) per (layer, stream, tensor) K/V, chunk %d/%d tokens (allocated on demand)\n",
                params.comp ? "compressed" : "raw", dev, c.cblk_k, c.cblk_v);
    } else {
        fprintf(stderr, "[KVEX] %s KV pool on device %d: VRAM cap %zu/%zu B per (layer, stream, tensor) K/V, RAM on overflow, chunk %d/%d tokens (allocated on demand)\n",
                params.comp ? "compressed" : "raw", dev, c.vram_k, c.vram_v, c.cblk_k, c.cblk_v);
    }
    {
        // the headroom left for the on-demand pool growth (the weights and the
        // per-stream stores are already allocated here)
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            fprintf(stderr, "[KVEX] device %d: %zu MiB free of %zu MiB total (n_stream=%d, ring_size=%u)\n",
                    dev, free_bytes / 1048576, total_bytes / 1048576, c.n_stream, c.ring_size);
        }
    }
    return true;
}

bool kv_stream_manager::comp_stream_compress(cache_entry & c, device_comp & dc, int dev, const char * h_base, comp_stream & cs,
                                             int cblk, size_t bpt, size_t chunk_raw, size_t chunk_bound,
                                             entry_vram & ev, ram_pool & pool_ram,
                                             const char * dense_base, uint32_t pool_ctx, int s_abs,
                                             const char * arena_base, uint32_t arena_ctx,
                                             int n_kv_new, void * stream,
                                             int dbg_lidx, char dbg_kv) {
    const int n_full = n_kv_new > cs.n_compressed ? (n_kv_new - cs.n_compressed) / cblk : 0;
    if (n_full <= 0) {
        return true;
    }

    cudaStream_t s = (cudaStream_t) stream;
    // wait for the GPU set_rows writes of these tokens to land in the store
    KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);

    const char * src = h_base + (size_t) cs.n_compressed * bpt;

    // ring: the store is the device ring (circular). copy n_tok tokens starting
    // at logical position p0 to a destination, handling the ring wrap (up to 2
    // segments); used for the D2D to the compress scratch and the D2H to h_raw
    const bool   is_ring = c.ring_size > 0;
    const int    ring_sz = c.ring_size;
    const int    n_comp0 = cs.n_compressed;
    auto ring_copy = [&](const char * ring, void * dst, int p0, int n_tok, cudaMemcpyKind kind, TransferClass cls) -> bool {
        const int phys0 = p0 % ring_sz;
        const int first = std::min(n_tok, ring_sz - phys0);
        if (!kvex_counted_copy(cls, dst, ring + (size_t) phys0 * bpt, (size_t) first * bpt, kind, s)) {
            return false;
        }
        if (first < n_tok) {
            const int second = n_tok - first;
            if (!kvex_counted_copy(cls, (char *) dst + (size_t) first * bpt, ring, (size_t) second * bpt, kind, s)) {
                return false;
            }
        }
        return true;
    };

    // dense pool (gather-FA): the chunks land at their fixed offsets in the
    // pool (token t of stream s at (s*pool_ctx + t)*bpt); the chunks at or
    // above the pool capacity go to the RAM arena instead (token t at
    // (s*arena_ctx + t - pool_ctx)*bpt), a one-shot D2H append per chunk
    if (dense_base) {
        const int c0 = n_comp0 / cblk;
        for (int j = 0; j < n_full; ++j) {
            const int tok0 = (c0 + j) * cblk;
            if (tok0 < (int) pool_ctx && tok0 + cblk > (int) pool_ctx) {
                // unreachable while the capacity is chunk-aligned: fail loud
                fprintf(stderr, "[KVEX] dense chunk %d straddles the pool capacity %u\n", c0 + j, pool_ctx);
                return false;
            }
            const char * dst;
            uint8_t tier;
            if (arena_base && tok0 >= (int) pool_ctx) {
                dst  = arena_base + ((size_t) s_abs * arena_ctx + (size_t) (tok0 - pool_ctx)) * bpt;
                tier = 1;
            } else {
                dst  = dense_base + ((size_t) s_abs * (size_t) pool_ctx + (size_t) tok0) * bpt;
                tier = 0;
            }
            bool ok;
            if (is_ring) {
                ok = ring_copy(h_base, (void *) dst, tok0, cblk,
                               tier == 0 ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost,
                               tier == 0 ? TransferClass::KV_POOL : TransferClass::KV_APPEND);
            } else if (tier == 0) {
                ok = kvex_counted_copy(TransferClass::KV_POOL, (void *) dst, src + (size_t) j * chunk_raw, chunk_raw, cudaMemcpyHostToDevice, s);
            } else {
                // host store (pinned): the arena append is host-to-host, no PCIe
                memcpy((void *) dst, src + (size_t) j * chunk_raw, chunk_raw);
                ok = true;
            }
            if (!ok) {
                fprintf(stderr, "[KVEX] dense pool write failed (chunk %d)\n", c0 + j);
                return false;
            }
            cs.off.push_back((uint64_t) (uintptr_t) dst);
            cs.n_comp.push_back((uint32_t) chunk_raw);
            cs.tier.push_back(tier);
            if (kvex_write_log) {
                // one line per dense chunk write: the address-uniqueness audit
                // of the immutability investigation (each chunk written once)
                fprintf(stderr, "[KVEX] wlog append %c l%d s%d ch%d tok0=%d tier=%d pool_ctx=%u dst=%p bytes=%zu\n",
                        dbg_kv, dbg_lidx, s_abs, c0 + j, tok0, tier, pool_ctx, (void *) dst, (size_t) chunk_raw);
            }
            if (tier == 1) {
                cs.arena_upto = std::max(cs.arena_upto, (uint32_t) (tok0 + cblk - (int) pool_ctx));
            }
        }
        cs.n_compressed += n_full * cblk;
        cs.mat_dirty = true;
        return true;
    }

    // device-matched compression: the chunks that fit the VRAM pool are
    // compressed on the GPU (nvCOMP), the rest on the CPU (LZ4). the tier is
    // decided before compressing, probing the pool with the worst-case chunk
    // size, so it is a VRAM prefix and a RAM suffix. raw mode (the mat pool
    // without compression) stores the raw chunks, same probe and tiering
    const bool raw = !params.comp;
    size_t max_out = raw ? chunk_raw : 0;
    if (!raw) {
        const nvcompBatchedLZ4CompressOpts_t opts = nvcompBatchedLZ4CompressDefaultOpts;
        KVEX_NV_CHECK(nvcompBatchedLZ4CompressGetMaxOutputChunkSize(chunk_raw, opts, &max_out), false);
    }

    // probe with the worst-case chunk size: the pool allocates each chunk
    // exactly (no slab granularity), so the probe is just the worst-case byte
    // sum. the cap and the exhaustion are enforced exactly in vram_alloc; this
    // only decides how many chunks to compress on the GPU
    uint64_t probe = ev.used;
    int n_vram = 0;
    while (n_vram < n_full && !dc.pool_exhausted && ev.cap != 0 && probe + max_out <= ev.cap) {
        probe += max_out;
        ++n_vram;
    }
    // the GPU compression of this device is disabled (an nvCOMP call failed):
    // compress everything on the CPU
    if (!raw && !gpu_comp_enabled(dev)) {
        n_vram = 0;
    }

    // VRAM prefix: get the raw chunks into d_comp_in (H2D from the host store,
    // or D2D from the device ring). compressed mode batch-compresses them on
    // the GPU into the scratch, then appends the actual sizes to the pool (no
    // gap); raw mode appends the staged chunks as is
    int n_cpu0 = n_vram;
    for (int base = 0; base < n_vram; base += dc.max_chunks) {
        const int m = std::min(dc.max_chunks, n_vram - base);
        if (is_ring) {
            // the ring is circular: copy each chunk, handling the wrap
            for (int j = 0; j < m; ++j) {
                const int p0 = n_comp0 + (base + j) * cblk;
                if (!ring_copy(h_base, (char *) dc.d_comp_in + (size_t) j * chunk_raw, p0, cblk, cudaMemcpyDeviceToDevice, TransferClass::KV_POOL)) {
                    fprintf(stderr, "[KVEX] D2D of the ring chunk failed (chunk %d)\n", base + j);
                    return false;
                }
            }
        } else {
            const char * rawp = src + (size_t) base * chunk_raw;
            if (!kvex_counted_copy(TransferClass::KV_POOL, dc.d_comp_in, rawp, (size_t) m * chunk_raw, cudaMemcpyHostToDevice, s)) {
                fprintf(stderr, "[KVEX] H2D of the raw chunks failed (nb %zu, err %s)\n",
                        (size_t) m * chunk_raw, cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        }
        if (!raw) {
            const nvcompBatchedLZ4CompressOpts_t opts = nvcompBatchedLZ4CompressDefaultOpts;
            for (int j = 0; j < m; ++j) {
                c.h_cptrs[j] = (char *) dc.d_comp_in + (size_t) j * chunk_raw;
                c.h_csz[j]   = chunk_raw;
                c.h_optrs[j] = (char *) dc.d_comp_out + (size_t) j * dc.comp_max_out;
            }
            if (!kvex_counted_copy(TransferClass::METADATA, dc.d_cptrs, c.h_cptrs, (size_t) m * sizeof(void *), cudaMemcpyHostToDevice, s) ||
                !kvex_counted_copy(TransferClass::METADATA, dc.d_csz,   c.h_csz,   (size_t) m * sizeof(size_t), cudaMemcpyHostToDevice, s) ||
                !kvex_counted_copy(TransferClass::METADATA, dc.d_optrs, c.h_optrs, (size_t) m * sizeof(void *), cudaMemcpyHostToDevice, s)) {
                fprintf(stderr, "[KVEX] H2D of the compress arrays failed\n");
                return false;
            }
            const nvcompStatus_t st = nvcompBatchedLZ4CompressAsync(dc.d_cptrs, dc.d_csz, chunk_raw, (size_t) m,
                                                                    dc.comp_temp, dc.comp_temp_bytes,
                                                                    dc.d_optrs, dc.d_osz, opts,
                                                                    (nvcompStatus_t *) dc.d_status, s);
            if (st != nvcompSuccess) {
                // nvCOMP failed: the device is in OOM or left a sticky CUDA error.
                // disable the GPU compression of the device (the chunks are then
                // done on the CPU), clear the sticky error so the decompression
                // path keeps working, and compress this batch and the rest on
                // the CPU
                gpu_comp_disable(dev);
                (void) cudaGetLastError();
                KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
                fprintf(stderr, "[KVEX] GPU LZ4 compress failed (nvCOMP status %d) on device %d: falling back to the CPU\n",
                        (int) st, dev);
                n_cpu0 = base;
                break;
            }
            // the sizes and the statuses land on the device: read them back
            if (!kvex_counted_copy(TransferClass::METADATA, c.h_osz, dc.d_osz, (size_t) m * sizeof(size_t), cudaMemcpyDeviceToHost, s) ||
                !kvex_counted_copy(TransferClass::METADATA, c.h_status, dc.d_status, m * sizeof(uint32_t), cudaMemcpyDeviceToHost, s)) {
                fprintf(stderr, "[KVEX] D2H of the compress results failed\n");
                return false;
            }
            KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
            for (int j = 0; j < m; ++j) {
                if (c.h_status[j] != (uint32_t) nvcompSuccess) {
                    fprintf(stderr, "[KVEX] GPU LZ4 compression failed (chunk %d, status %d)\n", base + j, (int) c.h_status[j]);
                    return false;
                }
            }
        }
        for (int j = 0; j < m; ++j) {
            // raw: the staged chunk as is; compressed: the GPU output size
            const size_t nb   = raw ? chunk_raw : c.h_osz[j];
            const char * csrc = raw ? (char *) dc.d_comp_in + (size_t) j * chunk_raw
                                    : (char *) dc.d_comp_out + (size_t) j * dc.comp_max_out;
            void * ptr = nullptr;
            uint64_t off = 0;
            uint8_t tier = 0;
            if (vram_alloc(dc, ev, nb, stream, &ptr)) {
                off = (uint64_t) (uintptr_t) ptr;
                if (!kvex_counted_copy(TransferClass::KV_POOL, ptr, csrc, nb, cudaMemcpyDeviceToDevice, s)) {
                    fprintf(stderr, "[KVEX] D2D of the pool chunk failed (nb %zu, err %s)\n",
                            nb, cudaGetErrorString(cudaGetLastError()));
                    vram_free(dc, ev, ptr, nb, stream);
                    return false;
                }
            } else {
                // the pool is full or OOM: degrade the chunk to the RAM tier
                // (copy the chunk bytes back to the host)
                if (!kvex_counted_copy(TransferClass::KV_POOL, c.h_comp, csrc, nb, cudaMemcpyDeviceToHost, s)) {
                    fprintf(stderr, "[KVEX] D2H of the pool chunk failed\n");
                    return false;
                }
                KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
                const int64_t o = pool_append_ram(pool_ram, nb);
                if (o < 0) {
                    fprintf(stderr, "[KVEX] KV pools full (%llu B VRAM, %llu B RAM) - free VRAM/RAM or lower -c\n",
                            (unsigned long long) ev.used, (unsigned long long) pool_ram.used);
                    return false;
                }
                memcpy(pool_at_ram(pool_ram, (uint64_t) o), c.h_comp, nb);
                off = (uint64_t) o;
                tier = 1;
            }
            cs.off.push_back(off);
            cs.n_comp.push_back((uint32_t) nb);
            cs.tier.push_back(tier);
            cs.n_compressed += cblk;
        }
    }

    // RAM suffix: compressed mode compresses the remaining chunks on the CPU
    // (n_cpu0 = n_vram, or the batch where the GPU compression failed); raw mode
    // copies the raw chunks. for the ring, D2H the raw chunk to h_raw first
    // (the CPU reads host memory)
    for (int i = n_cpu0; i < n_full; ++i) {
        const char * lsrc = src + (size_t) i * chunk_raw;
        if (is_ring) {
            const int p0 = n_comp0 + i * cblk;
            if (!ring_copy(h_base, c.h_raw, p0, cblk, cudaMemcpyDeviceToHost, TransferClass::KV_POOL)) {
                fprintf(stderr, "[KVEX] D2H of the ring chunk failed (chunk %d)\n", i);
                return false;
            }
            KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
            lsrc = c.h_raw;
        }
        size_t nb;
        if (raw) {
            nb = chunk_raw;
        } else {
            const int n = LZ4_compress_default(lsrc, c.h_comp, (int) chunk_raw, (int) chunk_bound);
            if (n <= 0) {
                fprintf(stderr, "[KVEX] LZ4 compression failed (chunk of %zu bytes)\n", chunk_raw);
                return false;
            }
            nb = (size_t) n;
        }
        int64_t off = pool_append_ram(pool_ram, nb);
        if (off < 0) {
            fprintf(stderr, "[KVEX] KV pools full (%llu B VRAM, %llu B RAM) - free VRAM/RAM or lower -c\n",
                    (unsigned long long) ev.used, (unsigned long long) pool_ram.used);
            return false;
        }
        memcpy(pool_at_ram(pool_ram, (uint64_t) off), raw ? lsrc : c.h_comp, nb);
        cs.off.push_back((uint64_t) off);
        cs.n_comp.push_back((uint32_t) nb);
        cs.tier.push_back(1);
        cs.n_compressed += cblk;
    }
    cs.mat_dirty = true;
    return true;
}

bool kv_stream_manager::comp_compress_new(cache_entry & c, int dev, const char * k_s, const char * v_s,
                                          int lidx, int s_abs, int n_kv_new, void * stream) {
    if (!comp_dev_ensure(c, dev, stream)) {
        return false;
    }
    device_comp & dc = c.comp_dev[dev];

    const int idx = lidx * c.n_stream + s_abs;

    // a decreasing n_kv means the cache was truncated (spec rollback): the
    // prefix chunks stay valid, the rest is dropped
    if (n_kv_new < c.cs_k[idx].n_seen) {
        comp_rewind(c, dev, lidx, s_abs, n_kv_new, stream);
    }
    if (kvex_isolation_debug) {
        fprintf(stderr, "[KVEX][ISO] compress l%d s%d: n_kv=%d seen=%d n_compressed=%d n_stream=%d dev=%d\n",
                lidx, s_abs, n_kv_new, c.cs_k[idx].n_seen, c.cs_k[idx].n_compressed, c.n_stream, dev);
    }
    c.cs_k[idx].n_seen = n_kv_new;
    c.cs_v[idx].n_seen = n_kv_new;

    // dense pool (gather-FA): the chunks of this layer land at their fixed
    // offsets in the pool (null when the pool is not allocated); the tokens at
    // or above the pool capacity go to the RAM arena, which is made sure to
    // hold the whole new range before the chunk write
    const char * dk = nullptr;
    const char * dv = nullptr;
    uint32_t pc_k = 0, pc_v = 0;
    const char * ak = nullptr;
    const char * av = nullptr;
    uint32_t ac_k = 0, ac_v = 0;
    if (lidx < (int) c.layer_handles.size() && c.layer_handles[lidx] >= 0 &&
        (size_t) c.layer_handles[lidx] < layers.size()) {
        layer_entry & le = layers[c.layer_handles[lidx]];
        dk   = (const char *) le.k_gather_base;
        dv   = (const char *) le.v_gather_base;
        pc_k = le.pool_ctx_k;
        pc_v = le.pool_ctx_v;
        if (dk && n_kv_new > (int) pc_k && !arena_ensure(le, c, true, pc_k, (uint32_t) n_kv_new)) {
            return false;
        }
        if (dv && n_kv_new > (int) pc_v && !arena_ensure(le, c, false, pc_v, (uint32_t) n_kv_new)) {
            return false;
        }
        ak   = (const char *) le.ram_k_base;
        av   = (const char *) le.ram_v_base;
        ac_k = le.ram_ctx_k;
        ac_v = le.ram_ctx_v;
    }

    if (!comp_stream_compress(c, dc, dev, k_s, c.cs_k[idx], c.cblk_k, c.bpt_k,
                              c.chunk_raw_k, c.chunk_bound_k,
                              dc.vram_k[idx], c.ram_k[idx],
                              dk, pc_k, s_abs,
                              ak, ac_k,
                              n_kv_new, stream, lidx, 'K')) {
        return false;
    }
    return comp_stream_compress(c, dc, dev, v_s, c.cs_v[idx], c.cblk_v, c.bpt_v,
                                c.chunk_raw_v, c.chunk_bound_v,
                                dc.vram_v[idx], c.ram_v[idx],
                                dv, pc_v, s_abs,
                                av, ac_v,
                                n_kv_new, stream, lidx, 'V');
}

bool kv_stream_manager::load_block_comp(cache_entry & c, int dev, const device_staging & stg,
                                        const char * k_s, const char * v_s, int lidx, int s_abs,
                                        int b_idx, int n_kv_s, int slot, void * stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const int block = params.block_size;
    const int tok0  = b_idx * block;
    const int n_act = std::min(block, n_kv_s - tok0);

    auto dc_it = c.comp_dev.find(dev);
    if (dc_it == c.comp_dev.end()) {
        fprintf(stderr, "[KVEX] comp workspace missing on device %d\n", dev);
        return false;
    }
    device_comp & dc = dc_it->second;

    const bool is_ring = c.ring_size > 0;
    const int  ring_sz = c.ring_size;

    const int idx = lidx * c.n_stream + s_abs;

    // fill one tensor slot: the complete chunks decompressed from the pools
    // (VRAM pool, or RAM pool via the device scratch), then the partial
    // tail copied raw from the store (host, or the device ring)
    const auto fill = [&](bool is_k) -> bool {
        comp_stream & cs = is_k ? c.cs_k[idx] : c.cs_v[idx];
        const char * h      = is_k ? k_s : v_s;
        void * q8_slot       = is_k ? stg.k_q8[slot]  : stg.v_q8[slot];
        void * f16_slot      = is_k ? stg.k_f16[slot] : stg.v_f16[slot];
        const bool is_q8     = is_k ? c.k_q8 : c.v_q8;
        const int    cblk     = is_k ? c.cblk_k : c.cblk_v;
        const size_t bpt      = is_k ? c.bpt_k  : c.bpt_v;
        const size_t chunk_raw = is_k ? c.chunk_raw_k : c.chunk_raw_v;
        void * out = is_q8 ? q8_slot : f16_slot;

        // cblk divides block, so the chunks inside the block are chunk-aligned
        const int n_full    = cs.n_compressed;
        const int n_full_in = std::min(n_act, std::max(0, n_full - tok0));
        const int n_ch      = n_full_in / cblk;
        const int c0        = tok0 / cblk;

        if (n_ch > 0) {
            const nvcompBatchedLZ4DecompressOpts_t opts = nvcompBatchedLZ4DecompressDefaultOpts;
            const ram_pool & rp = is_k ? c.ram_k[idx] : c.ram_v[idx];

            // the RAM-tier chunks of the block are contiguous in the RAM pool:
            // H2D them into the device scratch, split only at the slab
            // boundaries (the pool may have grown inside the block)
            int i_ram0 = -1, i_ram1 = -1;
            for (int i = 0; i < n_ch; ++i) {
                if (cs.tier[c0 + i] == 1) {
                    if (i_ram0 < 0) { i_ram0 = i; }
                    i_ram1 = i;
                }
            }
            if (i_ram0 >= 0) {
                const uint64_t a = cs.off[c0 + i_ram0];
                const uint64_t b = cs.off[c0 + i_ram1] + cs.n_comp[c0 + i_ram1];
                uint64_t pos = a;
                while (pos < b) {
                    const uint64_t s_end = ram_slab_end(rp, pos);
                    const uint64_t n = std::min(b, s_end) - pos;
                    if (!kvex_counted_copy(TransferClass::KV_POOL, (char *) dc.ram_scratch + (pos - a), pool_at_ram(rp, pos), n,
                                            cudaMemcpyHostToDevice, s)) {
                        fprintf(stderr, "[KVEX] H2D of the RAM-tier chunks failed (block %d)\n", b_idx);
                        return false;
                    }
                    pos += n;
                }
            }
            for (int i = 0; i < n_ch; ++i) {
                const int ci = c0 + i;
                // tier 0: the chunk is a device pointer in the CUDA pool; tier 1:
                // an offset from the start of the RAM-tier range in the scratch
                c.h_cptrs[i] = cs.tier[ci] == 0 ?
                    (void *) cs.off[ci] :
                    (void *) ((char *) dc.ram_scratch + (cs.off[ci] - cs.off[c0 + i_ram0]));
                c.h_csz[i]   = cs.n_comp[ci];
                c.h_osz[i]   = chunk_raw;
                c.h_optrs[i] = (char *) out + (size_t) i * chunk_raw;
            }
            if (!kvex_counted_copy(TransferClass::METADATA, dc.d_cptrs, c.h_cptrs, (size_t) n_ch * sizeof(void *), cudaMemcpyHostToDevice, s) ||
                !kvex_counted_copy(TransferClass::METADATA, dc.d_optrs, c.h_optrs, (size_t) n_ch * sizeof(void *), cudaMemcpyHostToDevice, s) ||
                !kvex_counted_copy(TransferClass::METADATA, dc.d_csz,   c.h_csz,   (size_t) n_ch * sizeof(size_t), cudaMemcpyHostToDevice, s) ||
                !kvex_counted_copy(TransferClass::METADATA, dc.d_osz,   c.h_osz,   (size_t) n_ch * sizeof(size_t), cudaMemcpyHostToDevice, s)) {
                fprintf(stderr, "[KVEX] H2D of the nvCOMP arrays failed\n");
                return false;
            }
            nvcompStatus_t dstat = nvcompBatchedLZ4DecompressAsync(dc.d_cptrs, dc.d_csz, dc.d_osz, dc.d_asz, n_ch,
                                                                   dc.temp, dc.temp_bytes, dc.d_optrs, opts,
                                                                   (nvcompStatus_t *) dc.d_status, s);
            if (dstat != nvcompSuccess) {
                // a sticky CUDA error (e.g. left by a failed GPU compression) can
                // poison the decompression: clear it and retry once
                (void) cudaGetLastError();
                dstat = nvcompBatchedLZ4DecompressAsync(dc.d_cptrs, dc.d_csz, dc.d_osz, dc.d_asz, n_ch,
                                                        dc.temp, dc.temp_bytes, dc.d_optrs, opts,
                                                        (nvcompStatus_t *) dc.d_status, s);
            }
            if (dstat != nvcompSuccess) {
                fprintf(stderr, "[KVEX] nvCOMP decompress error %d at %s:%d\n", (int) dstat, __FILE__, __LINE__);
                return false;
            }
        }

        const int n_tail = n_act - n_full_in;
        if (n_tail > 0) {
            if (is_ring) {
                // the tail is the most recent tokens, held in the device ring
                const int phys0 = (tok0 + n_full_in) % ring_sz;
                const int first = std::min(n_tail, ring_sz - phys0);
                if (!kvex_counted_copy(TransferClass::KV_POOL, (char *) out + (size_t) n_full_in * bpt, h + (size_t) phys0 * bpt,
                                        (size_t) first * bpt, cudaMemcpyDeviceToDevice, s) ||
                    (first < n_tail &&
                     !kvex_counted_copy(TransferClass::KV_POOL, (char *) out + (size_t) (n_full_in + first) * bpt, h,
                                        (size_t) (n_tail - first) * bpt, cudaMemcpyDeviceToDevice, s))) {
                    fprintf(stderr, "[KVEX] D2D of the ring tail failed (block %d)\n", b_idx);
                    return false;
                }
            } else {
                const size_t off = (size_t) (tok0 + n_full_in) * bpt;
                const size_t nb  = (size_t) n_tail * bpt;
                if (!kvex_counted_copy(TransferClass::KV_POOL, (char *) out + (size_t) n_full_in * bpt, h + off, nb,
                                       cudaMemcpyHostToDevice, s)) {
                    fprintf(stderr, "[KVEX] H2D of the KV tail failed (block %d)\n", b_idx);
                    return false;
                }
            }
        }

        if (is_q8) {
            kvex_fa_launch_dequant_q8(q8_slot, (half *) f16_slot, n_act * (int) ((size_t) c.n_head_kv * (size_t) c.head_dim), s);
        }
        return true;
    };

    if (!fill(true)) {
        return false;
    }
    return fill(false);
}

// release the materialized KV buffer and the fill scratch of one device
void kv_stream_manager::mat_free(device_comp & dc) {
    if (dc.mat_k) { cudaFree(dc.mat_k); dc.mat_k = nullptr; }
    if (dc.mat_v) { cudaFree(dc.mat_v); dc.mat_v = nullptr; }
    dc.mat_k_stream_bytes = 0;
    dc.mat_v_stream_bytes = 0;
    if (dc.mat_ram_scratch) { cudaFree(dc.mat_ram_scratch); dc.mat_ram_scratch = nullptr; }
    dc.mat_ram_scratch_bytes = 0;
    if (dc.fill_temp)     { cudaFree(dc.fill_temp); dc.fill_temp = nullptr; }
    if (dc.d_fill_cptrs)  { cudaFree(dc.d_fill_cptrs); dc.d_fill_cptrs = nullptr; }
    if (dc.d_fill_csz)    { cudaFree(dc.d_fill_csz); dc.d_fill_csz = nullptr; }
    if (dc.d_fill_optrs)  { cudaFree(dc.d_fill_optrs); dc.d_fill_optrs = nullptr; }
    if (dc.d_fill_osz)    { cudaFree(dc.d_fill_osz); dc.d_fill_osz = nullptr; }
    if (dc.d_fill_asz)    { cudaFree(dc.d_fill_asz); dc.d_fill_asz = nullptr; }
    if (dc.d_fill_status) { cudaFree(dc.d_fill_status); dc.d_fill_status = nullptr; }
    if (dc.h_fill_cptrs)  { free(dc.h_fill_cptrs); dc.h_fill_cptrs = nullptr; }
    if (dc.h_fill_csz)    { free(dc.h_fill_csz); dc.h_fill_csz = nullptr; }
    if (dc.h_fill_optrs)  { free(dc.h_fill_optrs); dc.h_fill_optrs = nullptr; }
    if (dc.h_fill_osz)    { free(dc.h_fill_osz); dc.h_fill_osz = nullptr; }
    if (dc.h_fill_status) { free(dc.h_fill_status); dc.h_fill_status = nullptr; }
    dc.fill_n_max = 0;
    dc.fill_temp_bytes = 0;
    dc.fill_last = nullptr;
}

// allocate the fill scratch (the nvCOMP arrays + temp) of one (cache, device).
// independent of the mat_k/mat_v buffers: the ptrs fill (native FA path) needs
// this without the manager-owned buffer. idempotent
bool kv_stream_manager::fill_scratch_ensure(cache_entry & c, device_comp & dc, int dev, void * stream) {
    cudaStream_t s = (cudaStream_t) stream;

    if (dc.fill_ready) {
        return true;
    }

    dc.mat_k_stream_bytes = (size_t) c.ctx_size * c.bpt_k;
    dc.mat_v_stream_bytes = (size_t) c.ctx_size * c.bpt_v;

    // nvCOMP arrays for a batch of the full-context chunk count of one stream.
    // the arrays are plain host memory, not pinned: the host rewrites them for
    // the next tensor of the fill while the previous async H2D can still be
    // reading them (the steady-state fills skip the status sync), and a pinned
    // source is read by the DMA at copy time. with a pageable source the
    // driver stages the bytes synchronously in the call, so the rewrite is
    // safe by construction. the size/status arrays are compressed mode only:
    // the raw fill needs just the source pointers
    dc.fill_n_max = std::max((c.ctx_size + c.cblk_k - 1) / c.cblk_k, (c.ctx_size + c.cblk_v - 1) / c.cblk_v);
    dc.h_fill_cptrs   = (void **)   malloc((size_t) dc.fill_n_max * sizeof(void *));
    if (params.comp) {
        dc.h_fill_csz     = (size_t *)  malloc((size_t) dc.fill_n_max * sizeof(size_t));
        dc.h_fill_optrs   = (void **)   malloc((size_t) dc.fill_n_max * sizeof(void *));
        dc.h_fill_osz     = (size_t *)  malloc((size_t) dc.fill_n_max * sizeof(size_t));
        dc.h_fill_status  = (uint32_t *)malloc((size_t) dc.fill_n_max * sizeof(uint32_t));
    }
    if (!dc.h_fill_cptrs ||
        (params.comp && (!dc.h_fill_csz || !dc.h_fill_optrs || !dc.h_fill_osz || !dc.h_fill_status))) {
        fprintf(stderr, "[KVEX] fill host scratch alloc failed\n");
        mat_free(dc);
        return false;
    }
    if (cudaMalloc(&dc.d_fill_cptrs, (size_t) dc.fill_n_max * sizeof(void *)) != cudaSuccess ||
        (params.comp && (cudaMalloc(&dc.d_fill_csz,     (size_t) dc.fill_n_max * sizeof(size_t))  != cudaSuccess ||
                         cudaMalloc(&dc.d_fill_optrs,   (size_t) dc.fill_n_max * sizeof(void *))  != cudaSuccess ||
                         cudaMalloc(&dc.d_fill_osz,     (size_t) dc.fill_n_max * sizeof(size_t))  != cudaSuccess ||
                         cudaMalloc(&dc.d_fill_asz,     (size_t) dc.fill_n_max * sizeof(size_t))  != cudaSuccess ||
                         cudaMalloc(&dc.d_fill_status,  (size_t) dc.fill_n_max * sizeof(nvcompStatus_t)) != cudaSuccess))) {
        fprintf(stderr, "[KVEX] fill device scratch alloc failed\n");
        mat_free(dc);
        return false;
    }
    if (params.comp) {
        const nvcompBatchedLZ4DecompressOpts_t opts = nvcompBatchedLZ4DecompressDefaultOpts;
        const size_t max_chunk_raw = std::max(c.chunk_raw_k, c.chunk_raw_v);
        if (nvcompBatchedLZ4DecompressGetTempSize(dc.fill_n_max, max_chunk_raw, opts,
                                                  &dc.fill_temp_bytes, dc.fill_n_max * max_chunk_raw, s) != nvcompSuccess) {
            fprintf(stderr, "[KVEX] nvCOMP temp size query failed\n");
            mat_free(dc);
            return false;
        }
        if (dc.fill_temp_bytes > 0 && cudaMalloc(&dc.fill_temp, dc.fill_temp_bytes) != cudaSuccess) {
            fprintf(stderr, "[KVEX] nvCOMP fill temp alloc failed\n");
            mat_free(dc);
            return false;
        }
    }
    // device scratch for the H2D of the RAM-tier chunks: the RAM range grows
    // with the ctx and is staged in fixed batches, so the scratch is fixed
    // size. allocated here, on the first fill, while the device still has
    // free VRAM (a grow-only realloc would OOM once the pool exhausts it)
    dc.mat_ram_scratch_bytes = (size_t) MAT_RAM_BATCH * (std::max(c.chunk_bound_k, c.chunk_bound_v) + 16);
    if (cudaMalloc(&dc.mat_ram_scratch, dc.mat_ram_scratch_bytes) != cudaSuccess) {
        fprintf(stderr, "[KVEX] RAM-tier scratch alloc failed (%zu bytes)\n", dc.mat_ram_scratch_bytes);
        mat_free(dc);
        return false;
    }
    dc.fill_last = nullptr;
    dc.fill_ready = true;
    return true;
}

// allocate the materialized buffer (mat_k/mat_v) and the fill scratch of one
// (cache, device)
bool kv_stream_manager::mat_ensure(cache_entry & c, device_comp & dc, int dev, void * stream) {
    const size_t mat_k_bytes = (size_t) params.mat_streams * (size_t) c.ctx_size * c.bpt_k;
    const size_t mat_v_bytes = (size_t) params.mat_streams * (size_t) c.ctx_size * c.bpt_v;
    if (cudaMalloc(&dc.mat_k, mat_k_bytes) != cudaSuccess || cudaMalloc(&dc.mat_v, mat_v_bytes) != cudaSuccess) {
        fprintf(stderr, "[KVEX] materialized KV buffer alloc failed on device %d (%zu + %zu bytes)\n",
                dev, mat_k_bytes, mat_v_bytes);
        mat_free(dc);
        return false;
    }
    fprintf(stderr, "[KVEX] device %d: materialized KV buffer %zu + %zu bytes (%d streams x %u ctx)\n",
            dev, mat_k_bytes, mat_v_bytes, params.mat_streams, c.ctx_size);

    if (!fill_scratch_ensure(c, dc, dev, stream)) {
        mat_free(dc);
        return false;
    }
    return true;
}

// write the complete chunks of one (layer, stream, tensor) into a slice of the
// materialized buffer (one batched nvCOMP decompress when compressed, one
// gather kernel in raw mode), then copy the partial tail raw from the store.
// the buffer holds the raw store type (q8_0 or F16), no dequant here. the
// metadata arrays are H2D'd only when the chunk metadata of the comp_stream
// changed since the last fill (append-only, so steady-state decode needs no
// copy at all)
bool kv_stream_manager::mat_fill_tensor(cache_entry & c, device_comp & dc, char * out,
                                        comp_stream & cs, ram_pool & pool_ram,
                                        int cblk, size_t bpt, size_t chunk_raw,
                                        int n_kv, const char * store, void * stream,
                                        bool dense, int s_abs,
                                        const char * arena_base, uint32_t arena_ctx, uint32_t bound) {
    cudaStream_t s = (cudaStream_t) stream;
    const bool   is_ring = c.ring_size > 0;
    const int    ring_sz = c.ring_size;
    const bool   raw = !params.comp;

    const int n_full = cs.n_compressed;
    const int n_ch   = n_full / cblk;

    // dense pool (gather-FA): the complete chunks are already at their fixed
    // offsets in the pool (written at the append time), only the partial tail
    // is copied here
    if (!dense && n_ch > 0) {
        const bool meta_dirty = dc.fill_last != &cs || cs.mat_dirty;

        // the RAM-tier chunks are contiguous in the RAM pool (appended in
        // chunk order, the pool is private to this tensor): stage them into
        // the device scratch in batches and decompress batch by batch. the
        // nvCOMP arrays keep the global chunk index, so a steady-state fill
        // (metadata unchanged) re-runs the same batched pointers
        for (int i0 = 0; i0 < n_ch; i0 += MAT_RAM_BATCH) {
            const int i1  = std::min(n_ch, i0 + MAT_RAM_BATCH);
            const int n_b = i1 - i0;

            int i_ram0 = -1, i_ram1 = -1;
            for (int i = i0; i < i1; ++i) {
                if (cs.tier[i] == 1) {
                    if (i_ram0 < 0) {
                        i_ram0 = i;
                    }
                    i_ram1 = i;
                }
            }

            if (i_ram0 >= 0 && meta_dirty) {
                // the batch RAM range is contiguous in the pool: H2D it into
                // the scratch, split only at the slab boundaries
                const uint64_t a = cs.off[i_ram0];
                const uint64_t b = cs.off[i_ram1] + cs.n_comp[i_ram1];
                uint64_t pos = a;
                while (pos < b) {
                    const uint64_t s_end = ram_slab_end(pool_ram, pos);
                    const uint64_t n = std::min(b, s_end) - pos;
                    if (!kvex_counted_copy(TransferClass::KV_POOL, (char *) dc.mat_ram_scratch + (pos - a), pool_at_ram(pool_ram, pos), n,
                                            cudaMemcpyHostToDevice, s)) {
                        fprintf(stderr, "[KVEX] H2D of the RAM-tier chunks failed\n");
                        return false;
                    }
                    pos += n;
                }
            }

            if (meta_dirty) {
                for (int i = i0; i < i1; ++i) {
                    // tier 0: the chunk is a device pointer in the CUDA pool;
                    // tier 1: an offset from the start of the batch RAM range
                    // in the scratch
                    dc.h_fill_cptrs[i] = cs.tier[i] == 0 ?
                        (void *) cs.off[i] :
                        (void *) ((char *) dc.mat_ram_scratch + (cs.off[i] - cs.off[i_ram0]));
                    // the raw fill needs just the source pointers: the output
                    // is the contiguous slice, the sizes are chunk_raw
                    if (!raw) {
                        dc.h_fill_csz[i]   = cs.n_comp[i];
                        dc.h_fill_osz[i]   = chunk_raw;
                        dc.h_fill_optrs[i] = out + (size_t) i * chunk_raw;
                    }
                }
                if (!kvex_counted_copy(TransferClass::METADATA, (char *) dc.d_fill_cptrs + (size_t) i0 * sizeof(void *), dc.h_fill_cptrs + i0, (size_t) n_b * sizeof(void *), cudaMemcpyHostToDevice, s) ||
                    (!raw && (!kvex_counted_copy(TransferClass::METADATA, (char *) dc.d_fill_optrs + (size_t) i0 * sizeof(void *), dc.h_fill_optrs + i0, (size_t) n_b * sizeof(void *), cudaMemcpyHostToDevice, s) ||
                             !kvex_counted_copy(TransferClass::METADATA, (char *) dc.d_fill_csz + (size_t) i0 * sizeof(size_t), dc.h_fill_csz + i0, (size_t) n_b * sizeof(size_t), cudaMemcpyHostToDevice, s) ||
                             !kvex_counted_copy(TransferClass::METADATA, (char *) dc.d_fill_osz + (size_t) i0 * sizeof(size_t), dc.h_fill_osz + i0, (size_t) n_b * sizeof(size_t), cudaMemcpyHostToDevice, s)))) {
                    fprintf(stderr, "[KVEX] H2D of the nvCOMP arrays failed\n");
                    return false;
                }
            }

            if (raw) {
                // raw pool: one gather kernel per batch, the raw equivalent of
                // the batched decompress (the output is implicit: chunk i lands
                // at out + i*chunk_raw)
                kvex_raw_gather_kernel<<<n_b, 256, 0, s>>>((const void * const *) (dc.d_fill_cptrs + i0),
                                                           out + (size_t) i0 * chunk_raw, chunk_raw);
                if (cudaGetLastError() != cudaSuccess) {
                    fprintf(stderr, "[KVEX] raw gather launch failed (err %s)\n", cudaGetErrorString(cudaGetLastError()));
                    return false;
                }
            } else {
                const nvcompBatchedLZ4DecompressOpts_t opts = nvcompBatchedLZ4DecompressDefaultOpts;
                nvcompStatus_t dstat = nvcompBatchedLZ4DecompressAsync(dc.d_fill_cptrs + i0, dc.d_fill_csz + i0, dc.d_fill_osz + i0,
                                                                       dc.d_fill_asz + i0, n_b,
                                                                       dc.fill_temp, dc.fill_temp_bytes, dc.d_fill_optrs + i0, opts,
                                                                       (nvcompStatus_t *) ((nvcompStatus_t *) dc.d_fill_status + i0), s);
                if (dstat != nvcompSuccess) {
                    // a sticky CUDA error (e.g. left by a failed GPU compression)
                    // can poison the decompression: clear it and retry once
                    (void) cudaGetLastError();
                    dstat = nvcompBatchedLZ4DecompressAsync(dc.d_fill_cptrs + i0, dc.d_fill_csz + i0, dc.d_fill_osz + i0,
                                                            dc.d_fill_asz + i0, n_b,
                                                            dc.fill_temp, dc.fill_temp_bytes, dc.d_fill_optrs + i0, opts,
                                                            (nvcompStatus_t *) ((nvcompStatus_t *) dc.d_fill_status + i0), s);
                }
                if (dstat != nvcompSuccess) {
                    fprintf(stderr, "[KVEX] nvCOMP decompress error %d at %s:%d\n", (int) dstat, __FILE__, __LINE__);
                    return false;
                }
            }
        }

        // the launch status only reports the launch: when the chunk metadata
        // changed since the last fill, read the per-chunk statuses and fail if
        // a chunk did not decompress (its output would keep stale bytes).
        // steady-state fills (metadata unchanged) skip the sync; the rebuild
        // flag above stays wider (the K and V fills alternate on the shared
        // d_fill_* arrays, so a rebuild happens every fill). the raw gather has
        // no per-chunk status (the copies are enqueued on the stream)
        if (cs.mat_dirty && !raw) {
            if (!kvex_counted_copy(TransferClass::METADATA, dc.h_fill_status, dc.d_fill_status, (size_t) n_ch * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, s)) {
                fprintf(stderr, "[KVEX] D2H of the fill status failed\n");
                return false;
            }
            KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
            for (int i = 0; i < n_ch; ++i) {
                if (dc.h_fill_status[i] != (uint32_t) nvcompSuccess) {
                    fprintf(stderr, "[KVEX] fill decompress chunk %d failed (status %u, n_ch=%d, temp=%zu bytes)\n",
                            i, dc.h_fill_status[i], n_ch, dc.fill_temp_bytes);
                    return false;
                }
            }
        }

        dc.fill_last = &cs;
        cs.mat_dirty = false;
    }

    // the partial tail: the most recent tokens, raw from the store. dense +
    // spill: the tokens below the pool capacity go to the pool, the tokens at
    // or above it go to the RAM arena (next block), incrementally
    const int n_pool_end = (dense && bound > 0) ? std::min(n_kv, (int) bound) : n_kv;
    const int n_tail = n_pool_end - n_full;
    if (n_tail > 0) {
        if (is_ring) {
            // the tail is the most recent tokens, held in the device ring
            const int phys0 = n_full % ring_sz;
            const int first = std::min(n_tail, ring_sz - phys0);
            if (!kvex_counted_copy(TransferClass::KV_POOL, out + (size_t) n_full * bpt, store + (size_t) phys0 * bpt,
                                    (size_t) first * bpt, cudaMemcpyDeviceToDevice, s) ||
                (first < n_tail &&
                 !kvex_counted_copy(TransferClass::KV_POOL, out + (size_t) (n_full + first) * bpt, store,
                                    (size_t) (n_tail - first) * bpt, cudaMemcpyDeviceToDevice, s))) {
                fprintf(stderr, "[KVEX] D2D of the ring tail failed\n");
                return false;
            }
        } else {
            if (!kvex_counted_copy(TransferClass::KV_POOL, out + (size_t) n_full * bpt, store + (size_t) n_full * bpt, (size_t) n_tail * bpt,
                                   cudaMemcpyHostToDevice, s)) {
                fprintf(stderr, "[KVEX] H2D of the KV tail failed\n");
                return false;
            }
        }
    }

    // dense + spill: append the tail tokens at or above the pool capacity to
    // the RAM arena. incremental: only the tokens past the arena write pointer
    // (each token crosses PCIe once, at its append time)
    if (dense && arena_base && bound > 0 && n_kv > (int) bound) {
        const int a0 = (int) bound + (int) cs.arena_upto;   // next token to append
        if (n_kv > a0) {
            // the source tokens must still be in the ring window (defensive:
            // the normal flow appends every ubatch and the ring has headroom)
            if (is_ring && a0 < n_kv - ring_sz) {
                fprintf(stderr, "[KVEX] arena append: tokens [%d, %d) already evicted from the ring\n",
                        a0, n_kv - ring_sz);
                return false;
            }
            char * dst = (char *) arena_base + ((size_t) s_abs * arena_ctx + (size_t) (a0 - bound)) * bpt;
            bool ok;
            if (is_ring) {
                const int n_a   = n_kv - a0;
                const int phys0 = a0 % ring_sz;
                const int first = std::min(n_a, ring_sz - phys0);
                ok = kvex_counted_copy(TransferClass::KV_APPEND, dst, store + (size_t) phys0 * bpt,
                                       (size_t) first * bpt, cudaMemcpyDeviceToHost, s) &&
                     (first >= n_a ||
                      kvex_counted_copy(TransferClass::KV_APPEND, dst + (size_t) first * bpt, store,
                                        (size_t) (n_a - first) * bpt, cudaMemcpyDeviceToHost, s));
            } else {
                // host store (pinned): the append is host-to-host, no PCIe
                memcpy(dst, store + (size_t) a0 * bpt, (size_t) (n_kv - a0) * bpt);
                ok = true;
            }
            if (!ok) {
                fprintf(stderr, "[KVEX] D2H of the arena tail append failed\n");
                return false;
            }
            cs.arena_upto = (uint32_t) (n_kv - bound);
        }
    }
    return true;
}

// decompress the ubatch streams of one layer into the k/v buffers. the
// per-stream slice stride comes from the buffer size (dc.mat_*_stream_bytes),
// or from the dense pool token capacity when dense
bool kv_stream_manager::fill_core(cache_entry & c, device_comp & dc, int32_t handle, int dev,
                                  void * k_out, void * v_out, bool dense, void * stream) {
    layer_entry & l = layers[handle];

    const size_t stride_k = dense ? (size_t) l.pool_ctx_k * c.bpt_k : dc.mat_k_stream_bytes;
    const size_t stride_v = dense ? (size_t) l.pool_ctx_v * c.bpt_v : dc.mat_v_stream_bytes;

    for (int st = 0; st < c.ns; ++st) {
        const int s_abs  = c.s0 + st;
        const int n_kv_s = c.n_kv[s_abs];

        const char * k_s = (const char *) l.k + (size_t) s_abs * c.k_stream_stride;
        const char * v_s = (const char *) l.v + (size_t) s_abs * c.v_stream_stride;

        if (kvex_isolation_debug) {
            fprintf(stderr, "[KVEX][ISO] fill cache=%d h=%d l%d: s%d n_kv=%d store_k=%p store_v=%p dense=%d\n",
                    l.cache_id, handle, l.lidx, s_abs, n_kv_s, (const void *) k_s, (const void *) v_s, (int) dense);
        }

        if (n_kv_s <= 0) {
            // no valid KV: the compressed state is rewound, the buffer slice of
            // this stream is left as is (the FA op of the stream is skipped)
            comp_rewind(c, dev, l.lidx, s_abs, 0, stream);
            continue;
        }

        if (!comp_compress_new(c, dev, k_s, v_s, l.lidx, s_abs, n_kv_s, stream)) {
            return false;
        }

        const int idx = l.lidx * c.n_stream + s_abs;
        // the mat buffer holds the ubatch streams at slices 0..ns-1; the dense
        // pool is indexed by the absolute stream
        const size_t off_k = dense ? (size_t) s_abs * stride_k : (size_t) st * stride_k;
        const size_t off_v = dense ? (size_t) s_abs * stride_v : (size_t) st * stride_v;
        // dense + spill: the tail tokens at or above the pool capacity go to
        // the RAM arena (comp_compress_new made sure it is allocated)
        const char * ak = dense ? (const char *) l.ram_k_base : nullptr;
        const char * av = dense ? (const char *) l.ram_v_base : nullptr;
        if (!mat_fill_tensor(c, dc, (char *) k_out + off_k,
                             c.cs_k[idx], c.ram_k[idx], c.cblk_k, c.bpt_k, c.chunk_raw_k,
                             n_kv_s, k_s, stream, dense, s_abs,
                             ak, l.ram_ctx_k, dense ? l.pool_ctx_k : 0u)) {
            return false;
        }
        if (!mat_fill_tensor(c, dc, (char *) v_out + off_v,
                             c.cs_v[idx], c.ram_v[idx], c.cblk_v, c.bpt_v, c.chunk_raw_v,
                             n_kv_s, v_s, stream, dense, s_abs,
                             av, l.ram_ctx_v, dense ? l.pool_ctx_v : 0u)) {
            return false;
        }
    }
    return true;
}

void kv_stream_manager::anchor_drain() {
    for (size_t i = 0; i < anchor_events.size();) {
        if (cudaEventQuery((cudaEvent_t) anchor_events[i].second) == cudaSuccess) {
            float ms = 0;
            cudaEventElapsedTime(&ms, (cudaEvent_t) anchor_events[i].first, (cudaEvent_t) anchor_events[i].second);
            anchor_t_gpu += ms;
            cudaEventDestroy((cudaEvent_t) anchor_events[i].first);
            cudaEventDestroy((cudaEvent_t) anchor_events[i].second);
            anchor_events.erase(anchor_events.begin() + i);
        } else {
            ++i;
        }
    }
}

void kv_stream_manager::anchor_print(int dev, const cache_entry & c, const layer_entry & l) {
    int n_attn = 0, n_vram = 0, n_ram = 0;
    for (const layer_entry & le : layers) {
        if (le.cache_id != l.cache_id) {
            continue;
        }
        ++n_attn;
        for (int st2 = 0; st2 < c.ns; ++st2) {
            const int idx = le.lidx * c.n_stream + c.s0 + st2;
            // n_compressed is in tokens: the chunk count is n_compressed / cblk
            for (int j = 0; j < c.cs_k[idx].n_compressed / c.cblk_k; ++j) { c.cs_k[idx].tier[j] == 0 ? ++n_vram : ++n_ram; }
            for (int j = 0; j < c.cs_v[idx].n_compressed / c.cblk_v; ++j) { c.cs_v[idx].tier[j] == 0 ? ++n_vram : ++n_ram; }
        }
    }
    fprintf(stderr, "[KVEX] anchor (last 32 fwd, dev %d): ctx=%d host=%.2fms gpu=%.2fms per layer (x%d layers) vram_chunks=%d ram_chunks=%d\n",
            dev, c.n_kv[c.s0], anchor_t_host / 32.0, anchor_t_gpu / 32.0, n_attn, n_vram, n_ram);
    if (kvex_anchor_detail) {
        // per (layer, stream) decomposition of the sums above: the exact terms
        // of the identity check (n_compressed / cblk per tensor, tier split,
        // pool/arena state). ns/cblk in the header line
        fprintf(stderr, "[KVEX] anchor detail: dev=%d ns=%d cblk_k=%d cblk_v=%d bpt_k=%zu bpt_v=%zu\n",
                dev, c.ns, c.cblk_k, c.cblk_v, c.bpt_k, c.bpt_v);
        for (const layer_entry & le : layers) {
            if (le.cache_id != l.cache_id) {
                continue;
            }
            for (int st2 = 0; st2 < c.ns; ++st2) {
                const int idx = le.lidx * c.n_stream + c.s0 + st2;
                int vk = 0, rk = 0, vv = 0, rv = 0;
                for (int j = 0; j < c.cs_k[idx].n_compressed / c.cblk_k; ++j) { c.cs_k[idx].tier[j] == 0 ? ++vk : ++rk; }
                for (int j = 0; j < c.cs_v[idx].n_compressed / c.cblk_v; ++j) { c.cs_v[idx].tier[j] == 0 ? ++vv : ++rv; }
                fprintf(stderr, "[KVEX] anchor detail: l%d s%d n_kv=%d K(ch=%d vram=%d ram=%d) V(ch=%d vram=%d ram=%d) pool=%u/%u arena_upto=%u/%u ram_ctx=%u/%u\n",
                        le.lidx, c.s0 + st2, c.n_kv[c.s0 + st2],
                        c.cs_k[idx].n_compressed / c.cblk_k, vk, rk,
                        c.cs_v[idx].n_compressed / c.cblk_v, vv, rv,
                        le.pool_ctx_k, le.pool_ctx_v,
                        c.cs_k[idx].arena_upto, c.cs_v[idx].arena_upto,
                        le.ram_ctx_k, le.ram_ctx_v);
            }
        }
    }
    anchor_t_host = 0;
    anchor_t_gpu  = 0;
}

bool kv_stream_manager::fill_mat(int32_t handle, void * comp_stream) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return false;
    }
    if (params.mat_streams <= 0) {
        return false;
    }

    layer_entry & l = layers[handle];
    cache_entry & c = caches[l.cache_id];
    if (c.ns <= 0) {
        return false;
    }
    if (c.ns > params.mat_streams) {
        fprintf(stderr, "[KVEX] ubatch streams %d exceed the materialized buffer (%d): falling back to the streaming path\n",
                c.ns, params.mat_streams);
        return false;
    }

    // the backend sets the current device for this op; the buffer is per device
    int dev;
    KVEX_CUDA_CHECK(cudaGetDevice(&dev), false);

    auto dc_it = c.comp_dev.find(dev);
    if (dc_it == c.comp_dev.end()) {
        if (!comp_dev_ensure(c, dev, comp_stream)) {
            return false;
        }
        dc_it = c.comp_dev.find(dev);
    }
    device_comp & dc = dc_it->second;
    if (!dc.mat_k) {
        if (!mat_ensure(c, dc, dev, comp_stream)) {
            return false;
        }
    }

    return fill_core(c, dc, handle, dev, dc.mat_k, dc.mat_v, false, comp_stream);
}

// the native FA path fill: the k/v buffers are graph tensors owned by the
// backend, the manager only needs its fill scratch of the current device
bool kv_stream_manager::fill_mat_ptrs(int32_t handle, void * comp_stream, void * k_out, void * v_out) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return false;
    }
    if (params.mat_streams <= 0 || !k_out || !v_out) {
        return false;
    }

    layer_entry & l = layers[handle];
    cache_entry & c = caches[l.cache_id];
    if (c.ns <= 0) {
        return false;
    }
    if (c.ns > params.mat_streams) {
        fprintf(stderr, "[KVEX] ubatch streams %d exceed the materialized buffer (%d): falling back to the streaming path\n",
                c.ns, params.mat_streams);
        return false;
    }

    int dev;
    KVEX_CUDA_CHECK(cudaGetDevice(&dev), false);

    // log the device this layer lands on, per (layer, device)
    if (!(l.seen_dev_mask & (1 << dev))) {
        l.seen_dev_mask |= 1 << dev;
        fprintf(stderr, "[KVEX] cache %d layer %d: first mat fill on device %d\n",
                l.cache_id, l.lidx, dev);
    }

    auto dc_it = c.comp_dev.find(dev);
    if (dc_it == c.comp_dev.end()) {
        if (!comp_dev_ensure(c, dev, comp_stream)) {
            return false;
        }
        dc_it = c.comp_dev.find(dev);
    }
    device_comp & dc = dc_it->second;
    if (!dc.fill_ready) {
        if (!fill_scratch_ensure(c, dc, dev, comp_stream)) {
            return false;
        }
    }

    // dev-only: same anchor as the custom path, timing the fill of the first
    // attn layer (cache 0, lidx 0): the GPU time of the write of the new tokens
    // and the fill into the materialized buffer (the native FA that follows is
    // not timed here)
    bool is_anchor = l.cache_id == 0 && l.lidx == 0;
    if (is_anchor) {
        anchor_drain();
    }
    cudaStream_t s = (cudaStream_t) comp_stream;
    cudaEvent_t a_e0 = nullptr, a_e1 = nullptr;
    std::chrono::steady_clock::time_point a_t0;
    if (is_anchor) {
        if (cudaEventCreate(&a_e0) != cudaSuccess || cudaEventCreate(&a_e1) != cudaSuccess) {
            (void) cudaGetLastError();
            is_anchor = false;
        } else {
            cudaEventRecord(a_e0, s);
            a_t0 = std::chrono::steady_clock::now();
        }
    }

    // dense (gather-FA): the layer has its dense pool registered, the k/v out
    // pointers are the pool bases (the graph passes the pool tensors)
    const bool dense = l.k_gather_base && l.v_gather_base;
    const bool ok = fill_core(c, dc, handle, dev, k_out, v_out, dense, comp_stream);

    if (is_anchor) {
        cudaEventRecord(a_e1, s);
        const double t_host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a_t0).count();
        anchor_events.emplace_back((void *) a_e0, (void *) a_e1);
        anchor_t_host += t_host_ms;
        if (++anchor_count % 32 == 0) {
            anchor_print(dev, c, l);
        }
    }

    return ok;
}

bool kv_stream_manager::mat_layout(int32_t handle,
                                   uint32_t * ctx_size, int * mat_streams,
                                   int * n_head_kv, int * head_dim,
                                   bool * k_q8, bool * v_q8) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size() || params.mat_streams <= 0) {
        return false;
    }
    const layer_entry & l = layers[handle];
    if ((size_t) l.cache_id >= caches.size()) {
        return false;
    }
    const cache_entry & c = caches[l.cache_id];
    if (ctx_size) {
        *ctx_size = c.ctx_size;
    }
    if (mat_streams) {
        *mat_streams = params.mat_streams;
    }
    if (n_head_kv) {
        *n_head_kv = c.n_head_kv;
    }
    if (head_dim) {
        *head_dim = c.head_dim;
    }
    if (k_q8) {
        *k_q8 = c.k_q8;
    }
    if (v_q8) {
        *v_q8 = c.v_q8;
    }
    return true;
}

void kv_stream_manager::set_mat_tensors(int32_t handle, const void * k_mat, const void * v_mat) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return;
    }
    layers[handle].k_mat = k_mat;
    layers[handle].v_mat = v_mat;
}

bool kv_stream_manager::get_mat_tensors(int32_t handle, const void ** k_mat, const void ** v_mat) const {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return false;
    }
    const layer_entry & l = layers[handle];
    if (!l.k_mat || !l.v_mat) {
        return false;
    }
    if (k_mat) {
        *k_mat = l.k_mat;
    }
    if (v_mat) {
        *v_mat = l.v_mat;
    }
    return true;
}

void kv_stream_manager::set_gather_pool(int32_t handle, const void * k_tensor, const void * k_base,
                                        const void * v_tensor, const void * v_base,
                                        uint32_t pool_ctx_k, uint32_t pool_ctx_v) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return;
    }
    layer_entry & l = layers[handle];

    // grow over the RAM arena: the arena tokens below the new capacity move
    // back into the (larger) pool, the rest of the arena shifts to the new
    // bound. structurally this does not happen (the pool grows to the cap
    // while the arena is empty: the spill starts at the cap), but keep the
    // invariant "arena = [bound, n_kv)" unconditional so the tier query stays
    // simple. counted as MIGRATION, synchronous like gather_migrate
    if (l.cache_id >= 0 && (size_t) l.cache_id < caches.size()) {
        cache_entry & c = caches[l.cache_id];
        auto migrate = [&](bool is_k) {
            const uint32_t old_b = is_k ? l.pool_ctx_k : l.pool_ctx_v;
            const uint32_t new_b = is_k ? pool_ctx_k : pool_ctx_v;
            if (new_b <= old_b) {
                return;
            }
            void ** base = is_k ? &l.ram_k_base : &l.ram_v_base;
            uint32_t * ctx = is_k ? &l.ram_ctx_k : &l.ram_ctx_v;
            const char * new_pool = is_k ? (const char *) k_base : (const char *) v_base;
            const size_t bpt = is_k ? c.bpt_k : c.bpt_v;
            if (!*base || *ctx == 0 || !new_pool) {
                return;
            }
            uint64_t moved = 0, shifted = 0;
            // phase 1: H2D the arena tokens below the new bound into the pool
            // (token t of stream s: pool (s*new_b + t)*bpt, arena (s*ctx + t - old_b)*bpt)
            for (uint32_t s = 0; s < (uint32_t) c.n_stream; ++s) {
                const int n_kv_s = c.n_kv[s];
                const int n_move = n_kv_s > (int) old_b ? std::min<int>((int) (new_b - old_b), n_kv_s - (int) old_b) : 0;
                if (n_move <= 0) {
                    continue;
                }
                if (!kvex_counted_copy(TransferClass::MIGRATION,
                                       (void *) (new_pool + ((size_t) s * new_b + old_b) * bpt),
                                       (const char *) *base + (size_t) s * *ctx * bpt,
                                       (size_t) n_move * bpt, cudaMemcpyHostToDevice, (cudaStream_t) 0)) {
                    fprintf(stderr, "[KVEX] arena grow migration failed (H2D)\n");
                    return;
                }
                moved += (uint64_t) n_move * bpt;
            }
            if (cudaStreamSynchronize((cudaStream_t) 0) != cudaSuccess) {
                fprintf(stderr, "[KVEX] arena grow migration: stream sync failed\n");
                return;
            }
            // phase 2: shift the remaining arena tokens to the new bound and
            // update the arena write pointers
            for (uint32_t s = 0; s < (uint32_t) c.n_stream; ++s) {
                const int n_kv_s = c.n_kv[s];
                if (n_kv_s > (int) new_b) {
                    const size_t shift = (size_t) (new_b - old_b) * bpt;
                    const size_t nb    = (size_t) (n_kv_s - (int) new_b) * bpt;
                    char * slice = (char *) *base + (size_t) s * *ctx * bpt;
                    memmove(slice, slice + shift, nb);
                    shifted += nb;
                }
                const int cs_idx = l.lidx * c.n_stream + s;
                if (cs_idx < (int) (is_k ? c.cs_k.size() : c.cs_v.size())) {
                    comp_stream & cs = is_k ? c.cs_k[cs_idx] : c.cs_v[cs_idx];
                    cs.arena_upto = n_kv_s > (int) new_b ? (uint32_t) (n_kv_s - (int) new_b) : 0u;
                }
            }
            grow_bytes_h2d += moved;
            if (kvex_write_log) {
                // grow over a used arena: the tokens below the new bound go back
                // to VRAM (H2D), the rest shifts (memmove): the immutability
                // audit exception (a) of the investigation
                fprintf(stderr, "[KVEX] wlog arena-migrate %c l%d bound %u -> %u moved=%llu B shifted=%llu B\n",
                        is_k ? 'K' : 'V', l.lidx, old_b, new_b,
                        (unsigned long long) moved, (unsigned long long) shifted);
            }
        };
        migrate(true);
        migrate(false);
    }

    l.k_gather      = k_tensor;
    l.v_gather      = v_tensor;
    l.k_gather_base = k_base;
    l.v_gather_base = v_base;
    l.pool_ctx_k    = pool_ctx_k;
    l.pool_ctx_v    = pool_ctx_v;
}

bool kv_stream_manager::get_gather_pool(int32_t handle, const void ** k_tensor, const void ** v_tensor,
                                        const void ** k_base, const void ** v_base,
                                        uint32_t * pool_ctx_k, uint32_t * pool_ctx_v) const {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return false;
    }
    const layer_entry & l = layers[handle];
    if (!l.k_gather_base || !l.v_gather_base) {
        return false;
    }
    if (k_tensor) {
        *k_tensor = l.k_gather;
    }
    if (v_tensor) {
        *v_tensor = l.v_gather;
    }
    if (k_base) {
        *k_base = l.k_gather_base;
    }
    if (v_base) {
        *v_base = l.v_gather_base;
    }
    if (pool_ctx_k) {
        *pool_ctx_k = l.pool_ctx_k;
    }
    if (pool_ctx_v) {
        *pool_ctx_v = l.pool_ctx_v;
    }
    return true;
}

bool kv_stream_manager::get_gather_tiers(int32_t handle,
                                         uint32_t * n_vram_k, uint32_t * n_vram_v,
                                         const void ** ram_k_base, const void ** ram_v_base,
                                         uint32_t * ram_ctx_k, uint32_t * ram_ctx_v) const {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return false;
    }
    const layer_entry & l = layers[handle];
    if (!l.k_gather_base || !l.v_gather_base) {
        return false;
    }
    // the boundary is the pool capacity: the tokens [0, n_vram) are VRAM
    // resident, the caller clamps per stream with the stream n_kv
    if (n_vram_k) {
        *n_vram_k = l.pool_ctx_k;
    }
    if (n_vram_v) {
        *n_vram_v = l.pool_ctx_v;
    }
    if (ram_k_base) {
        *ram_k_base = l.ram_k_base;
    }
    if (ram_v_base) {
        *ram_v_base = l.ram_v_base;
    }
    if (ram_ctx_k) {
        *ram_ctx_k = l.ram_ctx_k;
    }
    if (ram_ctx_v) {
        *ram_ctx_v = l.ram_ctx_v;
    }
    return true;
}

bool kv_stream_manager::arena_reserve(int32_t handle, uint32_t n_tok) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return false;
    }
    layer_entry & l = layers[handle];
    if (!l.k_gather_base || !l.v_gather_base) {
        return false;
    }
    if ((size_t) l.cache_id >= caches.size()) {
        return false;
    }
    cache_entry & c = caches[l.cache_id];
    // only the tensors whose pool capacity is below n_tok spill: ensure their
    // arena holds the tokens [bound, n_tok) (arena_ensure underflows below)
    if (n_tok > l.pool_ctx_k && !arena_ensure(l, c, true,  l.pool_ctx_k, n_tok)) {
        return false;
    }
    if (n_tok > l.pool_ctx_v && !arena_ensure(l, c, false, l.pool_ctx_v, n_tok)) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// state save/restore over the ring store (docs/KVEX_CROSS_SLOT_ISOLATION.md,
// 2026-12-18). the logical K/V rows of a stream live in the pool/arena/ring,
// not in the k/v tensors (which hold only the ring window): export gathers the
// rows of the cell ranges into a host buffer (store type bytes), import
// scatters them back and rebuilds the chunk metadata. both run at a cache
// boundary (no compute in flight) and are synchronous on return
// ---------------------------------------------------------------------------

bool kv_stream_manager::state_bpt(int32_t cache_id, bool is_k, size_t * bpt) {
    if (!initialized || cache_id < 0 || (size_t) cache_id >= caches.size() || !bpt) {
        return false;
    }
    *bpt = is_k ? caches[cache_id].bpt_k : caches[cache_id].bpt_v;
    return true;
}

// gather the logical rows of the cell ranges of one (layer, stream, tensor)
// into out (store type bytes, rows in range order). the sources of the position
// t: dense -> the pool (t < pool_ctx, device), the arena (t >= pool_ctx, host),
// the ring tail (device); comp -> the LZ4 chunk of t (decompressed on the CPU),
// the store tail. strict (export): a position with no source fails (lost data =
// a manager bug elsewhere). tolerant (import old-state materialization): the
// never-stored positions stay zero
bool kv_stream_manager::state_gather(cache_entry & c, layer_entry & le, int32_t lidx, int32_t s_abs, bool is_k,
                                     const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
                                     int32_t n_kv, char * out, bool tolerant) {
    if (c.ring_size == 0) {
        fprintf(stderr, "[KVEX] state_gather: the ring is off - the tensor path handles the state\n");
        return false;
    }

    const size_t idx  = (size_t) lidx * c.n_stream + s_abs;
    comp_stream & cs  = is_k ? c.cs_k[idx] : c.cs_v[idx];
    ram_pool   & pram = is_k ? c.ram_k[idx] : c.ram_v[idx];
    const int    cblk = is_k ? c.cblk_k : c.cblk_v;
    const size_t bpt  = is_k ? c.bpt_k : c.bpt_v;
    const size_t chunk_raw = is_k ? c.chunk_raw_k : c.chunk_raw_v;
    const int    ring_sz = c.ring_size;

    const char * store = (const char *) (is_k ? le.k : le.v) + (size_t) s_abs * (size_t) (is_k ? c.k_stream_stride : c.v_stream_stride);

    const bool     dense     = is_k ? le.k_gather_base != nullptr : le.v_gather_base != nullptr;
    const char *   pool      = dense ? (const char *) (is_k ? le.k_gather_base : le.v_gather_base) : nullptr;
    const uint32_t pool_ctx  = is_k ? le.pool_ctx_k : le.pool_ctx_v;
    const char *   arena     = is_k ? (const char *) le.ram_k_base : (const char *) le.ram_v_base;
    const uint32_t arena_ctx = is_k ? le.ram_ctx_k : le.ram_ctx_v;

    // the decompress scratch of the comp chunks: the cache-boundary fill scratch
    // of the cache (no fill in flight, the compress path does not run here)
    char * scr_c = c.h_comp;   // the compressed bytes (D2H of a tier-0 chunk)
    char * scr_r = c.h_raw;    // the decompressed chunk

    // D2H + sync on the default stream (the state runs at a cache boundary: no
    // compute in flight, the default stream is free)
    auto d2h = [&](void * dst, const void * src, size_t nb) -> bool {
        if (!kvex_counted_copy(TransferClass::KV_POOL, dst, src, nb, cudaMemcpyDeviceToHost, (cudaStream_t) 0)) {
            return false;
        }
        return cudaStreamSynchronize((cudaStream_t) 0) == cudaSuccess;
    };

    // the source class of the position t in the dense mode: 0 pool, 1 arena,
    // 2 ring tail, 3 no source (the chunk append guarantees the arena), 4
    // evicted from the ring
    auto dense_class = [&](int32_t t) -> int {
        if (t < (int32_t) cs.n_compressed) {
            if (t < (int32_t) pool_ctx) {
                return 0;
            }
            if (arena && (size_t) (t - (int32_t) pool_ctx) < arena_ctx) {
                return 1;
            }
            return 3;
        }
        if (arena && t >= (int32_t) pool_ctx && (size_t) (t - (int32_t) pool_ctx) < cs.arena_upto) {
            return 1;
        }
        if (t < n_kv - ring_sz) {
            return 4;
        }
        return 2;
    };

    int64_t row   = 0;   // the row cursor in out
    int     last_ch = -1;   // the chunk currently in scr_r (comp)

    for (int32_t r = 0; r < n_ranges; ++r) {
        const int32_t from = range_from[r];
        const int32_t to   = range_to[r];
        int32_t t = from;

        if (dense) {
            // the source class is monotonic within a range: copy span by span
            while (t < to) {
                const int cls = dense_class(t);
                int32_t t1 = t + 1;
                while (t1 < to && dense_class(t1) == cls) {
                    ++t1;
                }
                const size_t nb = (size_t) (t1 - t) * bpt;
                char * dst = out + row * bpt;
                if (cls == 0) {
                    // pool span (device): the rows are contiguous in the pool
                    if (!d2h(dst, pool + ((size_t) s_abs * pool_ctx + (size_t) t) * bpt, nb)) {
                        fprintf(stderr, "[KVEX] state_gather: D2H of the pool span failed\n");
                        return false;
                    }
                } else if (cls == 1) {
                    // arena span (host)
                    memcpy(dst, arena + ((size_t) s_abs * arena_ctx + (size_t) (t - (int32_t) pool_ctx)) * bpt, nb);
                } else if (cls == 2) {
                    // ring span (device): contiguous logical rows, slots wrap
                    const int32_t p0    = t % ring_sz;
                    const int32_t first = std::min(t1 - t, ring_sz - p0);
                    if (!d2h(dst, store + (size_t) p0 * bpt, (size_t) first * bpt) ||
                        (t1 - t > first && !d2h(dst + (size_t) first * bpt, store, (size_t) (t1 - t - first) * bpt))) {
                        fprintf(stderr, "[KVEX] state_gather: D2H of the ring span failed\n");
                        return false;
                    }
                } else {
                    // cls 3: manager bug; cls 4: evicted from the ring
                    if (cls == 3 || !tolerant) {
                        fprintf(stderr, "[KVEX] state_gather: position %d of stream %d has no source (cls %d, n_kv %d)\n",
                                t, s_abs, cls, n_kv);
                        return false;
                    }
                    memset(dst, 0, nb);
                }
                row += t1 - t;
                t = t1;
            }
            continue;
        }

        // comp: the rows live in the LZ4 chunks or in the store tail
        while (t < to) {
            if (t < (int32_t) cs.n_compressed) {
                const int32_t ch = t / cblk;
                if (ch != last_ch) {
                    if ((size_t) ch >= cs.off.size()) {
                        fprintf(stderr, "[KVEX] state_gather: chunk %d of stream %d missing (n_compressed %d)\n",
                                ch, s_abs, cs.n_compressed);
                        return false;
                    }
                    bool ok;
                    if (!params.comp) {
                        // raw mode: the chunk holds the raw store bytes
                        ok = cs.tier[ch] == 0 ?
                            d2h(scr_r, (const void *) cs.off[ch], chunk_raw) :
                            (memcpy(scr_r, pool_at_ram(pram, cs.off[ch]), chunk_raw), true);
                    } else {
                        // decompress on the CPU: the nvCOMP output is the standard
                        // LZ4 block format, the same the CPU compress path emits
                        const char * csrc;
                        if (cs.tier[ch] == 0) {
                            ok  = d2h(scr_c, (const void *) cs.off[ch], cs.n_comp[ch]);
                            csrc = scr_c;
                        } else {
                            ok   = true;
                            csrc = pool_at_ram(pram, cs.off[ch]);
                        }
                        if (ok && LZ4_decompress_safe(csrc, scr_r, (int) cs.n_comp[ch], (int) chunk_raw) != (int) chunk_raw) {
                            fprintf(stderr, "[KVEX] state_gather: LZ4 decompress of chunk %d failed\n", ch);
                            ok = false;
                        }
                    }
                    if (!ok) {
                        fprintf(stderr, "[KVEX] state_gather: cannot read chunk %d of stream %d\n", ch, s_abs);
                        return false;
                    }
                    last_ch = ch;
                }
                memcpy(out + row * bpt, scr_r + (size_t) (t % cblk) * bpt, bpt);
                ++row;
                ++t;
                continue;
            }

            // the store tail: the contiguous rows [t, to) live in the ring (the
            // tail is shorter than a chunk, so shorter than the ring)
            const int32_t win0 = n_kv - ring_sz;
            if (t < win0) {
                if (!tolerant) {
                    fprintf(stderr, "[KVEX] state_gather: tail of stream %d evicted from the ring (win0 %d)\n", s_abs, win0);
                    return false;
                }
                memset(out + row * bpt, 0, (size_t) (win0 - t) * bpt);
                row += win0 - t;
                t = win0;
            }
            const int32_t n_t = to - t;
            if (n_t > 0) {
                const int32_t p0    = t % ring_sz;
                const int32_t first = std::min(n_t, ring_sz - p0);
                if (!d2h(out + row * bpt, store + (size_t) p0 * bpt, (size_t) first * bpt) ||
                    (n_t > first && !d2h(out + (row + first) * bpt, store, (size_t) (n_t - first) * bpt))) {
                    fprintf(stderr, "[KVEX] state_gather: D2H of the store tail failed\n");
                    return false;
                }
                row += n_t;
            }
            t = to;
        }
    }

    return true;
}

bool kv_stream_manager::state_export(int32_t handle, int32_t s_abs, bool is_k,
                                     const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
                                     int32_t n_kv, void * out) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size() || !out) {
        return false;
    }
    layer_entry & le = layers[handle];
    if ((size_t) le.cache_id >= caches.size()) {
        return false;
    }
    cache_entry & c = caches[le.cache_id];
    if (c.ring_size == 0) {
        fprintf(stderr, "[KVEX] state_export: the ring is off - the tensor path handles the state\n");
        return false;
    }
    if (s_abs < 0 || s_abs >= c.n_stream || le.lidx >= c.n_layer) {
        fprintf(stderr, "[KVEX] state_export: invalid layer/stream (lidx %d, s_abs %d)\n", le.lidx, s_abs);
        return false;
    }
    if (!state_ranges_ok(range_from, range_to, n_ranges, n_kv)) {
        fprintf(stderr, "[KVEX] state_export: invalid cell ranges (n_kv %d)\n", n_kv);
        return false;
    }

    // the state runs outside the graph: the current device is not the layer
    // device, derive it from the store pointer (as in the gather migrate)
    int cur_dev = -1;
    (void) cudaGetDevice(&cur_dev);
    const int dev = state_dev_of(is_k ? le.k : le.v);
    if (dev < 0) {
        fprintf(stderr, "[KVEX] state_export: cannot derive the device of the store\n");
        return false;
    }
    (void) cudaSetDevice(dev);

    const bool ok = state_gather(c, le, le.lidx, s_abs, is_k, range_from, range_to, n_ranges, n_kv, (char *) out, false);

    if (cur_dev >= 0) {
        (void) cudaSetDevice(cur_dev);
    }
    return ok;
}

bool kv_stream_manager::state_import(int32_t handle, int32_t s_abs, bool is_k,
                                     const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
                                     int32_t n_kv, const void * in) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size() || !in) {
        return false;
    }
    layer_entry & le = layers[handle];
    if ((size_t) le.cache_id >= caches.size()) {
        return false;
    }
    cache_entry & c = caches[le.cache_id];
    if (c.ring_size == 0) {
        fprintf(stderr, "[KVEX] state_import: the ring is off - the tensor path handles the state\n");
        return false;
    }
    if (s_abs < 0 || s_abs >= c.n_stream || le.lidx >= c.n_layer) {
        fprintf(stderr, "[KVEX] state_import: invalid layer/stream (lidx %d, s_abs %d)\n", le.lidx, s_abs);
        return false;
    }
    if (!state_ranges_ok(range_from, range_to, n_ranges, n_kv)) {
        fprintf(stderr, "[KVEX] state_import: invalid cell ranges (n_kv %d)\n", n_kv);
        return false;
    }

    // the state runs outside the graph: the current device is not the layer
    // device, derive it from the store pointer (as in the gather migrate)
    int cur_dev = -1;
    (void) cudaGetDevice(&cur_dev);
    const int dev = state_dev_of(is_k ? le.k : le.v);
    if (dev < 0) {
        fprintf(stderr, "[KVEX] state_import: cannot derive the device of the store\n");
        return false;
    }
    (void) cudaSetDevice(dev);

    const bool ok = state_scatter(c, le, le.lidx, s_abs, is_k, range_from, range_to, n_ranges, n_kv, (const char *) in);

    // the chunk H2D of the comp re-append is async on the default stream: the
    // rebuilt chunks must land before the graph restarts
    if (ok) {
        (void) cudaStreamSynchronize((cudaStream_t) 0);
    }

    if (cur_dev >= 0) {
        (void) cudaSetDevice(cur_dev);
    }
    return ok;
}

// scatter the logical rows of the cell ranges into the store of one
// (layer, stream, tensor) and rebuild its chunk metadata. in: the row buffer
// (n_rows * bpt bytes, rows in range order). dense overwrites the fixed
// pool/arena offsets in place and refills the ring tail; comp materializes the
// old rows, frees the chunks and re-appends from the position-ordered rows
bool kv_stream_manager::state_scatter(cache_entry & c, layer_entry & le, int32_t lidx, int32_t s_abs, bool is_k,
                                      const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
                                      int32_t n_kv, const char * in) {
    if (c.ring_size == 0) {
        fprintf(stderr, "[KVEX] state_scatter: the ring is off - the tensor path handles the state\n");
        return false;
    }

    const size_t idx  = (size_t) lidx * c.n_stream + s_abs;
    comp_stream & cs  = is_k ? c.cs_k[idx] : c.cs_v[idx];
    ram_pool   & pram = is_k ? c.ram_k[idx] : c.ram_v[idx];
    const int    cblk = is_k ? c.cblk_k : c.cblk_v;
    const size_t bpt  = is_k ? c.bpt_k : c.bpt_v;
    const size_t chunk_raw = is_k ? c.chunk_raw_k : c.chunk_raw_v;
    const size_t chunk_bound = is_k ? c.chunk_bound_k : c.chunk_bound_v;
    const int    ring_sz = c.ring_size;

    const char * store = (const char *) (is_k ? le.k : le.v) + (size_t) s_abs * (size_t) (is_k ? c.k_stream_stride : c.v_stream_stride);

    const bool     dense     = is_k ? le.k_gather_base != nullptr : le.v_gather_base != nullptr;
    const char *   pool      = dense ? (const char *) (is_k ? le.k_gather_base : le.v_gather_base) : nullptr;
    const uint32_t pool_ctx  = is_k ? le.pool_ctx_k : le.pool_ctx_v;
    const char *   arena     = is_k ? (const char *) le.ram_k_base : (const char *) le.ram_v_base;
    uint32_t       arena_ctx = is_k ? le.ram_ctx_k : le.ram_ctx_v;

    // H2D + sync on the default stream (the rows must land before the graph
    // restarts)
    auto h2d = [&](void * dst, const void * src, size_t nb) -> bool {
        if (!kvex_counted_copy(TransferClass::KV_POOL, dst, src, nb, cudaMemcpyHostToDevice, (cudaStream_t) 0)) {
            return false;
        }
        return cudaStreamSynchronize((cudaStream_t) 0) == cudaSuccess;
    };

    const int n_full   = (n_kv / cblk) * cblk;   // the rebuilt chunk extent
    const int n_chunks = n_full / cblk;

    if (dense) {
        // the rows at or above the pool capacity go to the arena: make sure it
        // holds the whole rebuilt range
        if (n_kv > (int) pool_ctx && !arena_ensure(le, c, is_k, pool_ctx, (uint32_t) n_kv)) {
            return false;
        }
        // the arena may have grown and moved: re-derive the pointers
        arena     = is_k ? (const char *) le.ram_k_base : (const char *) le.ram_v_base;
        arena_ctx = is_k ? le.ram_ctx_k : le.ram_ctx_v;

        // rebuild the chunk metadata from scratch: the dense chunks hold the
        // fixed pool/arena offsets of the current store (the pool may have grown
        // or migrated between save and restore), nothing is freed (the decode
        // re-append overwrites the region, as in the spec rewind)
        cs.off.clear();
        cs.n_comp.clear();
        cs.tier.clear();
        cs.off.reserve((size_t) n_chunks);
        cs.n_comp.reserve((size_t) n_chunks);
        cs.tier.reserve((size_t) n_chunks);
        for (int32_t j = 0; j < n_chunks; ++j) {
            const int32_t tok0 = j * cblk;
            if (tok0 >= (int32_t) pool_ctx) {
                if (!arena) {
                    fprintf(stderr, "[KVEX] state_scatter: chunk %d is above the pool capacity but the arena is missing\n", j);
                    return false;
                }
                cs.off.push_back((uint64_t) (uintptr_t) (arena + ((size_t) s_abs * arena_ctx + (size_t) (tok0 - (int32_t) pool_ctx)) * bpt));
                cs.tier.push_back(1);
            } else {
                cs.off.push_back((uint64_t) (uintptr_t) (pool + ((size_t) s_abs * pool_ctx + (size_t) tok0) * bpt));
                cs.tier.push_back(0);
            }
            cs.n_comp.push_back((uint32_t) chunk_raw);
        }

        // write the covered rows: pool / arena below the chunk extent, ring for
        // the tail. the uncovered rows keep the store content (free cells: the
        // tensor path leaves the same garbage there)
        int64_t row = 0;
        for (int32_t r = 0; r < n_ranges; ++r) {
            const int32_t from     = range_from[r];
            const int32_t to       = range_to[r];
            const int32_t chunk_to = std::min(to, n_full);

            int32_t t = from;
            while (t < chunk_to) {
                const int32_t n_pool = std::min(chunk_to, (int32_t) pool_ctx) - t;
                const char * src = in + row * bpt;
                if (n_pool > 0) {
                    if (!h2d((char *) pool + ((size_t) s_abs * pool_ctx + (size_t) t) * bpt, src, (size_t) n_pool * bpt)) {
                        fprintf(stderr, "[KVEX] state_scatter: H2D of the pool rows failed\n");
                        return false;
                    }
                    row += n_pool;
                    t   += n_pool;
                }
                if (t < chunk_to) {
                    const int32_t n_a = chunk_to - t;
                    memcpy((char *) arena + ((size_t) s_abs * arena_ctx + (size_t) (t - (int32_t) pool_ctx)) * bpt,
                           in + row * bpt, (size_t) n_a * bpt);
                    row += n_a;
                    t   += n_a;
                }
            }

            const int32_t tail_from = std::max(from, n_full);
            if (to > tail_from) {
                // tail rows: the ring slots (contiguous logical rows, wrap)
                const int32_t n_t   = to - tail_from;
                const char * src    = in + row * bpt;
                const int32_t p0    = tail_from % ring_sz;
                const int32_t first = std::min(n_t, ring_sz - p0);
                if (!h2d((char *) store + (size_t) p0 * bpt, src, (size_t) first * bpt) ||
                    (n_t > first && !h2d((char *) store, src + (size_t) first * bpt, (size_t) (n_t - first) * bpt))) {
                    fprintf(stderr, "[KVEX] state_scatter: H2D of the ring tail failed\n");
                    return false;
                }
                row += n_t;
            }
        }

        cs.n_compressed = n_full;
        cs.n_seen       = n_kv;
        cs.mat_dirty    = true;
        // the arena write pointer: the arena holds the committed tokens
        // [pool_ctx, n_full) (the tail [n_full, n_kv) lives in the ring until
        // the next fill appends it), zero when the rebuild fits the pool
        cs.arena_upto = n_full > (int) pool_ctx ? (uint32_t) (n_full - (int) pool_ctx) : 0u;
        c.n_kv[s_abs] = n_kv;
        return true;
    }

    // comp: two passes. (1) materialize all the rows of the rebuilt stream in
    // a transient host buffer (the covered rows from in, the rest from the old
    // state, zero where no source remains); (2) free the old chunks and
    // re-append the rebuilt ones in ascending order, then refill the ring tail
    char * merged = (char *) malloc((size_t) n_kv * bpt);
    if (!merged) {
        fprintf(stderr, "[KVEX] state_scatter: merged buffer alloc failed (%zu bytes)\n", (size_t) n_kv * bpt);
        return false;
    }

    // (1a) the covered rows: the rows of in are in range order, merged holds
    // them at the absolute cell position (the ranges may have gaps)
    {
        int64_t src_row = 0;
        for (int32_t r = 0; r < n_ranges; ++r) {
            const int64_t n = range_to[r] - range_from[r];
            memcpy(merged + (int64_t) range_from[r] * bpt, in + src_row * bpt, (size_t) n * bpt);
            src_row += n;
        }
    }

    // (1b) the uncovered rows: the old state, tolerant (zero where no source
    // remains: never stored or evicted). each gap is gathered into merged at
    // its absolute position
    {
        int32_t prev = 0;
        for (int32_t r = 0; r <= n_ranges; ++r) {
            const int32_t gap_from = prev;
            const int32_t gap_to   = r < n_ranges ? range_from[r] : n_kv;
            prev = r < n_ranges ? range_to[r] : n_kv;
            if (gap_to <= gap_from) {
                continue;
            }
            const int32_t gf[1] = { gap_from };
            const int32_t gt[1] = { gap_to };
            if (!state_gather(c, le, lidx, s_abs, is_k, gf, gt, 1, n_kv, merged + (size_t) gap_from * bpt, true)) {
                fprintf(stderr, "[KVEX] state_scatter: old-state materialization of the gap [%d, %d) failed\n", gap_from, gap_to);
                free(merged);
                return false;
            }
        }
    }

    // (2a) free the old chunks of this (layer, stream, tensor): the VRAM ones
    // go back to the pool of the device that holds them (the entry usage is
    // non-zero on that device only, stable per-layer placement), the RAM pool
    // usage drops to 0 (the slabs stay allocated, reused from offset 0)
    {
        int cur_dev = -1;
        (void) cudaGetDevice(&cur_dev);
        for (auto & e : c.comp_dev) {
            cudaSetDevice(e.first);
            entry_vram & ev = is_k ? e.second.vram_k[idx] : e.second.vram_v[idx];
            if (ev.used == 0) {
                continue;
            }
            for (size_t j = 0; j < cs.off.size(); ++j) {
                if (cs.tier[j] == 0) {
                    vram_free(e.second, ev, (void *) cs.off[j], cs.n_comp[j], (cudaStream_t) 0);
                }
            }
            ev.used = 0;
            e.second.pool_exhausted = false;
            e.second.pool_exhausted_logged = false;
        }
        if (cur_dev >= 0) {
            (void) cudaSetDevice(cur_dev);
        }
        pram.used = 0;
    }

    cs.off.clear();
    cs.n_comp.clear();
    cs.tier.clear();

    // (2b) re-append the rebuilt chunks in ascending order (the RAM chunks of
    // an entry must stay contiguous for the fill batches, so they land as the
    // VRAM pool exhausts, the same order invariant as the compress path)
    {
        const int dev = state_dev_of(is_k ? le.k : le.v);
        if (dev < 0) {
            fprintf(stderr, "[KVEX] state_scatter: cannot derive the device of the store\n");
            free(merged);
            return false;
        }
        if (!comp_dev_ensure(c, dev, (cudaStream_t) 0)) {
            free(merged);
            return false;
        }
        device_comp & dc = c.comp_dev[dev];
        entry_vram  & ev = is_k ? dc.vram_k[idx] : dc.vram_v[idx];

        for (int j = 0; j < n_chunks; ++j) {
            const char * lsrc = merged + (size_t) j * (size_t) cblk * bpt;
            const char * csrc = lsrc;
            size_t nb = chunk_raw;
            if (params.comp) {
                // CPU LZ4: the same block format the GPU compress emits, the
                // decompress paths accept both
                const int n = LZ4_compress_default(lsrc, c.h_comp, (int) chunk_raw, (int) chunk_bound);
                if (n <= 0) {
                    fprintf(stderr, "[KVEX] state_scatter: LZ4 compress failed (chunk %d)\n", j);
                    free(merged);
                    return false;
                }
                nb   = (size_t) n;
                csrc = c.h_comp;
            }
            void * ptr = nullptr;
            uint64_t off;
            uint8_t tier;
            if (vram_alloc(dc, ev, nb, (cudaStream_t) 0, &ptr)) {
                off  = (uint64_t) (uintptr_t) ptr;
                tier = 0;
                if (!kvex_counted_copy(TransferClass::KV_POOL, ptr, csrc, nb, cudaMemcpyHostToDevice, (cudaStream_t) 0)) {
                    fprintf(stderr, "[KVEX] state_scatter: H2D of the chunk failed (chunk %d)\n", j);
                    free(merged);
                    return false;
                }
            } else {
                // the pool is full or OOM: the chunk degrades to the RAM tier
                const int64_t o = pool_append_ram(pram, nb);
                if (o < 0) {
                    fprintf(stderr, "[KVEX] state_scatter: KV pools full (%llu B VRAM, %llu B RAM) - free VRAM/RAM or lower -c\n",
                            (unsigned long long) ev.used, (unsigned long long) pram.used);
                    free(merged);
                    return false;
                }
                memcpy(pool_at_ram(pram, (uint64_t) o), csrc, nb);
                off  = (uint64_t) o;
                tier = 1;
            }
            cs.off.push_back(off);
            cs.n_comp.push_back((uint32_t) nb);
            cs.tier.push_back(tier);
        }
    }

    // (2c) the ring tail: the rows [n_full, n_kv) into the ring slots (the tail
    // is shorter than a chunk, so shorter than the ring). the ring window below
    // them is never read again: the next fill re-materializes the pool tail
    // from the ring, the next append reads [n_full, ...)
    if (n_kv > n_full) {
        const int32_t n_t   = n_kv - n_full;
        const char * src    = merged + (size_t) n_full * bpt;
        const int32_t p0    = n_full % ring_sz;
        const int32_t first = std::min(n_t, ring_sz - p0);
        if (!h2d((char *) store + (size_t) p0 * bpt, src, (size_t) first * bpt) ||
            (n_t > first && !h2d((char *) store, src + (size_t) first * bpt, (size_t) (n_t - first) * bpt))) {
            fprintf(stderr, "[KVEX] state_scatter: H2D of the ring tail failed\n");
            free(merged);
            return false;
        }
    }

    cs.n_compressed = n_full;
    cs.n_seen       = n_kv;
    cs.mat_dirty    = true;
    cs.arena_upto   = 0;   // the comp mode does not use the arena
    c.n_kv[s_abs]   = n_kv;

    free(merged);
    return true;
}

// D2D migrate a gather pool to a new (larger) buffer for grow. the caller has
// already synchronized the scheduler, so no compute reads the old pool anymore.
// per stream s, copy old_pool_ctx tokens from old_base + s*old_ctx*bpt to
// new_base + s*new_ctx*bpt (the unused tail holds garbage, FA never reads it).
// counted as MIGRATION / D2D (same-device, not PCIe). synchronous on return.
bool kv_stream_manager::gather_migrate(const void * old_k, const void * old_v,
                                       uint32_t old_pool_ctx_k, uint32_t old_pool_ctx_v,
                                       const void * new_k, const void * new_v,
                                       uint32_t new_pool_ctx_k, uint32_t new_pool_ctx_v,
                                       uint32_t n_stream, size_t bpt_k, size_t bpt_v) {
    if (!old_k || !old_v || !new_k || !new_v || n_stream == 0) {
        return false;
    }
    // the device that owns the old pool: derive it from the pointer (the caller
    // runs during graph build, where the current device is not the pool device)
    cudaPointerAttributes attr;
    KVEX_CUDA_CHECK(cudaPointerGetAttributes(&attr, old_k), false);
    KVEX_CUDA_CHECK(cudaSetDevice(attr.device), false);

    const char * ok = (const char *) old_k;
    const char * ov = (const char *) old_v;
    char * nk = (char *) new_k;
    char * nv = (char *) new_v;

    uint64_t moved_k = 0, moved_v = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        const char * src_k = ok + (size_t) s * old_pool_ctx_k * bpt_k;
        char * dst_k = nk + (size_t) s * new_pool_ctx_k * bpt_k;
        if (!kvex_counted_copy(TransferClass::MIGRATION, dst_k, src_k,
                               (size_t) old_pool_ctx_k * bpt_k, cudaMemcpyDeviceToDevice, (cudaStream_t) 0)) {
            fprintf(stderr, "[KVEX] gather pool migrate failed (K stream %u)\n", s);
            return false;
        }
        moved_k += (uint64_t) old_pool_ctx_k * bpt_k;
        const char * src_v = ov + (size_t) s * old_pool_ctx_v * bpt_v;
        char * dst_v = nv + (size_t) s * new_pool_ctx_v * bpt_v;
        if (!kvex_counted_copy(TransferClass::MIGRATION, dst_v, src_v,
                               (size_t) old_pool_ctx_v * bpt_v, cudaMemcpyDeviceToDevice, (cudaStream_t) 0)) {
            fprintf(stderr, "[KVEX] gather pool migrate failed (V stream %u)\n", s);
            return false;
        }
        moved_v += (uint64_t) old_pool_ctx_v * bpt_v;
    }
    // the copies are async on the null stream: wait so the caller can free the
    // old buffer as soon as this returns
    KVEX_CUDA_CHECK(cudaStreamSynchronize((cudaStream_t) 0), false);
    grow_bytes_d2d += moved_k + moved_v;
    if (kvex_write_log) {
        // grow event: the whole used region is relocated D2D (on-device, once
        // per event, not PCIe): immutability audit exception (a)
        fprintf(stderr, "[KVEX] wlog pool-migrate pool %u -> %u tok/stream, ns=%u moved K=%llu B V=%llu B (D2D)\n",
                old_pool_ctx_k, new_pool_ctx_k, n_stream,
                (unsigned long long) moved_k, (unsigned long long) moved_v);
    }
    return true;
}

void kv_stream_manager::set_cache_obj(int32_t cache_id, void * cache_obj) {
    if (!initialized || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return;
    }
    caches[cache_id].cache_obj = cache_obj;
}

void * kv_stream_manager::cache_obj(int32_t handle) const {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        return nullptr;
    }
    const int32_t cache_id = layers[handle].cache_id;
    if (cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return nullptr;
    }
    return caches[cache_id].cache_obj;
}

bool kv_stream_manager::mat_ptr(int32_t handle, int dev, void ** k, void ** v,
                                size_t * k_stream_bytes, size_t * v_stream_bytes,
                                size_t * bpt_k, size_t * bpt_v) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size() || params.mat_streams <= 0) {
        return false;
    }
    const layer_entry & l = layers[handle];
    if ((size_t) l.cache_id >= caches.size()) {
        return false;
    }
    const cache_entry & c = caches[l.cache_id];
    auto dc_it = c.comp_dev.find(dev);
    if (dc_it == c.comp_dev.end() || !dc_it->second.mat_k) {
        return false;
    }
    *k = dc_it->second.mat_k;
    *v = dc_it->second.mat_v;
    if (k_stream_bytes) {
        *k_stream_bytes = dc_it->second.mat_k_stream_bytes;
    }
    if (v_stream_bytes) {
        *v_stream_bytes = dc_it->second.mat_v_stream_bytes;
    }
    if (bpt_k) {
        *bpt_k = c.bpt_k;
    }
    if (bpt_v) {
        *bpt_v = c.bpt_v;
    }
    return true;
}

bool kv_stream_manager::attn(int32_t handle, void * comp_stream,
                             const float * q_dev, float * out_dev,
                             int n_q, int n_stream,
                             int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                             float scale) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        fprintf(stderr, "[KVEX] attn with an invalid handle %d\n", handle);
        return false;
    }
    if (n_q <= 0 || n_stream <= 0) {
        return false;
    }

    layer_entry & l = layers[handle];
    cache_entry & c = caches[l.cache_id];
    if (n_stream != c.ns) {
        fprintf(stderr, "[KVEX] n_stream %d != ubatch n_stream %d\n", n_stream, c.ns);
        return false;
    }

    // dev-only: the first attn layer (cache 0, lidx 0) is the per-forward
    // anchor: time this call on the host and on the GPU. the event pair is
    // drained on the next anchor call, by which time it is complete
    bool is_anchor = params.comp && l.cache_id == 0 && l.lidx == 0;
    if (is_anchor) {
        anchor_drain();
    }

    // the backend sets the current device for this op; stream to it
    int dev;
    KVEX_CUDA_CHECK(cudaGetDevice(&dev), false);

    // log the device this layer lands on, per (layer, device): the placement is
    // decided by the scheduler, this shows where each layer actually runs
    if (!(l.seen_dev_mask & (1 << dev))) {
        l.seen_dev_mask |= 1 << dev;
        fprintf(stderr, "[KVEX] cache %d layer %d: first attn on device %d (n_q=%d)\n",
                l.cache_id, l.lidx, dev, n_q);
    }

    // the staging is device memory: allocate it on first use per device
    // the F16 slots are always allocated; the q8_0 slots only when that store
    // is q8_0 (the dequant output lands in the F16 slot)
    auto it = c.staging.find(dev);
    if (it == c.staging.end()) {
        const size_t slot_f16 = (size_t) params.block_size * (size_t) c.n_head_kv * (size_t) c.head_dim * sizeof(half);
        const size_t slot_q8  = (size_t) params.block_size * (size_t) c.n_head_kv * ((size_t) c.head_dim / 32) * 34;
        device_staging stg;
        bool ok = true;
        for (int i = 0; i < 2 && ok; ++i) {
            stg.k_q8[i]  = nullptr;
            stg.v_q8[i]  = nullptr;
            stg.k_f16[i] = nullptr;
            stg.v_f16[i] = nullptr;
            if (c.k_q8) { ok = (cudaMalloc(&stg.k_q8[i], slot_q8) == cudaSuccess); }
            if (ok && c.v_q8) { ok = (cudaMalloc(&stg.v_q8[i], slot_q8) == cudaSuccess); }
            if (ok) { ok = (cudaMalloc(&stg.k_f16[i], slot_f16) == cudaSuccess); }
            if (ok) { ok = (cudaMalloc(&stg.v_f16[i], slot_f16) == cudaSuccess); }
        }
        if (!ok) {
            for (int j = 0; j < 2; ++j) {
                if (stg.k_q8[j]) { cudaFree(stg.k_q8[j]); }
                if (stg.v_q8[j]) { cudaFree(stg.v_q8[j]); }
                if (stg.k_f16[j]) { cudaFree(stg.k_f16[j]); }
                if (stg.v_f16[j]) { cudaFree(stg.v_f16[j]); }
            }
            fprintf(stderr, "[KVEX] staging alloc failed (%zu bytes per F16 slot)\n", slot_f16);
            return false;
        }
        fprintf(stderr, "[KVEX] cache %d: staging allocated on device %d (%zu bytes per F16 slot%s)\n",
                l.cache_id, dev, slot_f16, (c.k_q8 || c.v_q8) ? ", with q8_0 slots" : "");
        it = c.staging.emplace(dev, stg).first;
    }
    const device_staging & stg = it->second;

    cudaStream_t s = (cudaStream_t) comp_stream;

    cudaEvent_t a_e0 = nullptr, a_e1 = nullptr;
    std::chrono::steady_clock::time_point a_t0;
    if (is_anchor) {
        if (cudaEventCreate(&a_e0) != cudaSuccess || cudaEventCreate(&a_e1) != cudaSuccess) {
            (void) cudaGetLastError();
            is_anchor = false;
        } else {
            cudaEventRecord(a_e0, s);
            a_t0 = std::chrono::steady_clock::now();
        }
    }

    const int hd        = c.head_dim;
    const int n_head    = c.n_head;
    const int n_head_kv = c.n_head_kv;
    const int block     = params.block_size;

    // q strides in elements (the tensor strides are in bytes)
    const int64_t q_nb1_el = q_nb1 / sizeof(float);
    const int64_t q_nb2_el = q_nb2 / sizeof(float);
    const int64_t q_nb3_el = q_nb3 / sizeof(float);

    // out is the FA layout [head_dim, n_head, n_q, n_stream], contiguous
    const size_t out_slab = (size_t) hd * (size_t) n_head * (size_t) n_q;

    // online-softmax workspace for one pass, reused across the streams
    const size_t n_acc = (size_t) n_q * (size_t) n_head * (size_t) hd;
    const size_t n_m   = (size_t) n_q * (size_t) n_head;

    float * acc = nullptr;
    float * mst = nullptr;
    float * lst = nullptr;
    KVEX_CUDA_CHECK(cudaMallocAsync(&acc, n_acc * sizeof(float), s), false);
    KVEX_CUDA_CHECK(cudaMallocAsync(&mst, n_m * sizeof(float), s), false);
    KVEX_CUDA_CHECK(cudaMallocAsync(&lst, n_m * sizeof(float), s), false);

    // load one KV block of a single tensor (K or V) into the staging slots for
    // block b_idx. if the store is q8_0, copy the q8_0 bytes then dequantize
    // them into the F16 slot; otherwise copy the F16 bytes straight into the
    // F16 slot (byte-identical to the original single-type copy)
    const auto load_block = [&](bool is_q8, const char * hp, void * q8_slot, void * f16_slot,
                                int b_idx, int n_act) -> bool {
        const size_t elems_per_token = (size_t) n_head_kv * (size_t) hd;
        const size_t bytes_per_token = is_q8 ? (elems_per_token / 32) * 34 : elems_per_token * sizeof(half);
        const size_t off = (size_t) b_idx * block * bytes_per_token;
        const size_t nb  = (size_t) n_act * bytes_per_token;
        if (is_q8) {
            if (!kvex_counted_copy(TransferClass::KV_POOL, q8_slot, hp + off, nb, cudaMemcpyHostToDevice, s)) {
                fprintf(stderr, "[KVEX] H2D copy failed (q8_0 block %d)\n", b_idx);
                return false;
            }
            kvex_fa_launch_dequant_q8(q8_slot, (half *) f16_slot, n_act * (int) elems_per_token, s);
        } else {
            if (!kvex_counted_copy(TransferClass::KV_POOL, f16_slot, hp + off, nb, cudaMemcpyHostToDevice, s)) {
                fprintf(stderr, "[KVEX] H2D copy failed (F16 block %d)\n", b_idx);
                return false;
            }
        }
        return true;
    };

    // compressed path: the complete chunks live in the pools (LZ4), the
    // partial tail streams raw from the store (host, or the device ring)
    if (params.comp) {
        for (int st = 0; st < c.ns; ++st) {
            const int s_abs  = c.s0 + st;
            const int n_kv_s = c.n_kv[s_abs];

            const char  * k_s = (const char *) l.k + (size_t) s_abs * c.k_stream_stride;
            const char  * v_s = (const char *) l.v + (size_t) s_abs * c.v_stream_stride;
            const float * q_s = q_dev + (size_t) st * q_nb3_el;
            float       * o_s = out_dev + (size_t) st * out_slab;

            if (n_kv_s <= 0) {
                // no valid KV: this stream's output rows are zero
                comp_rewind(c, dev, l.lidx, s_abs, 0, comp_stream);
                KVEX_CUDA_CHECK(cudaMemsetAsync(o_s, 0, out_slab * sizeof(float), s), false);
                continue;
            }

            if (!comp_compress_new(c, dev, k_s, v_s, l.lidx, s_abs, n_kv_s, comp_stream)) {
                return false;
            }

            kvex_fa_launch_reset(acc, mst, lst, n_q, n_head, hd, s);

            const int n_blocks = (n_kv_s + block - 1) / block;

            if (!load_block_comp(c, dev, stg, k_s, v_s, l.lidx, s_abs, 0, n_kv_s, 0, comp_stream)) {
                return false;
            }

            for (int b = 0; b < n_blocks; ++b) {
                // prefetch block b+1 into the other slot; everything is enqueued
                // on s, so the copy into slot (b+1)&1 cannot race the kernel of b&1
                if (b + 1 < n_blocks) {
                    if (!load_block_comp(c, dev, stg, k_s, v_s, l.lidx, s_abs, b + 1, n_kv_s, (b + 1) & 1, comp_stream)) {
                        return false;
                    }
                }

                const int b_act = std::min(block, n_kv_s - b * block);
                kvex_fa_launch_block(q_s, (const half *) stg.k_f16[b & 1], (const half *) stg.v_f16[b & 1],
                        acc, mst, lst, scale,
                        n_q, n_head, n_head_kv, hd, b_act, b * block, n_kv_s - n_q,
                        q_nb1_el, q_nb2_el, (size_t) block, s);
            }

            kvex_fa_launch_finalize(acc, lst, o_s, n_q, n_head, hd, s);

            if (is_anchor && st == 0) {
                // one anchor measurement per forward: the host wall time of
                // this call (the API enqueue of all the blocks) and the GPU
                // time of the attention (decompress + dequant + FA)
                cudaEventRecord(a_e1, s);
                const double t_host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a_t0).count();
                anchor_events.emplace_back((void *) a_e0, (void *) a_e1);
                anchor_t_host += t_host_ms;
                if (++anchor_count % 32 == 0) {
                    anchor_print(dev, c, l);
                }
            }
        }

        KVEX_CUDA_CHECK(cudaFreeAsync(acc, s), false);
        KVEX_CUDA_CHECK(cudaFreeAsync(mst, s), false);
        KVEX_CUDA_CHECK(cudaFreeAsync(lst, s), false);
        return true;
    }

    for (int st = 0; st < c.ns; ++st) {
        const int s_abs  = c.s0 + st;
        const int n_kv_s = c.n_kv[s_abs];

        const char  * k_s = (const char *) l.k + (size_t) s_abs * c.k_stream_stride;
        const char  * v_s = (const char *) l.v + (size_t) s_abs * c.v_stream_stride;
        const float * q_s = q_dev + (size_t) st * q_nb3_el;
        float       * o_s = out_dev + (size_t) st * out_slab;

        if (n_kv_s <= 0) {
            // no valid KV: this stream's output rows are zero
            KVEX_CUDA_CHECK(cudaMemsetAsync(o_s, 0, out_slab * sizeof(float), s), false);
            continue;
        }

        kvex_fa_launch_reset(acc, mst, lst, n_q, n_head, hd, s);

        const int n_blocks = (n_kv_s + block - 1) / block;

        // load block 0 into slot 0 before the loop starts
        if (!load_block(c.k_q8, k_s, stg.k_q8[0], stg.k_f16[0], 0, std::min(block, n_kv_s))) {
            return false;
        }
        if (!load_block(c.v_q8, v_s, stg.v_q8[0], stg.v_f16[0], 0, std::min(block, n_kv_s))) {
            return false;
        }

        for (int b = 0; b < n_blocks; ++b) {
            // prefetch block b+1 into the other slot; everything is enqueued on
            // s, so the copy into slot (b+1)&1 cannot race the kernel of b&1
            if (b + 1 < n_blocks) {
                const int n_act = std::min(block, n_kv_s - (b + 1) * block);
                if (!load_block(c.k_q8, k_s, stg.k_q8[(b + 1) & 1], stg.k_f16[(b + 1) & 1], b + 1, n_act)) {
                    return false;
                }
                if (!load_block(c.v_q8, v_s, stg.v_q8[(b + 1) & 1], stg.v_f16[(b + 1) & 1], b + 1, n_act)) {
                    return false;
                }
            }

            const int b_act = std::min(block, n_kv_s - b * block);
            kvex_fa_launch_block(q_s, (const half *) stg.k_f16[b & 1], (const half *) stg.v_f16[b & 1],
                    acc, mst, lst, scale,
                    n_q, n_head, n_head_kv, hd, b_act, b * block, n_kv_s - n_q,
                    q_nb1_el, q_nb2_el, (size_t) block, s);
        }

        kvex_fa_launch_finalize(acc, lst, o_s, n_q, n_head, hd, s);
    }

    KVEX_CUDA_CHECK(cudaFreeAsync(acc, s), false);
    KVEX_CUDA_CHECK(cudaFreeAsync(mst, s), false);
    KVEX_CUDA_CHECK(cudaFreeAsync(lst, s), false);

    // dev-only: on the first decode step the prefill is done, so the host
    // store is complete; dump it for offline analysis
    if (dump_pending && n_q == 1 && c.n_kv[c.s0] > 1) {
        KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
        for (size_t i = 0; i < layers.size(); ++i) {
            const layer_entry & le = layers[i];
            const cache_entry & ce = caches[le.cache_id];
            const int n_kv_s = ce.n_kv[ce.s0];
            if (n_kv_s <= 0) {
                continue;
            }
            if (ce.ring_size > 0) {
                // the ring holds only the recent tokens; the full context is in
                // the compressed pools, so there is nothing whole to dump
                continue;
            }
            const size_t elems = (size_t) ce.n_head_kv * (size_t) ce.head_dim;
            const char * k_s   = (const char *) le.k + (size_t) ce.s0 * ce.k_stream_stride;
            const char * v_s   = (const char *) le.v + (size_t) ce.s0 * ce.v_stream_stride;
            const size_t k_nb  = (size_t) n_kv_s * (ce.k_q8 ? elems / 32 * 34 : elems * 2);
            const size_t v_nb  = (size_t) n_kv_s * (ce.v_q8 ? elems / 32 * 34 : elems * 2);
            char path[320];
            snprintf(path, sizeof(path), "%s/layer_%03d_k.%s", dump_dir, (int) i, ce.k_q8 ? "q8" : "f16");
            FILE * f = fopen(path, "wb");
            if (!f || fwrite(k_s, 1, k_nb, f) != k_nb) {
                fprintf(stderr, "[KVEX] dump: cannot write %s\n", path);
            } else {
                fprintf(stderr, "[KVEX] dump: %s (%zu bytes)\n", path, k_nb);
            }
            if (f) {
                fclose(f);
            }
            snprintf(path, sizeof(path), "%s/layer_%03d_v.%s", dump_dir, (int) i, ce.v_q8 ? "q8" : "f16");
            f = fopen(path, "wb");
            if (!f || fwrite(v_s, 1, v_nb, f) != v_nb) {
                fprintf(stderr, "[KVEX] dump: cannot write %s\n", path);
            } else {
                fprintf(stderr, "[KVEX] dump: %s (%zu bytes)\n", path, v_nb);
            }
            if (f) {
                fclose(f);
            }
        }
        dump_pending = false;
    }

    return true;
}

} // namespace kvex
