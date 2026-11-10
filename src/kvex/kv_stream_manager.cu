#include "kv_stream_manager.h"

#include "kvex_fa_kernel.cuh"

#include <cuda_runtime.h>

#include <lz4.h>
#include <nvcomp/lz4.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace kvex {

namespace {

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
        (void) cudaGetLastError();
        return false;
    }
    ev.used += nb;
    return true;
}

// free a chunk of nb bytes to the per-device CUDA pool and drop the entry usage
void kv_stream_manager::vram_free(device_comp & dc, entry_vram & ev, void * ptr, size_t nb, void * stream) {
    if (!ptr) {
        return;
    }
    cudaFreeAsync(ptr, (cudaStream_t) stream);
    ev.used -= nb;
    dc.pool_exhausted = false; // a free made room: the pool may allocate again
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

    fprintf(stderr, "[KVEX] Manager initialized (block %d%s)\n", p.block_size,
            p.comp ? ", LZ4 compressed KV" : "");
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

    if (params.comp) {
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
        c.chunk_bound_k = (size_t) LZ4_compressBound((int) c.chunk_raw_k);
        c.chunk_bound_v = (size_t) LZ4_compressBound((int) c.chunk_raw_v);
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

        c.h_comp   = (char *)    malloc(std::max(c.chunk_bound_k, c.chunk_bound_v));
        c.h_cptrs  = (void **)   malloc(c.max_chunks * sizeof(void *));
        c.h_optrs  = (void **)   malloc(c.max_chunks * sizeof(void *));
        c.h_csz    = (size_t *)  malloc(c.max_chunks * sizeof(size_t));
        c.h_osz    = (size_t *)  malloc(c.max_chunks * sizeof(size_t));
        c.h_status = (uint32_t *) malloc(c.max_chunks * sizeof(uint32_t));
        c.h_raw    = (char *)    malloc(std::max(c.chunk_raw_k, c.chunk_raw_v));
        if (!c.h_comp || !c.h_cptrs || !c.h_optrs || !c.h_csz || !c.h_osz || !c.h_status || !c.h_raw) {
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
}

void kv_stream_manager::reset(int32_t cache_id) {
    if (!initialized || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return;
    }
    cache_entry & c = caches[cache_id];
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
        }
    }
    // the RAM slabs stay allocated, reused from offset 0
    for (size_t i = 0; i < c.ram_k.size(); ++i) {
        c.ram_k[i].used = 0;
        c.ram_v[i].used = 0;
    }
}

void kv_stream_manager::comp_rewind(cache_entry & c, int dev, int lidx, int s_abs, int n_kv_new, void * stream) {
    const int idx = lidx * c.n_stream + s_abs;
    auto dc_it = c.comp_dev.find(dev);
    for (int i = 0; i < 2; ++i) {
        comp_stream & cs = i == 0 ? c.cs_k[idx] : c.cs_v[idx];
        const int cblk = i == 0 ? c.cblk_k : c.cblk_v;
        // a truncation rewrites only the tail of the store (spec rollback), so
        // the chunks of the kept prefix are still valid and stay in their pool;
        // drop only the rest
        const int n_keep    = (n_kv_new / cblk) * cblk;
        const size_t n_keep_ch = (size_t) (n_keep / cblk);
        if (cs.off.size() > n_keep_ch) {
            // free the dropped VRAM chunks (the tail) to the pool, stream-ordered
            // so the free lands after the last kernel that read them
            entry_vram * ev = nullptr;
            if (dc_it != c.comp_dev.end()) {
                ev = i == 0 ? &dc_it->second.vram_k[idx] : &dc_it->second.vram_v[idx];
            }
            if (ev) {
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
        // the RAM chunks are appended in order, so the last kept one holds the
        // write position of the next; the dropped tail space is reused. the VRAM
        // usage is the running sum in the entry tracker (already updated by the
        // frees above)
        uint64_t used_r = 0;
        for (size_t j = 0; j < n_keep_ch; ++j) {
            if (cs.tier[j] == 1) {
                used_r = cs.off[j] + cs.n_comp[j];
            }
        }
        if (idx < (int) c.ram_k.size()) {
            (i == 0 ? c.ram_k[idx] : c.ram_v[idx]).used = used_r;
        }
        cs.n_compressed = n_keep;
        cs.n_seen = n_kv_new;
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
    dc.max_chunks = c.max_chunks;
    dc.vram_k.resize(n_entry);
    dc.vram_v.resize(n_entry);
    for (int i = 0; i < n_entry; ++i) {
        dc.vram_k[i].cap = c.vram_k;
        dc.vram_v[i].cap = c.vram_v;
    }

    auto dc_fail = [&]() {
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

    // device scratch for the H2D of the RAM-tier chunks of one FA block: the
    // worst case is a full block of incompressible chunks (+16 per chunk for the
    // 16-byte alignment padding between chunks in the RAM pool)
    dc.ram_scratch_bytes = (size_t) dc.max_chunks * (std::max(c.chunk_bound_k, c.chunk_bound_v) + 16);
    if (cudaMalloc(&dc.ram_scratch, dc.ram_scratch_bytes) != cudaSuccess) {
        fprintf(stderr, "[KVEX] RAM-tier scratch alloc failed (%zu bytes)\n", dc.ram_scratch_bytes);
        return dc_fail();
    }

    // nvCOMP decompress workspace for the max chunks of one FA block
    const nvcompBatchedLZ4DecompressOpts_t opts = nvcompBatchedLZ4DecompressDefaultOpts;
    const nvcompBatchedLZ4CompressOpts_t copts = nvcompBatchedLZ4CompressDefaultOpts;
    const size_t max_chunk_raw = std::max(c.chunk_raw_k, c.chunk_raw_v);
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

    // nvCOMP compress workspace for the VRAM-tier chunks of one FA block: the
    // raw chunks are H2D'd to d_comp_in, compressed on the GPU into the
    // d_comp_out scratch, and the actual sizes are appended to the pool (the
    // RAM-tier chunks are compressed on the CPU instead)
    KVEX_NV_CHECK(nvcompBatchedLZ4CompressGetMaxOutputChunkSize(max_chunk_raw, copts, &dc.comp_max_out), dc_fail());
    dc.comp_max_out  = (dc.comp_max_out + 15) & ~(size_t) 15; // 16-byte aligned scratch slots
    dc.comp_in_bytes  = (size_t) dc.max_chunks * max_chunk_raw;
    dc.comp_out_bytes = (size_t) dc.max_chunks * dc.comp_max_out;
    if (cudaMalloc(&dc.d_comp_in, dc.comp_in_bytes) != cudaSuccess ||
        cudaMalloc(&dc.d_comp_out, dc.comp_out_bytes) != cudaSuccess) {
        fprintf(stderr, "[KVEX] compress scratch alloc failed (%zu + %zu bytes)\n", dc.comp_in_bytes, dc.comp_out_bytes);
        return dc_fail();
    }
    KVEX_NV_CHECK(nvcompBatchedLZ4CompressGetTempSize(dc.max_chunks, max_chunk_raw, copts,
                                                      &dc.comp_temp_bytes, dc.max_chunks * max_chunk_raw, s), dc_fail());
    if (dc.comp_temp_bytes > 0 && cudaMalloc(&dc.comp_temp, dc.comp_temp_bytes) != cudaSuccess) {
        fprintf(stderr, "[KVEX] nvCOMP compress temp alloc failed\n");
        return dc_fail();
    }

    c.comp_dev.emplace(dev, std::move(dc));
    if (c.vram_k == SIZE_MAX) {
        fprintf(stderr, "[KVEX] compressed KV on device %d: no VRAM cap (CUDA pool, RAM on overflow) per (layer, stream, tensor) K/V, chunk %d/%d tokens (allocated on demand)\n",
                dev, c.cblk_k, c.cblk_v);
    } else {
        fprintf(stderr, "[KVEX] compressed KV on device %d: VRAM cap %zu/%zu B per (layer, stream, tensor) K/V, RAM on overflow, chunk %d/%d tokens (allocated on demand)\n",
                dev, c.vram_k, c.vram_v, c.cblk_k, c.cblk_v);
    }
    return true;
}

bool kv_stream_manager::comp_stream_compress(cache_entry & c, device_comp & dc, int dev, const char * h_base, comp_stream & cs,
                                             int cblk, size_t bpt, size_t chunk_raw, size_t chunk_bound,
                                             entry_vram & ev, ram_pool & pool_ram,
                                             int n_kv_new, void * stream) {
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
    auto ring_copy = [&](const char * ring, void * dst, int p0, int n_tok, cudaMemcpyKind kind) -> bool {
        const int phys0 = p0 % ring_sz;
        const int first = std::min(n_tok, ring_sz - phys0);
        if (cudaMemcpyAsync(dst, ring + (size_t) phys0 * bpt, (size_t) first * bpt, kind, s) != cudaSuccess) {
            return false;
        }
        if (first < n_tok) {
            const int second = n_tok - first;
            if (cudaMemcpyAsync((char *) dst + (size_t) first * bpt, ring, (size_t) second * bpt, kind, s) != cudaSuccess) {
                return false;
            }
        }
        return true;
    };

    // device-matched compression: the chunks that fit the VRAM pool are
    // compressed on the GPU (nvCOMP), the rest on the CPU (LZ4). the tier is
    // decided before compressing, probing the pool with the worst-case chunk
    // size, so it is a VRAM prefix and a RAM suffix
    const nvcompBatchedLZ4CompressOpts_t opts = nvcompBatchedLZ4CompressDefaultOpts;
    size_t max_out = 0;
    KVEX_NV_CHECK(nvcompBatchedLZ4CompressGetMaxOutputChunkSize(chunk_raw, opts, &max_out), false);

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
    if (!gpu_comp_enabled(dev)) {
        n_vram = 0;
    }

    // VRAM prefix: get the raw chunks into d_comp_in (H2D from the host store, or
    // D2D from the device ring), batch-compress them on the GPU into the scratch,
    // then append the actual sizes to the pool (no gap)
    int n_cpu0 = n_vram;
    for (int base = 0; base < n_vram; base += dc.max_chunks) {
        const int m = std::min(dc.max_chunks, n_vram - base);
        if (is_ring) {
            // the ring is circular: copy each chunk, handling the wrap
            for (int j = 0; j < m; ++j) {
                const int p0 = n_comp0 + (base + j) * cblk;
                if (!ring_copy(h_base, (char *) dc.d_comp_in + (size_t) j * chunk_raw, p0, cblk, cudaMemcpyDeviceToDevice)) {
                    fprintf(stderr, "[KVEX] D2D of the ring chunk failed (chunk %d)\n", base + j);
                    return false;
                }
            }
        } else {
            const char * raw = src + (size_t) base * chunk_raw;
            if (cudaMemcpyAsync(dc.d_comp_in, raw, (size_t) m * chunk_raw, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                fprintf(stderr, "[KVEX] H2D of the raw chunks failed (nb %zu, err %s)\n",
                        (size_t) m * chunk_raw, cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        }
        for (int j = 0; j < m; ++j) {
            c.h_cptrs[j] = (char *) dc.d_comp_in + (size_t) j * chunk_raw;
            c.h_csz[j]   = chunk_raw;
            c.h_optrs[j] = (char *) dc.d_comp_out + (size_t) j * dc.comp_max_out;
        }
        if (cudaMemcpyAsync(dc.d_cptrs, c.h_cptrs, (size_t) m * sizeof(void *), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(dc.d_csz,   c.h_csz,   (size_t) m * sizeof(size_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(dc.d_optrs, c.h_optrs, (size_t) m * sizeof(void *), cudaMemcpyHostToDevice, s) != cudaSuccess) {
            fprintf(stderr, "[KVEX] H2D of the compress arrays failed\n");
            return false;
        }
        const nvcompStatus_t st = nvcompBatchedLZ4CompressAsync(dc.d_cptrs, dc.d_csz, chunk_raw, (size_t) m,
                                                                dc.comp_temp, dc.comp_temp_bytes,
                                                                dc.d_optrs, dc.d_osz, opts,
                                                                (nvcompStatus_t *) dc.d_status, s);
        if (st != nvcompSuccess) {
            // nvCOMP failed: the device is in OOM or left a sticky CUDA error.
            // disable the GPU compression of the device (the chunks are then done
            // on the CPU), clear the sticky error so the decompression path keeps
            // working, and compress this batch and the rest on the CPU
            gpu_comp_disable(dev);
            (void) cudaGetLastError();
            KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
            fprintf(stderr, "[KVEX] GPU LZ4 compress failed (nvCOMP status %d) on device %d: falling back to the CPU\n",
                    (int) st, dev);
            n_cpu0 = base;
            break;
        }
        // the sizes and the statuses land on the device: read them back
        if (cudaMemcpyAsync(c.h_osz, dc.d_osz, (size_t) m * sizeof(size_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(c.h_status, dc.d_status, m * sizeof(uint32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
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
        for (int j = 0; j < m; ++j) {
            const size_t nb = c.h_osz[j];
            const char * comp = (char *) dc.d_comp_out + (size_t) j * dc.comp_max_out;
            void * ptr = nullptr;
            uint64_t off = 0;
            uint8_t tier = 0;
            if (vram_alloc(dc, ev, nb, stream, &ptr)) {
                off = (uint64_t) (uintptr_t) ptr;
                if (cudaMemcpyAsync(ptr, comp, nb, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                    fprintf(stderr, "[KVEX] D2D of the compressed chunk failed (nb %zu, err %s)\n",
                            nb, cudaGetErrorString(cudaGetLastError()));
                    vram_free(dc, ev, ptr, nb, stream);
                    return false;
                }
            } else {
                // the pool is full or OOM: degrade the chunk to the RAM tier
                // (copy the compressed bytes back to the host)
                if (cudaMemcpyAsync(c.h_comp, comp, nb, cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                    fprintf(stderr, "[KVEX] D2H of the compressed chunk failed\n");
                    return false;
                }
                KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
                const int64_t o = pool_append_ram(pool_ram, nb);
                if (o < 0) {
                    fprintf(stderr, "[KVEX] compressed KV pools full (%llu B VRAM, %llu B RAM) - free VRAM/RAM or lower -c\n",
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

    // RAM suffix: the CPU compresses the remaining chunks (n_cpu0 = n_vram, or the
    // batch where the GPU compression failed). for the ring, D2H the raw chunk to
    // h_raw first (the CPU LZ4 reads host memory)
    for (int i = n_cpu0; i < n_full; ++i) {
        const char * lsrc = src + (size_t) i * chunk_raw;
        if (is_ring) {
            const int p0 = n_comp0 + i * cblk;
            if (!ring_copy(h_base, c.h_raw, p0, cblk, cudaMemcpyDeviceToHost)) {
                fprintf(stderr, "[KVEX] D2H of the ring chunk failed (chunk %d)\n", i);
                return false;
            }
            KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
            lsrc = c.h_raw;
        }
        const int nb = LZ4_compress_default(lsrc, c.h_comp, (int) chunk_raw, (int) chunk_bound);
        if (nb <= 0) {
            fprintf(stderr, "[KVEX] LZ4 compression failed (chunk of %zu bytes)\n", chunk_raw);
            return false;
        }
        int64_t off = pool_append_ram(pool_ram, (size_t) nb);
        if (off < 0) {
            fprintf(stderr, "[KVEX] compressed KV pools full (%llu B VRAM, %llu B RAM) - free VRAM/RAM or lower -c\n",
                    (unsigned long long) ev.used, (unsigned long long) pool_ram.used);
            return false;
        }
        memcpy(pool_at_ram(pool_ram, (uint64_t) off), c.h_comp, (size_t) nb);
        cs.off.push_back((uint64_t) off);
        cs.n_comp.push_back((uint32_t) nb);
        cs.tier.push_back(1);
        cs.n_compressed += cblk;
    }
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
    c.cs_k[idx].n_seen = n_kv_new;
    c.cs_v[idx].n_seen = n_kv_new;

    if (!comp_stream_compress(c, dc, dev, k_s, c.cs_k[idx], c.cblk_k, c.bpt_k,
                              c.chunk_raw_k, c.chunk_bound_k,
                              dc.vram_k[idx], c.ram_k[idx],
                              n_kv_new, stream)) {
        return false;
    }
    return comp_stream_compress(c, dc, dev, v_s, c.cs_v[idx], c.cblk_v, c.bpt_v,
                                c.chunk_raw_v, c.chunk_bound_v,
                                dc.vram_v[idx], c.ram_v[idx],
                                n_kv_new, stream);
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
                    if (cudaMemcpyAsync((char *) dc.ram_scratch + (pos - a), pool_at_ram(rp, pos), n,
                                        cudaMemcpyHostToDevice, s) != cudaSuccess) {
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
            if (cudaMemcpyAsync(dc.d_cptrs, c.h_cptrs, (size_t) n_ch * sizeof(void *), cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(dc.d_optrs, c.h_optrs, (size_t) n_ch * sizeof(void *), cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(dc.d_csz,   c.h_csz,   (size_t) n_ch * sizeof(size_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(dc.d_osz,   c.h_osz,   (size_t) n_ch * sizeof(size_t), cudaMemcpyHostToDevice, s) != cudaSuccess) {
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
                if (cudaMemcpyAsync((char *) out + (size_t) n_full_in * bpt, h + (size_t) phys0 * bpt,
                                    (size_t) first * bpt, cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
                    (first < n_tail &&
                     cudaMemcpyAsync((char *) out + (size_t) (n_full_in + first) * bpt, h,
                                     (size_t) (n_tail - first) * bpt, cudaMemcpyDeviceToDevice, s) != cudaSuccess)) {
                    fprintf(stderr, "[KVEX] D2D of the ring tail failed (block %d)\n", b_idx);
                    return false;
                }
            } else {
                const size_t off = (size_t) (tok0 + n_full_in) * bpt;
                const size_t nb  = (size_t) n_tail * bpt;
                if (cudaMemcpyAsync((char *) out + (size_t) n_full_in * bpt, h + off, nb,
                                    cudaMemcpyHostToDevice, s) != cudaSuccess) {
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
            if (cudaMemcpyAsync(q8_slot, hp + off, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                fprintf(stderr, "[KVEX] H2D copy failed (q8_0 block %d)\n", b_idx);
                return false;
            }
            kvex_fa_launch_dequant_q8(q8_slot, (half *) f16_slot, n_act * (int) elems_per_token, s);
        } else {
            if (cudaMemcpyAsync(f16_slot, hp + off, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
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
