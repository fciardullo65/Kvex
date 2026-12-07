#include "llama-moe-stream.h"

#include "llama-impl.h"
#include "llama-cparams.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-moe-index.h"
#include "llama-moe-ram.h"
#include "llama-moe-loader.h"
#include "llama-moe-tier.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>

// the max_batch of the S2 cache (llama-moe-cache.cpp): the off prefill beyond
// it bypasses the cache and runs the standard CPU ops, so the engine must
// mirror them to stay bit-identical to the off run
static constexpr uint32_t MOE_S2_MAX_BATCH = 32;

// the score-driven tiered streaming MoE engine (the tiered design). The
// engine is constructed at context init when cparams.moe_stream is set and
// the model has streamed routed expert weights. Step 9: the data and the
// config are wired (the RAM pool, the SSD loader, the tier manager with the
// CUDA transport); the run_layer pipeline lands in step 10.

#if defined(GGML_USE_CUDA) && defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h> // _aligned_malloc / _aligned_free (the pageable pool fallback)

// the tier transport: the CUDA driver API (cu*) on the per-device copy
// stream, loaded dynamically from nvcuda.dll so the core library keeps no
// link dependency on CUDA. The per-device state carries the retained primary
// context (the region buffers are allocated in it), the non-blocking copy
// stream and the map of the region buffers (the base pointer -> the buffer,
// for the kernel views). The tier's per-layer context carries the pointer to
// the owning device state (the layer_user seam).
namespace tier_tp {

struct state {
    HMODULE lib = nullptr;
    // the CUDA driver API (cu*) of nvcuda.dll - the stable driver ABI; the
    // cuda* runtime entry points live in the versioned cudart DLL, which the
    // core library does not load
    int (*p_cuinit)(unsigned) = nullptr;
    int (*p_primaryctxretain)(void **, int) = nullptr;
    int (*p_primaryctxrelease)(void *) = nullptr;
    int (*p_ctxsetcurrent)(void *) = nullptr;
    int (*p_streamcreate)(void **, unsigned) = nullptr;
    int (*p_streamdestroy)(void *) = nullptr;
    int (*p_streamsync)(void *) = nullptr;
    int (*p_memcpyhtodasync)(void *, const void *, size_t, void *) = nullptr;
    int (*p_memcpydtohasync)(void *, const void *, size_t, void *) = nullptr;
    int (*p_memcpydtodasync)(void *, const void *, size_t, void *) = nullptr;
    int (*p_hostfunc)(void *, void (*)(void *), void *) = nullptr;
    int (*p_mallochost)(void **, size_t, unsigned) = nullptr;
    int (*p_freehost)(void *) = nullptr;
    int (*p_memsetd8async)(void *, unsigned, size_t, void *) = nullptr;
    // the error reporting exports (absent in the very old drivers; their
    // absence only degrades the failure message, never fails the init)
    int (*p_errname)(int, const char **) = nullptr;
    int (*p_errstring)(int, const char **) = nullptr;

    // heap-allocated per device (the mutex makes the type non-movable)
    struct per_dev {
        state * st = nullptr;
        ggml_backend_t backend = nullptr;
        void * stream = nullptr; // the copy stream
        void * ctx = nullptr;    // the retained primary context
        std::mutex mu;
        std::map<void *, ggml_backend_buffer_t> bufs; // the region buffers
    };
    std::vector<per_dev *> devs;

    // the pinned host blocks (the RAM pool blocks and the tier staging): the
    // pin is cuMemHostAlloc (the pinned_ptrs set), the last resort is a
    // pageable block (ram_free: _aligned_free). The set tells ram_free how to
    // release; the fallback counter is the diagnostic of the pin budget
    // saturation
    std::unordered_set<void *> pinned_ptrs;
    std::mutex pinned_mu;
    std::atomic<uint64_t> ram_fb{0};
};

// the last init failure, reported with the throwing message (the init runs
// single-threaded at context init)
static std::string g_err;

const char * last_error() {
    return g_err.c_str();
}

static bool resolve(state & st) {
    st.lib = LoadLibraryA("nvcuda.dll");
    if (st.lib == nullptr) {
        g_err = "LoadLibraryA(nvcuda.dll) failed, error " + std::to_string((uint32_t) GetLastError());
        return false;
    }
    st.p_cuinit            = (int (*)(unsigned)) GetProcAddress(st.lib, "cuInit");
    st.p_primaryctxretain  = (int (*)(void **, int)) GetProcAddress(st.lib, "cuDevicePrimaryCtxRetain");
    st.p_primaryctxrelease = (int (*)(void *)) GetProcAddress(st.lib, "cuDevicePrimaryCtxRelease");
    st.p_ctxsetcurrent     = (int (*)(void *)) GetProcAddress(st.lib, "cuCtxSetCurrent");
    st.p_streamcreate      = (int (*)(void **, unsigned)) GetProcAddress(st.lib, "cuStreamCreate");
    st.p_streamdestroy     = (int (*)(void *)) GetProcAddress(st.lib, "cuStreamDestroy");
    st.p_streamsync        = (int (*)(void *)) GetProcAddress(st.lib, "cuStreamSynchronize");
    // the unversioned cuMemcpy* exports are the pre-3.2 32-bit ABI and fail
    // with 201 on a primary context; the CUDA headers map the names to the
    // _v2 symbols (the 64-bit ABI)
    st.p_memcpyhtodasync   = (int (*)(void *, const void *, size_t, void *)) GetProcAddress(st.lib, "cuMemcpyHtoDAsync_v2");
    st.p_memcpydtohasync   = (int (*)(void *, const void *, size_t, void *)) GetProcAddress(st.lib, "cuMemcpyDtoHAsync_v2");
    st.p_memcpydtodasync   = (int (*)(void *, const void *, size_t, void *)) GetProcAddress(st.lib, "cuMemcpyDtoDAsync_v2");
    st.p_hostfunc          = (int (*)(void *, void (*)(void *), void *)) GetProcAddress(st.lib, "cuLaunchHostFunc");
    st.p_mallochost        = (int (*)(void **, size_t, unsigned)) GetProcAddress(st.lib, "cuMemHostAlloc");
    st.p_freehost          = (int (*)(void *)) GetProcAddress(st.lib, "cuMemFreeHost");
    st.p_memsetd8async     = (int (*)(void *, unsigned, size_t, void *)) GetProcAddress(st.lib, "cuMemsetD8Async");
    {
        struct ep { const char * name; void * p; };
        const ep ep_list[] = {
            {"cuInit", (void *) st.p_cuinit},
            {"cuDevicePrimaryCtxRetain", (void *) st.p_primaryctxretain},
            {"cuDevicePrimaryCtxRelease", (void *) st.p_primaryctxrelease},
            {"cuCtxSetCurrent", (void *) st.p_ctxsetcurrent},
            {"cuStreamCreate", (void *) st.p_streamcreate},
            {"cuStreamDestroy", (void *) st.p_streamdestroy},
            {"cuStreamSynchronize", (void *) st.p_streamsync},
            {"cuMemcpyHtoDAsync_v2", (void *) st.p_memcpyhtodasync},
            {"cuMemcpyDtoHAsync_v2", (void *) st.p_memcpydtohasync},
            {"cuMemcpyDtoDAsync_v2", (void *) st.p_memcpydtodasync},
            {"cuLaunchHostFunc", (void *) st.p_hostfunc},
            {"cuMemHostAlloc", (void *) st.p_mallochost},
            {"cuMemFreeHost", (void *) st.p_freehost},
            {"cuMemsetD8Async", (void *) st.p_memsetd8async},
        };
        for (const auto & e : ep_list) {
            if (e.p == nullptr) {
                g_err = "GetProcAddress(" + std::string(e.name) + ") failed, error " +
                        std::to_string((uint32_t) GetLastError());
                break;
            }
        }
        if (!g_err.empty()) {
            FreeLibrary(st.lib);
            st.lib = nullptr;
            return false;
        }
    }
    // the error reporting exports are optional, resolved after the mandatory
    // check above
    st.p_errname   = (int (*)(int, const char **)) GetProcAddress(st.lib, "cuGetErrorName");
    st.p_errstring = (int (*)(int, const char **)) GetProcAddress(st.lib, "cuGetErrorString");
    return true;
}

// the driver API failure report: the numeric CUresult always, the name and
// the message resolved through cuGetErrorName/cuGetErrorString when the
// exports exist
static void cu_report(const state & st, const char * where, int rc) {
    const char * name = nullptr;
    const char * msg  = nullptr;
    if (st.p_errname) {
        st.p_errname(rc, &name);
    }
    if (st.p_errstring) {
        st.p_errstring(rc, &msg);
    }
    LLAMA_LOG_ERROR("%s: %s failed: tid=%lu CUresult=%d name=%s msg=%s\n", "tier_tp", where,
                    (unsigned long) GetCurrentThreadId(), rc, name ? name : "?", msg ? msg : "?");
}

// the driver API context switch: the copy stream and the region buffers live
// on the primary context of the backend device
static bool set_ctx(state::per_dev & d) {
    if (d.ctx == nullptr) {
        LLAMA_LOG_ERROR("tier_tp: set_ctx failed: no retained context\n");
        return false;
    }
    const int rc = d.st->p_ctxsetcurrent(d.ctx);
    if (rc != 0) {
        cu_report(*d.st, "set_ctx", rc);
    }
    return rc == 0;
}

// the tier transport callbacks (the signatures of llama_moe_tier::transport);
// the per-device state is carried by the tier's layer context

static void * dev_alloc(size_t bytes, void * lctx) {
    const llama_moe_tier::layer_ctx & c = *(llama_moe_tier::layer_ctx *) lctx;
    state::per_dev & d = *(state::per_dev *) c.user;
    if (!set_ctx(d)) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(d.backend, bytes);
    if (buf == nullptr) {
        LLAMA_LOG_ERROR("tier_tp: dev_alloc failed: the backend buffer alloc of %zu B\n", bytes);
        return nullptr;
    }
    void * base = ggml_backend_buffer_get_base(buf);
    if (base == nullptr || ((uintptr_t) base) % 256 != 0) {
        LLAMA_LOG_ERROR("tier_tp: dev_alloc failed: the buffer of %zu B is not 256-aligned\n", bytes);
        ggml_backend_buffer_free(buf);
        return nullptr;
    }
    // the zero rows: clear on the copy stream (the backend clear would use a
    // per-thread stream that nothing in the tier path drains, racing the
    // relocate's prefix H2D)
    const int rc = d.st->p_memsetd8async(base, 0, bytes, d.stream);
    if (rc != 0) {
        cu_report(*d.st, "dev_alloc memset", rc);
        ggml_backend_buffer_free(buf);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(d.mu);
        d.bufs[(void *) base] = buf;
    }
    return base;
}

static void dev_free(void * ptr, size_t /*bytes*/, void * lctx) {
    const llama_moe_tier::layer_ctx & c = *(llama_moe_tier::layer_ctx *) lctx;
    state::per_dev & d = *(state::per_dev *) c.user;
    if (!set_ctx(d)) {
        return;
    }
    // the stream sync first: a pending DMA may still touch the buffer
    const int rc = d.st->p_streamsync(d.stream);
    if (rc != 0) {
        cu_report(*d.st, "dev_free cuStreamSynchronize", rc);
    }
    ggml_backend_buffer_t buf = nullptr;
    {
        std::lock_guard<std::mutex> lock(d.mu);
        auto it = d.bufs.find(ptr);
        if (it == d.bufs.end()) {
            return;
        }
        buf = it->second;
        d.bufs.erase(it);
    }
    ggml_backend_buffer_free(buf);
}

static bool h2d(void * dst, const void * src, size_t bytes, void * lctx) {
    const llama_moe_tier::layer_ctx & c = *(llama_moe_tier::layer_ctx *) lctx;
    state::per_dev & d = *(state::per_dev *) c.user;
    if (!set_ctx(d)) {
        return false;
    }
    // the host source is pinned (the cuMemHostAlloc of ram_alloc) or a
    // pageable fallback block (the H2D then stages, off the decode path)
    const int rc = d.st->p_memcpyhtodasync(dst, src, bytes, d.stream);
    if (rc != 0) {
        cu_report(*d.st, "h2d cuMemcpyHtoDAsync", rc);
    }
    return rc == 0;
}

static bool d2h(void * dst, const void * src, size_t bytes, void * lctx) {
    const llama_moe_tier::layer_ctx & c = *(llama_moe_tier::layer_ctx *) lctx;
    state::per_dev & d = *(state::per_dev *) c.user;
    if (!set_ctx(d)) {
        return false;
    }
    const int rc = d.st->p_memcpydtohasync(dst, src, bytes, d.stream);
    if (rc != 0) {
        cu_report(*d.st, "d2h cuMemcpyDtoHAsync", rc);
    }
    return rc == 0;
}

// the device -> device copy on an explicit stream (the prefill fill: the
// region row -> the slab row). It takes the compute stream, not the copy
// stream: the copy must be ordered with the H2D fills and the MMQ of the
// same stream (the copy stream would race them)
static bool d2d(void * user, int32_t dev, void * dst, const void * src, size_t bytes, void * stream) {
    state & st = *(state *) user;
    if (st.devs.empty() || dev < 0 || dev >= (int32_t) st.devs.size()) {
        return false;
    }
    state::per_dev & d = *st.devs[dev];
    if (!set_ctx(d)) {
        return false;
    }
    const int rc = d.st->p_memcpydtodasync(dst, src, bytes, stream);
    if (rc != 0) {
        cu_report(st, "d2d cuMemcpyDtoDAsync", rc);
    }
    return rc == 0;
}

static bool wait(void * lctx) {
    const llama_moe_tier::layer_ctx & c = *(llama_moe_tier::layer_ctx *) lctx;
    state::per_dev & d = *(state::per_dev *) c.user;
    if (!set_ctx(d)) {
        return false;
    }
    const int rc = d.st->p_streamsync(d.stream);
    if (rc != 0) {
        cu_report(*d.st, "wait cuStreamSynchronize", rc);
    }
    return rc == 0;
}

// the free VRAM of the layer's device, measured in real time (the block fill
// cap): the budget can be stale (the model load, the co-tenant), the fill
// must fit what is free NOW
static bool free_bytes(void * lctx, size_t * out) {
    const llama_moe_tier::layer_ctx & c = *(llama_moe_tier::layer_ctx *) lctx;
    state::per_dev & d = *(state::per_dev *) c.user;
    size_t free_mem = 0;
    size_t total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free_mem, &total);
    *out = free_mem;
    return true;
}

// the RAM allocation hooks (the RAM pool blocks and the tier staging): the
// H2D sources are pinned host memory. The pin is cuMemHostAlloc (the driver
// allocation, the shared tracking across contexts): it refuses cleanly when
// the pin budget is exhausted, so the pool falls back to a PAGEABLE block (the
// working set fits, the promote H2D from a pageable slot stages on the worker
// thread, the decode CPU reads do not care). The register path
// (cuMemHostRegister) is NOT used: on Windows/WDDM it does not refuse cleanly
// at budget exhaustion, it poisons the driver (section 35). The pool
// sub-allocates the exact-size expert slots from these blocks (section 36), so
// the pow2 rounding of cuMemHostAlloc lands on the large block, not on the
// small expert (section 32). The pin needs a current context on the calling
// thread; the worker has none, so set device 0's primary context. ram_free
// matches via the pinned_ptrs set and the fallback counter
static void * ram_alloc(size_t bytes, void * user) {
    state & st = *(state *) user;
    void * ptr = nullptr;
    if (!st.devs.empty() && set_ctx(*st.devs[0])) {
        if (st.p_mallochost(&ptr, bytes, 0x00u) == 0) {
            std::lock_guard<std::mutex> lock(st.pinned_mu);
            st.pinned_ptrs.insert(ptr);
            return ptr;
        }
        // the clean refusal (the pin budget exhausted): the pageable fallback
        // below, no cu_report (the expected path once the budget is reached)
    }
    ptr = _aligned_malloc(bytes, 4096); // the cuMemHostAlloc page alignment
    if (ptr == nullptr) {
        cu_report(st, "ram_alloc pageable fallback", 1);
        return nullptr;
    }
    st.ram_fb.fetch_add(1, std::memory_order_relaxed);
    return ptr;
}

static void ram_free(void * ptr, size_t /*bytes*/, void * user) {
    state & st = *(state *) user;
    {
        std::lock_guard<std::mutex> lock(st.pinned_mu);
        if (st.pinned_ptrs.erase(ptr) != 0) {
            if (!st.devs.empty()) {
                set_ctx(*st.devs[0]);
            }
            st.p_freehost(ptr);
            return;
        }
    }
    _aligned_free(ptr);
}

// the per-device state of a device (the layer_user seam) and the region
// buffer of a base pointer (the kernel view's t->buffer)
static void * dev_state(void * user, int32_t dev) {
    state & st = *(state *) user;
    if (st.devs.empty() || dev < 0 || dev >= (int32_t) st.devs.size()) {
        return nullptr;
    }
    return st.devs[dev];
}

static ggml_backend_buffer_t buffer_of(void * user, int32_t dev, void * base) {
    state & st = *(state *) user;
    if (st.devs.empty() || dev < 0 || dev >= (int32_t) st.devs.size()) {
        return nullptr;
    }
    state::per_dev & d = *st.devs[dev];
    std::lock_guard<std::mutex> lock(d.mu);
    const auto it = d.bufs.find(base);
    return it == d.bufs.end() ? nullptr : it->second;
}

// the host callback on the compute stream (the gate release): it runs on a
// CUDA host thread when the stream reaches it (after the enqueued work); the
// callback must not call any CUDA API
static bool host_func(void * user, int32_t dev, void * stream, void (*fn)(void *), void * ud) {
    state & st = *(state *) user;
    if (st.devs.empty() || dev < 0 || dev >= (int32_t) st.devs.size()) {
        return false;
    }
    state::per_dev & d = *st.devs[dev];
    if (!set_ctx(d)) {
        return false;
    }
    const int rc = st.p_hostfunc(stream, fn, ud);
    if (rc != 0) {
        cu_report(st, "host_func cuLaunchHostFunc", rc);
    }
    return rc == 0;
}

// the failure cleanup of a partially initialized state
static void cleanup(state & st) {
    for (auto & dev_ptr : st.devs) {
        if (dev_ptr != nullptr) {
            if (dev_ptr->stream != nullptr && dev_ptr->ctx != nullptr) {
                st.p_ctxsetcurrent(dev_ptr->ctx);
                st.p_streamdestroy(dev_ptr->stream);
            }
            if (dev_ptr->ctx != nullptr) {
                st.p_primaryctxrelease(dev_ptr->ctx);
            }
            delete dev_ptr;
            dev_ptr = nullptr;
        }
    }
    if (st.lib != nullptr) {
        FreeLibrary(st.lib);
        st.lib = nullptr;
    }
}

// creates the state; nullptr on failure (last_error)
static state * init(int32_t n_device, const ggml_backend_t * backends) {
    g_err.clear();
    LLAMA_LOG_INFO("tier_tp::init: %d devices, resolving nvcuda.dll\n", (int) n_device);
    state * stp = new state();
    if (!resolve(*stp)) {
        delete stp;
        return nullptr;
    }
    {
        const int r = stp->p_cuinit(0);
        if (r != 0) {
            g_err = "cuInit failed, CUresult " + std::to_string(r);
            cleanup(*stp);
            delete stp;
            return nullptr;
        }
    }
    stp->devs.resize((size_t) n_device);
    for (int32_t d = 0; d < n_device; ++d) {
        state::per_dev * dv = new state::per_dev();
        dv->st = stp;
        dv->backend = backends[(size_t) d];
        // the copy stream on the primary context of the backend device (the
        // same context the region buffers are allocated in)
        int r = stp->p_primaryctxretain(&dv->ctx, d);
        if (r != 0) {
            g_err = "cuDevicePrimaryCtxRetain failed for device " + std::to_string(d) + ", CUresult " + std::to_string(r);
            delete dv;
            cleanup(*stp);
            delete stp;
            return nullptr;
        }
        if (dv->ctx == nullptr) {
            g_err = "cuDevicePrimaryCtxRetain returned a null context for device " + std::to_string(d);
            delete dv;
            cleanup(*stp);
            delete stp;
            return nullptr;
        }
        r = stp->p_ctxsetcurrent(dv->ctx);
        if (r != 0) {
            g_err = "cuCtxSetCurrent failed for device " + std::to_string(d) + ", CUresult " + std::to_string(r);
            stp->p_primaryctxrelease(dv->ctx);
            delete dv;
            cleanup(*stp);
            delete stp;
            return nullptr;
        }
        r = stp->p_streamcreate(&dv->stream, 0x1u /* CU_STREAM_NON_BLOCKING */);
        if (r != 0) {
            g_err = "cuStreamCreate failed for device " + std::to_string(d) + ", CUresult " + std::to_string(r);
            stp->p_primaryctxrelease(dv->ctx);
            delete dv;
            cleanup(*stp);
            delete stp;
            return nullptr;
        }
        stp->devs[d] = dv;
        LLAMA_LOG_INFO("tier_tp::init: device %d: ctx + copy stream ready\n", d);
    }
    return stp;
}

// the stream sync drains the pending copies; call after the tier is stopped
// (its region release) and before the process leaves the context
static bool shutdown(void * user) {
    state * st = (state *) user;
    for (auto * dv : st->devs) {
        if (dv->stream != nullptr && dv->ctx != nullptr) {
            st->p_ctxsetcurrent(dv->ctx);
            st->p_streamsync(dv->stream);
            st->p_streamdestroy(dv->stream);
        }
        if (dv->ctx != nullptr) {
            st->p_primaryctxrelease(dv->ctx);
        }
        delete dv;
    }
    if (st->lib != nullptr) {
        FreeLibrary(st->lib);
        st->lib = nullptr;
    }
    delete st;
    return true;
}

} // namespace tier_tp

#endif // GGML_USE_CUDA && _WIN32

// the staging buffer alloc: pinned host memory when the driver allows it (the
// copies become truly async, no driver staging round trip), a plain pageable
// block otherwise (the same code, the staging cost returns)
template <typename T>
void llama_moe_stream::stage_init(llama_moe_stream::host_stage<T> & buf, size_t count) {
    const size_t bytes = count * sizeof(T);
    void * p = nullptr;
#if defined(GGML_USE_CUDA) && defined(_WIN32)
    if (tier_state != nullptr) {
        p = tier_tp::ram_alloc(bytes, tier_state); // the pinned alloc (it sets the ctx)
    }
#endif
    if (p != nullptr) {
        buf.ptr = (T *) p;
        buf.pinned = true;
        return;
    }
    p = std::malloc(bytes);
    if (p == nullptr) {
        throw std::runtime_error("llama_moe_stream: the host staging alloc of " + std::to_string(bytes) + " B failed");
    }
    buf.ptr = (T *) p;
}

template <typename T>
void llama_moe_stream::stage_free(llama_moe_stream::host_stage<T> & buf) {
    if (buf.ptr == nullptr) {
        return;
    }
#if defined(GGML_USE_CUDA) && defined(_WIN32)
    if (buf.pinned) {
        tier_tp::ram_free(buf.ptr, 0, tier_state);
        buf.ptr = nullptr;
        return;
    }
#endif
    std::free(buf.ptr);
    buf.ptr = nullptr;
}

// the loader expert source adapter: the index get() and alloc_bytes() over
// the index pointer
static const llama_moe_expert_desc * idx_desc(uint32_t key, void * user) {
    const llama_moe_expert_index * idx = (const llama_moe_expert_index *) user;
    return idx->get(key);
}
static size_t idx_alloc_bytes(uint32_t key, void * user) {
    const llama_moe_expert_index * idx = (const llama_moe_expert_index *) user;
    return idx->alloc_bytes(key);
}

llama_moe_stream::llama_moe_stream(const llama_model & model, const llama_cparams & cparams,
                                   const std::vector<ggml_backend_t> & backends,
                                   const std::vector<ggml_backend_buffer_type_t> & bufts)
    : model(model),
      cparams(cparams),
      index(model.moe_expert_index ? model.moe_expert_index.get() : nullptr),
      T_max(std::max<uint32_t>(cparams.n_ubatch, 1)) {
    if (!index) {
        throw std::runtime_error("llama_moe_stream: model has no expert index (the routed expert weights are not streamed)");
    }
    // the engine is CUDA-only (the tier transport of the RAM -> VRAM path)
    const bool cuda_win =
#if defined(GGML_USE_CUDA) && defined(_WIN32)
        true;
#else
        false;
#endif
    if (!cuda_win) {
        throw std::runtime_error("llama_moe_stream: requires the CUDA backend on Windows");
    }
    // the device scan: the GPU/IGPU backends in `backends` order define the
    // device indices, the CPU backend serves the CPU group
    for (size_t i = 0; i < backends.size(); ++i) {
        const ggml_backend_t be = backends[i];
        if (!be) {
            continue;
        }
        const ggml_backend_dev_t dev = ggml_backend_get_device(be);
        if (!dev) {
            continue;
        }
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_CPU) {
            if (backend_cpu == nullptr) {
                backend_cpu = be;
            }
        } else if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpu_devices.push_back({be, bufts[i]});
        }
    }
    if (gpu_devices.empty()) {
        throw std::runtime_error("llama_moe_stream: no GPU device found in the context backends");
    }
    if (backend_cpu == nullptr) {
        throw std::runtime_error("llama_moe_stream: no CPU backend found in the context backends");
    }
    layer_state.reset(new std::atomic<int32_t>[(size_t) model.hparams.n_layer()]());
    build_index_and_layers();
    build_tier();
    build_scratch();
    // the fill handler of the MOE_FILL op (the unified dispatch with the S2 cache)
    fill_handle = llama_moe_fill::register_fill([this](ggml_tensor * dst, void * stream) {
        this->run_layer(dst, dst->src[0], dst->src[1], dst->src[2], (int32_t) dst->op_params[1], stream);
    });
    llama_moe_fill::install();
    int32_t n_moe = 0;
    for (const auto & g : layer_geoms) {
        if (g.dev >= 0) {
            n_moe++;
        }
    }
    LLAMA_LOG_INFO("%s: %zu GPU devices, %d MoE layers, T_max = %u%s\n", __func__,
                   gpu_devices.size(), n_moe, (unsigned) T_max, no_vram ? ", no-VRAM mode" : "");
}

llama_moe_stream::~llama_moe_stream() {
    // the dtor must stay defensive about a partially constructed engine
    if (fill_handle >= 0) {
        llama_moe_fill::unregister_fill(fill_handle);
        fill_handle = -1;
    }
    // the tier manager first: the thread join and the region release (the
    // dev_free calls) run while the transport state is alive; the RAM pool
    // and the staging are freed through the transport (their pinned memory),
    // so they go before the state destruction
    tier.reset();
    if (ram) {
        ram->shutdown();
        ram.reset();
    }
    // the host staging: free it while the tier state is alive (the pinned free
    // needs a current context; the pageable free is order-independent)
    stage_free(cur_host);
    stage_free(weights_host);
    stage_free(sel_host);
    stage_free(ids_host);
    stage_free(contrib_host);
#if defined(GGML_USE_CUDA) && defined(_WIN32)
    if (staging != nullptr && tier_state != nullptr) {
        tier_tp::ram_free(staging, staging_bytes, tier_state);
        staging = nullptr;
    }
    if (tier_state != nullptr) {
        tier_tp::shutdown(tier_state);
        tier_state = nullptr;
    }
#endif
    loader.reset();
    for (auto & sc : scratch) {
        if (sc.ctx) {
            ggml_free(sc.ctx);
            sc.ctx = nullptr;
        }
    }
    scratch.clear();
    if (transient_expert != nullptr) {
        std::free(transient_expert);
        transient_expert = nullptr;
    }
    if (cpu_ctx) {
        ggml_free(cpu_ctx);
        cpu_ctx = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
}

void llama_moe_stream::build_index_and_layers() {
    const auto & hp = model.hparams;
    const int32_t n_layer = (int32_t) hp.n_layer();
    layer_geoms.resize(n_layer);
    // TEMP (expert-stream debug): the decode hit histogram
    dbg_hist.reset(new std::atomic<uint32_t>[(size_t) n_layer * (size_t) hp.n_expert]());
    // TEMP (expert-stream debug): the per-key on-demand SSD load histogram
    dbg_load_hist.reset(new std::atomic<uint32_t>[(size_t) n_layer * (size_t) hp.n_expert]());
    int32_t k = -1;
    for (int32_t il = 0; il < n_layer; ++il) {
        const auto & ts = model.moe_expert_layer_tensors[il];
        if (ts.empty()) {
            continue; // not a streamed MoE layer
        }
        // the owner device: the model device of the layer matched by handle to
        // a GPU of the context
        const ggml_backend_dev_t mdev = model.dev_layer(il);
        int32_t dev = -1;
        for (size_t i = 0; i < gpu_devices.size(); ++i) {
            if (mdev && mdev == ggml_backend_get_device(gpu_devices[i].backend)) {
                dev = (int32_t) i;
                break;
            }
        }
        if (dev < 0) {
            throw std::runtime_error("llama_moe_stream: MoE layer " + std::to_string(il) +
                                     " has streamed experts but its device is not a GPU");
        }
        layer_geom & g = layer_geoms[il];
        g.n_embd        = (int32_t) hp.n_embd;
        g.n_ff          = (int32_t) hp.n_ff_exp((uint32_t) il);
        g.n_expert      = (int32_t) hp.n_expert;
        g.n_expert_used = (int32_t) hp.n_expert_used((uint32_t) il);
        g.dev           = dev;
        if (k < 0) {
            k = g.n_expert_used;
        } else if (k != g.n_expert_used) {
            throw std::runtime_error("llama_moe_stream: n_expert_used is not uniform across the MoE layers");
        }
        // the rank order of the tensor pairs: gate_up (or gate) 0, up 1, down 2
        if (ts.size() == 2) {
            g.fused        = true;
            g.gate_up_type = ts[0].second;
            g.down_type    = ts[1].second;
        } else if (ts.size() == 3) {
            g.fused        = false;
            g.gate_up_type = ts[0].second; // reinterpreted as the gate
            g.up_type      = ts[1].second;
            g.down_type    = ts[2].second;
        } else {
            throw std::runtime_error("llama_moe_stream: unexpected number of streamed tensors for MoE layer " +
                                     std::to_string(il) + ": " + std::to_string(ts.size()));
        }
        // the exact per-expert slab size from the index (uniform within the
        // layer, free to differ across layers: the mixed quantization models),
        // and the per-tensor geometry; the two must agree
        size_t s_il = 0;
        for (int32_t e = 0; e < g.n_expert; ++e) {
            const size_t b = index->alloc_bytes((uint32_t) il * (uint32_t) g.n_expert + (uint32_t) e);
            if (s_il == 0) {
                s_il = b;
            } else if (s_il != b) {
                throw std::runtime_error("llama_moe_stream: the expert slab size of layer " + std::to_string(il) +
                                         " is not uniform within the layer");
            }
        }
        if (g.fused) {
            g.gate_up_bytes = ggml_row_size(g.gate_up_type, (int64_t) g.n_embd) * (size_t) (2 * g.n_ff);
        } else {
            g.gate_up_bytes = ggml_row_size(g.gate_up_type, (int64_t) g.n_embd) * (size_t) g.n_ff;
            g.up_bytes      = ggml_row_size(g.up_type, (int64_t) g.n_embd) * (size_t) g.n_ff;
        }
        g.down_bytes = ggml_row_size(g.down_type, (int64_t) g.n_ff) * (size_t) g.n_embd;
        // the region layout of the index: the views must start and stride on
        // quantized-block boundaries (the GPU kernels divide the byte strides
        // by the type block size)
        const llama_moe_expert_desc * d0 = index->get((uint32_t) il * (uint32_t) g.n_expert);
        g.gate_off = d0->regions[0].dest;
        g.down_off = d0->regions[d0->regions.size() - 1].dest;
        if (!g.fused) {
            g.up_off = d0->regions[1].dest;
        }
        const auto on_block = [](size_t off, ggml_type type) {
            const size_t ts = ggml_type_size(type);
            return ts > 0 && off % ts == 0;
        };
        if (d0->regions[0].length != g.gate_up_bytes ||
            d0->regions[d0->regions.size() - 1].length != g.down_bytes ||
            (!g.fused && d0->regions[1].length != g.up_bytes) ||
            !on_block(g.gate_off, g.gate_up_type) ||
            (!g.fused && !on_block(g.up_off, g.up_type)) ||
            !on_block(g.down_off, g.down_type) ||
            !on_block(s_il, g.gate_up_type) ||
            (!g.fused && !on_block(s_il, g.up_type)) ||
            !on_block(s_il, g.down_type)) {
            std::string msg = "llama_moe_stream: the expert geometry of layer " + std::to_string(il) +
                              " does not match the index layout: fused=" + (g.fused ? "yes" : "no") +
                              " n_embd=" + std::to_string(g.n_embd) + " n_ff=" + std::to_string(g.n_ff) +
                              " gate_up=" + std::string(ggml_type_name(g.gate_up_type)) +
                              " up=" + std::string(ggml_type_name(g.up_type)) +
                              " down=" + std::string(ggml_type_name(g.down_type)) +
                              " calc gate_up/up/down=" + std::to_string(g.gate_up_bytes) + "/" +
                              std::to_string(g.up_bytes) + "/" + std::to_string(g.down_bytes);
            for (const auto & r : d0->regions) {
                msg += " region len=" + std::to_string(r.length) + " dest=" + std::to_string(r.dest);
            }
            msg += " row=" + std::to_string(s_il);
            throw std::runtime_error(msg);
        }
        g.slab_bytes = s_il;
    }
    if (k <= 0) {
        throw std::runtime_error("llama_moe_stream: no MoE layer with streamed experts found in the model");
    }
}

void llama_moe_stream::build_tier() {
    const int32_t n_layer  = (int32_t) model.hparams.n_layer();
    const int32_t n_expert = (int32_t) model.hparams.n_expert;

    // the RAM pool: the cap is the explicit flag (a hard cap); else the dynamic
    // cap, 90% of the pool domain (the free OS memory plus the pool own
    // committed bytes, the total minus the co-tenant), recomputed on each call
    // (a safety net, not a target: it leaves room for the OS and the co-tenant).
    // The same bound drives the tier eviction (the tier config below)
    int64_t ram_cap = 0;
    {
        llama_moe_ram::config cfg;
        if (cparams.moe_ram_cap > 0) {
            cfg.cap_bytes = (int64_t) cparams.moe_ram_cap; // the explicit hard cap
        } else {
            cfg.cap_bytes = 0;   // no hard cap
            cfg.cap_pct   = 90;  // the dynamic cap: 90% of the pool domain
        }
        ram_cap = cfg.cap_bytes; // 0 = the tier bound follows the pool effective cap
        cfg.floor_bytes = (int64_t) index->max_expert_bytes();
        ram = std::make_unique<llama_moe_ram>();
        if (!ram->init(cfg)) {
            throw std::runtime_error("llama_moe_stream: failed to initialize the RAM pool");
        }
    }

    // the SSD reader: the index descriptors, the range reads over the model
    // files (the loader is the only inference-time accessor of the files)
    {
        llama_moe_loader::expert_source src;
        src.desc        = idx_desc;
        src.alloc_bytes = idx_alloc_bytes;
        src.user        = (void *) index;
        llama_moe_loader::range_reader rdr;
        rdr.read = llama_moe_loader::default_read;
        rdr.user = const_cast<llama_files *>(&model.files);
        loader = std::make_unique<llama_moe_loader>(src, *ram, rdr);
    }

    if (cparams.moe_no_vram) {
        // the no-VRAM mode: the pool and the regions stay off; the dispatch
        // reads the experts from the SSD into a transient buffer and computes
        // them on the CPU (the loader read path)
        no_vram = true;
        LLAMA_LOG_INFO("%s: no-VRAM mode: the pool and the regions are off\n", __func__);
        return;
    }

#if defined(GGML_USE_CUDA) && defined(_WIN32)
    // the tier transport: the per-device ctx + copy stream + the region
    // buffer map
    {
        std::vector<ggml_backend_t> be_devs;
        for (const auto & d : gpu_devices) {
            be_devs.push_back(d.backend);
        }
        tier_state = tier_tp::init((int32_t) gpu_devices.size(), be_devs.data());
        if (tier_state == nullptr) {
            throw std::runtime_error("llama_moe_stream: failed to init the tier transport: " +
                                     std::string(tier_tp::last_error()));
        }
        // the pinned RAM allocation for the pool slots
        ram->set_alloc_fn({tier_tp::ram_alloc, tier_tp::ram_free, tier_state});
    }

    // the shared pinned host staging: one full layer of the largest rows
    // (the per-rank zero rows + the expert rows)
    {
        const auto align256 = [](size_t v) { return (v + 255u) & ~(size_t) 255u; };
        int32_t k_max = 0;
        for (const auto & lg : layer_geoms) {
            if (lg.dev >= 0) {
                k_max = std::max(k_max, lg.n_expert_used);
            }
        }
        staging_bytes = (size_t)(n_expert + k_max) * align256(index->max_expert_bytes());
        staging = tier_tp::ram_alloc(staging_bytes, tier_state);
        if (staging == nullptr) {
            throw std::runtime_error("llama_moe_stream: failed to allocate the pinned staging (" +
                                     std::to_string(staging_bytes) + " B)");
        }
    }
#endif

    // the initial VRAM budget: the free VRAM per device (a layer's rows count
    // against its own device, not the cross-device sum), capped by the
    // explicit flag
    const int32_t n_dev = (int32_t) gpu_devices.size();
    std::vector<int64_t> budget_dev((size_t) n_dev, 0);
    for (int32_t d = 0; d < n_dev; ++d) {
        size_t free_mem = 0;
        size_t total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(gpu_devices[d].backend), &free_mem, &total);
        budget_dev[d] = (int64_t) free_mem;
    }
    if (cparams.moe_vram_cap > 0) {
        int64_t sum = 0;
        for (const int64_t b : budget_dev) {
            sum += b;
        }
        if (sum > cparams.moe_vram_cap) {
            for (auto & b : budget_dev) {
                b = (int64_t) ((double) b * (double) cparams.moe_vram_cap / (double) sum);
            }
        }
    }

    // the tier manager: the single background thread that reconciles the
    // residency toward the score-driven target
    {
        llama_moe_tier::config cfg;
        cfg.n_layer           = n_layer;
        cfg.n_expert          = n_expert;
        cfg.tau               = cparams.moe_score_window;
        cfg.hyst_ticks        = cparams.moe_hyst_ticks;
        cfg.cooldown_s        = cparams.moe_cooldown_s;
        cfg.ram_cap_bytes     = ram_cap; // the tier bound: the pool cap (never
                                         // the VRAM budget: the working set is
                                         // larger than the VRAM, a VRAM-sized
                                         // bound thrashed the SSD)
        cfg.n_dev             = n_dev;
        cfg.dev_of            = &llama_moe_stream::dev_of_cb;
        cfg.row_bytes         = &llama_moe_stream::row_bytes_cb;
        cfg.min_rows          = &llama_moe_stream::min_rows_cb;
        cfg.geom_user         = this;
        cfg.max_expert_bytes  = index->max_expert_bytes();
        cfg.layer_user        = &llama_moe_stream::layer_user_cb;
        cfg.layer_user_arg    = this;
        cfg.staging           = staging;
        cfg.background_thread = true;

        llama_moe_tier::transport tp;
#if defined(GGML_USE_CUDA) && defined(_WIN32)
        tp.dev_alloc  = tier_tp::dev_alloc;
        tp.dev_free   = tier_tp::dev_free;
        tp.h2d        = tier_tp::h2d;
        tp.d2h        = tier_tp::d2h;
        tp.wait       = tier_tp::wait;
        tp.free_bytes = tier_tp::free_bytes;
#endif
        llama_moe_tier::gate gt;
        gt.can_touch = &llama_moe_stream::gate_can_touch;
        gt.activate  = &llama_moe_stream::gate_activate;
        gt.claim     = &llama_moe_stream::gate_claim;
        gt.release   = &llama_moe_stream::gate_release;
        gt.user      = this;

        tier = std::make_unique<llama_moe_tier>(*ram, *loader);
        if (!tier->init(cfg, tp, gt)) {
            throw std::runtime_error("llama_moe_stream: failed to init the tier manager");
        }
        tier->set_vram_budget_dev(budget_dev.data(), n_dev);
        // TEMP: the memory census (the non-pool overhead attribution)
        tier->dbg_set_census_fn([this] { return build_mem_census(); });
    }

    // the per-layer views over the region rows (the zero-rows base at init;
    // re-pointed at every base change in step 10)
    {
        size_t n_views = 8;
        for (const auto & g : layer_geoms) {
            if (g.dev >= 0) {
                n_views += g.fused ? 2 : 3;
            }
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_views * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (!ctx) {
            throw std::runtime_error("llama_moe_stream: failed to create the view context");
        }
    }
    layer_views.resize(layer_geoms.size());
    for (size_t il = 0; il < layer_geoms.size(); ++il) {
        const layer_geom & g = layer_geoms[il];
        if (g.dev < 0) {
            continue; // an inert layer
        }
        layer_view & lv = layer_views[il];
        moe_vram::region & reg = tier->region((int32_t) il);
        lv.base = (char *) reg.base();
#if defined(GGML_USE_CUDA) && defined(_WIN32)
        lv.buf = tier_tp::buffer_of(tier_state, g.dev, lv.base);
#endif
        if (lv.buf == nullptr) {
            throw std::runtime_error("llama_moe_stream: the region buffer of layer " + std::to_string(il) +
                                     " is not tracked by the transport");
        }
        ggml_backend_buffer_t b = lv.buf;
        const int64_t n_rows = (int64_t) reg.n_rows();
        auto make_view = [&](ggml_type type, int64_t ne0, int64_t ne1, const char * name, char * data) {
            ggml_tensor * t = ggml_new_tensor_3d(ctx, type, ne0, ne1, n_rows);
            t->nb[2] = (int64_t) g.slab_bytes;
            t->data = data;
            t->buffer = b;
            ggml_format_name(t, name);
            return t;
        };
        if (g.fused) {
            lv.gate_up = make_view(g.gate_up_type, g.n_embd, 2 * (int64_t) g.n_ff, "moe_stream.gate_up", lv.base + g.gate_off);
            lv.down    = make_view(g.down_type, g.n_ff, g.n_embd, "moe_stream.down", lv.base + g.down_off);
        } else {
            lv.gate_up = make_view(g.gate_up_type, g.n_embd, g.n_ff, "moe_stream.gate", lv.base + g.gate_off);
            lv.up      = make_view(g.up_type, g.n_embd, g.n_ff, "moe_stream.up", lv.base + g.up_off);
            lv.down    = make_view(g.down_type, g.n_ff, g.n_embd, "moe_stream.down", lv.base + g.down_off);
        }
        LLAMA_LOG_INFO("%s: layer %zu: region %.1f MiB (%d rows), device %d\n", __func__, il,
                       (double) (size_t) reg.n_rows() * g.slab_bytes / (1024.0 * 1024.0),
                       reg.n_rows(), g.dev);
    }
    int64_t budget_total = 0;
    for (const int64_t b : budget_dev) {
        budget_total += b;
    }
    LLAMA_LOG_INFO("%s: tier: %d layers, %d experts, tau = %.0f s, hyst = %d ticks, cooldown = %.0f s, "
                   "RAM cap %.1f MiB%s, VRAM budget %.1f MiB%s (%d devices)\n", __func__,
                   n_layer, n_expert, cparams.moe_score_window, cparams.moe_hyst_ticks, cparams.moe_cooldown_s,
                   (double) ram->effective_cap() / (1024.0 * 1024.0),
                   cparams.moe_ram_cap > 0 ? "" : " (dynamic, 90% of the pool domain)",
                   (double) budget_total / (1024.0 * 1024.0),
                   cparams.moe_vram_cap > 0 ? "" : " (free VRAM)", n_dev);
}

// the per-device scratch of the GPU group: the fixed offsets of the
// subgraph tensors, sized once for T_max
void llama_moe_stream::build_scratch() {
    // the uniform geometry of the first handled layer
    const layer_geom * g = nullptr;
    for (const auto & lg : layer_geoms) {
        if (lg.dev >= 0) {
            g = &lg;
            break;
        }
    }
    if (g == nullptr) {
        return; // no MoE layer, the ctor would have thrown
    }
    const int32_t k = g->n_expert_used;
    const size_t Tm = (size_t) T_max;
    const auto align256 = [](size_t v) { return (v + 255u) & ~(size_t) 255u; };

    if (!no_vram) {
        const size_t s_ids      = (size_t) k * Tm * sizeof(int32_t);
        const size_t s_gu       = (size_t) (g->fused ? 2 * g->n_ff : g->n_ff) * (size_t) k * Tm * sizeof(float);
        const size_t s_up       = g->fused ? 0 : (size_t) g->n_ff * (size_t) k * Tm * sizeof(float);
        const size_t s_hidden   = (size_t) g->n_ff * (size_t) k * Tm * sizeof(float);
        const size_t s_experts  = (size_t) g->n_embd * (size_t) k * Tm * sizeof(float);
        const size_t s_weighted = s_experts;
        const size_t s_adds     = (size_t) (k - 1) * (size_t) g->n_embd * Tm * sizeof(float);
        const size_t s_contrib  = (size_t) g->n_embd * Tm * sizeof(float);
        const size_t s_w        = (size_t) k * Tm * sizeof(float);

        scratch.resize(gpu_devices.size());
        for (size_t dev = 0; dev < gpu_devices.size(); ++dev) {
            device_scratch & sc = scratch[dev];
            sc.off_ids      = 0;
            sc.off_gu       = align256(sc.off_ids + s_ids);
            sc.off_up       = align256(sc.off_gu + s_gu);
            sc.off_hidden   = align256(sc.off_up + s_up);
            sc.off_experts  = align256(sc.off_hidden + s_hidden);
            sc.off_weighted = align256(sc.off_experts + s_experts);
            sc.off_adds     = align256(sc.off_weighted + s_weighted);
            sc.off_contrib  = align256(sc.off_adds + s_adds);
            sc.off_w        = align256(sc.off_contrib + s_contrib);
            sc.size         = align256(sc.off_w + s_w);
            sc.buf.reset(ggml_backend_alloc_buffer(gpu_devices[dev].backend, sc.size));
            if (!sc.buf) {
                throw std::runtime_error("llama_moe_stream: failed to allocate the scratch of device " + std::to_string(dev));
            }
            sc.base = (char *) ggml_backend_buffer_get_base(sc.buf.get());
            if (((uintptr_t) sc.base) % 256 != 0) {
                throw std::runtime_error("llama_moe_stream: the scratch of device " + std::to_string(dev) + " is not 256-aligned");
            }
            // the no_alloc subgraph context: the tensors are rebuilt at the
            // same offsets on every run_layer
            ggml_init_params params = {
                /*.mem_size   =*/ (size_t) (16 * k + 128) * ggml_tensor_overhead() + (size_t) 65536,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            sc.ctx = ggml_init(params);
            if (!sc.ctx) {
                throw std::runtime_error("llama_moe_stream: failed to create the scratch context of device " + std::to_string(dev));
            }
            LLAMA_LOG_INFO("%s: device %zu: scratch %.1f MiB\n", __func__, dev, (double) sc.size / (1024.0 * 1024.0));
        }

        // the per-device prefill expert buffer (the large-batch prefill, T
        // beyond the S2 cache max_batch): the n_expert rows in the slab layout,
        // sized for the largest slab of the device's layers; reused across the
        // layers (the stream ordering makes the reuse safe)
        prefill_bufs.resize(gpu_devices.size());
        for (size_t dev = 0; dev < gpu_devices.size(); ++dev) {
            size_t slab_max = 0;
            for (const auto & lg : layer_geoms) {
                if (lg.dev == (int32_t) dev) {
                    slab_max = std::max(slab_max, lg.slab_bytes);
                }
            }
            if (slab_max == 0) {
                continue; // no handled layer on this device
            }
            device_prefill & pf = prefill_bufs[dev];
            pf.size = (size_t) model.hparams.n_expert * slab_max;
            pf.buf.reset(ggml_backend_alloc_buffer(gpu_devices[dev].backend, pf.size));
            if (!pf.buf) {
                throw std::runtime_error("llama_moe_stream: failed to allocate the prefill buffer of device " + std::to_string(dev));
            }
            pf.base = (char *) ggml_backend_buffer_get_base(pf.buf.get());
            LLAMA_LOG_INFO("%s: device %zu: prefill buffer %.1f MiB\n", __func__, dev, (double) pf.size / (1024.0 * 1024.0));
        }
    }

    // the host staging of the D2H inputs and the CPU group (pinned when the
    // driver allows it: the D2H/H2D become truly async, no driver staging
    // round trip; the buffers are tiny, ~33 KB at the decode T=1)
    stage_init(cur_host, (size_t) g->n_embd * Tm);
    stage_init(weights_host, (size_t) k * Tm);
    stage_init(sel_host, (size_t) k * Tm);
    stage_init(ids_host, (size_t) k * Tm);
    stage_init(contrib_host, (size_t) g->n_embd * Tm);
    const int n_pinned = (int) cur_host.pinned + (int) weights_host.pinned + (int) sel_host.pinned +
                         (int) ids_host.pinned + (int) contrib_host.pinned;
    LLAMA_LOG_INFO("%s: the host staging: %d/5 buffers pinned (the async D2H/H2D, no driver staging)\n",
                   __func__, n_pinned);
    // TEMP (expert-stream debug): the staging pin state on stderr (the INFO
    // line above is filtered by the default log level; this one is not)
    std::fprintf(stderr, "MOE_STAGE pinned cur=%d weights=%d sel=%d ids=%d contrib=%d ptrs cur=%p weights=%p sel=%p ids=%p contrib=%p\n",
                 (int) cur_host.pinned, (int) weights_host.pinned, (int) sel_host.pinned,
                 (int) ids_host.pinned, (int) contrib_host.pinned,
                 cur_host.ptr, weights_host.ptr, sel_host.ptr, ids_host.ptr, contrib_host.ptr);
    // the CPU group scratch (the ggml subgraph of one expert key; the max
    // n_ff across the handled layers)
    int32_t n_ff_max = 0;
    for (const auto & lg : layer_geoms) {
        if (lg.dev >= 0) {
            n_ff_max = std::max(n_ff_max, lg.n_ff);
        }
    }
    const size_t Fm = (size_t) n_ff_max;
    cpu_x.resize((size_t) g->n_embd * Tm);
    cpu_hgu.resize(2 * Fm * Tm);
    cpu_hup.resize(Fm * Tm);
    cpu_silu.resize(Fm * Tm);
    cpu_hidden.resize(Fm * Tm);
    cpu_out.resize((size_t) g->n_embd * Tm);
    {
        ggml_init_params params = {
            /*.mem_size   =*/ (size_t) (16 + 64) * ggml_tensor_overhead() + (size_t) 65536,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        cpu_ctx = ggml_init(params);
        if (!cpu_ctx) {
            throw std::runtime_error("llama_moe_stream: failed to create the CPU subgraph context");
        }
    }

    // the transient expert buffer (the large-batch standard path and the
    // no-VRAM path)
    transient_expert = (char *) std::malloc(index->max_expert_bytes());
    if (transient_expert == nullptr) {
        throw std::runtime_error("llama_moe_stream: failed to allocate the transient expert buffer");
    }
}

size_t llama_moe_stream::row_bytes_cb(int32_t il, void * user) {
    return ((llama_moe_stream *) user)->layer_geoms[(size_t) il].slab_bytes;
}

int32_t llama_moe_stream::min_rows_cb(int32_t il, void * user) {
    llama_moe_stream * self = (llama_moe_stream *) user;
    if (il < 0 || il >= (int32_t) self->layer_geoms.size()) {
        return 1;
    }
    const layer_geom & g = self->layer_geoms[(size_t) il];
    return g.dev >= 0 ? g.n_expert_used : 1;
}

int32_t llama_moe_stream::dev_of_cb(int32_t il, void * user) {
    llama_moe_stream * self = (llama_moe_stream *) user;
    const int32_t dev = self->layer_geoms[(size_t) il].dev;
    return dev < 0 ? 0 : dev; // the inert layers take device 0 (cost 0)
}

void * llama_moe_stream::layer_user_cb(int32_t il, void * user) {
    llama_moe_stream * self = (llama_moe_stream *) user;
    const int32_t dev = self->layer_geoms[(size_t) il].dev;
#if defined(GGML_USE_CUDA) && defined(_WIN32)
    if (self->tier_state != nullptr && dev >= 0) {
        return tier_tp::dev_state(self->tier_state, dev);
    }
#endif
    return nullptr;
}

bool llama_moe_stream::gate_can_touch(int32_t il, void * user) {
    llama_moe_stream * self = (llama_moe_stream *) user;
    if (il < 0 || il >= (int32_t) self->layer_geoms.size()) {
        return false;
    }
    // the move gate: a base change is safe while the worker holds the layer
    // (its own claim), it must not run while the compute is mid-layer
    return self->layer_state[(size_t) il].load(std::memory_order_acquire) != LAYER_COMPUTE;
}

void llama_moe_stream::gate_activate(int32_t il, void * user) {
    llama_moe_stream * self = (llama_moe_stream *) user;
    if (il < 0 || il >= (int32_t) self->layer_geoms.size()) {
        return;
    }
    // wait for the worker's per-layer op to finish, then take the layer; the
    // op is bounded and the worker releases it on every exit path
    std::atomic<int32_t> & st = self->layer_state[(size_t) il];
    int32_t expected = LAYER_IDLE;
    while (!st.compare_exchange_weak(expected, LAYER_COMPUTE,
                                     std::memory_order_acq_rel, std::memory_order_acquire)) {
        expected = LAYER_IDLE;
        std::this_thread::yield();
    }
}

bool llama_moe_stream::gate_claim(int32_t il, void * user) {
    llama_moe_stream * self = (llama_moe_stream *) user;
    if (il < 0 || il >= (int32_t) self->layer_geoms.size()) {
        return false;
    }
    std::atomic<int32_t> & st = self->layer_state[(size_t) il];
    int32_t expected = LAYER_IDLE;
    return st.compare_exchange_strong(expected, LAYER_WORKER,
                                      std::memory_order_acq_rel, std::memory_order_acquire);
}

void llama_moe_stream::gate_release(int32_t il, void * user) {
    llama_moe_stream * self = (llama_moe_stream *) user;
    if (il < 0 || il >= (int32_t) self->layer_geoms.size()) {
        return;
    }
    self->layer_state[(size_t) il].store(LAYER_IDLE, std::memory_order_release);
}

bool llama_moe_stream::handles_layer(int32_t il) const {
    if (il < 0 || il >= (int32_t) layer_geoms.size()) {
        return false;
    }
    return layer_geoms[il].dev >= 0;
}

ggml_backend_t llama_moe_stream::backend(int32_t il) const {
    if (!handles_layer(il)) {
        return nullptr;
    }
    return gpu_devices[layer_geoms[il].dev].backend;
}

// re-point the layer views when the region base or the row count changed (the
// relocate, the on-demand grow). The views are only used by the per-call
// subgraph (rebuilt every run_layer), so the in-place update is safe.
void llama_moe_stream::repoint_views(int32_t il) {
    const layer_geom & g = layer_geoms[il];
    if (g.dev < 0) {
        return;
    }
    layer_view & lv = layer_views[il];
    const moe_vram::region & reg = tier->region(il);
    const char * new_base = (const char *) reg.base();
    const int32_t new_n_rows = reg.n_rows();
    if (new_base == lv.base && new_n_rows == lv.n_rows) {
        return; // unchanged
    }
#if defined(GGML_USE_CUDA) && defined(_WIN32)
    lv.buf = tier_tp::buffer_of(tier_state, g.dev, (void *) new_base);
#endif
    if (lv.buf == nullptr) {
        LLAMA_LOG_ERROR("%s: layer %d: the region buffer is not tracked by the transport\n", __func__, il);
        return;
    }
    auto repoint = [&](ggml_tensor * t, const char * data) {
        if (t == nullptr) {
            return;
        }
        t->data  = (void *) data;
        t->buffer = lv.buf;
        t->ne[2]  = (int64_t) new_n_rows;
    };
    repoint(lv.gate_up, new_base + g.gate_off);
    if (!g.fused) {
        repoint(lv.up, new_base + g.up_off);
    }
    repoint(lv.down, new_base + g.down_off);
    lv.base   = (char *) new_base;
    lv.n_rows = new_n_rows;
    LLAMA_LOG_INFO("%s: layer %d: the views re-pointed (base %p, %d rows)\n", __func__, il,
                   (void *) new_base, new_n_rows);
}

// a host pointer to the expert weights (the pinned RAM slot in the tiered mode,
// loaded on demand; the transient buffer from the SSD in the no-VRAM mode)
char * llama_moe_stream::expert_host(uint32_t key) {
    if (no_vram) {
        // the transient read: no RAM slot, no binding
        if (!loader->read_expert(key, transient_expert)) {
            LLAMA_LOG_ERROR("%s: failed to read expert %u from the SSD\n", __func__, key);
            return nullptr;
        }
        return transient_expert;
    }
    // the reader ref is taken atomically with the slot fetch: the worker's
    // eviction may unbind the key, but the slot is never freed while the ref
    // is held (the free-list return is deferred), so the CPU group read stays
    // clean
    void * p = ram->acquire_ptr(key);
    if (p == nullptr) {
        // the on-demand load (the SSD -> the RAM slot, serialized with the
        // manager's loads); a bounded allocation fails and the next dispatch
        // retries after the manager's eviction
        dbg_ssd_loads++; // TEMP (expert-stream debug): the on-demand SSD reads
        tier->dbg_decode().ssd.fetch_add(1, std::memory_order_relaxed);
        if (dbg_load_hist != nullptr) {
            dbg_load_hist[key].fetch_add(1, std::memory_order_relaxed);
        }
        if (!loader->load(key)) {
            LLAMA_LOG_WARN("%s: failed to load expert %u into the RAM pool\n", __func__, key);
            return nullptr;
        }
        p = ram->acquire_ptr(key);
        if (p == nullptr) {
            // evicted between the load and the fetch: the next dispatch retries
            LLAMA_LOG_WARN("%s: the slot of expert %u was evicted at the fetch\n", __func__, key);
            return nullptr;
        }
    }
    return (char *) p;
}

char * llama_moe_stream::expert_transient(uint32_t key) {
    if (!loader->read_expert(key, transient_expert)) {
        LLAMA_LOG_ERROR("%s: failed to read expert %u from the SSD\n", __func__, key);
        return nullptr;
    }
    return transient_expert;
}

// the CPU group: the ggml quantized matmul of the routed experts, on the host
// (the CPU backend kernels), into contrib_host. The (rank, token) pairs are
// grouped by expert key (sorted), the quantized subgraph is rebuilt per key
// (the views over the expert bytes, the token columns gathered), then the
// expert output is accumulated scaled by the router weight
void llama_moe_stream::cpu_group(int32_t il, const layer_geom & g, uint32_t T,
                                 const std::vector<std::pair<int32_t, int32_t>> & pairs) {
    const int32_t n_embd = g.n_embd;
    const int32_t n_ff = g.n_ff;
    const uint32_t n_expert = (uint32_t) model.hparams.n_expert;
    // zero the contribution
    std::fill(contrib_host.begin(), contrib_host.begin() + (size_t) n_embd * T, 0.0f);

    // group the pairs by expert key (the std::map is sorted, deterministic)
    std::map<uint32_t, std::vector<std::pair<int32_t, uint32_t>>> by_key; // key -> (rank, token)
    for (const auto & p : pairs) {
        const int32_t r = p.first;
        const int32_t t = p.second;
        const uint32_t e   = (uint32_t) sel_host[(size_t) t * g.n_expert_used + (size_t) r];
        const uint32_t key = (uint32_t) il * n_expert + e;
        by_key[key].emplace_back(r, (uint32_t) t);
    }

    // TEMP (expert-stream debug): the decode timing (T == 1 isolates the
    // decode; the small prefill is not measured)
    const bool dbg_t = (T == 1);
    auto since_ns = [](std::chrono::steady_clock::time_point t0) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - t0).count();
    };
    for (const auto & kv : by_key) {
        const uint32_t key = kv.first;
        auto tf = std::chrono::steady_clock::now();
        char * w = expert_host(key);
        if (dbg_t) {
            dbg_t_fetch_ns += since_ns(tf);
        }
        if (w == nullptr) {
            continue; // a failed load: the contribution stays 0
        }
        const std::vector<std::pair<int32_t, uint32_t>> & plist = kv.second;
        const uint32_t T_k = (uint32_t) plist.size();

        // gather the token columns of the key into cpu_x
        float * x = cpu_x.data();
        for (uint32_t j = 0; j < T_k; ++j) {
            const uint32_t t = plist[j].second;
            std::copy_n(cur_host.data() + (size_t) t * n_embd, (size_t) n_embd, x + (size_t) j * n_embd);
        }

        ggml_reset(cpu_ctx); // the no_alloc subgraph context (rebuilt per key)

        ggml_tensor * x_t = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, n_embd, T_k);
        x_t->data = x;
        ggml_tensor * w_gu = ggml_new_tensor_2d(cpu_ctx, g.gate_up_type, n_embd, g.fused ? 2 * n_ff : n_ff);
        w_gu->data = w;
        ggml_tensor * hgu = ggml_mul_mat(cpu_ctx, w_gu, x_t); // [2n_ff|n_ff, T_k]
        hgu->data = cpu_hgu.data();
        ggml_tensor * hidden_t;
        if (g.fused) {
            ggml_tensor * gate_v = ggml_view_2d(cpu_ctx, hgu, n_ff, T_k, hgu->nb[1], 0);
            ggml_tensor * up_v   = ggml_view_2d(cpu_ctx, hgu, n_ff, T_k, hgu->nb[1], (size_t) n_ff * hgu->nb[0]);
            ggml_tensor * silu_t = ggml_silu(cpu_ctx, gate_v);
            silu_t->data = cpu_silu.data();
            hidden_t = ggml_mul(cpu_ctx, silu_t, up_v);
        } else {
            ggml_tensor * w_up = ggml_new_tensor_2d(cpu_ctx, g.up_type, n_embd, n_ff);
            w_up->data = w + g.up_off;
            ggml_tensor * hup = ggml_mul_mat(cpu_ctx, w_up, x_t); // [n_ff, T_k]
            hup->data = cpu_hup.data();
            ggml_tensor * silu_t = ggml_silu(cpu_ctx, hgu);
            silu_t->data = cpu_silu.data();
            hidden_t = ggml_mul(cpu_ctx, silu_t, hup);
        }
        hidden_t->data = cpu_hidden.data();
        ggml_tensor * w_dn = ggml_new_tensor_2d(cpu_ctx, g.down_type, n_ff, n_embd);
        w_dn->data = w + g.down_off;
        ggml_tensor * out_t = ggml_mul_mat(cpu_ctx, w_dn, hidden_t); // [n_embd, T_k]
        out_t->data = cpu_out.data();
        {
            ggml_cgraph * graph = ggml_new_graph_custom(cpu_ctx, 32, false);
            ggml_build_forward_expand(graph, out_t);
            auto tc = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend_cpu, graph);
            if (dbg_t) {
                dbg_t_matmul_ns += since_ns(tc);
            }
        }

        // the slot reads end with the synchronous compute (the accumulation
        // below reads cpu_out, not the slot): drop the reader ref
        if (!no_vram) {
            ram->release_ref(key);
        }

        // accumulate the expert output into the contribution (scaled by the
        // router weight)
        const float * o = cpu_out.data();
        for (uint32_t j = 0; j < T_k; ++j) {
            const int32_t r = plist[j].first;
            const int32_t t = (int32_t) plist[j].second;
            const float wgt = weights_host[(size_t) t * g.n_expert_used + (size_t) r];
            const float * col = o + (size_t) j * n_embd;
            float * ct = contrib_host.data() + (size_t) t * n_embd;
            for (int32_t i = 0; i < n_embd; ++i) {
                ct[i] += col[i] * wgt;
            }
        }
    }
}

// the gate release host callback (the cuLaunchHostFunc of the compute stream):
// the layer goes back to IDLE when the GPU work of the layer is done (the
// callback runs after the enqueued kernels, so the worker may relocate the
// region only then). It runs on a CUDA host thread and must not call any
// CUDA API
struct gate_release_arg {
    llama_moe_stream * self;
    int32_t il;
};
void llama_moe_stream::gate_release_host(void * ud) {
    gate_release_arg * g = (gate_release_arg *) ud;
    g->self->layer_state[(size_t) g->il].store(LAYER_IDLE, std::memory_order_release);
    delete g;
}

// the fill handler: the tiered dispatch. The main thread, on
// the layer's compute stream: claims the layer (the compute mark), D2Hs the
// router output, records the hits, builds the GPU ids (the region rows),
// computes the resident experts on the GPU (the same math as the S2 reference)
// and the missing experts on the CPU (the dequantize + the F32 matmul),
// combines them into moe_out, and releases the layer on the stream (the host
// callback)
void llama_moe_stream::run_layer(ggml_tensor * moe_out, ggml_tensor * selected_experts,
                                 ggml_tensor * weights, ggml_tensor * cur,
                                 int32_t il, void * comp_stream) {
    const layer_geom & g = layer_geoms[il];
    const int32_t dev = g.dev;
    const int32_t k = g.n_expert_used;
    const int32_t n_embd = g.n_embd;
    const int32_t n_ff = g.n_ff;
    const uint32_t T = (uint32_t) cur->ne[2];
    const uint32_t n_expert = (uint32_t) model.hparams.n_expert;
    GGML_ASSERT(T <= T_max);

    // TEMP (expert-stream debug): the decode timing breakdown (T == 1 isolates
    // the decode). Each region is timed into its dbg_t_*_ns counter; the total
    // (dbg_t_layer_ns) is the whole host time of one decode layer
    const bool dbg_t = (T == 1);
    auto dbg_ns = [](std::chrono::steady_clock::time_point t0) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - t0).count();
    };
    const auto dbg_t_start = std::chrono::steady_clock::now();

    // 1. the per-layer compute claim: wait for the worker's per-layer op to
    // finish and mark the layer COMPUTE (the manager defers the layer's ops
    // while the mark is held); the release is the host callback on the
    // compute stream. The no-VRAM mode has no tier (no worker)
    if (tier != nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        tier->activate(il);
        if (dbg_t) {
            dbg_t_gate_act_ns += dbg_ns(t0);
        }
        // the manager may have enqueued a copy to this layer's rows just
        // before it released the layer; the region read must see it complete
        // (the copy-stream sync covers the worker's last async DMA)
        auto t1 = std::chrono::steady_clock::now();
        tier->wait_layer(il);
        if (dbg_t) {
            dbg_t_gate_wait_ns += dbg_ns(t1);
            dbg_t_gate_ns += dbg_ns(t0);
        }
    }

    // 2. the prefill -> decode boundary: the one-shot block fill (the layer is
    // gated, so the fill populates the other layers; this layer's set lands on
    // the next tick)
    if (!no_vram && T == 1 && !tier->fill_done()) {
        tier->request_fill_and_wait();
    }

    // 3. the free-VRAM budget for the manager (the co-tenant moves the free
    // VRAM; the budget is the free VRAM plus the tier occupancy, so a stable
    // co-tenant keeps the budget stable). The driver query + the layer sweep
    // ran every layer (19% of the host time, RUN 13): the budget feeds the
    // tier reconcile, which runs at the tick rate (100 ms), so recompute it
    // at most every 100 ms; the cached value is re-pushed every call (cheap)
    if (!no_vram) {
        auto t0 = std::chrono::steady_clock::now();
        if (!budget_valid || dbg_ns(budget_t) >= 100000000ull) {
            const int32_t n_dev = (int32_t) gpu_devices.size();
            std::vector<int64_t> budget_dev((size_t) n_dev, 0);
            for (int32_t d = 0; d < n_dev; ++d) {
                size_t free_mem = 0;
                size_t total = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(gpu_devices[d].backend), &free_mem, &total);
                budget_dev[d] = (int64_t) free_mem;
            }
            // the tier occupancy counts back into the budget of the device that
            // holds the region. Count the DATA rows only: the region reserves
            // min_rows per-rank zero rows (standing VRAM that never carries an
            // expert), but their bytes are part of the allocation. Counting them
            // made the budget (and the select_vram_set slice) target min_rows
            // experts more per layer than the region has data rows for; those
            // targets are colder than every resident, make_room refuses them and
            // they retry every tick (the region_full churn: ~10 attempts per
            // layer per tick in the 08:42 run). The data-row occupancy is the
            // real addressing capacity: the target stays at or above the usable
            // rows (no residency loss), the structural overshoot is gone
            for (int32_t l = 0; l < (int32_t) layer_geoms.size(); ++l) {
                const int32_t ldev = layer_geoms[l].dev;
                if (ldev < 0) {
                    continue;
                }
                const moe_vram::region & reg = tier->region(l);
                const int32_t data_rows = reg.n_rows() - reg.min_rows();
                budget_dev[(size_t) ldev] += (int64_t) (data_rows > 0 ? data_rows : 0) * (int64_t) layer_geoms[l].slab_bytes;
            }
            if (cparams.moe_vram_cap > 0) {
                int64_t sum = 0;
                for (const int64_t b : budget_dev) {
                    sum += b;
                }
                if (sum > cparams.moe_vram_cap) {
                    for (auto & b : budget_dev) {
                        b = (int64_t) ((double) b * (double) cparams.moe_vram_cap / (double) sum);
                    }
                }
            }
            tier->set_vram_budget_dev(budget_dev.data(), n_dev);
            budget_t = t0;
            budget_valid = true;
        }
        if (dbg_t) {
            dbg_t_budget_ns += dbg_ns(t0);
        }
    }

    const ggml_backend_t be = gpu_devices[dev].backend;

    // 4. the D2H of the router output: the pinned dest makes the copy truly
    // async, the sync below drains the stream (the wait is the router kernels,
    // the same wait the blocking pageable copy paid)
    auto t_rdsel = std::chrono::steady_clock::now();
    ggml_backend_tensor_get_async(be, selected_experts, sel_host.data(), 0, (size_t) k * T * sizeof(int32_t));
    ggml_backend_synchronize(be);
    if (dbg_t) {
        dbg_t_rdsel_ns += dbg_ns(t_rdsel);
    }

    // 5. the dispatch: the hits, the GPU ids (the region row; a not-resident
    // pair gets rank r's zero row, so every (row, token) reference is unique),
    // and the list of the (rank, token) pairs not in VRAM. The host buffers
    // mirror the (k, T) tensors: the flat index is t * k + r
    std::vector<std::pair<int32_t, int32_t>> missing;
    auto t_disp = std::chrono::steady_clock::now();
    if (!no_vram) {
        for (int32_t r = 0; r < k; ++r) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t e   = (uint32_t) sel_host[(size_t) t * k + r];
                const uint32_t key = (uint32_t) il * n_expert + e;
                tier->record_hit(key);
                if (T == 1) {
                    // TEMP (expert-stream debug): the decode hit histogram
                    dbg_hist[(size_t) key].fetch_add(1, std::memory_order_relaxed);
                }
                if (T > MOE_S2_MAX_BATCH) {
                    // the large-batch prefill: the raw expert ids over the
                    // prefill buffer (the region rows are not involved)
                    ids_host[(size_t) t * k + r] = (int32_t) e;
                } else {
                    const int32_t row = tier->vram_row(il, key);
                    if (row > 0) {
                        ids_host[(size_t) t * k + r] = row;
                    } else {
                        ids_host[(size_t) t * k + r] = r;
                        missing.emplace_back(r, (int32_t) t);
                    }
                }
            }
        }
    } else {
        // the no-VRAM mode: every pair is computed on the CPU
        missing.reserve((size_t) k * T);
        for (int32_t r = 0; r < k; ++r) {
            for (uint32_t t = 0; t < T; ++t) {
                missing.emplace_back(r, (int32_t) t);
            }
        }
    }
    if (dbg_t) {
        dbg_t_dispatch_ns += dbg_ns(t_disp);
        dbg_miss_pairs += missing.size();
    }
    if (!no_vram && T == 1) {
        // TEMP (expert-stream debug): the decode counters of the tier tick
        // (decode only: the prefill batches are not part of the hit rate)
        tier->dbg_decode().pairs.fetch_add((uint64_t) k, std::memory_order_relaxed);
        tier->dbg_decode().miss.fetch_add(missing.size(), std::memory_order_relaxed);
    }

    // the router weights are always needed on the host (the w_dev H2D and,
    // when there are misses, the CPU group); the router input only for the CPU group
    auto t_sync = std::chrono::steady_clock::now();
    ggml_backend_tensor_get_async(be, weights, weights_host.data(), 0, (size_t) k * T * sizeof(float));
    if (!missing.empty()) {
        ggml_backend_tensor_get_async(be, cur, cur_host.data(), 0, (size_t) n_embd * T * sizeof(float));
    }
    ggml_backend_synchronize(be);
    if (dbg_t) {
        dbg_t_sync_ns += dbg_ns(t_sync);
    }
    // the hit timer: everything between the router sync and the cpu_group
    // (the miss log, the subgraph rebuild, the H2D and the hit-group enqueue)
    const auto t_hit = std::chrono::steady_clock::now();

    // TEMP debug (removed before the final acceptance): the decode miss ids;
    // silence means every pair is resident. The env gate keeps the string
    // build + the stderr write out of the decode hot path by default
    static const bool dbg_miss_log = std::getenv("MOE_DBG_MISS") != nullptr;
    if (dbg_miss_log && T <= MOE_S2_MAX_BATCH && !missing.empty()) {
        std::string ids;
        for (const auto & pr : missing) {
            ids += std::to_string(sel_host[(size_t) pr.second * (size_t) k + (size_t) pr.first]);
            ids += ',';
        }
        std::fprintf(stderr, "MOE_MISS il=%d T=%u n_missing=%zu ids=%s\n", il, T, missing.size(), ids.c_str());
    }

    // the large batch (beyond the S2 cache max_batch): the GPU group over the
    // per-device prefill buffer (the slab layout, the same as the region). The
    // touched experts are filled on demand: the VRAM-resident ones copy their
    // region row (D2D, the one-location invariant), the rest load from the RAM
    // tier; the ids are the raw expert ids (the same bytes and the same
    // kernels as the off prefill).
    // The buffer is reused across the layers (the stream ordering makes it
    // safe). The no_vram mode has no prefill buffer and falls through below
    if (T > MOE_S2_MAX_BATCH && !no_vram) {
        device_prefill & pf = prefill_bufs[(size_t) dev];
        GGML_ASSERT(pf.base != nullptr);

        // the touched set (dedup, ascending order for determinism)
        std::vector<char> seen((size_t) n_expert, 0);
        for (uint32_t t = 0; t < T; ++t) {
            for (int32_t r = 0; r < k; ++r) {
                seen[(size_t) sel_host[(size_t) t * k + r]] = 1;
            }
        }
        std::vector<uint32_t> touched;
        touched.reserve((size_t) n_expert);
        for (uint32_t e = 0; e < n_expert; ++e) {
            if (seen[(size_t) e] != 0) {
                touched.push_back(e);
            }
        }

        device_scratch & sc = scratch[(size_t) dev];
        char * sbase = sc.base;
        ggml_context * scctx = sc.ctx;
        ggml_reset(scctx);
        ggml_backend_buffer_t sbuf = sc.buf.get();
        ggml_backend_buffer_t pfb  = pf.buf.get();

        // the leaf over the whole prefill buffer (the fill H2D destination)
        ggml_tensor * pf_t = ggml_new_tensor_1d(scctx, GGML_TYPE_F32, (int64_t) (pf.size / sizeof(float)));
        pf_t->data   = pf.base;
        pf_t->buffer = pfb;

        // the fill: the VRAM-resident experts copy their region row into the
        // buffer row (the async D2D on the compute stream: the bytes are
        // already on the device, the one-location invariant), the rest load
        // the RAM slot -> the buffer row (the async H2D). The reader refs are
        // held until the graph compute is synced below. A load failure zeroes
        // the row (no stale data)
        std::vector<uint32_t> held;
        held.reserve(touched.size());
        std::vector<uint8_t> zero_row;
        for (uint32_t e : touched) {
            const uint32_t key = (uint32_t) il * n_expert + e;
            // the one-location invariant: a resident expert is NOT loaded into
            // the RAM pool (that would bind it in both tiers). The gate (held
            // until the sync below) keeps the region row stable for the copy
            char * row = tier != nullptr ? (char *) tier->vram_ptr(il, key) : nullptr;
            if (row != nullptr) {
                bool d2d_ok = false;
                #if defined(GGML_USE_CUDA) && defined(_WIN32)
                d2d_ok = tier_tp::d2d(tier_state, dev, pf.base + (size_t) e * g.slab_bytes,
                                      row, g.slab_bytes, comp_stream);
                #endif
                if (!d2d_ok) {
                    if (zero_row.empty()) {
                        zero_row.resize(g.slab_bytes, 0);
                    }
                    ggml_backend_tensor_set_async(be, pf_t, zero_row.data(), (size_t) e * g.slab_bytes, g.slab_bytes);
                    LLAMA_LOG_WARN("%s: layer %d: the resident expert %u was not copied to the prefill slab\n",
                                   __func__, il, e);
                } else {
                    dbg_prefill_d2d++;
                }
                continue;
            }
            char * slot = expert_host(key);
            if (slot == nullptr) {
                if (zero_row.empty()) {
                    zero_row.resize(g.slab_bytes, 0);
                }
                ggml_backend_tensor_set_async(be, pf_t, zero_row.data(), (size_t) e * g.slab_bytes, g.slab_bytes);
                LLAMA_LOG_WARN("%s: layer %d: the expert %u is not readable at the prefill: a zero row\n",
                               __func__, il, e);
            } else {
                ggml_backend_tensor_set_async(be, pf_t, slot, (size_t) e * g.slab_bytes, g.slab_bytes);
                held.push_back(key);
            }
        }

        // the main-graph inputs as leaves: the graph visit must not follow them
        // into the main graph
        ggml_tensor * cur_t = ggml_new_tensor_3d(scctx, cur->type, cur->ne[0], cur->ne[1], cur->ne[2]);
        cur_t->data   = cur->data;
        cur_t->nb[0]  = cur->nb[0];
        cur_t->nb[1]  = cur->nb[1];
        cur_t->nb[2]  = cur->nb[2];
        cur_t->buffer = cur->buffer;
        ggml_tensor * w_dev = ggml_new_tensor_3d(scctx, GGML_TYPE_F32, 1, (int64_t) k, (int64_t) T);
        w_dev->data   = sbase + sc.off_w;
        w_dev->buffer = sbuf;
        ggml_backend_tensor_set_async(be, w_dev, weights_host.data(), 0, (size_t) k * T * sizeof(float));

        // the ids: the raw expert ids (the dispatch above already wrote them)
        ggml_tensor * ids_t = ggml_new_tensor_2d(scctx, GGML_TYPE_I32, k, T);
        ids_t->data = sbase + sc.off_ids;
        ids_t->buffer = sbuf;
        ggml_backend_tensor_set_async(be, ids_t, ids_host.data(), 0, (size_t) k * T * sizeof(int32_t));

        // the prefill views over the buffer rows (the expert axis is the raw id)
        auto make_pf_view = [&](ggml_type type, int64_t ne0, int64_t ne1, char * data) {
            ggml_tensor * t = ggml_new_tensor_3d(scctx, type, ne0, ne1, (int64_t) n_expert);
            t->nb[2] = (int64_t) g.slab_bytes;
            t->data   = data;
            t->buffer = pfb;
            return t;
        };

        // the GPU group: the same ops and the same order as the off tail
        const int64_t n_ff_i = (int64_t) n_ff;
        ggml_tensor * hidden;
        if (g.fused) {
            ggml_tensor * gu = ggml_mul_mat_id(scctx, make_pf_view(g.gate_up_type, n_embd, 2 * n_ff_i, pf.base + g.gate_off), cur_t, ids_t);
            gu->data = sbase + sc.off_gu;
            gu->buffer = sbuf;
            ggml_tensor * gate_v = ggml_view_3d(scctx, gu, n_ff_i, k, T, gu->nb[1], gu->nb[2], 0);
            ggml_tensor * up_v   = ggml_view_3d(scctx, gu, n_ff_i, k, T, gu->nb[1], gu->nb[2], (size_t) n_ff_i * gu->nb[0]);
            gate_v->buffer = sbuf;
            up_v->buffer = sbuf;
            hidden = ggml_swiglu_split(scctx, gate_v, up_v);
            hidden->data = sbase + sc.off_hidden;
            hidden->buffer = sbuf;
        } else {
            ggml_tensor * up_g   = ggml_mul_mat_id(scctx, make_pf_view(g.up_type, n_embd, n_ff_i, pf.base + g.up_off), cur_t, ids_t);
            up_g->data = sbase + sc.off_gu;
            up_g->buffer = sbuf;
            ggml_tensor * gate_g = ggml_mul_mat_id(scctx, make_pf_view(g.gate_up_type, n_embd, n_ff_i, pf.base + g.gate_off), cur_t, ids_t);
            gate_g->data = sbase + sc.off_up;
            gate_g->buffer = sbuf;
            hidden = ggml_swiglu_split(scctx, gate_g, up_g);
            hidden->data = sbase + sc.off_hidden;
            hidden->buffer = sbuf;
        }
        ggml_tensor * experts = ggml_mul_mat_id(scctx, make_pf_view(g.down_type, n_ff_i, n_embd, pf.base + g.down_off), hidden, ids_t);
        experts->data = sbase + sc.off_experts;
        experts->buffer = sbuf;
        ggml_tensor * weighted = ggml_mul(scctx, experts, w_dev);
        weighted->data = sbase + sc.off_weighted;
        weighted->buffer = sbuf;

        // the combine: the rank-order add chain, the final add into moe_out
        ggml_tensor * final = nullptr;
        if (k == 1) {
            ggml_tensor * v0  = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], 0);
            v0->buffer = sbuf;
            ggml_tensor * dst = ggml_new_tensor_2d(scctx, GGML_TYPE_F32, n_embd, T);
            dst->data = moe_out->data;
            dst->buffer = moe_out->buffer;
            final = ggml_cpy(scctx, v0, dst);
            final->data = moe_out->data;
            final->buffer = moe_out->buffer;
        } else {
            ggml_tensor * acc = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], 0);
            acc->buffer = sbuf;
            for (int32_t i = 1; i < k; ++i) {
                ggml_tensor * v   = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], (size_t) i * weighted->nb[1]);
                v->buffer = sbuf;
                ggml_tensor * sum = ggml_add(scctx, acc, v);
                if (i == k - 1) {
                    sum->data = moe_out->data; // the final add writes the output
                    sum->buffer = moe_out->buffer;
                } else {
                    sum->data = sbase + sc.off_adds + (size_t) (i - 1) * n_embd * T * sizeof(float);
                    sum->buffer = sbuf;
                }
                acc = sum;
            }
            final = acc;
        }

        {
            ggml_cgraph * graph = ggml_new_graph_custom(scctx, 16 + 2 * k, false);
            ggml_build_forward_expand(graph, final);
            ggml_backend_graph_compute(be, graph);
        }

        // the sync: the fill H2D and the MMQ are done, the RAM slots can be
        // released (the one-shot prefill serializes the host, which is fine)
        ggml_backend_synchronize(be);
        for (uint32_t key : held) {
            ram->release_ref(key);
        }

        // the gate release (the host callback, after the enqueued GPU work)
        #if defined(GGML_USE_CUDA) && defined(_WIN32)
        gate_release_arg * gr = new gate_release_arg{this, il};
        if (!tier_tp::host_func(tier_state, dev, comp_stream, &llama_moe_stream::gate_release_host, gr)) {
            gate_release_host(gr); // the enqueue failed: release on the host
        }
        #endif
        return;
    }

    if (no_vram) {
        // the no-VRAM mode: the whole MoE region on the CPU, then the H2D
        cpu_group(il, g, T, missing);
        ggml_backend_tensor_set_async(be, moe_out, contrib_host.data(), 0, (size_t) n_embd * T * sizeof(float));
        #if defined(GGML_USE_CUDA) && defined(_WIN32)
        gate_release_arg * gr = new gate_release_arg{this, il};
        if (!tier_tp::host_func(tier_state, dev, comp_stream, &llama_moe_stream::gate_release_host, gr)) {
            gate_release_host(gr); // the enqueue failed: release on the host
        }
        #endif
        return;
    }

    device_scratch & sc = scratch[dev];
    char * sbase = sc.base;
    ggml_context * scctx = sc.ctx;
    ggml_reset(scctx); // the no_alloc subgraph context (the tensors are rebuilt)
    // the no_alloc tensors have buffer == NULL; the CUDA backend reads it
    // (the set_tensor check, the mul_mat padding checks), so set it explicitly
    ggml_backend_buffer_t sbuf = sc.buf.get();

    // the main-graph inputs as leaves: the graph visit must not follow them
    // into the main graph (it would pull every node of it into the subgraph)
    ggml_tensor * cur_t = ggml_new_tensor_3d(scctx, cur->type, cur->ne[0], cur->ne[1], cur->ne[2]);
    cur_t->data   = cur->data;
    cur_t->nb[0]  = cur->nb[0];
    cur_t->nb[1]  = cur->nb[1];
    cur_t->nb[2]  = cur->nb[2];
    cur_t->buffer = cur->buffer;
    // the router weights: an H2D copy into the scratch (the mul reads it on the
    // GPU; the main-graph tensor buffer is not borrowed into the subgraph)
    ggml_tensor * w_dev = ggml_new_tensor_3d(scctx, GGML_TYPE_F32, 1, (int64_t) k, (int64_t) T);
    w_dev->data   = sbase + sc.off_w;
    w_dev->buffer = sbuf;
    auto t_h2d = std::chrono::steady_clock::now();
    ggml_backend_tensor_set_async(be, w_dev, weights_host.data(), 0, (size_t) k * T * sizeof(float));
    if (dbg_t) {
        dbg_t_hit_h2d_ns += dbg_ns(t_h2d);
    }

    // 5. the region views (re-pointed when the base or the row count changed)
    repoint_views(il);
    layer_view & lv = layer_views[il];

    // 6. the GPU group: the resident experts (rank r's zero row for the missing)
    ggml_tensor * ids_t = ggml_new_tensor_2d(scctx, GGML_TYPE_I32, k, T);
    ids_t->data = sbase + sc.off_ids;
    ids_t->buffer = sbuf;
    t_h2d = std::chrono::steady_clock::now();
    ggml_backend_tensor_set_async(be, ids_t, ids_host.data(), 0, (size_t) k * T * sizeof(int32_t));
    if (dbg_t) {
        dbg_t_hit_h2d_ns += dbg_ns(t_h2d);
    }

    const int64_t n_ff_i = (int64_t) n_ff;
    ggml_tensor * hidden;
    if (g.fused) {
        // the merged gate_up: one mul_mat_id, the gate/up views (the S2 path)
        ggml_tensor * gu = ggml_mul_mat_id(scctx, lv.gate_up, cur_t, ids_t); // [2n_ff, k, T]
        gu->data = sbase + sc.off_gu;
        gu->buffer = sbuf;
        ggml_tensor * gate_v = ggml_view_3d(scctx, gu, n_ff_i, k, T, gu->nb[1], gu->nb[2], 0);
        ggml_tensor * up_v   = ggml_view_3d(scctx, gu, n_ff_i, k, T, gu->nb[1], gu->nb[2], (size_t) n_ff_i * gu->nb[0]);
        gate_v->buffer = sbuf;
        up_v->buffer = sbuf;
        hidden = ggml_swiglu_split(scctx, gate_v, up_v); // [n_ff, k, T]
        hidden->data = sbase + sc.off_hidden;
        hidden->buffer = sbuf;
    } else {
        // the separate gate and up (the S2 path)
        ggml_tensor * up_g   = ggml_mul_mat_id(scctx, lv.up, cur_t, ids_t);     // [n_ff, k, T]
        up_g->data = sbase + sc.off_gu;
        up_g->buffer = sbuf;
        ggml_tensor * gate_g = ggml_mul_mat_id(scctx, lv.gate_up, cur_t, ids_t); // [n_ff, k, T]
        gate_g->data = sbase + sc.off_up;
        gate_g->buffer = sbuf;
        hidden = ggml_swiglu_split(scctx, gate_g, up_g);
        hidden->data = sbase + sc.off_hidden;
        hidden->buffer = sbuf;
    }
    ggml_tensor * experts = ggml_mul_mat_id(scctx, lv.down, hidden, ids_t); // [n_embd, k, T]
    experts->data = sbase + sc.off_experts;
    experts->buffer = sbuf;
    ggml_tensor * weighted = ggml_mul(scctx, experts, w_dev);      // [n_embd, k, T]
    weighted->data = sbase + sc.off_weighted;
    weighted->buffer = sbuf;

    // the hit subgraph rebuild: everything from t_hit to the enqueue (the reset,
    // the leaves, the H2D, the repoint, the build); split from the enqueue below
    if (dbg_t) {
        dbg_t_hit_build_ns += dbg_ns(t_hit);
    }

    // the hit group compute: enqueue the GPU work (the CUDA backend is async,
    // no stream sync here), so the CPU miss group below overlaps the GPU hits
    {
        const auto t_enq = std::chrono::steady_clock::now();
        ggml_cgraph * graph = ggml_new_graph_custom(scctx, 32, false);
        ggml_build_forward_expand(graph, weighted);
        // the combine (sync) below drains the stream; the stream order is
        // unchanged, so the results are identical to a sync enqueue
        ggml_backend_graph_compute_async(be, graph);
        if (dbg_t) {
            dbg_t_hit_enq_ns += dbg_ns(t_enq);
        }
    }

    // the decode miss group: the not-resident experts are computed on the CPU
    // from the RAM slots (cpu_group), no expert bytes over PCIe; the reader refs
    // are taken and dropped inside cpu_group, so no sync is needed here
    if (dbg_t) {
        dbg_t_hit_ns += dbg_ns(t_hit); // the total: build + enqueue (+ the miss log)
    }
    if (!missing.empty()) {
        auto t0 = std::chrono::steady_clock::now();
        cpu_group(il, g, T, missing);
        if (dbg_t) {
            dbg_t_cpu_ns += dbg_ns(t0);
        }
    }

    // TEMP (debug): the pre-combine window (the contrib H2D + the drain probe +
    // the combine graph build); it closes right before the combine enqueue
    auto t_precomb = std::chrono::steady_clock::now();

    // the combine: the rank-order add chain over the hit group (the miss pairs
    // contributed an exact zero: their ids point at the per-rank zero rows), then
    // the CPU contribution. With a contribution the chain sums go to the scratch
    // and a final add writes moe_out
    ggml_tensor * contrib_t = nullptr;
    if (!missing.empty()) {
        contrib_t = ggml_new_tensor_2d(scctx, GGML_TYPE_F32, n_embd, T);
        contrib_t->data = sbase + sc.off_contrib;
        contrib_t->buffer = sbuf;
        ggml_backend_tensor_set_async(be, contrib_t, contrib_host.data(), 0, (size_t) n_embd * T * sizeof(float));
    }

    // no drain probe: the combine below is enqueued async and the next layer's
    // router sync is the barrier that drains it, so a probe sync here would only
    // add a WDDM round-trip per layer (dbg_t_drain_ns stays 0)

    ggml_tensor * final = nullptr;
    if (contrib_t != nullptr && k == 1) {
        ggml_tensor * v0  = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], 0);
        v0->buffer = sbuf;
        final = ggml_add(scctx, v0, contrib_t);
        final->data = moe_out->data;
        final->buffer = moe_out->buffer;
    } else if (contrib_t != nullptr) {
        ggml_tensor * acc = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], 0);
        acc->buffer = sbuf;
        for (int32_t i = 1; i < k; ++i) {
            ggml_tensor * v   = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], (size_t) i * weighted->nb[1]);
            v->buffer = sbuf;
            ggml_tensor * sum = ggml_add(scctx, acc, v);
            sum->data = sbase + sc.off_adds + (size_t) (i - 1) * n_embd * T * sizeof(float);
            sum->buffer = sbuf;
            acc = sum;
        }
        final = ggml_add(scctx, acc, contrib_t);
        final->data = moe_out->data;
        final->buffer = moe_out->buffer;
    } else if (k == 1) {
        ggml_tensor * v0  = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], 0);
        v0->buffer = sbuf;
        ggml_tensor * dst = ggml_new_tensor_2d(scctx, GGML_TYPE_F32, n_embd, T);
        dst->data = moe_out->data;
        dst->buffer = moe_out->buffer;
        final = ggml_cpy(scctx, v0, dst);
        final->data = moe_out->data;
        final->buffer = moe_out->buffer;
    } else {
        ggml_tensor * acc = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], 0);
        acc->buffer = sbuf;
        for (int32_t i = 1; i < k; ++i) {
            ggml_tensor * v   = ggml_view_2d(scctx, weighted, n_embd, T, weighted->nb[2], (size_t) i * weighted->nb[1]);
            v->buffer = sbuf;
            ggml_tensor * sum = ggml_add(scctx, acc, v);
            if (i == k - 1) {
                sum->data = moe_out->data; // the final add writes the output
                sum->buffer = moe_out->buffer;
            } else {
                sum->data = sbase + sc.off_adds + (size_t) (i - 1) * n_embd * T * sizeof(float);
                sum->buffer = sbuf;
            }
            acc = sum;
        }
        final = acc;
    }

    {
        // the graph has no auto-grow: size it for the node count (the per-rank
        // combine views and adds, the final contribution add)
        ggml_cgraph * graph = ggml_new_graph_custom(scctx, 32 + 4 * k, false);
        ggml_build_forward_expand(graph, final);
        if (dbg_t) {
            dbg_t_precomb_ns += dbg_ns(t_precomb);
        }
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, graph);
        if (dbg_t) {
            dbg_t_combine_ns += dbg_ns(t0);
        }
    }

    // 8. the gate release (the host callback, after the enqueued GPU work)
    auto t_rel = std::chrono::steady_clock::now();
#if defined(GGML_USE_CUDA) && defined(_WIN32)
    gate_release_arg * gr = new gate_release_arg{this, il};
    if (!tier_tp::host_func(tier_state, dev, comp_stream, &llama_moe_stream::gate_release_host, gr)) {
        gate_release_host(gr); // the enqueue failed: release on the host
    }
#endif
    if (dbg_t) {
        dbg_t_rel_ns += dbg_ns(t_rel);
    }

    if (dbg_t) {
        dbg_t_layer_ns += dbg_ns(dbg_t_start);
        dbg_layers++;
    }
}

// TEMP (expert-stream debug): the memory census (removed before the final
// acceptance): the model buffers per buffer type, the stream-owned host
// memory, the transport pinned stats, the context extra. The attribution of
// the non-pool private commit: priv - ram_block - stage - cpu - the private
// part of the CPU buft (ram_block is the pool true commit, the block bytes)
std::string llama_moe_stream::build_mem_census() {
    std::string s;
    char buf[256];

    for (const auto & [buft, size] : model.memory_breakdown()) {
        std::snprintf(buf, sizeof(buf), " mb[%s]=%llu", ggml_backend_buft_name(buft),
                      (unsigned long long) size);
        s += buf;
    }

    std::snprintf(buf, sizeof(buf), " stage=%llu", (unsigned long long) staging_bytes);
    s += buf;

    size_t cpu_bytes = 0;
    cpu_bytes += (cpu_x.size() + cpu_hgu.size() + cpu_hup.size() + cpu_silu.size() +
                  cpu_hidden.size() + cpu_out.size()) * sizeof(float);
    std::snprintf(buf, sizeof(buf), " cpu=%llu", (unsigned long long) cpu_bytes);
    s += buf;

    if (tier_state != nullptr) {
        auto * ts = (tier_tp::state *) tier_state;
        std::lock_guard<std::mutex> lock(ts->pinned_mu);
        // pin= counts the pinned blocks (the section 36 sub-allocation: the
        // pool pins whole blocks, not per-expert slots)
        std::snprintf(buf, sizeof(buf), " pin=%zu fb=%llu", ts->pinned_ptrs.size(),
                      (unsigned long long) ts->ram_fb.load(std::memory_order_relaxed));
        s += buf;
    }

    if (census_extra_) {
        s += census_extra_();
    }
    return s;
}

// TEMP (expert-stream debug): the decode hit histogram and the tier move
// counters (removed before the final acceptance)
void llama_moe_stream::dbg_dump(const char * path) {
    std::FILE * f = std::fopen(path, "wb");
    if (f == nullptr) {
        return;
    }
    uint64_t promote = 0, demote = 0, swap = 0;
    uint64_t promote_att = 0, demote_att = 0, swap_att = 0;
    uint64_t p_full = 0, p_row = 0, p_noram = 0, p_h2d = 0;
    std::vector<int32_t> vram_used, vram_cap;
    llama_moe_tier::dbg_snapshot snap{};
    if (tier != nullptr) {
        tier->dbg_ops(&promote, &demote, &swap, &promote_att, &demote_att, &swap_att);
        tier->dbg_promote_reasons(&p_full, &p_row, &p_noram, &p_h2d);
        snap = tier->dbg_snap();
        tier->dbg_vram_fill(&vram_used, &vram_cap);
    }
    std::fprintf(f, "# tier ops done/attempted: promote=%llu/%llu demote=%llu/%llu swap=%llu/%llu\n",
                 (unsigned long long) promote, (unsigned long long) promote_att,
                 (unsigned long long) demote, (unsigned long long) demote_att,
                 (unsigned long long) swap, (unsigned long long) swap_att);
    if (tier != nullptr) {
        std::fprintf(f, "# promote fail: region_full=%llu row_alloc_null=%llu not_in_ram=%llu h2d_fail=%llu\n",
                     (unsigned long long) p_full, (unsigned long long) p_row,
                     (unsigned long long) p_noram, (unsigned long long) p_h2d);
        std::fprintf(f, "# compaction: ok=%llu blocked=%llu\n",
                     (unsigned long long) snap.compact, (unsigned long long) snap.compact_fail);
        // TEMP (expert-stream debug): the eviction + fill probes. evict_recon =
        // the reconcile_ram EVICT drops (0 = the path is dead, the bound == the
        // cap); evict_room = the make_ram_room fallback drops (the RAM eviction
        // that fires when the pool is full); fill_enq / fill_blocked = the
        // proactive fill activity (blocked high + enq ~ 0 = the fill is frozen)
        std::fprintf(f, "# evict/fill probes: evict_recon=%llu evict_room=%llu fill_enq=%llu fill_blocked=%llu\n",
                     (unsigned long long) snap.evict_recon, (unsigned long long) snap.evict_room,
                     (unsigned long long) snap.fill_enq, (unsigned long long) snap.fill_blocked);
        std::fprintf(f, "# ram pool: committed=%lld max_committed=%lld block=%lld avail_os=%lld additional=%lld bound=%d pending=%d\n",
                     (long long) snap.ram_committed, (long long) snap.ram_max_committed,
                     (long long) snap.ram_block,
                     (long long) snap.ram_avail, (long long) snap.ram_additional,
                     snap.ram_bound, snap.ram_pending);
#if defined(GGML_USE_CUDA) && defined(_WIN32)
        if (tier_state != nullptr) {
            auto * ts = (tier_tp::state *) tier_state;
            std::fprintf(f, "# ram pool: pageable fallbacks=%llu (the driver pinned budget was exhausted)\n",
                         (unsigned long long) ts->ram_fb.load(std::memory_order_relaxed));
        }
#endif
        std::fprintf(f, "# vram fill: used_rows=%d total_rows=%d\n", snap.vram_used, snap.vram_rows);
        // the residency invariant: 0 = no expert ever in both RAM and VRAM (the
        // distribution is consistent); >0 = a corrupt distribution (the worst
        // per-tick count, the scan runs at the end of every reconcile)
        std::fprintf(f, "# invariant: dup_tier_max=%lld (worst tick: experts in BOTH RAM and VRAM; 0 = consistent)\n",
                     (long long) snap.dup_tier);
    }
    std::fprintf(f, "# prefill: resident D2D fills=%llu (region-row copies: no RAM bind, no SSD read)\n",
                 (unsigned long long) dbg_prefill_d2d);
    // TEMP (expert-stream debug): the decode timing breakdown, the average per
    // decode layer visit (microseconds). Localizes the host-side decode cost:
    // the tier gate, the VRAM budget query, the router D2H sync, the dispatch,
    // the CPU group (the RAM/SSD fetch vs the ggml compute), the combine
    if (dbg_layers > 0) {
        const double L = (double) dbg_layers;
        size_t n_moe = 0;
        for (const auto & lg : layer_geoms) {
            if (lg.dev >= 0) {
                n_moe++;
            }
        }
        const double per_tok_ms = (double) dbg_t_layer_ns / L * (double) n_moe / 1e6;
        std::fprintf(f, "# decode timing: layers=%llu ssd_loads=%llu miss_pairs=%llu miss_per_layer=%.2f\n",
                     (unsigned long long) dbg_layers, (unsigned long long) dbg_ssd_loads,
                     (unsigned long long) dbg_miss_pairs, (double) dbg_miss_pairs / L);
        std::fprintf(f, "# decode timing per layer (us): gate=%.1f (act=%.1f wait=%.1f) budget=%.1f rdsel=%.1f sync=%.1f dispatch=%.1f hit=%.1f (build=%.1f h2d=%.1f enq=%.1f) cpu=%.1f (fetch=%.1f matmul=%.1f) precomb=%.1f (drain=%.1f) combine=%.1f rel=%.1f total=%.1f\n",
                     (double) dbg_t_gate_ns / L / 1e3,
                     (double) dbg_t_gate_act_ns / L / 1e3,
                     (double) dbg_t_gate_wait_ns / L / 1e3,
                     (double) dbg_t_budget_ns / L / 1e3,
                     (double) dbg_t_rdsel_ns / L / 1e3,
                     (double) dbg_t_sync_ns / L / 1e3,
                     (double) dbg_t_dispatch_ns / L / 1e3,
                     (double) dbg_t_hit_ns / L / 1e3,
                     (double) dbg_t_hit_build_ns / L / 1e3,
                     (double) dbg_t_hit_h2d_ns / L / 1e3,
                     (double) dbg_t_hit_enq_ns / L / 1e3,
                     (double) dbg_t_cpu_ns / L / 1e3,
                     (double) dbg_t_fetch_ns / L / 1e3,
                     (double) dbg_t_matmul_ns / L / 1e3,
                     (double) dbg_t_precomb_ns / L / 1e3,
                     (double) dbg_t_drain_ns / L / 1e3,
                     (double) dbg_t_combine_ns / L / 1e3,
                     (double) dbg_t_rel_ns / L / 1e3,
                     (double) dbg_t_layer_ns / L / 1e3);
        std::fprintf(f, "# decode timing: host time per token = %.2f ms (moe_layers=%zu); compare with 1000/decode_t_s\n",
                     per_tok_ms, n_moe);
        // TEMP (expert-stream debug): the loader load() phase split (the pinned
        // slot alloc vs the SSD reads); all callers (dispatch + manager fill)
        const uint64_t ld_n     = loader->dbg_load_n.load(std::memory_order_relaxed);
        const uint64_t ld_alloc = loader->dbg_alloc_ns.load(std::memory_order_relaxed);
        const uint64_t ld_io    = loader->dbg_io_ns.load(std::memory_order_relaxed);
        std::fprintf(f, "# loader: loads=%llu alloc=%.1f us/load io=%.1f us/load (alloc share %.0f%%)\n",
                     (unsigned long long) ld_n,
                     ld_n ? (double) ld_alloc / (double) ld_n / 1e3 : 0.0,
                     ld_n ? (double) ld_io    / (double) ld_n / 1e3 : 0.0,
                     (ld_alloc + ld_io) ? 100.0 * (double) ld_alloc / (double) (ld_alloc + ld_io) : 0.0);
    }
    // TEMP (expert-stream debug): the per-key on-demand SSD load histogram (the
    // thrashing diagnosis). total = the on-demand loads (== dbg_ssd_loads);
    // distinct = the keys loaded at least once; the buckets show the shape: a
    // few keys with 50+ loads = the same experts reload in a loop (thrashing),
    // most keys with 1 load = the working set streams once (healthy)
    if (dbg_load_hist != nullptr) {
        const size_t n_keys = layer_geoms.size() * (size_t) model.hparams.n_expert;
        uint64_t total = 0;
        uint32_t distinct = 0;
        uint64_t b1 = 0, b2_4 = 0, b5_9 = 0, b10_49 = 0, b50 = 0;
        std::vector<std::pair<uint32_t, uint32_t>> top; // (count, key)
        for (size_t i = 0; i < n_keys; ++i) {
            const uint32_t h = dbg_load_hist[i].load(std::memory_order_relaxed);
            if (h == 0) {
                continue;
            }
            ++distinct;
            total += h;
            top.emplace_back(h, (uint32_t) i);
            if (h == 1) { ++b1; }
            else if (h < 5) { ++b2_4; }
            else if (h < 10) { ++b5_9; }
            else if (h < 50) { ++b10_49; }
            else { ++b50; }
        }
        std::fprintf(f, "# ssd load hist (on-demand): total=%llu distinct=%llu buckets 1=%llu 2-4=%llu 5-9=%llu 10-49=%llu 50+=%llu\n",
                     (unsigned long long) total, (unsigned long long) distinct,
                     (unsigned long long) b1, (unsigned long long) b2_4,
                     (unsigned long long) b5_9, (unsigned long long) b10_49,
                     (unsigned long long) b50);
        std::sort(top.begin(), top.end(), [](const std::pair<uint32_t, uint32_t> & a,
                                             const std::pair<uint32_t, uint32_t> & b) {
            return a.first > b.first;
        });
        const size_t n_top = std::min((size_t) 16, top.size());
        const uint32_t n_exp = (uint32_t) model.hparams.n_expert;
        std::fprintf(f, "# ssd load hist top %zu (the reload offenders):\n", n_top);
        for (size_t i = 0; i < n_top; ++i) {
            const uint32_t key = top[i].second;
            std::fprintf(f, "#   loads=%u key=%u layer=%u expert=%u\n",
                         top[i].first, key, key / n_exp, key % n_exp);
        }
    }
    const uint32_t n_expert = (uint32_t) model.hparams.n_expert;
    for (size_t il = 0; il < layer_geoms.size(); ++il) {
        if (layer_geoms[il].dev < 0) {
            continue; // an inert layer
        }
        uint64_t sum = 0;
        uint32_t nonzero = 0;
        for (uint32_t e = 0; e < n_expert; ++e) {
            const uint32_t h = dbg_hist[(size_t) il * n_expert + e].load(std::memory_order_relaxed);
            sum += h;
            nonzero += (h != 0) ? 1u : 0u;
        }
        const int32_t vu = (il < vram_used.size()) ? vram_used[il] : 0;
        const int32_t vc = (il < vram_cap.size()) ? vram_cap[il] : 0;
        std::fprintf(f, "# layer %zu: dev=%d decode hits=%llu distinct=%u vram=%d/%d\n", il,
                     layer_geoms[il].dev,
                     (unsigned long long) sum, nonzero, vu, vc);
        for (uint32_t e = 0; e < n_expert; ++e) {
            const uint32_t h = dbg_hist[(size_t) il * n_expert + e].load(std::memory_order_relaxed);
            if (h != 0) {
                std::fprintf(f, "DBG_HIST %zu %u %u\n", il, e, h);
            }
        }
    }
    std::fclose(f);
}
