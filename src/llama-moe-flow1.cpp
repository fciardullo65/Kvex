#include "llama-moe-flow1.h"

#include <algorithm>
#include <cassert>

llama_moe_flow1::llama_moe_flow1(llama_uerm & uerm, llama_moe_ram & ram, int32_t n_device, uint32_t n_key, transport tp)
    : uerm_(uerm), ram_(ram), tp_(tp), map_(n_key, -1) {
    (void) n_device; // the pools are global; the device is carried per slot
}

llama_moe_flow1::~llama_moe_flow1() {
    // the engine synchronizes the copy streams and drains the host
    // callbacks before the destruction (step 4)
    std::lock_guard<std::mutex> lock(mu_);
    assert(in_flight_.empty());
}

void llama_moe_flow1::on_promote(uint32_t key, int32_t dev) {
    // the UERM begin_transfer has applied: the TRANSFERRING state, the
    // transfer reference, the budget. The RAM source is valid: the transfer
    // reference protects it (5)
    void * src = ram_.ptr_of(key);
    const size_t bytes = ram_.bytes_of(key);
    if (src == nullptr) {
        // the RAM source is gone (impossible under the transfer reference
        // protection, section 5): the explicit error (invariant 6); the
        // rollback to the SSD-backed state with the mandatory reload
        std::lock_guard<std::mutex> lock(mu_);
        ++st_.src_missing;
        if (on_error_) {
            on_error_("flow1: promote without a RAM source");
        }
        uerm_.notify_transferred(key, dev, false);
        uerm_.notify_ram_corrupt(key);
        return;
    }

    // the destination slot: the exact-size reuse or the pool commit (11)
    int32_t sidx = -1;
    {
        std::lock_guard<std::mutex> lock(mu_);
        sidx = find_empty_locked(dev, bytes);
        if (sidx >= 0) {
            slots_[sidx].st = slot_state::RESERVED_DESTINATION;
            slots_[sidx].key = key;
            map_[key] = sidx;
        }
    }
    void * dst = nullptr;
    if (sidx < 0) {
        dst = tp_.slot_alloc(bytes, dev, tp_.user);
        if (dst == nullptr) {
            std::lock_guard<std::mutex> lock(mu_);
            ++st_.alloc_failures;
            if (on_error_) {
                on_error_("flow1: destination allocation failed");
            }
            uerm_.notify_transferred(key, dev, false);
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        sidx = (int32_t) slots_.size();
        slots_.push_back({ slot_state::RESERVED_DESTINATION, dev, key, bytes, dst });
        map_[key] = sidx;
    } else {
        std::lock_guard<std::mutex> lock(mu_);
        dst = slots_[sidx].ptr;
    }

    // the residency-map entry first, then the weights (2, step 2): the kernel
    // may run at the DMA event before the readback validates; design-accepted
    std::vector<int32_t> map_snap;
    {
        std::lock_guard<std::mutex> lock(mu_);
        map_snap = map_;
    }
    tp_.map_h2d(dev, map_snap.data(), map_snap.size(), tp_.user);

    const bool ok = tp_.h2d(src, dst, bytes, dev, tp_.user);
    if (!ok) {
        void * ptr = nullptr;
        size_t b = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            map_[key] = -1;
            slots_[sidx].st = slot_state::FREEING;
            ++st_.alloc_failures;
            ptr = slots_[sidx].ptr;
            b = slots_[sidx].bytes;
        }
        if (on_error_) {
            on_error_("flow1: the H2D submission failed");
        }
        tp_.slot_free(ptr, b, dev, { &free_trampoline, new flow1_free { this, sidx } }, tp_.user);
        uerm_.notify_transferred(key, dev, false);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        slots_[sidx].st = slot_state::TRANSFERRING;
        in_flight_.insert(key);
        ++st_.promotions;
    }
    tp_.on_complete(dev, { &cb_trampoline, new flow1_cb { this, key, dev, sidx, 0 } }, tp_.user);
}

void llama_moe_flow1::on_demote(uint32_t key, int32_t dev) {
    // the UERM demote has applied: the SSD state, the cooldown, the budget;
    // the compute references are zero (the drain checked them, 7.4). The RAM
    // is untouched: the single copy is in the slot
    int32_t sidx = -1;
    {
        std::lock_guard<std::mutex> lock(mu_);
        sidx = map_[key];
        map_[key] = -1;
    }
    if (sidx < 0) {
        std::lock_guard<std::mutex> lock(mu_);
        if (on_error_) {
            on_error_("flow1: demote without a slot");
        }
        return;
    }

    // the residency-map invalidation on the copy stream (2)
    std::vector<int32_t> map_snap;
    {
        std::lock_guard<std::mutex> lock(mu_);
        map_snap = map_;
    }
    tp_.map_h2d(dev, map_snap.data(), map_snap.size(), tp_.user);

    void * ptr = nullptr;
    size_t b = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++st_.demotions;
        slots_[sidx].st = slot_state::FREEING;
        ptr = slots_[sidx].ptr;
        b = slots_[sidx].bytes;
    }
    tp_.slot_free(ptr, b, dev, { &free_trampoline, new flow1_free { this, sidx } }, tp_.user);
}

void llama_moe_flow1::set_checksum(uint32_t key, uint64_t sum) {
    std::lock_guard<std::mutex> lock(mu_);
    checksums_[key] = sum;
}

uint64_t llama_moe_flow1::checksum(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = checksums_.find(key);
    return it == checksums_.end() ? 0 : it->second;
}

void llama_moe_flow1::set_on_error(std::function<void(const char *)> fn) {
    std::lock_guard<std::mutex> lock(mu_);
    on_error_ = std::move(fn);
}

int32_t llama_moe_flow1::slot_of(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (key >= map_.size()) {
        return -1;
    }
    return map_[key];
}

llama_moe_flow1::slot_state llama_moe_flow1::slot_state_of(int32_t slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot < 0 || slot >= (int32_t) slots_.size()) {
        return slot_state::EMPTY;
    }
    return slots_[slot].st;
}

size_t llama_moe_flow1::n_slots() const {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_.size();
}

size_t llama_moe_flow1::n_slots_free(int32_t dev) const {
    std::lock_guard<std::mutex> lock(mu_);
    size_t n = 0;
    for (const auto & s : slots_) {
        if (s.st == slot_state::EMPTY && s.dev == dev) {
            n += 1;
        }
    }
    return n;
}

llama_moe_flow1::stats llama_moe_flow1::get_stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return st_;
}

void llama_moe_flow1::on_dma_complete(uint32_t key, int32_t dev, int32_t sidx) {
    // the host callback after the weights DMA (2, step 3-4): the D2H
    // readback, stream-ordered on the copy stream, overlapped with compute
    void * src = nullptr;
    size_t bytes = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        src = slots_[sidx].ptr;
        bytes = slots_[sidx].bytes;
    }
    flow1_cb * cb = new flow1_cb { this, key, dev, sidx, 1 };
    cb->buf.resize(bytes);
    const bool ok = tp_.d2h(src, cb->buf.data(), bytes, dev, tp_.user);
    if (!ok) {
        delete cb;
        on_readback(key, dev, sidx, nullptr, bytes);
        return;
    }
    tp_.on_complete(dev, { &cb_trampoline, cb }, tp_.user);
}

void llama_moe_flow1::on_readback(uint32_t key, int32_t dev, int32_t sidx, const uint8_t * readback, size_t bytes) {
    // the re-validation (2, step 6): the destination checksum against the
    // load-time checksum carried by the expert record
    uint64_t expected = 0;
    bool have = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = checksums_.find(key);
        if (it != checksums_.end()) {
            expected = it->second;
            have = true;
        }
    }
    const bool match = have && readback != nullptr && llama_moe_checksum(readback, bytes) == expected;

    if (match) {
        // the publish (2, step 6): the VRAM state, then the single-copy
        // release: the RAM allocation returns to the free list (5)
        uerm_.notify_transferred(key, dev, true);
        {
            std::lock_guard<std::mutex> lock(mu_);
            slots_[sidx].st = slot_state::VRAM;
            in_flight_.erase(key);
        }
        ram_.unbind(key);
        return;
    }

    // the mismatch (2, step 6): the slot is freed, the residency map is
    // invalidated, the physical state stays RAM, the RAM copy is re-validated;
    // explicit, never silent (invariant 8)
    void * ptr = nullptr;
    size_t b = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++st_.transfer_failures;
        map_[key] = -1;
        slots_[sidx].st = slot_state::FREEING;
        in_flight_.erase(key);
        ptr = slots_[sidx].ptr;
        b = slots_[sidx].bytes;
    }
    std::vector<int32_t> map_snap;
    {
        std::lock_guard<std::mutex> lock(mu_);
        map_snap = map_;
    }
    tp_.map_h2d(dev, map_snap.data(), map_snap.size(), tp_.user);
    tp_.slot_free(ptr, b, dev, { &free_trampoline, new flow1_free { this, sidx } }, tp_.user);
    uerm_.notify_transferred(key, dev, false); // the TRANSFER_FAILED rollback (18.5)

    if (!have) {
        // the checksum was never recorded: the explicit error; the RAM copy
        // is left intact
        std::lock_guard<std::mutex> lock(mu_);
        if (on_error_) {
            on_error_("flow1: re-validation without a checksum");
        }
        return;
    }

    void * ram_ptr = ram_.ptr_of(key);
    if (ram_ptr == nullptr) {
        // the RAM copy is gone too: the SSD-backed state, the mandatory reload
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++st_.ram_corrupt;
        }
        if (on_error_) {
            on_error_("flow1: the mismatch without a RAM source");
        }
        uerm_.notify_ram_corrupt(key);
        return;
    }
    const uint64_t ram_sum = llama_moe_checksum(ram_ptr, bytes);
    if (ram_sum == expected) {
        std::lock_guard<std::mutex> lock(mu_);
        ++st_.ram_revalidated;
        // the RAM copy is valid: it stays RAM, the reconciliation re-schedules
        return;
    }
    // the RAM copy is corrupt: the SSD-backed state, the mandatory reload
    // (invariant 6)
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++st_.ram_corrupt;
    }
    ram_.unbind(key);
    uerm_.notify_ram_corrupt(key);
}

void llama_moe_flow1::slot_freed(int32_t sidx) {
    std::lock_guard<std::mutex> lock(mu_);
    if (sidx >= 0 && sidx < (int32_t) slots_.size()) {
        slots_[sidx].st = slot_state::EMPTY;
        slots_[sidx].key = UINT32_MAX;
    }
}

int32_t llama_moe_flow1::find_empty_locked(int32_t dev, size_t bytes) {
    // the caller holds mu_; the exact-size reuse (11), no padding
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].st == slot_state::EMPTY && slots_[i].dev == dev && slots_[i].bytes == bytes) {
            return (int32_t) i;
        }
    }
    return -1;
}

void llama_moe_flow1::cb_trampoline(void * user) {
    flow1_cb * c = (flow1_cb *) user;
    llama_moe_flow1 * self = c->self;
    const uint32_t key = c->key;
    const int32_t dev = c->dev;
    const int32_t slot = c->slot;
    const int stage = c->stage;
    uint8_t * data = c->buf.data();
    const size_t bytes = c->buf.size();
    if (stage == 0) {
        self->on_dma_complete(key, dev, slot);
    } else {
        // the readback buffer is read before the context is released
        self->on_readback(key, dev, slot, data, bytes);
    }
    delete c;
}

void llama_moe_flow1::free_trampoline(void * user) {
    flow1_free * c = (flow1_free *) user;
    c->self->slot_freed(c->slot);
    delete c;
}

#if defined(GGML_USE_CUDA) && defined(_WIN32)
// ---------------------------------------------------------------------------
// the CUDA copy-stream transport (section 2): the raw runtime API on the
// backend device. The runtime is loaded dynamically so the core library
// keeps no link dependency on the CUDA runtime; the step 3 tests use the
// mock transport and do not touch this path.
// ---------------------------------------------------------------------------

#include <windows.h>

namespace {

struct cuda_tp {
    HMODULE lib = nullptr;
    int (*p_setdevice)(int) = nullptr;
    int (*p_streamcreate)(void **) = nullptr;
    int (*p_streamdestroy)(void *) = nullptr;
    int (*p_streamsync)(void *) = nullptr;
    int (*p_malloc)(void **, size_t) = nullptr;
    int (*p_free)(void *) = nullptr;
    int (*p_freeasync)(void *, void *) = nullptr;
    int (*p_memcpyasync)(void *, const void *, size_t, int, void *) = nullptr;
    int (*p_hostfunc)(void *, void (*)(void *), void *) = nullptr;

    struct per_dev {
        void * stream = nullptr;
        void * map_dev = nullptr;
    };
    std::vector<per_dev> devs;
};

static bool cuda_tp_resolve(cuda_tp & st) {
    st.lib = LoadLibraryA("nvcuda.dll");
    if (st.lib == nullptr) {
        return false;
    }
    st.p_setdevice     = (int (*)(int)) GetProcAddress(st.lib, "cudaSetDevice");
    st.p_streamcreate  = (int (*)(void **)) GetProcAddress(st.lib, "cudaStreamCreate");
    st.p_streamdestroy = (int (*)(void *)) GetProcAddress(st.lib, "cudaStreamDestroy");
    st.p_streamsync    = (int (*)(void *)) GetProcAddress(st.lib, "cudaStreamSynchronize");
    st.p_malloc        = (int (*)(void **, size_t)) GetProcAddress(st.lib, "cudaMalloc");
    st.p_free          = (int (*)(void *)) GetProcAddress(st.lib, "cudaFree");
    st.p_freeasync     = (int (*)(void *, void *)) GetProcAddress(st.lib, "cudaFreeAsync");
    st.p_memcpyasync   = (int (*)(void *, const void *, size_t, int, void *)) GetProcAddress(st.lib, "cudaMemcpyAsync");
    st.p_hostfunc      = (int (*)(void *, void (*)(void *), void *)) GetProcAddress(st.lib, "cudaLaunchHostFunc");
    if (!st.p_setdevice || !st.p_streamcreate || !st.p_streamdestroy || !st.p_streamsync ||
        !st.p_malloc || !st.p_free || !st.p_freeasync || !st.p_memcpyasync || !st.p_hostfunc) {
        FreeLibrary(st.lib);
        st.lib = nullptr;
        return false;
    }
    return true;
}

static void * cuda_tp_slot_alloc(size_t bytes, int32_t dev, void * user) {
    cuda_tp & st = *(cuda_tp *) user;
    void * ptr = nullptr;
    if (st.p_setdevice(dev) != 0 || st.p_malloc(&ptr, bytes) != 0) {
        return nullptr;
    }
    return ptr;
}

static void cuda_tp_slot_free(void * ptr, size_t bytes, int32_t dev, llama_moe_flow1::host_fn on_free, void * user) {
    (void) bytes;
    cuda_tp & st = *(cuda_tp *) user;
    if (st.p_setdevice(dev) != 0 || st.p_freeasync(ptr, st.devs[dev].stream) != 0) {
        on_free.fn(on_free.user);
        return;
    }
    st.p_hostfunc(st.devs[dev].stream, on_free.fn, on_free.user);
}

static bool cuda_tp_h2d(const void * src, void * dst, size_t bytes, int32_t dev, void * user) {
    cuda_tp & st = *(cuda_tp *) user;
    if (st.p_setdevice(dev) != 0) {
        return false;
    }
    return st.p_memcpyasync(dst, src, bytes, 1 /* cudaMemcpyHostToDevice */, st.devs[dev].stream) == 0;
}

static bool cuda_tp_d2h(const void * src, void * dst, size_t bytes, int32_t dev, void * user) {
    cuda_tp & st = *(cuda_tp *) user;
    if (st.p_setdevice(dev) != 0) {
        return false;
    }
    return st.p_memcpyasync(dst, src, bytes, 2 /* cudaMemcpyDeviceToHost */, st.devs[dev].stream) == 0;
}

static void cuda_tp_on_complete(int32_t dev, llama_moe_flow1::host_fn fn, void * user) {
    cuda_tp & st = *(cuda_tp *) user;
    if (st.p_setdevice(dev) == 0) {
        st.p_hostfunc(st.devs[dev].stream, fn.fn, fn.user);
    }
}

static void cuda_tp_map_h2d(int32_t dev, const int32_t * map, size_t n, void * user) {
    cuda_tp & st = *(cuda_tp *) user;
    if (st.p_setdevice(dev) != 0) {
        return;
    }
    st.p_memcpyasync(st.devs[dev].map_dev, map, n * sizeof(int32_t), 1, st.devs[dev].stream);
}

} // namespace

bool llama_moe_flow1::cuda_init(int32_t n_device, uint32_t n_key, transport & tp) {
    cuda_tp st;
    if (!cuda_tp_resolve(st)) {
        return false;
    }
    st.devs.resize((size_t) n_device);
    for (int32_t d = 0; d < n_device; ++d) {
        if (st.p_setdevice(d) != 0 ||
            st.p_streamcreate(&st.devs[d].stream) != 0 ||
            st.p_malloc(&st.devs[d].map_dev, (size_t) n_key * sizeof(int32_t)) != 0) {
            for (auto & dv : st.devs) {
                if (dv.stream != nullptr) {
                    st.p_streamdestroy(dv.stream);
                    dv.stream = nullptr;
                }
                if (dv.map_dev != nullptr) {
                    st.p_free(dv.map_dev);
                    dv.map_dev = nullptr;
                }
            }
            FreeLibrary(st.lib);
            st.lib = nullptr;
            return false;
        }
    }
    tp.slot_alloc  = cuda_tp_slot_alloc;
    tp.slot_free   = cuda_tp_slot_free;
    tp.h2d         = cuda_tp_h2d;
    tp.d2h         = cuda_tp_d2h;
    tp.on_complete = cuda_tp_on_complete;
    tp.map_h2d     = cuda_tp_map_h2d;
    tp.user        = new cuda_tp(std::move(st));
    return true;
}

bool llama_moe_flow1::cuda_shutdown(void * user) {
    cuda_tp * st = (cuda_tp *) user;
    for (auto & dv : st->devs) {
        if (dv.stream != nullptr) {
            st->p_streamsync(dv.stream);
            st->p_streamdestroy(dv.stream);
            dv.stream = nullptr;
        }
        if (dv.map_dev != nullptr) {
            st->p_free(dv.map_dev);
            dv.map_dev = nullptr;
        }
    }
    if (st->lib != nullptr) {
        FreeLibrary(st->lib);
        st->lib = nullptr;
    }
    delete st;
    return true;
}

#endif // GGML_USE_CUDA && _WIN32
