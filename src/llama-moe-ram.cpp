#include "llama-moe-ram.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
    #include <windows.h>
#else
    #include <cstdio>
#endif

// the host alignment for the expert allocations: covers the quantization
// block access and the direct-I/O staging
#define LLAMA_MOE_RAM_ALIGN 64

// the block size of a slot class: the smallest pow2 with the sub-allocation
// waste <= 3%, capped at 64 MiB; an oversized slot gets an exact block (the
// driver rounds it up on its own). The cuMemHostAlloc commit is pow2-rounded
// per block, so the large blocks pay ~1.0x while the small per-expert
// allocations paid ~1.6x (section 32)
static size_t block_size_for(size_t slot) {
    const size_t cap = (size_t) 64 << 20;
    if (slot > cap) {
        return slot;
    }
    size_t b = 256;
    while (b < cap) {
        if (b - (b / slot) * slot <= (b * 3) / 100) {
            return b;
        }
        b *= 2;
    }
    return cap;
}

size_t llama_moe_ram::class_for(size_t bytes) {
    for (size_t i = 0; i < classes_.size(); ++i) {
        if (classes_[i].slot_bytes == bytes) {
            return i;
        }
    }
    slot_class c;
    c.slot_bytes    = bytes;
    c.block_bytes   = block_size_for(bytes);
    c.slots_per_blk = (uint32_t) (c.block_bytes / bytes);
    c.next_idx      = 0;
    classes_.push_back(std::move(c));
    return classes_.size() - 1;
}

bool llama_moe_ram::init(const config & cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_ = cfg;
    free_list_bytes_ = 0;
    committed_bytes_ = 0;
    block_bytes_ = 0;
    classes_.clear();
    slot_map_.clear();
    bound_.clear();
    pending_.clear();
    return true;
}

void llama_moe_ram::shutdown() {
    std::lock_guard<std::mutex> lock(mu_);
    // the blocks own every slot (the bound and the free-listed ones): free the
    // blocks whole, the bound_/pending_ pointers die with them
    for (auto & c : classes_) {
        for (auto & b : c.blocks) {
            if (b.base != nullptr) {
                os_free(b.base, c.block_bytes);
            }
        }
    }
    classes_.clear();
    slot_map_.clear();
    bound_.clear();
    pending_.clear();
    free_list_bytes_ = 0;
    committed_bytes_ = 0;
    block_bytes_ = 0;
}

void llama_moe_ram::set_alloc_fn(alloc_fn fn) {
    std::lock_guard<std::mutex> lock(mu_);
    alloc_fn_ = fn;
}

bool llama_moe_ram::pinned() const {
    std::lock_guard<std::mutex> lock(mu_);
    return alloc_fn_.alloc != nullptr;
}

void * llama_moe_ram::allocate(size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    if (bytes == 0) {
        return nullptr;
    }

    // the class of this size (created on first use: the block size is derived
    // from the exact expert size, dynamic, no hard-coding)
    const size_t ci = class_for(bytes);
    slot_class & c = classes_[ci];

    // the free-slot reuse (section 11: the committed bytes do not move)
    if (!c.free_slots.empty()) {
        const uint32_t sidx = c.free_slots.back();
        c.free_slots.pop_back();
        sub_blk & b = c.blocks[sidx / c.slots_per_blk];
        assert(b.base != nullptr); // a freed block's slots left the free list
        b.listed -= 1;
        free_list_bytes_ -= (int64_t) c.slot_bytes;
        return (char *) b.base + (size_t) (sidx % c.slots_per_blk) * c.slot_bytes;
    }

    // new slot: bounded by the effective cap (the hard cap, or the dynamic
    // percent of the available OS memory); 0 = the OS-availability backstop
    const int64_t limit = effective_cap();
    if (limit > 0) {
        if (committed_bytes_ + (int64_t) bytes > limit) {
            return nullptr;
        }
    } else if (additional_allocatable_locked() < (int64_t) bytes) {
        return nullptr;
    }

    // the dense slot index; the block is created on demand (the cap bounds the
    // slot bytes, the block commit is the slot bytes plus the sub-allocation
    // slack, section 36)
    const uint32_t sidx = c.next_idx;
    const uint32_t bidx = sidx / c.slots_per_blk;
    if (bidx >= c.blocks.size()) {
        void * base = os_alloc(c.block_bytes);
        if (base == nullptr) {
            // OS pressure: contract the empty blocks and retry once (section 11)
            contract_locked(cfg_.floor_bytes);
            base = os_alloc(c.block_bytes);
            if (base == nullptr) {
                return nullptr;
            }
        }
        c.blocks.push_back(sub_blk{base, 0});
        block_bytes_ += (int64_t) c.block_bytes;
    }
    c.next_idx = sidx + 1;
    committed_bytes_ += (int64_t) bytes;
    if (committed_bytes_ > max_committed_bytes_) {
        max_committed_bytes_ = committed_bytes_;
    }
    void * ptr = (char *) c.blocks[bidx].base + (size_t) (sidx % c.slots_per_blk) * c.slot_bytes;
    slot_map_.emplace(ptr, slot_ref{(uint32_t) ci, sidx});
    return ptr;
}

void llama_moe_ram::free_list_put(void * ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    free_list_put_locked(ptr, bytes);
}

void llama_moe_ram::free_list_put_locked(void * ptr, size_t bytes) {
    assert(ptr != nullptr && bytes > 0);
    // the slot map resolves the pointer back to its class and slot; the block
    // stays committed (only the contract frees a fully-empty block whole)
    const auto it = slot_map_.find(ptr);
    assert(it != slot_map_.end()); // every pool slot returns here
    slot_class & c = classes_[it->second.class_idx];
    assert(bytes == c.slot_bytes);
    const uint32_t sidx = it->second.slot_idx;
    sub_blk & b = c.blocks[sidx / c.slots_per_blk];
    b.listed += 1;
    c.free_slots.push_back(sidx);
    free_list_bytes_ += (int64_t) c.slot_bytes;
    fire_release();
}

int64_t llama_moe_ram::contract(int64_t target_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    return contract_locked(target_bytes);
}

int64_t llama_moe_ram::contract_locked(int64_t target_bytes) {
    int64_t released = 0;
    for (;;) {
        if (committed_bytes_ <= target_bytes) {
            break;
        }
        // the largest fully-empty block first; the free list never drops
        // below the floor (the partially-used blocks stay committed). The scan
        // finds the empty blocks on demand (no stale empty list: a reused slot
        // un-empts its block before the contract can pick it)
        size_t best_c = (size_t) -1;
        uint32_t best_b = 0;
        size_t best_bytes = 0;
        for (size_t ci = 0; ci < classes_.size(); ++ci) {
            const slot_class & c = classes_[ci];
            for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
                const sub_blk & b = c.blocks[bi];
                if (b.base == nullptr || b.listed != c.slots_per_blk) {
                    continue;
                }
                if (best_c == (size_t) -1 || c.block_bytes > best_bytes) {
                    best_c = ci;
                    best_b = (uint32_t) bi;
                    best_bytes = c.block_bytes;
                }
            }
        }
        if (best_c == (size_t) -1) {
            break; // no fully-empty block: the contraction stands
        }
        slot_class & c = classes_[best_c];
        sub_blk & b = c.blocks[best_b];
        const size_t drop = (size_t) c.slots_per_blk * c.slot_bytes;
        if (free_list_bytes_ - (int64_t) drop < cfg_.floor_bytes) {
            break; // the free cache stays above the floor
        }
        // the block's slots leave the free list and the slot map
        const uint32_t lo = best_b * c.slots_per_blk;
        const uint32_t hi = lo + c.slots_per_blk;
        c.free_slots.erase(std::remove_if(c.free_slots.begin(), c.free_slots.end(),
                                          [lo, hi](uint32_t s) { return s >= lo && s < hi; }),
                           c.free_slots.end());
        for (uint32_t j = 0; j < c.slots_per_blk; ++j) {
            slot_map_.erase((char *) b.base + (size_t) j * c.slot_bytes);
        }
        os_free(b.base, c.block_bytes);
        b.base = nullptr;
        b.listed = 0;
        block_bytes_ -= (int64_t) c.block_bytes;
        committed_bytes_ -= (int64_t) drop;
        free_list_bytes_ -= (int64_t) drop;
        released += (int64_t) c.block_bytes;
        fire_release();
    }
    return released;
}

bool llama_moe_ram::bind(uint32_t key, void * ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(ptr != nullptr && bytes > 0);
    if (bound_.find(key) != bound_.end()) {
        return false;
    }
    bound_[key] = {{ptr, bytes}, 0};
    return true;
}

void * llama_moe_ram::ptr_of(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    return it == bound_.end() ? nullptr : it->second.b.ptr;
}

size_t llama_moe_ram::bytes_of(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    return it == bound_.end() ? 0 : it->second.b.bytes;
}

void * llama_moe_ram::acquire_ptr(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    if (it == bound_.end()) {
        return nullptr;
    }
    it->second.refs += 1;
    return it->second.b.ptr;
}

void llama_moe_ram::release_ref(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = bound_.find(key);
    if (it != bound_.end()) {
        assert(it->second.refs > 0);
        it->second.refs -= 1;
        return;
    }
    it = pending_.find(key);
    if (it == pending_.end()) {
        return; // no live ref (a double release or the shutdown)
    }
    assert(it->second.refs > 0);
    it->second.refs -= 1;
    if (it->second.refs > 0) {
        return;
    }
    const void * slot = it->second.b.ptr;
    free_list_put_locked(it->second.b.ptr, it->second.b.bytes);
    pending_.erase(it);
}

bool llama_moe_ram::unbind(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    if (it == bound_.end()) {
        return false;
    }
    if (it->second.refs > 0) {
        // a reader is still on the slot: the free-list return is deferred to
        // the last release_ref (the slot is never freed under the reader)
        pending_[key] = it->second;
        bound_.erase(it);
        return true;
    }
    free_list_put_locked(it->second.b.ptr, it->second.b.bytes);
    bound_.erase(it);
    return true;
}

int32_t llama_moe_ram::pending_refs(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = pending_.find(key);
    return it == pending_.end() ? 0 : it->second.refs;
}

bool llama_moe_ram::unbind_os(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    if (it == bound_.end()) {
        return false;
    }
    // a sub-slot is never returned to the OS directly (the block owns it): the
    // slot goes back to the free list, the block returns via contract when
    // fully empty
    free_list_put_locked(it->second.b.ptr, it->second.b.bytes);
    bound_.erase(it);
    return true;
}

void llama_moe_ram::for_each_bound(bool (*fn)(uint32_t key, size_t bytes, void * user), void * user) const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto & it : bound_) {
        if (!fn(it.first, it.second.b.bytes, user)) {
            return;
        }
    }
}

void llama_moe_ram::set_on_release(on_release_fn fn) {
    std::lock_guard<std::mutex> lock(mu_);
    on_release_ = std::move(fn);
}

int64_t llama_moe_ram::available_os() const {
#if defined(_WIN32)
    MEMORYSTATUSEX ex = {};
    ex.dwLength = sizeof(ex);
    if (!GlobalMemoryStatusEx(&ex)) {
        return 0;
    }
    return (int64_t) ex.ullAvailPhys;
#else
    FILE * f = fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return 0;
    }
    int64_t avail = 0;
    char line[128];
    while (fgets(line, sizeof(line), f) != nullptr) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            long long kb = 0;
            if (sscanf(line + 13, "%lld", &kb) == 1) {
                avail = kb * 1024;
            }
            break;
        }
    }
    fclose(f);
    return avail;
#endif
}

int64_t llama_moe_ram::additional_allocatable() const {
    std::lock_guard<std::mutex> lock(mu_);
    return additional_allocatable_locked();
}

int64_t llama_moe_ram::additional_allocatable_locked() const {
    const int64_t avail = available_os();
    return avail > cfg_.safe_reserve ? avail - cfg_.safe_reserve : 0;
}

void * llama_moe_ram::os_alloc(size_t bytes) {
    if (alloc_fn_.alloc != nullptr) {
        return alloc_fn_.alloc(bytes, alloc_fn_.user);
    }
    // the aligned host allocation: the CPU-buffer path (section 11)
#if defined(_WIN32)
    return _aligned_malloc(bytes, LLAMA_MOE_RAM_ALIGN);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, LLAMA_MOE_RAM_ALIGN, bytes) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void llama_moe_ram::os_free(void * ptr, size_t bytes) {
    (void) bytes;
    if (alloc_fn_.free != nullptr) {
        alloc_fn_.free(ptr, bytes, alloc_fn_.user);
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

int64_t llama_moe_ram::free_list_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return free_list_bytes_;
}

int64_t llama_moe_ram::committed_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return committed_bytes_;
}

int64_t llama_moe_ram::block_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return block_bytes_;
}

int64_t llama_moe_ram::floor_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_.floor_bytes;
}

int64_t llama_moe_ram::cap_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_.cap_bytes;
}

int64_t llama_moe_ram::effective_cap() const {
    // the hard cap wins; else the dynamic cap: the percent of the pool domain,
    // the free OS memory plus the pool own committed bytes (the total minus the
    // co-tenant); 0 = unbounded
    if (cfg_.cap_bytes > 0) {
        return cfg_.cap_bytes;
    }
    if (cfg_.cap_pct > 0) {
        // the domain base, not the free alone: available_os() excludes the pool
        // own committed bytes, so a percent of the free alone falls below the
        // committed as the pool grows or the co-tenant expands, and every new
        // commit is refused (the pool sticks over its own cap). The domain
        // (free + committed = total - co-tenant) is independent of how much the
        // pool committed, so the cap stays above the committed and reacts to the
        // co-tenant only through the free part
        const int64_t domain = available_os() + committed_bytes_.load(std::memory_order_relaxed);
        return domain * (int64_t) cfg_.cap_pct / 100;
    }
    return 0;
}

int32_t llama_moe_ram::bound_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return (int32_t) bound_.size();
}

int32_t llama_moe_ram::pending_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return (int32_t) pending_.size();
}

int64_t llama_moe_ram::max_committed_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return max_committed_bytes_;
}

void llama_moe_ram::fire_release() {
    if (on_release_) {
        on_release_();
    }
}
