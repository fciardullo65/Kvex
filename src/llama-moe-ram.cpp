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

bool llama_moe_ram::init(const config & cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_ = cfg;
    free_list_bytes_ = 0;
    committed_bytes_ = 0;
    free_list_.clear();
    bound_.clear();
    return true;
}

void llama_moe_ram::shutdown() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & b : free_list_) {
        os_free(b.ptr, b.bytes);
    }
    free_list_.clear();
    for (auto & it : bound_) {
        os_free(it.second.ptr, it.second.bytes);
    }
    bound_.clear();
    free_list_bytes_ = 0;
    committed_bytes_ = 0;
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

    // the exact-size free-list reuse (section 11: no padding, no minimum)
    for (size_t i = 0; i < free_list_.size(); ++i) {
        if (free_list_[i].bytes == bytes) {
            block b = free_list_[i];
            free_list_.erase(free_list_.begin() + (long) i);
            free_list_bytes_ -= (int64_t) bytes;
            return b.ptr;
        }
    }

    // new commit: bounded by the user cap or by the OS availability
    if (cfg_.cap_bytes > 0) {
        if (committed_bytes_ + (int64_t) bytes > cfg_.cap_bytes) {
            return nullptr;
        }
    } else if (additional_allocatable_locked() < (int64_t) bytes) {
        return nullptr;
    }

    void * ptr = os_alloc(bytes);
    if (ptr == nullptr) {
        // OS pressure: contract the free list and retry once (section 11)
        contract_locked(cfg_.floor_bytes);
        ptr = os_alloc(bytes);
        if (ptr == nullptr) {
            return nullptr;
        }
    }

    committed_bytes_ += (int64_t) bytes;
    return ptr;
}

void llama_moe_ram::free_list_put(void * ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    free_list_put_locked(ptr, bytes);
}

void llama_moe_ram::free_list_put_locked(void * ptr, size_t bytes) {
    assert(ptr != nullptr && bytes > 0);
    free_list_.push_back({ptr, bytes});
    free_list_bytes_ += (int64_t) bytes;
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
        // the largest free-listed block first; the free list never drops
        // below the floor (the active blocks are not free-listed)
        int best = -1;
        for (size_t i = 0; i < free_list_.size(); ++i) {
            if (best < 0 || free_list_[i].bytes > free_list_[(size_t) best].bytes) {
                best = (int) i;
            }
        }
        if (best < 0 || free_list_bytes_ - (int64_t) free_list_[(size_t) best].bytes < cfg_.floor_bytes) {
            break;
        }
        const block b = free_list_[(size_t) best];
        free_list_.erase(free_list_.begin() + best);
        free_list_bytes_ -= (int64_t) b.bytes;
        committed_bytes_ -= (int64_t) b.bytes;
        os_free(b.ptr, b.bytes);
        released += (int64_t) b.bytes;
        fire_release();
    }
    return released;
}

void llama_moe_ram::bind(uint32_t key, void * ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(ptr != nullptr && bytes > 0);
    assert(bound_.find(key) == bound_.end());
    bound_[key] = {ptr, bytes};
}

void * llama_moe_ram::ptr_of(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    return it == bound_.end() ? nullptr : it->second.ptr;
}

size_t llama_moe_ram::bytes_of(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    return it == bound_.end() ? 0 : it->second.bytes;
}

bool llama_moe_ram::unbind(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    if (it == bound_.end()) {
        return false;
    }
    free_list_put_locked(it->second.ptr, it->second.bytes);
    bound_.erase(it);
    return true;
}

bool llama_moe_ram::unbind_os(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = bound_.find(key);
    if (it == bound_.end()) {
        return false;
    }
    os_free(it->second.ptr, it->second.bytes);
    committed_bytes_ -= (int64_t) it->second.bytes;
    bound_.erase(it);
    fire_release();
    return true;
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

int64_t llama_moe_ram::floor_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_.floor_bytes;
}

int64_t llama_moe_ram::cap_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_.cap_bytes;
}

void llama_moe_ram::fire_release() {
    if (on_release_) {
        on_release_();
    }
}
