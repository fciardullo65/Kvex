#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <vector>

// RAM substrate for the streamed expert weights (design section 11): the
// committed pool plus the exact-size free list, the available-OS capacity
// and the physical contraction. It makes no residency decisions: the UERM
// core admits and the FLOW 2 worker allocates and binds.
class llama_moe_ram {
public:
    // the allocation hook: the engine wires the pinned path (cudaMallocHost)
    // on the backend device; the default is the aligned host allocation
    // (the documented CPU-buffer fallback, section 11)
    struct alloc_fn {
        void * (*alloc)(size_t bytes, void * user);
        void  (*free)(void * ptr, size_t bytes, void * user);
        void * user;
    };

    struct config {
        int64_t cap_bytes = 0;    // --moe-ram-cap; 0 = unset, dynamic
        int64_t safe_reserve = 0; // bytes held for alignment and the transient I/O and DMA buffers
        int64_t floor_bytes = 0;  // the largest expert size + overhead; never released below
    };

    bool init(const config & cfg);
    void shutdown();

    void set_alloc_fn(alloc_fn fn);
    bool pinned() const;

    // exact-size allocation: the free-list reuse (the exact-size block) or a
    // new committed block; nullptr when the growth is bounded (the cap or the
    // OS availability) - the caller tail-releases and retries
    void * allocate(size_t bytes);
    // logical release: back to the free list, the memory stays committed
    void free_list_put(void * ptr, size_t bytes);
    // physical release to the OS: free-listed blocks only, never below the
    // floor; returns the bytes released
    int64_t contract(int64_t target_bytes);

    // the key -> allocation mapping (section 5: the substrate owns the RAM
    // allocations); an allocation is bound while an expert owns it
    void bind(uint32_t key, void * ptr, size_t bytes);
    void * ptr_of(uint32_t key) const;
    size_t bytes_of(uint32_t key) const;
    // unbind and return to the free list; false when the key is unbound
    bool unbind(uint32_t key);
    // unbind and return to the OS (the physical release of a bound block)
    bool unbind_os(uint32_t key);

    // the wake hook: fired on every free-list addition and bound-block
    // release; the FLOW 2 worker waits on it for the WAIT grant (7.6)
    using on_release_fn = std::function<void()>;
    void set_on_release(on_release_fn fn);

    int64_t available_os() const;
    int64_t additional_allocatable() const;
    int64_t free_list_bytes() const;
    int64_t committed_bytes() const;
    int64_t floor_bytes() const;
    int64_t cap_bytes() const;

private:
    struct block {
        void * ptr;
        size_t bytes;
    };

    void * os_alloc(size_t bytes);
    void   os_free(void * ptr, size_t bytes);
    void   fire_release();
    int64_t additional_allocatable_locked() const;
    int64_t contract_locked(int64_t target_bytes);
    void   free_list_put_locked(void * ptr, size_t bytes);

    // the critical section: the FLOW 2 worker (allocate, bind), the main
    // thread (on_tail_release unbind) and the FLOW 1 host callbacks (the
    // single-copy unbind) run concurrently
    mutable std::mutex mu_;

    config cfg_;
    alloc_fn alloc_fn_ = {};
    on_release_fn on_release_;

    int64_t free_list_bytes_ = 0;
    int64_t committed_bytes_ = 0;
    std::vector<block> free_list_;
    std::map<uint32_t, block> bound_;
};
