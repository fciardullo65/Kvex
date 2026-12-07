#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

// RAM substrate for the streamed expert weights (design section 11): the
// committed pool plus the block sub-allocation free list, the available-OS
// capacity and the physical contraction. It makes no residency decisions: the
// UERM core admits and the FLOW 2 worker allocates and binds.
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
        int64_t cap_bytes = 0;    // --moe-ram-cap; the hard cap; 0 = no hard cap
        int     cap_pct   = 0;    // the dynamic cap: this percent of the pool domain (the free OS memory plus the pool own committed bytes, i.e. the total minus the co-tenant), recomputed on each call; 0 = off (used only when cap_bytes = 0)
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
    // allocations); an allocation is bound while an expert owns it. A key is
    // bound at most once: the overwrite would orphan the old slot (leak,
    // refcount drift); false when the key is already bound, the caller frees
    // its own slot (both hold the same immutable bytes)
    bool bind(uint32_t key, void * ptr, size_t bytes);
    void * ptr_of(uint32_t key) const;
    size_t bytes_of(uint32_t key) const;
    // the reader ref (the dispatch CPU group): fetch the slot pointer and take
    // the ref in one critical section, so a concurrent unbind can never hand
    // out a slot that is about to be freed; nullptr when the key is unbound
    void * acquire_ptr(uint32_t key);
    // drop the reader ref; the last ref of an unbound slot returns it to the
    // free list (the deferred unbind)
    void   release_ref(uint32_t key);
    // unbind; the free-list return is deferred (the pending slot) while a
    // reader ref is live; false when the key is unbound
    bool unbind(uint32_t key);
    // the live reader refs of the pending slot of the key (0 when there is
    // none); the loader refuses to rebind a key while its old slot is pending,
    // so a release_ref can never hit a re-bound entry
    int32_t pending_refs(uint32_t key) const;
    // unbind; the slot returns to the free list (a sub-slot is never returned
    // to the OS directly, the block owns it; the block returns via contract
    // when fully empty)
    bool unbind_os(uint32_t key);
    // visit each bound allocation (the tier manager's RAM tier management);
    // the callback returns false to stop
    void for_each_bound(bool (*fn)(uint32_t key, size_t bytes, void * user), void * user) const;

    // the wake hook: fired on every free-list addition and bound-block
    // release; the FLOW 2 worker waits on it for the WAIT grant (7.6)
    using on_release_fn = std::function<void()>;
    void set_on_release(on_release_fn fn);

    int64_t available_os() const;
    int64_t additional_allocatable() const;
    int64_t free_list_bytes() const;
    int64_t committed_bytes() const;
    // the true OS commit: the sum of the block bytes (the slot bytes plus the
    // sub-allocation slack); committed_bytes() counts the useful slot bytes
    int64_t block_bytes() const;
    int64_t floor_bytes() const;
    int64_t cap_bytes() const;
    // the effective cap: the hard cap when set, else the dynamic percent of the
    // pool domain (the free OS memory plus the pool own committed bytes, the
    // total minus the co-tenant; recomputed on each call); 0 = unbounded
    int64_t effective_cap() const;

    // TEMP (expert-stream debug): the pool occupancy snapshot (removed before
    // the final acceptance): the bound / pending key count and the committed
    // peak (the high-water mark, the OOM happens near it)
    int32_t bound_count() const;
    int32_t pending_count() const;
    int64_t max_committed_bytes() const;

private:
    struct block {
        void * ptr;
        size_t bytes;
    };
    // a bound block plus its live reader refs (the dispatch takes one before
    // reading the slot bytes and drops it after)
    struct bound_block {
        block b;
        int32_t refs;
    };

    // the block sub-allocation (section 36): each expert-size class owns pow2
    // blocks (the cuMemHostAlloc commit is pow2-rounded per block, so the large
    // blocks pay ~1.0x while the small per-expert allocations paid ~1.6x,
    // section 32); a block is cut into exact-size slots, a slot never returns
    // to the OS alone (the block does, whole, via contract when fully empty)
    struct sub_blk {
        void *   base;   // nullptr after the contract freed the block
        uint32_t listed; // the free-listed slots of this block
    };
    struct slot_class {
        size_t   slot_bytes;    // the exact slot size (the caller's bytes)
        size_t   block_bytes;   // the pow2 block (the waste <= 3% or the cap)
        uint32_t slots_per_blk; // block_bytes / slot_bytes
        uint32_t next_idx;      // the dense slot counter (the next new slot)
        std::vector<sub_blk>   blocks;     // index = slot_idx / slots_per_blk
        std::vector<uint32_t>  free_slots; // the free-listed slot indices (LIFO)
    };
    // the slot map: the free path resolves a pointer back to its class and slot
    struct slot_ref {
        uint32_t class_idx;
        uint32_t slot_idx;
    };

    size_t class_for(size_t bytes); // the class index (created on first use)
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
    std::atomic<int64_t> committed_bytes_ = 0; // atomic: effective_cap() reads it lock-free (the tier bound calls it without mu_)
    int64_t block_bytes_ = 0; // the true OS commit (the block bytes: the slot bytes + the slack)
    int64_t max_committed_bytes_ = 0; // TEMP: the committed high-water mark
    std::vector<slot_class> classes_;
    std::unordered_map<void *, slot_ref> slot_map_;
    std::map<uint32_t, bound_block> bound_;
    std::map<uint32_t, bound_block> pending_; // unbound, reader refs still live
};
