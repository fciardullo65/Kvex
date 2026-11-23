#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <vector>

#include "llama-moe-index.h"
#include "llama-moe-ram.h"
#include "llama-uerm.h"

// FLOW 1: the RAM -> VRAM physical executor (design section 2). Owns the
// per-GPU destination pools, the residency map, the DMA submission and the
// destination re-validation. It makes no residency decisions: it transfers
// exactly the experts UERM has placed in a device window (no speculative
// VRAM admission, no victim selection - D6).
class llama_moe_flow1 {
public:
    // a host callback fired after the copy-stream work (cudaLaunchHostFunc
    // in the real transport; the mock fires it from the test thread)
    struct host_fn {
        void (*fn)(void * user);
        void * user;
    };

    // the DMA transport seam: stream-ordered on the copy stream of the
    // device. The map pointer of map_h2d is valid only during the call.
    struct transport {
        // the exact-size destination allocation (the pool commit, 11)
        void * (*slot_alloc)(size_t bytes, int32_t dev, void * user);
        // the stream-ordered release; on_free fires when the device memory
        // is actually free
        void (*slot_free)(void * ptr, size_t bytes, int32_t dev, host_fn on_free, void * user);
        bool (*h2d)(const void * src, void * dst, size_t bytes, int32_t dev, void * user);
        bool (*d2h)(const void * src, void * dst, size_t bytes, int32_t dev, void * user);
        // enqueue a host callback after the copy-stream work of dev
        void (*on_complete)(int32_t dev, host_fn fn, void * user);
        // the residency-map H2D (the S2 slot-map pattern)
        void (*map_h2d)(int32_t dev, const int32_t * map, size_t n, void * user);
        void * user;
    };

    enum class slot_state : int32_t {
        EMPTY,                // free, reusable for an exact-size request
        RESERVED_DESTINATION, // reserved, the DMA is not submitted yet
        TRANSFERRING,         // the H2D in flight, the destination is not published
        VRAM,                 // published, the single valid copy
        FREEING,              // the stream-ordered release in flight
    };

    struct stats {
        uint32_t promotions = 0;
        uint32_t demotions = 0;
        uint32_t transfer_failures = 0; // the readback mismatches
        uint32_t alloc_failures = 0;    // the destination allocation or DMA submission failed
        uint32_t ram_revalidated = 0;   // the mismatch: the RAM copy re-validated, stays RAM
        uint32_t ram_corrupt = 0;       // the mismatch: the RAM copy corrupt, the mandatory reload
        uint32_t src_missing = 0;       // the promote without a valid RAM source
    };

    llama_moe_flow1(llama_uerm & uerm, llama_moe_ram & ram, int32_t n_device, uint32_t n_key, transport tp);
    ~llama_moe_flow1();

    llama_moe_flow1(const llama_moe_flow1 &) = delete;
    llama_moe_flow1 & operator=(const llama_moe_flow1 &) = delete;

    // the main-thread API (the dispatch pattern of section 4): the UERM
    // PROMOTE / DEMOTE events
    void on_promote(uint32_t key, int32_t dev);
    void on_demote(uint32_t key, int32_t dev);

    // the load-time checksum from FLOW 2 (the re-validation reference, 2)
    void set_checksum(uint32_t key, uint64_t sum);
    uint64_t checksum(uint32_t key) const;

    void set_on_error(std::function<void(const char *)> fn);

    // the test accessors
    int32_t slot_of(uint32_t key) const; // the map entry; -1 when absent
    slot_state slot_state_of(int32_t slot) const;
    size_t n_slots() const;
    size_t n_slots_free(int32_t dev) const;
    stats get_stats() const;

    // the CUDA copy-stream transport (section 2): the raw runtime API on the
    // backend device, loaded dynamically so the core library keeps no link
    // dependency on the CUDA runtime. The engine (step 4) creates it per
    // device set; the step 3 tests use the mock transport.
#if defined(GGML_USE_CUDA) && defined(_WIN32)
    static bool cuda_init(int32_t n_device, uint32_t n_key, transport & tp);
    static bool cuda_shutdown(void * user);
#endif

private:
    struct slot {
        slot_state st = slot_state::EMPTY;
        int32_t dev = -1;
        uint32_t key = UINT32_MAX;
        size_t bytes = 0;
        void * ptr = nullptr;
    };

    // the host-callback contexts: heap-allocated, they outlive the submit
    struct flow1_cb {
        llama_moe_flow1 * self;
        uint32_t key;
        int32_t dev;
        int32_t slot;
        int stage; // 0: the weights DMA complete, 1: the readback DMA complete
        std::vector<uint8_t> buf; // the readback buffer (stage 1)
    };
    struct flow1_free {
        llama_moe_flow1 * self;
        int32_t slot;
    };
    static void cb_trampoline(void * user);
    static void free_trampoline(void * user);

    void on_dma_complete(uint32_t key, int32_t dev, int32_t sidx);
    void on_readback(uint32_t key, int32_t dev, int32_t sidx, const uint8_t * readback, size_t bytes);
    void slot_freed(int32_t sidx);
    int32_t find_empty_locked(int32_t dev, size_t bytes); // the caller holds mu_

    // the critical section: the slots, the map, the checksums and the
    // statistics; never held across the transport calls
    mutable std::mutex mu_;

    llama_uerm & uerm_;
    llama_moe_ram & ram_;
    transport tp_;

    std::vector<slot> slots_;
    std::vector<int32_t> map_;       // key -> slot index, -1 when absent
    std::map<uint32_t, uint64_t> checksums_;
    std::set<uint32_t> in_flight_;
    stats st_;
    std::function<void(const char *)> on_error_;
};
