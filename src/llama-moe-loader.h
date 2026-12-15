#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "llama-moe-index.h"
#include "llama-moe-ram.h"

// The SSD reader (the new tiered-streaming design, plan section 2; replaces
// FLOW 2). Reads one expert's GGUF regions: into an exact-size RAM slot bound
// to the key (the tiered path), or into a caller-provided buffer with no RAM
// slot and no binding (the transient read of the no-VRAM dispatch path, plan
// step 8). It makes no residency decision: the caller (the main thread at
// dispatch, or the tier manager's proactive RAM fill) decides when to load.
// The expert descriptor source and the range reader are seams so the engine
// wires the model index and files and the tests wire fakes.
class llama_moe_loader {
public:
    // the per-(layer, expert) descriptor source (the index adapts: its get()
    // and alloc_bytes() are the functions, the index is the user pointer)
    struct expert_source {
        const llama_moe_expert_desc * (*desc)(uint32_t key, void * user);
        size_t (*alloc_bytes)(uint32_t key, void * user);
        void * user;
    };

    // the range read seam: read one GGUF region into dest; false on I/O error
    struct range_reader {
        bool (*read)(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user);
        void * user;
    };

    llama_moe_loader(const expert_source & src, llama_moe_ram & ram, const range_reader & reader);
    ~llama_moe_loader() = default;

    llama_moe_loader(const llama_moe_loader &) = delete;
    llama_moe_loader & operator=(const llama_moe_loader &) = delete;

    // read the expert's regions into a new RAM slot and bind it to the key.
    // Synchronous, callable from any thread (the loads are serialized, so a
    // concurrent loader of the same key never double-binds it). false when
    // the descriptor is missing, the RAM allocation is bounded (the caller
    // evicts and retries) or a region read fails (the allocation is rolled
    // back)
    bool load(uint32_t key);

    // the reserved-slot load: the caller already allocated the slot (the
    // on-demand eviction reserves it right after the drop, so the fill thread
    // cannot steal it while this load waits on the file mutex) and reads +
    // binds into it. The slot returns to the free list when the load cannot
    // proceed (the key got bound elsewhere, the pending refs, the read error)
    bool load_reserved(uint32_t key, void * ptr, size_t bytes);

    // true when the key has a bound RAM slot (the expert is in the RAM tier)
    bool in_ram(uint32_t key) const;
    void * ram_ptr(uint32_t key) const;
    size_t ram_bytes(uint32_t key) const;
    // the exact RAM slot size the key needs (the descriptor alloc_bytes); 0 when
    // the descriptor is missing. The tier's on-demand eviction uses it to know
    // how much room to free before the retry
    size_t alloc_bytes(uint32_t key) const { return src.alloc_bytes(key, src.user); }
    // discard the RAM copy (the eviction): unbind, back to the free list
    bool drop(uint32_t key);

    // read the expert's regions into a caller-provided buffer (of at least
    // alloc_bytes(key) bytes): no RAM slot, no binding. The transient read of
    // the no-VRAM dispatch path, where the pool and the regions
    // are disabled and the expert is computed on the CPU from the buffer.
    // Serialized with load: both seek + read the same model file stream.
    // false when the descriptor is missing or a region read fails
    bool read_expert(uint32_t key, void * dest) const;

    // the default reader over the model files (llama-mmap.h): seek + read_raw
    // stage the direct-I/O path automatically
    static bool default_read(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user);

    // TEMP (expert-stream debug): the load() phase split; the manager fill and
    // the dispatch on-demand loads share these counters
    std::atomic<uint64_t> dbg_load_n{0};
    std::atomic<uint64_t> dbg_alloc_ns{0};
    std::atomic<uint64_t> dbg_io_ns{0};

private:
    // the read + zero + bind over an allocated slot (mu_ held, the slot is
    // never returned to the free list by the caller on this path)
    bool load_bound(const llama_moe_expert_desc * desc, uint32_t key, void * ptr, size_t bytes);

    expert_source src;
    llama_moe_ram & ram;
    range_reader reader;
    mutable std::mutex mu_; // serializes the file reads (the loaders and the transient reads)
};
