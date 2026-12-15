#pragma once

// T1 byte accounting: transfer bytes per class and direction, plus a token
// count for the bytes/token ratios of the spec gates. The type is header-only;
// the single instance lives in ggml-base (kvex_count.cpp): ggml-cuda.dll and
// llama-kvex.dll would otherwise each hold a private copy and the dump would
// miss half of the bytes. D2D (same device) is counted but excluded from
// pcie_bytes()

#include <cstdint>
#include <map>
#include <mutex>
#include <sstream>
#include <string>

#include "ggml.h"

namespace kvex {

enum class TransferClass {
    HIDDEN,      // hidden state at a device boundary
    PARTIAL,     // partials (out+LSE) from the CPU branch
    Q_REPLICA,   // Q replicated to the CPU branch
    KV_POOL,     // KV pool data (must be 0 in the decode of the pool-direct design)
    KV_APPEND,   // one-shot append of new tokens to the RAM arena (gather tier 1)
    METADATA,    // block-table, sizes, statuses
    WEIGHT,      // model weights
    MIGRATION,   // chunk migration (rebalance)
    OTHER
};

enum class TransferDir {
    H2D,  // host to device
    D2H,  // device to host
    P2P,  // device to device across a PCIe link
    D2D   // device to device on the same device (not PCIe)
};

// allocation tiers of the KV pools (gate A1)
enum class AllocTier {
    VRAM0,  // device 0 VRAM pool
    VRAM1,  // device 1 VRAM pool
    RAM     // pinned RAM pool
};

class ByteCounter {
public:
    void add(TransferClass cls, TransferDir dir, uint64_t size) {
        std::lock_guard<std::mutex> lock(mtx);
        bytes[cls][dir] += size;
        total_bytes += size;
    }

    void increment_token(uint64_t n = 1) {
        std::lock_guard<std::mutex> lock(mtx);
        token_count += n;
    }

    // allocation tracking: net bytes per tier (delta can be negative on free);
    // the peak is the high-water mark of the current usage
    void track_alloc(AllocTier tier, int64_t delta) {
        std::lock_guard<std::mutex> lock(mtx);
        cur_alloc[(size_t) tier] += delta;
        if (cur_alloc[(size_t) tier] > peak_alloc[(size_t) tier]) {
            peak_alloc[(size_t) tier] = cur_alloc[(size_t) tier];
        }
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mtx);
        bytes.clear();
        total_bytes = 0;
        token_count = 0;
        for (size_t i = 0; i < 3; ++i) {
            cur_alloc[i] = 0;
            peak_alloc[i] = 0;
        }
    }

    // bytes that cross a PCIe link (same-device D2D excluded)
    uint64_t pcie_bytes() const {
        std::lock_guard<std::mutex> lock(mtx);
        return pcie_bytes_unlocked();
    }

    std::string to_json() const;

private:
    // callers must hold mtx
    uint64_t pcie_bytes_unlocked() const {
        uint64_t sum = 0;
        for (const auto & cl : bytes) {
            for (const auto & d : cl.second) {
                if (d.first != TransferDir::D2D) {
                    sum += d.second;
                }
            }
        }
        return sum;
    }

    mutable std::mutex mtx;
    std::map<TransferClass, std::map<TransferDir, uint64_t>> bytes;
    uint64_t total_bytes = 0;
    uint64_t token_count = 0;
    int64_t cur_alloc[3] = { 0, 0, 0 };
    int64_t peak_alloc[3] = { 0, 0, 0 };
};

// the instance is owned by ggml-base, the only shared library both counting
// DLLs link (ggml-cuda links it PRIVATE, llama-kvex links ggml which links it
// PUBLIC): one instance, visible to both
GGML_API ByteCounter & kvex_byte_counter();

inline ByteCounter & get_byte_counter() {
    return kvex_byte_counter();
}

inline void on_copy(TransferClass cls, TransferDir dir, uint64_t size) {
    get_byte_counter().add(cls, dir, size);
}

inline void track_alloc(AllocTier tier, int64_t delta) {
    get_byte_counter().track_alloc(tier, delta);
}

inline const char * transfer_class_name(TransferClass cls) {
    switch (cls) {
        case TransferClass::HIDDEN:    return "hidden";
        case TransferClass::PARTIAL:   return "partial";
        case TransferClass::Q_REPLICA: return "q_replica";
        case TransferClass::KV_POOL:   return "kv_pool";
        case TransferClass::KV_APPEND: return "kv_append";
        case TransferClass::METADATA:  return "metadata";
        case TransferClass::WEIGHT:    return "weight";
        case TransferClass::MIGRATION: return "migration";
        default:                       return "other";
    }
}

inline const char * transfer_dir_name(TransferDir dir) {
    switch (dir) {
        case TransferDir::H2D: return "h2d";
        case TransferDir::D2H: return "d2h";
        case TransferDir::P2P: return "p2p";
        default:               return "d2d";
    }
}

inline std::string ByteCounter::to_json() const {
    std::lock_guard<std::mutex> lock(mtx);
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"token_count\": " << token_count << ",\n";
    oss << "  \"total_bytes\": " << total_bytes << ",\n";
    oss << "  \"pcie_bytes\": " << pcie_bytes_unlocked() << ",\n";
    oss << "  \"alloc\": {\n";
    {
        const char * tier_names[3] = { "vram0", "vram1", "ram" };
        for (size_t i = 0; i < 3; ++i) {
            oss << "    \"" << tier_names[i] << "\": { \"current\": " << cur_alloc[i]
                << ", \"peak\": " << peak_alloc[i] << " }";
            if (i < 2) {
                oss << ",\n";
            }
        }
    }
    oss << "\n  },\n";
    oss << "  \"bytes_per_class\": {\n";

    // no structured bindings: this header is included from .cu files that nvcc
    // compiles without an explicit C++17 standard
    bool first_class = true;
    for (const auto & cl : bytes) {
        const TransferClass cls = cl.first;
        if (!first_class) {
            oss << ",\n";
        }
        first_class = false;

        oss << "    \"" << transfer_class_name(cls) << "\": {\n";
        bool first_dir = true;
        for (const auto & d : cl.second) {
            if (!first_dir) {
                oss << ",\n";
            }
            first_dir = false;
            oss << "      \"" << transfer_dir_name(d.first) << "\": " << d.second;
        }
        oss << "\n    }";
    }

    oss << "\n  }\n";
    oss << "}";
    return oss.str();
}

} // namespace kvex
