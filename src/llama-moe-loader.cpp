#include "llama-moe-loader.h"

#include "llama-mmap.h"

#include <algorithm>
#include <chrono>
#include <cstring>

llama_moe_loader::llama_moe_loader(const expert_source & src, llama_moe_ram & ram, const range_reader & reader)
    : src(src), ram(ram), reader(reader) {
}

bool llama_moe_loader::default_read(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user) {
    auto & files = *reinterpret_cast<llama_files *>(user);
    try {
        files[file_idx]->seek(offset, SEEK_SET);
        files[file_idx]->read_raw(dest, length);
    } catch (const std::exception &) {
        return false; // the EOF, the short read or the OS error
    }
    return true;
}

bool llama_moe_loader::load(uint32_t key) {
    // the check-then-load is serialized: the main thread (the dispatch
    // on-demand load) and the tier manager (the proactive RAM fill) may load
    // the same key at once; the second loader finds it bound and returns
    std::lock_guard<std::mutex> lock(mu_);
    if (in_ram(key)) {
        return true; // already bound (a concurrent loader)
    }
    if (ram.pending_refs(key) > 0) {
        // a reader is still on the old slot (the deferred unbind): a rebind
        // would break the release_ref of the pending slot; retry later
        return false;
    }
    const llama_moe_expert_desc * desc = src.desc(key, src.user);
    if (desc == nullptr) {
        return false;
    }
    const size_t bytes = src.alloc_bytes(key, src.user);
    if (bytes == 0) {
        return false;
    }
    // TEMP (expert-stream debug): the phase split of a load
    auto t0 = std::chrono::steady_clock::now();
    void * ptr = ram.allocate(bytes);
    dbg_alloc_ns.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    if (ptr == nullptr) {
        return false; // bounded (the cap or the OS); the caller evicts and retries
    }
    return load_bound(desc, key, ptr, bytes);
}

bool llama_moe_loader::load_bound(const llama_moe_expert_desc * desc, uint32_t key, void * ptr, size_t bytes) {
    // mu_ held; the slot is allocated (the caller's reserved slot or the load's)
    auto t0 = std::chrono::steady_clock::now();
    for (const auto & reg : desc->regions) {
        if (!reader.read(reg.file_idx, reg.offset, reg.length, (char *) ptr + reg.dest, reader.user)) {
            ram.free_list_put(ptr, bytes); // the rollback: back to the free list
            return false;
        }
    }
    dbg_io_ns.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    dbg_load_n.fetch_add(1, std::memory_order_relaxed);
    // zero the guard tail (past the last region): the MMQ k-loop reads a
    // phantom K past the down section and must hit zero, not the next row
    size_t data_end = 0;
    for (const auto & reg : desc->regions) {
        data_end = std::max(data_end, reg.dest + reg.length);
    }
    std::memset((char *) ptr + data_end, 0, bytes - data_end);
    if (!ram.bind(key, ptr, bytes)) {
        ram.free_list_put(ptr, bytes); // a concurrent loader bound it: the winner slot holds the same bytes
    }
    return true;
}

bool llama_moe_loader::load_reserved(uint32_t key, void * ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    if (in_ram(key)) {
        ram.free_list_put(ptr, bytes); // a concurrent loader bound it: the winner slot holds the same bytes
        return true;
    }
    if (ram.pending_refs(key) > 0) {
        // a reader is still on the old slot: a rebind would break its
        // release_ref; the reserved slot goes back to the free list
        ram.free_list_put(ptr, bytes);
        return false;
    }
    const llama_moe_expert_desc * desc = src.desc(key, src.user);
    if (desc == nullptr) {
        ram.free_list_put(ptr, bytes);
        return false;
    }
    return load_bound(desc, key, ptr, bytes);
}

bool llama_moe_loader::in_ram(uint32_t key) const {
    return ram.ptr_of(key) != nullptr;
}

void * llama_moe_loader::ram_ptr(uint32_t key) const {
    return ram.ptr_of(key);
}

size_t llama_moe_loader::ram_bytes(uint32_t key) const {
    return ram.bytes_of(key);
}

bool llama_moe_loader::drop(uint32_t key) {
    const bool ok = ram.unbind(key);
    return ok;
}

bool llama_moe_loader::read_expert(uint32_t key, void * dest) const {
    // serialize with load: both threads seek + read the same model files
    std::lock_guard<std::mutex> lock(mu_);
    const llama_moe_expert_desc * desc = src.desc(key, src.user);
    if (desc == nullptr || dest == nullptr) {
        return false;
    }
    for (const auto & reg : desc->regions) {
        if (!reader.read(reg.file_idx, reg.offset, reg.length, (char *) dest + reg.dest, reader.user)) {
            return false;
        }
    }
    return true;
}
