#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct llama_model_loader;

// one GGUF file region of an expert (design section 12)
struct llama_moe_expert_region {
    uint16_t file_idx; // the GGUF shard
    size_t   offset;   // absolute offset in the file
    size_t   length;   // byte length
    size_t   dest;     // destination offset within the expert RAM allocation
};

// per-(layer, expert) descriptor: the regions that reconstruct the expert
// weights, packed in a fixed order into the padded row. Each dest is a
// multiple of its type block size, and the total is a multiple of the block
// sizes of all the types and of 256 (the GPU kernels index the rows in
// quantized-block units)
struct llama_moe_expert_desc {
    uint32_t key; // layer * n_expert + expert
    std::vector<llama_moe_expert_region> regions;
    size_t alloc_bytes; // the padded row size
};

// the expert location index (design section 12). Built from the loader
// metadata only: no weight data is read. The expert axis must be the last
// (slowest) dim of each declared tensor, so each expert is one contiguous
// region per tensor, starting and ending on quantization-block boundaries.
class llama_moe_expert_index {
public:
    // layer_tensors: the routed-expert tensor names of each MoE layer
    // (fused: ffn_gate_up_exps, ffn_down_exps; split: ffn_gate_exps,
    // ffn_up_exps, ffn_down_exps). Returns false when a declared tensor is
    // missing, has no expert axis, or fails the on-disk verification.
    bool build(llama_model_loader & ml, int32_t n_layer, int32_t n_expert,
               const std::vector<std::vector<std::string>> & layer_tensors);

    bool ok() const { return ok_; }

    // key must be < n_layer * n_expert
    const llama_moe_expert_desc * get(uint32_t key) const;
    size_t alloc_bytes(uint32_t key) const;
    size_t max_expert_bytes() const { return max_bytes_; }

private:
    bool ok_ = false;
    size_t max_bytes_ = 0;
    std::vector<llama_moe_expert_desc> desc_;
};

// FNV-1a 64-bit over the buffer: the load-time checksum (section 6, 12)
uint64_t llama_moe_checksum(const void * data, size_t len);
