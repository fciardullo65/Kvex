#include "llama-moe-index.h"

#include "llama-model-loader.h"
#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <numeric>

namespace {
    size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
}

bool llama_moe_expert_index::build(llama_model_loader & ml, int32_t n_layer, int32_t n_expert,
                                   const std::vector<std::vector<std::string>> & layer_tensors) {
    ok_ = false;
    max_bytes_ = 0;
    desc_.assign((size_t) n_layer * n_expert, llama_moe_expert_desc());

    for (int32_t l = 0; l < n_layer; ++l) {
        // per-tensor expert slab stride: the expert axis is the last dim
        std::vector<const llama_model_loader::llama_tensor_weight *> w(layer_tensors[l].size());
        std::vector<size_t> slab(layer_tensors[l].size(), 0);
        for (size_t t = 0; t < layer_tensors[l].size(); ++t) {
            const auto * weight = ml.get_weight(layer_tensors[l][t].c_str());
            if (weight == nullptr || weight->tensor == nullptr) {
                return false;
            }
            const ggml_tensor * meta = weight->tensor;
            // the expert axis: the slowest dim with the expert count; the
            // slab is its full stride (a multiple of the quantization block)
            int dim = -1;
            for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
                if (meta->ne[i] == n_expert) {
                    dim = i;
                    break;
                }
            }
            if (dim < 1) {
                return false; // the expert axis must be a true dim, not dim 0
            }
            w[t] = weight;
            slab[t] = meta->nb[dim];
            // the slabs must tile the tensor exactly: the expert axis is the
            // topmost non-trivial dim
            if ((size_t) n_expert * slab[t] != ggml_nbytes(meta)) {
                return false;
            }
            // each region must lie inside its file
            if (weight->offs + (size_t) n_expert * slab[t] > ml.files[weight->idx]->size()) {
                return false;
            }
        }

        // the dest alignment: the GPU kernels index the region rows in
        // quantized-block units (the byte strides divided by the type block
        // size), so every dest offset and the row stride must be exact
        // multiples of the type block sizes
        size_t align = 256;
        for (size_t t = 0; t < layer_tensors[l].size(); ++t) {
            const size_t ts = ggml_type_size(w[t]->tensor->type);
            if (ts > 1) {
                align = std::lcm(align, ts);
            }
        }

        for (int32_t e = 0; e < n_expert; ++e) {
            const uint32_t key = (uint32_t) (l * n_expert + e);
            llama_moe_expert_desc & d = desc_[key];
            d.key = key;
            d.regions.clear();
            size_t dest = 0;
            for (size_t t = 0; t < layer_tensors[l].size(); ++t) {
                const size_t ts = ggml_type_size(w[t]->tensor->type);
                dest = align_up(dest, ts); // the region base on its own block boundary
                llama_moe_expert_region r;
                r.file_idx = w[t]->idx;
                r.offset   = w[t]->offs + (size_t) e * slab[t];
                r.length   = slab[t];
                r.dest     = dest; // the regions pack in a fixed order
                d.regions.push_back(r);
                dest += slab[t];
            }
            // the guard tail (one align unit past the last region): the MMQ
            // k-loop reads a phantom K past the down section and must hit
            // zero, not the next row's gate
            d.alloc_bytes = align_up(dest, align) + align;
            max_bytes_ = std::max(max_bytes_, d.alloc_bytes);
        }
    }

    ok_ = true;
    return true;
}

const llama_moe_expert_desc * llama_moe_expert_index::get(uint32_t key) const {
    assert(ok_);
    assert(key < desc_.size());
    return &desc_[key];
}

size_t llama_moe_expert_index::alloc_bytes(uint32_t key) const {
    assert(ok_);
    assert(key < desc_.size());
    return desc_[key].alloc_bytes;
}

uint64_t llama_moe_checksum(const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ULL; // FNV-1a 64-bit offset basis
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL; // FNV prime
    }
    return h;
}
