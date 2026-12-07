#pragma once

#include "ggml-backend.h"

#include <functional>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct ggml_tensor;

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size);
    ~llama_moe_cache();

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // expert-stream S2: the explicit fill op. handle and n_expert identify the cache and the layer
    // in the op params; fill is the compute handler: it uploads the experts selected by sel and
    // publishes the slot map of layer il to op_dst on the compute stream
    int32_t handle() const;
    int32_t n_expert(int32_t il) const;
    void fill(ggml_tensor * op_dst, const ggml_tensor * sel, int32_t il);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
    int32_t fill_handle = -1;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;

// expert-stream: the shared registration of the GGML_OP_MOE_FILL dispatch. The
// S2 cache and the streaming engine both register their per-instance fill
// function here; the dispatcher is installed as the global ggml handler once
namespace llama_moe_fill {
    // register a fill function, returns the handle to store in the op params
    int32_t  register_fill(std::function<void(ggml_tensor * dst, void * stream)> fn);
    void     unregister_fill(int32_t handle);
    void     install(); // idempotent; registers the dispatcher with ggml
}
