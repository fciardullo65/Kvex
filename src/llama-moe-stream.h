#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

struct llama_model;
struct llama_cparams;
struct ggml_context;

// llama_moe_ram / loader / tier, forward declared
class llama_moe_ram;
class llama_moe_loader;
class llama_moe_tier;
class llama_moe_expert_index;

// the score-driven tiered streaming MoE engine (the tiered design). Owns the
// RAM pool, the SSD loader, the per-layer VRAM regions and the tier manager
// (the single background thread that reconciles the residency toward the
// score-driven target). Step 9: the data and the config are wired; the
// run_layer pipeline lands in step 10.
class llama_moe_stream {
public:
    // constructed at context init when the model has streamed MoE expert weights
    // and cparams.moe_stream is set; throws when the configuration is invalid
    llama_moe_stream(const llama_model & model, const llama_cparams & cparams,
                     const std::vector<ggml_backend_t> & backends,
                     const std::vector<ggml_backend_buffer_type_t> & bufts);
    ~llama_moe_stream();

    llama_moe_stream(const llama_moe_stream &) = delete;
    llama_moe_stream & operator=(const llama_moe_stream &) = delete;

    // true when the engine computes the MoE region of layer il (its routed
    // expert weights are streamed and the layer owns a GPU device)
    bool handles_layer(int32_t il) const;

    // the backend of the device that owns layer il (the fill op is placed
    // there); nullptr when the layer is not handled
    ggml_backend_t backend(int32_t il) const;

    // the handle stored in the fill op params (the dispatch of section 14)
    int32_t handle() const { return fill_handle; }

    // the fill handler: compute the MoE region of layer il and write moe_out;
    // called on the main inference thread with the raw compute stream of the
    // layer's device (the tiered dispatch)
    void run_layer(struct ggml_tensor * moe_out, struct ggml_tensor * selected_experts,
                   struct ggml_tensor * weights, struct ggml_tensor * cur,
                   int32_t il, void * comp_stream);

    // TEMP (expert-stream debug): dump the decode hit histogram and the tier
    // move counters to a file (removed before the final acceptance)
    void dbg_dump(const char * path);

    // TEMP (expert-stream debug): the context registers an extra census
    // fragment (the KV and the compute graph allocations); the tick thread
    // prints it next to the tick (removed before the final acceptance)
    void dbg_set_census_extra(std::function<std::string()> fn) {
        census_extra_ = std::move(fn);
    }

private:
    // the per-layer geometry (the shapes are uniform across the MoE layers of
    // one model, the per-expert size may differ per layer: the mixed
    // quantization models). The inert layers (no streamed experts) keep dev
    // -1 and a zero slab
    struct layer_geom {
        int32_t n_embd = 0;
        int32_t n_ff = 0;
        int32_t n_expert = 0;
        int32_t n_expert_used = 0; // k
        int32_t dev = -1; // the owning device index, -1 when not handled
        ggml_type gate_up_type = GGML_TYPE_COUNT; // the fused gate_up, or the gate (split path)
        ggml_type up_type = GGML_TYPE_COUNT;      // the split path only
        ggml_type down_type = GGML_TYPE_COUNT;
        size_t gate_up_bytes = 0; // the gate_up slab of one expert
        size_t up_bytes = 0;      // the split path only
        size_t down_bytes = 0;    // the down slab of one expert
        size_t gate_off = 0;      // the dest offsets of the slabs in the padded row (the index layout)
        size_t up_off = 0;        // the split path only
        size_t down_off = 0;
        size_t slab_bytes = 0;    // the padded expert row size (a multiple of the type block sizes)
        bool fused = true;        // the gate_up path (one tensor) vs separate
    };

    // the expert views over one layer's region rows (the expert axis is the
    // rows; the split path adds the gate and up views). The data and the
    // buffer are re-pointed when the region base changes (the relocate,
    // step 10)
    struct layer_view {
        ggml_backend_buffer_t buf = nullptr;
        char * base = nullptr;
        int32_t n_rows = 0; // the region row count the views were built for
        struct ggml_tensor * gate_up = nullptr; // the fused gate_up or the gate
        struct ggml_tensor * up = nullptr;      // the split path only
        struct ggml_tensor * down = nullptr;
    };

    // a GPU device with its backend and buffer type (the regions and the
    // fill op live there)
    struct device_info {
        ggml_backend_t             backend;
        ggml_backend_buffer_type_t buft;
    };

    // the per-device scratch of the GPU group: the subgraph intermediates.
    // Sized once for the ubatch bound (n_ubatch); the stable pointers keep
    // the captured CUDA graphs of the subgraphs valid
    struct device_scratch {
        struct ggml_context * ctx = nullptr; // reset on every run_layer
        ggml_backend_buffer_ptr buf;
        size_t size = 0;
        char * base = nullptr;
        // the fixed 256-aligned offsets of the subgraph tensors; the split
        // path uses gu for the gate and up for the up
        size_t off_ids = 0;      // I32  [k, T_max]
        size_t off_gu = 0;       // F32  [2n_ff, k, T_max] (fused) / [n_ff, k, T_max] (split)
        size_t off_up = 0;       // F32  [n_ff, k, T_max] (split)
        size_t off_hidden = 0;   // F32  [n_ff, k, T_max]
        size_t off_experts = 0;  // F32  [n_embd, k, T_max]
        size_t off_weighted = 0; // F32  [n_embd, k, T_max]
        size_t off_adds = 0;     // F32  (k-1) x [n_embd, T_max], the combine chain
        size_t off_contrib = 0;  // F32  [n_embd, T_max], the CPU miss contribution (the H2D for the combine)
        size_t off_w = 0;        // F32  [1, k, T_max], the H2D copy of the router weights
    };

    // the per-device prefill expert buffer (the large-batch prefill, T beyond
    // the S2 cache max_batch): a temp GPU buffer of one layer's experts (the
    // n_expert rows in the slab layout), filled on demand from the RAM tier and
    // reused across the layers. Separate from the VRAM region: no gate, no
    // manager interaction, no relocate
    struct device_prefill {
        ggml_backend_buffer_ptr buf;
        size_t size = 0;
        char * base = nullptr;
    };

    // the tier config seams (the layer -> device mapping, the gate)
    static size_t row_bytes_cb(int32_t il, void * user);
    static int32_t min_rows_cb(int32_t il, void * user);
    static int32_t dev_of_cb(int32_t il, void * user);
    static void * layer_user_cb(int32_t il, void * user);
    // the gate callbacks over the per-layer state (the idle / compute /
    // worker machine; activate waits for the worker op to finish)
    static bool   gate_can_touch(int32_t il, void * user);
    static void   gate_activate(int32_t il, void * user);
    static bool   gate_claim(int32_t il, void * user);
    static void   gate_release(int32_t il, void * user);
    // the cuLaunchHostFunc callback (the gate release, the compute stream)
    static void gate_release_host(void * ud);

    void build_index_and_layers();
    void build_tier();
    void build_scratch();

    // the run_layer helpers (step 10)
    // re-point the layer views (the data, the buffer, the row count) when the
    // region base or the row count changed (the relocate, the on-demand grow)
    void repoint_views(int32_t il);
    // the CPU group: compute the given (rank, token) pairs on the host with
    // the ggml quantized kernels (the CPU backend, the subgraph is rebuilt
    // per expert key), into contrib_host
    void cpu_group(int32_t il, const layer_geom & g, uint32_t T,
                   const std::vector<std::pair<int32_t, int32_t>> & pairs);
    // a host pointer to the expert weights (the pinned RAM slot in the tiered
    // mode, loaded on demand; the transient buffer from the SSD in no_vram)
    char * expert_host(uint32_t key);
    // the transient read (both modes): the expert bytes straight from the
    // SSD (the mmap page cache), no RAM slot and no binding; the large-batch
    // path uses it, so the prefill never grows the pinned pool
    char * expert_transient(uint32_t key);

    const llama_model & model;
    const llama_cparams & cparams;

    std::vector<device_info> gpu_devices; // per device index
    ggml_backend_t backend_cpu = nullptr; // the CPU backend of the CPU group

    // the expert location index, owned by the model
    const llama_moe_expert_index * index = nullptr;
    std::unique_ptr<llama_moe_ram>    ram;
    std::unique_ptr<llama_moe_loader> loader;
    std::unique_ptr<llama_moe_tier>   tier;

    bool no_vram = false; // the no-VRAM mode: the pool and the regions are off
    void * tier_state = nullptr; // the tier transport state (the CUDA state)
    void * staging = nullptr;    // the shared pinned host staging (one full layer)
    size_t staging_bytes = 0;

    // the per-layer gate state: the idle / compute / worker machine that
    // serializes the manager's per-layer ops (the block fill, the reconcile)
    // with the dispatch. The worker claims before a per-layer op and releases
    // after; the compute activates at the dispatch entry and releases on the
    // compute stream (the host callback)
    enum layer_state_t : int32_t { LAYER_IDLE = 0, LAYER_COMPUTE = 1, LAYER_WORKER = 2 };

    std::vector<layer_geom> layer_geoms; // the per-layer geometry, -1 dev for the non-MoE layers
    std::vector<layer_view> layer_views; // per layer (the inert layers keep a null view)
    std::unique_ptr<std::atomic<int32_t>[]> layer_state; // the per-layer gate state (step 10)

    std::vector<device_scratch> scratch;

    // the per-device prefill expert buffers (the large-batch prefill, T beyond
    // the S2 cache max_batch): one layer's experts in the slab layout, filled
    // on demand from the RAM tier and reused across the layers
    std::vector<device_prefill> prefill_bufs;

    // the host staging of the D2H inputs and the CPU group (sized once for T_max):
    // pinned host memory when the driver allows it (the copies become truly
    // async, no driver staging round trip), a plain pageable block otherwise
    template <typename T>
    struct host_stage {
        T * ptr = nullptr;
        bool pinned = false;

        T * data() const { return ptr; }
        T & operator[](size_t i) const { return ptr[i]; }
        T * begin() const { return ptr; }
    };

    template <typename T> void stage_init(host_stage<T> & buf, size_t count);
    template <typename T> void stage_free(host_stage<T> & buf);

    host_stage<float>   cur_host;     // the D2H of cur [n_embd * T]
    host_stage<float>   weights_host; // the D2H of weights [k * T]
    host_stage<int32_t> sel_host;     // the D2H of selected_experts [k * T]
    host_stage<int32_t> ids_host;     // the GPU group ids (the region row; rows 0..k-1 are the per-rank zero rows)
    host_stage<float>   contrib_host; // the CPU miss group contribution [n_embd * T]
    // the host scratch of the CPU group (the ggml subgraph of one expert key,
    // the views over the quantized expert bytes; sized for the max n_ff)
    std::vector<float> cpu_x;      // [n_embd * T_max] the gathered token columns
    std::vector<float> cpu_hgu;    // [2n_ff * T_max] the gate_up output
    std::vector<float> cpu_hup;    // [n_ff * T_max] the up output (the split path)
    std::vector<float> cpu_silu;   // [n_ff * T_max]
    std::vector<float> cpu_hidden; // [n_ff * T_max]
    std::vector<float> cpu_out;    // [n_embd * T_max] the expert output
    // the no_alloc subgraph context of the CPU group (reset per expert key)
    struct ggml_context * cpu_ctx = nullptr;
    // the transient expert buffer of the no-VRAM path [max_expert_bytes]
    char * transient_expert = nullptr;

    // the maximum tokens of one call (cparams.n_ubatch); the scratch and the
    // host staging are sized for it once, the tensor pointers stay stable
    uint32_t T_max = 1;

    // the experts with a persistent load failure: the explicit abort
    std::mutex load_failed_mu;
    std::set<uint32_t> load_failed;

    int32_t fill_handle = -1;

    // the global routed-token counter (the token position)
    uint64_t token_pos = 0;

    // TEMP (expert-stream debug): the per (layer, expert) decode-hit histogram
    // [n_layer * n_expert], written at the dispatch, read by dbg_dump
    std::unique_ptr<std::atomic<uint32_t>[]> dbg_hist;

    // TEMP (expert-stream debug): the memory census (the non-pool overhead
    // attribution): the model buffers per buft, the stream-owned host memory,
    // the transport pinned stats, the context extra (removed before the final
    // acceptance)
    std::string build_mem_census();
    std::function<std::string()> census_extra_;

    // TEMP (expert-stream debug): the per (layer, expert) on-demand SSD load
    // histogram [n_layer * n_expert], written by expert_host (the inference
    // thread), read by dbg_dump: the thrashing diagnosis (a few keys with a
    // high count = the same experts reload from the SSD in a loop)
    std::unique_ptr<std::atomic<uint32_t>[]> dbg_load_hist;

    // TEMP (expert-stream debug): the decode timing breakdown, nanoseconds, the
    // host-side time per decode layer (removed before the final acceptance).
    // Localizes where the decode wall time goes: the tier gate wait, the VRAM
    // budget query, the router D2H sync, the dispatch, the CPU group (split
    // into the RAM/SSD fetch and the ggml compute), and the combine enqueue.
    // Single-threaded (run_layer runs on the inference thread), plain counters
    uint64_t dbg_t_gate_ns = 0;     // tier activate + wait_layer (the worker gate)
    uint64_t dbg_t_gate_act_ns = 0; // the activate wait (the COMPUTE mark)
    uint64_t dbg_t_gate_wait_ns = 0; // the wait_layer wait (the worker's last copy)
    uint64_t dbg_t_budget_ns = 0;   // the free-VRAM budget query + the layer loop
    uint64_t dbg_t_rdsel_ns = 0;    // the selected_experts D2H + the stream drain (the router wait)
    uint64_t dbg_t_sync_ns = 0;     // the router D2H synchronize (the stream drain)
    uint64_t dbg_t_dispatch_ns = 0; // the hit/miss dispatch loop
    uint64_t dbg_t_hit_ns = 0;      // the miss log + the subgraph build + the hit-group enqueue
    uint64_t dbg_t_hit_build_ns = 0; // the hit subgraph rebuild (reset + leaves + H2D + build)
    uint64_t dbg_t_hit_h2d_ns = 0;  // the two H2D copies inside the build (w_dev + ids)
    uint64_t dbg_t_hit_enq_ns = 0;   // the hit-group ggml_backend_graph_compute enqueue
    uint64_t dbg_t_cpu_ns = 0;      // cpu_group total
    uint64_t dbg_t_fetch_ns = 0;    // the expert_host fetch inside cpu_group (RAM/SSD)
    uint64_t dbg_t_matmul_ns = 0;   // the ggml compute inside cpu_group
    uint64_t dbg_t_precomb_ns = 0;  // the contrib H2D + the drain probe + the combine graph build
    uint64_t dbg_t_drain_ns = 0;    // the sync drain probe before the combine (the stream left)
    uint64_t dbg_t_combine_ns = 0;  // the combine graph enqueue
    uint64_t dbg_t_rel_ns = 0;      // the gate_release host-func enqueue (the gap window)
    uint64_t dbg_t_layer_ns = 0;    // the whole run_layer (decode)
    uint64_t dbg_layers = 0;        // the decode layer-visits measured
    uint64_t dbg_ssd_loads = 0;     // the on-demand SSD loads triggered by expert_host
    uint64_t dbg_prefill_d2d = 0;   // the prefill experts served by a D2D region-row copy (no RAM bind)
    uint64_t dbg_miss_pairs = 0;    // the (rank, token) miss pairs in the decode

    // the VRAM budget cache: the driver query + the layer sweep feed the tier
    // reconcile, which runs at the tick rate, so the budget is recomputed at
    // most every 100 ms instead of every layer (single-threaded: run_layer)
    std::chrono::steady_clock::time_point budget_t{};
    bool budget_valid = false;

    // the persistent view context (the layer views)
    struct ggml_context * ctx = nullptr;
};
