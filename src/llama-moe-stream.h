#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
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
struct llama_moe_stats;

// llama_moe_ram / loader / tier, forward declared
class llama_moe_ram;
class llama_moe_loader;
class llama_moe_tier;
class llama_moe_expert_index;
class llama_moe_predictor;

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

    // leva D (the GPU dispatch): the one-shot setup behind the MOE_GPU_DISPATCH
    // env gate (the per-device maps, the host shadow, the pinned miss list);
    // any failure leaves gpu_dispatch false (the old path, logged)
    void build_gpu_dispatch();
    // leva D: drain the layer's delta queue and apply it to the shadow map.
    // The GPU dispatch on: the deltas update the shadow and set the dirty flag
    // (the H2D happens at the next leva D visit); the gate off: the deltas are
    // discarded (the shadow is unused, the queue stays bounded)
    void apply_deltas(int32_t il);
    // the leva D decode layer: the GPU hit/miss decision (the dispatch kernel)
    // + the event wait. True when the layer was handled; false when the setup
    // failed and the caller falls back to the old path (the partial enqueue is
    // inert, see the body)
    bool run_layer_gpu_dispatch(struct ggml_tensor * moe_out, struct ggml_tensor * selected_experts,
                                struct ggml_tensor * weights, struct ggml_tensor * cur,
                                int32_t il, void * comp_stream);
    // the decode tail of run_layer (the layer ns + the periodic dumps), shared
    // by the old path and the leva D path
    void dbg_layer_end(const std::chrono::steady_clock::time_point & t_start);

    // head 184 predictive prefetch (step 2): the drafter loads when
    // head184.gguf sits next to the model; false = the prediction is off and
    // the capture stays idle
    bool predict_on() const { return predictor != nullptr; }

    // one decode step's capture row, called by the context after the
    // extraction. tap_rows[q] = the router input of the tap layer q for the
    // row (nullptr when absent), stat_rows[l] = the 5 stats of layer l.
    // The forward runs on the worker thread (latest capture wins); the main
    // thread never waits. The training convention: the prediction of step r
    // uses the capture of step r-1 with the ids (r-1, r)
    void predict_capture(const float * const * tap_rows, const float * const * stat_rows,
                         int32_t token);

    // TEMP (expert-stream debug): dump the decode hit histogram and the tier
    // move counters to a file (removed before the final acceptance)
    void dbg_dump(const char * path);

    // TEMP (expert-stream debug): the periodic timing probe (removed before the
    // final acceptance): appends the cumulative decode timing breakdown (the
    // gate cost + the regions) to moe-timing-dump.txt every ~60 s of decode, so
    // the gate cost is visible over time even in a long or killed run. The call
    // site is run_layer (the inference thread, the single writer of the plain
    // counters below), not the tier tick (a cross-thread read would race)
    void dbg_dump_timing();

    // TEMP (expert-stream debug): the periodic 10 s report (removed before the
    // final acceptance): appends one temporal-report line to moe-report-dump.txt
    // every ~10 s of decode: the residency (the VRAM / RAM expert count + the
    // resident share), the decode hit rates (the VRAM / RAM / SSD), the output
    // tokens/s and the fetch load time, all over the last 10 s window. The call
    // site is run_layer (the inference thread, the single writer of the plain
    // counters), like dbg_dump_timing; it needs the tier, so it is gated on it
    void dbg_dump_report();

    // TEMP (expert-stream debug): the context registers an extra census
    // fragment (the KV and the compute graph allocations); the tick thread
    // prints it next to the tick (removed before the final acceptance)
    void dbg_set_census_extra(std::function<std::string()> fn) {
        census_extra_ = std::move(fn);
    }

    // the monitor snapshot: the decode counters, the residency and the move
    // ops. The tier counters are atomic; the stream timing counters are plain
    // (the inference thread writes them), so a concurrent monitor read is
    // informational only
    void get_stats(llama_moe_stats & st) const;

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
    // the cuLaunchHostFunc callback (the MMQ probe: it timestamps the GPU
    // completion of the hit subgraph, the compute stream)
    static void mmq_stamp_host(void * ud);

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

    // head 184 predictive prefetch: the drafter and its async worker. The main
    // thread copies the capture row into the pending slot (latest wins); the
    // worker runs the forward and publishes the top-24 result (step 3 consumes
    // it). The training convention: the job of step r carries the pending
    // capture (step r-1) with the ids (r-1, r)
    std::unique_ptr<llama_moe_predictor> predictor;
    std::thread       pred_thread;
    std::atomic<bool> pred_running{false};
    std::mutex        pred_mu;
    std::condition_variable pred_cv;

    std::vector<float> pred_pending_taps;   // [n_taps * dim_tap]
    std::vector<float> pred_pending_stats;  // [nstats], stat-major q * n_layer + l
    int32_t pred_pending_id = -1;
    bool pred_pending_valid = false;

    std::vector<float> pred_job_taps;       // the job the worker takes
    std::vector<float> pred_job_stats;
    int32_t pred_job_id_prev = -1;
    int32_t pred_job_id_cur  = -1;
    bool pred_job_valid = false;

    std::vector<int32_t> pred_result;       // [gamma][n_layer][topk], the latest
    std::vector<float> pred_margin;         // [gamma * n_layer], the top1-top2 logit margin (the confidence proxy)
    uint64_t pred_result_seq = 0;           // bumped on every publish (pred_mu)
    uint64_t pred_last_seq = 0;             // the seq the tier last pulled (tick thread only)

    std::atomic<uint64_t> dbg_predict_posted{0};
    std::atomic<uint64_t> dbg_predict_done{0};
    std::atomic<uint64_t> dbg_predict_fail{0};

    // the router lookahead predictor (MOE_PREDICT_MODE=lookahead, the Strata
    // RouterLookahead). Training free: the per-layer router matrix (ffn_gate_inp)
    // is copied to the host once; a worker applies W_{L+1} to the layer-L hidden
    // state (the hypothesis h_L ~= h_{L+1}) and top-k's it, to predict the next
    // layer's experts while the current layer runs. No drafter, no graph op.
    std::atomic<bool> lookahead_on{false};
    std::vector<std::vector<float>> la_router; // [layer] host F32 router W, n_embd * n_expert
    std::thread       la_thread;
    std::atomic<bool> la_running{false};
    std::mutex        la_mu;
    std::condition_variable la_cv;
    std::vector<float> la_job_h;          // [n_embd] the layer-L hidden snapshot
    int32_t           la_job_layer = -1;  // the layer whose hidden this is (predict L+1)
    bool              la_job_valid = false;
    std::vector<int32_t> la_top1;         // [n_layer] the latest predicted expert, -1 none
    std::vector<float>   la_conf;         // [n_layer] the top1-top2 logit margin
    uint64_t        la_seq = 0;           // bumped on every worker publish (la_mu)
    uint64_t        la_last_seq = 0;      // the seq the pred_source lambda last pulled

    bool mix_on = false; // the mix policy (MOE_PREDICT_MIX=1): the pred_source
                         // emits a small high-confidence wave, not the full snapshot
    int32_t   mix_period = 1;   // the neural wave loads every mix_period predictions
    uint64_t  mix_emit_cnt = 0; // the neural predictions consumed (under pred_mu)
    int32_t   mix_cap = 4;      // the wave size (MOE_PREDICT_MIX_CAP, default 4)
    float     mix_margin = 0.0f; // the min neural margin to load (MOE_PREDICT_MIX_MARGIN, 0 = off)

    void build_predictor();
    void pred_worker();
    void lookahead_worker();
    void lookahead_tap(int32_t il, const float * h);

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

    // leva D (the GPU dispatch): the per-device residency maps (the full
    // [n_layer * n_expert] layout, the layers of a device index it by the
    // global il), the host shadow (the H2D source) and the pinned miss list
    // (the kernel writes it straight from the device)
    bool gpu_dispatch = false;       // the env gate passed and the setup succeeded
    std::vector<ggml_backend_buffer_ptr> dev_map_buf;
    std::vector<char *> dev_map;
    std::vector<int32_t> shadow_map;
    std::vector<char> map_dirty;
    host_stage<int32_t> miss_host;    // [k] the kernel miss list (-1 = hit)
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
    uint64_t dbg_t_map_ns = 0;      // leva D: the delta drain + the map H2D enqueue
    uint64_t dbg_t_evt_ns = 0;      // leva D: the event record -> wait (the host stall)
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
    // the MMQ probe: the hit subgraph GPU duration. The host callback that fills
    // these runs on a CUDA worker thread (not the inference thread), so they are
    // atomic; every other timing counter above is plain
    std::atomic<uint64_t> dbg_t_mmq_ns{0};  // the cumulative MMQ GPU ns
    std::atomic<uint64_t> dbg_t_mmq_cnt{0}; // the sampled decode layers

    // TEMP: the periodic timing probe state (removed before the final
    // acceptance): the steady_clock deadline of the next moe-timing-dump.txt
    // snapshot (the first one ~60 s after the first decode layer) + the flag
    // that the first snapshot truncated the file
    std::chrono::steady_clock::time_point dbg_next_timing_dump_{};
    bool dbg_timing_wrote_ = false;

    // TEMP: the periodic 10 s report state (removed before the final
    // acceptance): the steady_clock deadline of the next moe-report-dump.txt
    // line + the flag that the first line truncated the file + the first-decode
    // stamp (the t_s axis origin) + the previous-sample cumulative counters and
    // stamp (the window deltas: the hit rates, the tps and the load time are
    // per-window, the residency is the instantaneous point-in-time count)
    std::chrono::steady_clock::time_point dbg_next_report_dump_{};
    bool dbg_report_wrote_ = false;
    bool dbg_report_have_prev_ = false;
    std::chrono::steady_clock::time_point dbg_report_t0_{};
    std::chrono::steady_clock::time_point dbg_report_prev_t{};
    uint64_t dbg_report_prev_layers = 0;
    uint64_t dbg_report_prev_fetch_ns = 0;
    uint64_t dbg_report_prev_pairs = 0;
    uint64_t dbg_report_prev_miss = 0;
    uint64_t dbg_report_prev_ssd = 0;

    // the VRAM budget cache: the driver query + the layer sweep feed the tier
    // reconcile, which runs at the tick rate, so the budget is recomputed at
    // most every 100 ms instead of every layer (single-threaded: run_layer)
    std::chrono::steady_clock::time_point budget_t{};
    bool budget_valid = false;

    // the persistent view context (the layer views)
    struct ggml_context * ctx = nullptr;
};
