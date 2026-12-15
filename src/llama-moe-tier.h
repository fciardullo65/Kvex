#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "llama-moe-loader.h"
#include "llama-moe-ram.h"
#include "llama-moe-score.h"
#include "llama-moe-strata.h"
#include "llama-moe-vram.h"

// The tier manager (the new tiered-streaming design, plan section 2.5). The
// tick thread is the ONLY mutator of the VRAM regions; the RAM pool is
// mutated by the tick (the moves, the eviction) and by the fill thread (the
// SSD -> RAM loads, the pool is internally mutex-guarded). Per tick it
// advances the score and reconciles the current tier state toward the
// score-driven target, skipping the layer that the computation is currently
// running (the per-layer compute gate). The main thread, at dispatch, only
// records the hits, reads the active layer's rows and slots (lock-free, safe
// because the gate forbids the manager from mutating an active layer), loads a
// missing expert SSD -> RAM on demand, and measures the free-VRAM budget.
//
// The device transport (host <-> device, the device buffers) and the per-layer
// compute gate are seams: the engine wires the CUDA path and the compute
// events, the tests wire host mocks. The reconcile (promote / demote / the
// in-place swap, the RAM eviction, the one-shot block fill at the prefill ->
// decode boundary) runs in the tick; the proactive RAM fill is enqueued by the
// tick (score order) and drained by the fill thread (SSD -> RAM, off the tick
// path).
class llama_moe_tier {
public:
    struct config {
        int32_t  n_layer = 0;
        int32_t  n_expert = 0;
        double   tau = 300.0;         // the score decay window, seconds
        int      tick_period_ms = 5;   // the manager tick; the reconcile is
                                       // pure CPU (the SSD fills run on the
                                       // fill thread, off the tick path)
        int      hyst_ticks = 3;       // the hysteresis: ticks on the other side of the cutoff
        double   cooldown_s = 30.0;    // the cooldown since the last move
        // Strata adaptive tier (batch decay alternative to EMA score)
        bool     use_strata = false;   // use Strata counts instead of EMA score
        int      strata_adapt_every = 1;      // windows between adaptations
        double   strata_decay_factor = 0.3;   // count decay per adaptation
        double   strata_min_gain = 1.2;       // minimum gain ratio for a swap
        // the count turnover: on = every strata_decay_period_s every count is
        // multiplied by strata_decay_factor, so the experts no longer accessed
        // fall out of the VRAM top-K faster; off = the exact cumulative hits
        bool     strata_decay = false;
        double   strata_decay_period_s = 2.0; // the turnover period, seconds
        // the divergence move gate: the engine moves only when the GLOBAL
        // weighted divergence reaches this fraction. Divergence (one value,
        // summed over every layer) = the score of the target experts not yet
        // resident (the unserved demand), over the score of the current
        // residents (the served demand). 0 = the gate is off (the per-tick
        // trickle moves every crossing key)
        double   move_divergence_threshold = 0.0;
        int64_t  ram_cap_bytes = 0;    // the RAM tier cap; 0 = no cap
        // the per-tick cap of the proactive RAM fill: the fill queue takes at
        // most this many candidates per tick. 0 = unbounded. The queue size
        // (ram_fill_queue) is the real throttle: the fill thread drains it at
        // the SSD rate, the loader file mutex is held there, not by the tick
        int32_t  ram_fill_per_tick = 16;
        // the fill queue cap: the candidates waiting for the fill thread (the
        // SSD -> RAM loads). The tick enqueues in score order, so the front of
        // the queue is the hottest candidate; a full queue drops the new
        // candidates (the next tick re-offers them). 0 = no cap
        int32_t  ram_fill_queue = 512;
        // the per-tick cap of the predictive prefetch (step 3): the predicted
        // keys enter after the score batch (the queue tail, the low priority),
        // the same filters. 0 = unbounded
        int32_t  ram_fill_pred_per_tick = 8;
        // the hole recovery (the demand-driven compaction): a region is
        // compacted only when it holds at least this many holes (the compaction
        // copies the occupied rows, so a trivial hole set is not worth it);
        // 0 = any hole count. The demand is posted by the region_full promote
        // gate; one layer per device per tick. The value must stay at or below
        // the per-layer hole count the demote churn actually produces (the
        // steady state spreads the holes thin, a high threshold never fires and
        // the starved layers stay blocked behind the region_full gate)
        int32_t  compact_min_holes = 4;
        int64_t  vram_budget_bytes = 0; // the single-device VRAM budget; 0 = unset, set at runtime
        // the free-VRAM headroom kept per device by the block fill (the
        // scratch buffers, the CUDA context, the fragmentation)
        int64_t  vram_headroom_bytes = 256 << 20;
        int32_t  n_dev = 1;            // the device count (the per-device budgets)
        // the layer -> device mapping (the per-device VRAM budget); null =
        // all layers on device 0
        int32_t (*dev_of)(int32_t il, void * user) = nullptr;
        int32_t  grow_rows = 8;        // the on-demand row_alloc grow increment (all layers)
        // the per-layer zero-row count (the router top-k, so each (row, token)
        // id reference stays unique); null = 1
        int32_t (*min_rows)(int32_t il, void * user) = nullptr;
        // the per-layer exact expert size (the row bytes); the caller wires it
        size_t (*row_bytes)(int32_t il, void * user);
        void * geom_user; // the user of row_bytes / min_rows / dev_of
        // the largest expert size (the staging buffer is sized for one full
        // layer of the largest rows)
        size_t max_expert_bytes = 0;
        // the per-layer user pointer, set from the callback into each layer_ctx
        // at init (the engine maps it to the layer's device transport state);
        // a layer with row_bytes() == 0 is inert (no streamed experts)
        void * (*layer_user)(int32_t il, void * user) = nullptr;
        void * layer_user_arg = nullptr;
        // the shared pinned host staging buffer (one full layer of the largest
        // rows); nullptr = allocate the internal buffer (the tests)
        void * staging = nullptr;
        // start the background thread; false for the tests (which call
        // tick_once directly)
        bool background_thread = true;
    };

    // the device transport seam. `lctx` is the per-layer context (the region
    // backend's user); the engine uses it to reach the layer's device. The
    // engine wires the CUDA path (the pinned DMA + the compute-event wait),
    // the tests wire a host mock. All copies are on the background copy
    // stream; the main thread never calls these (only `wait` at dispatch).
    struct transport {
        void * (*dev_alloc)(size_t bytes, void * lctx); // a fresh device buffer, zeroed
        void   (*dev_free)(void * ptr, size_t bytes, void * lctx);
        bool   (*h2d)(void * dst, const void * src, size_t bytes, void * lctx); // host -> device
        bool   (*d2h)(void * dst, const void * src, size_t bytes, void * lctx); // device -> host
        bool   (*wait)(void * lctx); // the copy-stream sync at dispatch
        // the free VRAM of the layer's device, measured in real time before
        // each allocation (the co-tenant moves it); null = no real-time cap
        bool   (*free_bytes)(void * lctx, size_t * out) = nullptr;
    };

    // the per-layer compute gate: a three-state machine (idle / compute /
    // worker) that serializes the manager's per-layer ops with the compute.
    // can_touch is the relocate move gate (the compute is not active; the
    // worker's own claim passes it); activate is the compute-side claim (wait
    // until idle, mark COMPUTE); claim is the worker-side claim (mark WORKER
    // when idle, false = defer); release goes back to IDLE (the worker after
    // its op, the compute after its GPU work). The engine wires the atomics,
    // the tests a fake.
    struct gate {
        bool (*can_touch)(int32_t il, void * user);
        void (*activate)(int32_t il, void * user);
        bool (*claim)(int32_t il, void * user);
        void (*release)(int32_t il, void * user);
        void * user;
    };

    // the per-layer context: carried as the region backend's user and passed
    // to the transport hooks. `user` is set from the config layer_user
    // callback at init (the engine maps it to the layer's device state)
    struct layer_ctx {
        llama_moe_tier * mgr;
        int32_t il;
        void * user;
    };

    // construct the manager bound to the RAM pool and the loader (which the
    // caller owns and outlives the manager); start the background thread in
    // init
    llama_moe_tier(llama_moe_ram & ram, llama_moe_loader & loader);
    ~llama_moe_tier();

    llama_moe_tier(const llama_moe_tier &) = delete;
    llama_moe_tier & operator=(const llama_moe_tier &) = delete;

    bool init(const config & cfg, transport tr, gate gt);
    void stop();

    bool ok() const { return ok_; }

    // the main thread, at dispatch (lock-free reads; safe because the gate
    // forbids the manager from mutating the active layer):
    void record_hit(uint32_t key); // one routed expert

    // the GPU dispatch map delta (leva D): the tier emits one per physical
    // residency change (a realized promote, a demote, a swap, a block fill).
    // op ADD = the key became resident on `row`; op REMOVE = the key left.
    // key is the global key (il * n_expert + expert). The engine drains the
    // per-layer queue at the layer claim to keep the GPU map in sync; the map
    // is a pure function of the physical residency, so a delta is emitted only
    // when the move is realized (never for a planned-but-not-done move).
    enum : uint8_t { DELTA_ADD = 0, DELTA_REMOVE = 1 };
    struct residency_delta {
        uint8_t  op;
        uint32_t key;
        int32_t  row; // the row index (ADD: the new row; REMOVE: the freed row)
    };
    // drain the pending deltas of layer il into out (out is cleared first).
    // The inference thread calls it at the claim; the worker emits under its
    // own claim, the gate serializes the two. Returns the number drained.
    int32_t drain_deltas(int32_t il, std::vector<residency_delta> & out);
    // the on-demand RAM load with eviction (the compute-thread path, expert_host):
    // load `key` SSD -> RAM and, when the pool is at its bound, drop the coldest
    // RAM residents (the lowest score) until the key fits, then retry. The RAM
    // tier is a cache: the dropped copies reload from the SSD on their next hit.
    // The score read is a benign heuristic (the manager is the sole float writer;
    // a stale read only makes the victim choice slightly suboptimal). True when
    // the key ends up bound in RAM
    bool load_on_demand(uint32_t key);
    void set_vram_budget(int64_t bytes); // the measured free VRAM (one device)
    // the per-device VRAM budgets (a layer's rows count against its own
    // device budget)
    void set_vram_budget_dev(const int64_t * per_dev, int32_t n_dev);
    // the dispatch reads for the active layer
    bool    in_vram(int32_t il, uint32_t key) const;
    void *  vram_ptr(int32_t il, uint32_t key) const;
    int32_t vram_row(int32_t il, uint32_t key) const;
    bool    in_ram(uint32_t key) const;
    void *  ram_ptr(uint32_t key) const;
    // the prefill -> decode boundary: signal the block fill and wait for it
    // (plan 2.7). The manager, on its next tick, computes the VRAM set,
    // creates each layer's region rows in one allocation, H2Ds each expert
    // from its pinned RAM slot and frees the slot; on completion the steady
    // state is active (the VRAM reconcile runs; during the prefill only the
    // RAM fill + eviction runs). With the background thread off (the tests)
    // it only posts the flag: the fill runs at the next tick_once
    void request_fill_and_wait();
    bool fill_done() const { return fill_done_.load(std::memory_order_acquire); }

    // the predictive prefetch (step 3): the stream registers the source of the
    // predicted expert keys (the latest prediction, the useful positions). The
    // tick pulls it once per tick and enqueues the keys after the score batch
    // (the fill queue tail, the low priority: the fill thread loads them
    // SSD -> RAM, never VRAM). The source runs on the tick thread and returns
    // empty when there is no new prediction. The conf vector (parallel to the
    // keys) carries the head's top1-top2 logit margin, the confidence proxy the
    // calibration counters bin on (an empty conf skips the binning)
    void set_pred_source(std::function<void(std::vector<uint32_t> &, std::vector<float> &)> fn) {
        pred_source_ = std::move(fn);
    }

    // the VRAM flush: when enough experts accumulate to promote, the main
    // thread blocks and the manager promotes in batch (no gate deferral)
    bool flush_pending() const { return flush_req_.load(std::memory_order_acquire); }
    void wait_flush();

    // the compute-side claim (the main thread, at the dispatch entry): wait
    // for the manager's per-layer op on the layer to finish and mark it
    // COMPUTE. The manager defers the layer's ops while the mark is held; the
    // release is the engine's compute-stream host callback
    void activate(int32_t il);

    // the dispatch-side copy-stream sync (the main thread, after the activate):
    // the manager may have enqueued a copy to this layer's rows just before it
    // released the layer; the region read must see it complete
    bool wait_layer(int32_t il);

    // the layer-done event (the engine's compute-stream host callback, on the
    // CUDA host thread): wakes the manager so the reconcile (the VRAM set + the
    // global divergence) runs on the freshest scores instead of waiting for the
    // tick deadline. No mutex: the callback must not block; a lost wakeup falls
    // back to the tick deadline
    void note_layer_done() {
        layer_events_.fetch_add(1, std::memory_order_release);
        cv_.notify_one();
    }

    // the steady-state flag (set by the block fill); the test seam
    void set_steady(bool on) { steady_.store(on, std::memory_order_release); }
    bool steady() const { return steady_.load(std::memory_order_acquire); }

    // one synchronous tick: advance the score (the decay) and reconcile the
    // current state toward the target. The background thread calls it per tick
    // (when background_thread is on); the tests call it directly with a
    // controlled dt
    void tick_once(double dt);
    void pred_window_update(const std::vector<uint32_t> & pred, const std::vector<float> & conf);

    // accessors for the tests and the slow rebalance (step 5+)
    llama_moe_score & score() { return score_; }
    // the tier counts (the test seam: the CUSTOM counts are the cumulative hits)
    const llama_moe_strata & strata() const { return strata_; }
    llama_moe_ram & ram() { return ram_; }
    moe_vram::region & region(int32_t il) { return *regions_[(size_t) il]; }
    int64_t vram_budget() const; // the sum of the per-device budgets
    // the effective move gate threshold (the startup log, the A/B attribution)
    double move_divergence_threshold() const { return cfg_.move_divergence_threshold; }

    // TEMP (expert-stream debug): the move-op counters since the init, read by
    // the engine's debug dump (removed before the final acceptance)
    void dbg_ops(uint64_t * promote, uint64_t * demote, uint64_t * swap,
                 uint64_t * promote_att, uint64_t * demote_att, uint64_t * swap_att) const {
        *promote     = dbg_promote_.load(std::memory_order_relaxed);
        *demote      = dbg_demote_.load(std::memory_order_relaxed);
        *swap        = dbg_swap_.load(std::memory_order_relaxed);
        *promote_att = dbg_promote_att_.load(std::memory_order_relaxed);
        *demote_att  = dbg_demote_att_.load(std::memory_order_relaxed);
        *swap_att    = dbg_swap_att_.load(std::memory_order_relaxed);
    }

    // TEMP (expert-stream debug): the promote failure reasons (the attempt
    // counter is the sum of these plus the successes) and the tier/RAM/VRAM
    // occupancy snapshot (removed before the final acceptance)
    void dbg_promote_reasons(uint64_t * full, uint64_t * row, uint64_t * noram, uint64_t * h2d) const {
        *full  = dbg_promote_full_.load(std::memory_order_relaxed);
        *row   = dbg_promote_row_.load(std::memory_order_relaxed);
        *noram = dbg_promote_noram_.load(std::memory_order_relaxed);
        *h2d   = dbg_promote_h2d_.load(std::memory_order_relaxed);
    }

    // TEMP (expert-stream debug): the memory census hook - the stream
    // registers the census builder, the tick thread prints it next to the
    // tick (removed before the final acceptance)
    void dbg_set_census_fn(std::function<std::string()> fn) {
        dbg_census_fn_ = std::move(fn);
    }

    struct dbg_snapshot {
        uint64_t promote, demote, swap;
        uint64_t promote_att, demote_att, swap_att;
        uint64_t promote_full, promote_row, promote_noram, promote_h2d;
        uint64_t compact, compact_fail; // the hole recovery (the compaction)
        uint64_t evict_recon, evict_room; // the two RAM eviction paths (the probes)
        uint64_t fill_enq, fill_blocked;  // the proactive fill (the probes)
        uint64_t fill_pred_enq;           // the predictive prefetch (step 3)
        uint64_t pred_offered, pred_hit, pred_expired; // the predictive evaluation: the window keys, the selected ones, the never-selected ones
        uint64_t pred_fill_used, pred_fill_drop; // the predicted fills consumed by a selection / dropped unused
        uint64_t ol_pend, ol_resfail, ol_room, ol_evict_ok; // the on-demand load breakdown
        int64_t  ram_committed, ram_max_committed, ram_avail, ram_additional;
        int64_t  ram_block; // the pool true commit (the block bytes: the slot bytes + the sub-allocation slack)
        int32_t  ram_bound, ram_pending;
        int32_t  vram_used, vram_rows; // the sum over the active layers
        int64_t  dup_tier; // the invariant check: the worst per-tick count of experts in BOTH RAM and VRAM
    };
    dbg_snapshot dbg_snap() const;
    // TEMP: the per-layer VRAM fill (occupied expert rows, total rows) for the
    // active layers, indexed by layer (removed before the final acceptance)
    void dbg_vram_fill(std::vector<int32_t> * used, std::vector<int32_t> * cap) const;

    // TEMP (expert-stream debug): the score-dump path for the offline
    // allocation study (empty = no dump). At stop the tick writes the
    // per-layer score vectors + the geometry (row bytes, min rows, device,
    // current rows) + the per-device budgets + the decode stats to the path
    // (removed before the final acceptance)
    void dbg_set_score_dump_path(const std::string & p) { dbg_score_dump_path_ = p; }

    // TEMP (expert-stream debug): the decode counters printed by the periodic
    // tick. The stream writes them at the dispatch (the inference thread), the
    // tick reads them: pairs = the (layer, rank) selections, miss = the
    // selections the VRAM did not serve, ssd = the on-demand SSD loads of the
    // miss path (miss - ssd = the RAM-served misses)
    struct dbg_decode_stats {
        std::atomic<uint64_t> pairs{0};
        std::atomic<uint64_t> miss{0};
        std::atomic<uint64_t> ssd{0};
    };
    dbg_decode_stats & dbg_decode() { return dbg_decode_stats_; }

    mutable std::atomic<uint64_t> dbg_promote_{0}, dbg_demote_{0}, dbg_swap_{0};
    mutable std::atomic<uint64_t> dbg_promote_att_{0}, dbg_demote_att_{0}, dbg_swap_att_{0};
    // TEMP: the promote failure reasons (region full / row_alloc null / key
    // not in RAM / h2d failed)
    mutable std::atomic<uint64_t> dbg_promote_full_{0}, dbg_promote_row_{0},
        dbg_promote_noram_{0}, dbg_promote_h2d_{0};
    // TEMP: the hole recovery counters (the compaction ok / blocked-or-refused)
    mutable std::atomic<uint64_t> dbg_compact_{0}, dbg_compact_fail_{0};
    // TEMP: the eviction probes, the two RAM-drop paths. evict_recon = the
    // reconcile_ram EVICT drops (the pool > bound safety net; 0 = it never
    // fired, the bound == the pool cap so pool can not exceed it). evict_room
    // = the make_ram_room fallback drops (the demote/swap RAM room: the
    // eviction that fires when the pool is full and a VRAM -> RAM move needs a
    // slot; this is the path that matters when the RAM runs out)
    mutable std::atomic<uint64_t> dbg_evict_recon_{0}, dbg_evict_room_{0};
    // TEMP: the proactive fill probes. fill_enq = the candidates enqueued to
    // the fill queue; fill_blocked = the candidates skipped because pool + cost
    // would exceed the bound (the freeze diagnosis: blocked high and enq ~ 0 =
    // the fill can not grow the pool, the decode loads stay on-demand)
    mutable std::atomic<uint64_t> dbg_fill_enq_{0}, dbg_fill_blocked_{0};
    mutable std::atomic<uint64_t> dbg_fill_pred_enq_{0}; // the predictive prefetch enqueues (step 3)
    // TEMP: the predictive evaluation (step 3): the rolling window of the
    // predicted key sets (the tick thread), the selection stamp per key (the
    // decode threads), the pending predicted fills. offered = the window saw
    // the keys, hit = a selection inside the window, expired = a window key
    // never selected; fill_used/fill_drop = the predicted fill consumed by a
    // selection or dropped by a RAM eviction unused
    std::mutex pred_mu_;
    uint64_t pred_step_ = 0;
    // the calibration bins (phase 1): the head's top1-top2 logit margin binned
    // into PRED_NBINS geometric bins (the thresholds in the .cpp). offered/hit
    // per bin answer "is the head calibrated" (does a bigger margin predict a
    // bigger hit rate); the phase 2 VRAM pre-promote gates on it
    static constexpr int PRED_NBINS = 10;
    std::vector<std::pair<uint64_t, std::vector<std::pair<uint32_t, float>>>> pred_win_;
    std::unordered_map<uint32_t, float> pred_active_; // the active key -> the latest margin
    std::unordered_set<uint32_t> pred_fill_pending_;
    std::unique_ptr<std::atomic<uint32_t>[]> pred_sel_step_;
    size_t pred_sel_step_n_ = 0;
    mutable std::atomic<uint64_t> dbg_pred_offered_{0}, dbg_pred_hit_{0}, dbg_pred_expired_{0},
        dbg_pred_fill_used_{0}, dbg_pred_fill_drop_{0};
    mutable std::atomic<uint64_t> dbg_pred_bin_offered_[PRED_NBINS];
    mutable std::atomic<uint64_t> dbg_pred_bin_hit_[PRED_NBINS];
    // TEMP: the on-demand load breakdown (the expert_host path). olpend = the
    // loads that failed on the key's own pending refs (the drain did not
    // finish); olresf = the reserved-slot load failures (the read error / the
    // pending / the missing desc); olroom = the loads that failed after the
    // drop loop (the eviction could not free the room); olok = the loads that
    // succeeded after at least one eviction drop
    mutable std::atomic<uint64_t> dbg_ol_pend_{0}, dbg_ol_resfail_{0},
        dbg_ol_room_{0}, dbg_ol_evict_ok_{0};
    // TEMP: the residency-invariant check, the worst per-tick count (the scan
    // runs at the end of reconcile, a quiescent point: 0 = no expert ever in
    // two tiers). dbg_dup_now_ is the current tick count (the DBG_TICK series),
    // dbg_dup_max_tick_ the tick of the first worst
    mutable std::atomic<int64_t> dbg_dup_tier_{0};
    mutable std::atomic<int64_t> dbg_dup_now_{0};
    mutable std::atomic<int64_t> dbg_dup_max_tick_{0};
    uint64_t dbg_tick_n_ = 0; // TEMP: the tick count for the periodic log
    dbg_decode_stats dbg_decode_stats_; // TEMP: the decode counters (the stream writes, the tick reads)
    std::function<std::string()> dbg_census_fn_; // TEMP: the memory census builder (the stream registers, the tick prints)
    std::string dbg_score_dump_path_; // TEMP: the score-dump path for the offline allocation study (empty = no dump)
    double dbg_next_dump_t_ = 60.0;   // TEMP: the tier time of the next periodic score dump (the first at t=60 s, then every 60 s)
    bool dbg_dump_wrote_ = false;     // TEMP: the first score dump wrote the file (the later ones append a snapshot block)

private:
    // the region-backend adapters: forward the region hooks to the transport,
    // carrying the per-layer context as the user
    static void * adapt_dev_alloc(size_t bytes, void * lctx);
    static void   adapt_dev_free(void * ptr, size_t bytes, void * lctx);
    static bool   adapt_d2h_staging(void * dst, const void * src, size_t bytes, void * lctx);
    static bool   adapt_h2d_staging(void * dst, const void * src, size_t bytes, void * lctx);
    static bool   adapt_can_relocate(void * lctx);

    void tick_loop();
    void dbg_log_tick(); // TEMP: the periodic occupancy log (stderr)
    void dbg_dump_scores(); // TEMP: the end-of-run score dump (the offline allocation study)
    void do_block_fill();
    void block_fill_layer(int32_t il, const std::vector<uint8_t> & in_set);
    void reconcile();
    void reconcile_layer(int32_t il, const std::vector<uint8_t> & in_set, bool gate_open);
    void reconcile_ram(const std::vector<uint8_t> & in_set);
    // the fill thread: drain the fill queue (the SSD -> RAM loads, the loader
    // file mutex held here, not by the tick)
    void fill_loop();
    // the inline drain (no fill thread: the tests drive tick_once directly)
    void drain_fill_queue();
    std::vector<uint8_t> select_vram_set() const;
    // the device of a layer (the cfg.dev_of mapping, clamped to the device
    // count; the budget indexing matches)
    int32_t dev_of_layer(int32_t il) const;
    // the hole recovery: consume the compaction demands posted by the
    // region_full promote gate (one layer per demanding device per tick)
    void compact_requested();
    int64_t ram_bound_bytes() const;
    // the ranking statistic the VRAM target is built from: the strata count in
    // strata mode, the EMA score otherwise. The reconcile order and the swap
    // guard must read the same statistic as the target (select_vram_set), or
    // the set converges to a mix of the two and the mismatch reads as a miss
    double rank_of(uint32_t key) const;
    bool cross_ok(uint32_t key) const;
    // the move primitives: they return true when the row ACTUALLY moved (the
    // H2D/D2H completed and the residency changed), false when the move deferred
    // (no RAM copy, the device is full, the backend refused). The reconcile
    // counts only the true returns, so the DBG_MOVE trace is the real move rate
    bool do_promote(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set);
    bool do_demote(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set);
    bool do_swap(int32_t il, uint32_t key_in, uint32_t key_out, const std::vector<uint8_t> & in_set);
    // the promote cascade (the I1 fix): the region is full and the device
    // cannot grow it; demote the coldest resident (the incoming expert must
    // be hotter) to open a hole, the promote reuses it (no grow, no raw VRAM
    // needed). False when no colder resident exists or the demote is deferred
    bool make_room(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set);
    // the RAM room for a demote or a swap: the allocate, with the coldest-RAM
    // eviction fallback (the RAM tier is a cache: the eviction discards the
    // coldest copies, they reload from the SSD on the next hit; the VRAM
    // targets keep theirs). Nullptr when the eviction cannot free the room
    void * make_ram_room(size_t sz, const std::vector<uint8_t> & in_set);
    void mark_move(uint32_t key);
    // emit one residency delta into the per-layer queue (the worker thread,
    // under the layer claim; the engine drains it at its own claim)
    void emit_delta(int32_t il, uint8_t op, uint32_t key, int32_t row);
    // the worker-side layer claim (the per-layer op runs under it) and the
    // release back to IDLE (every exit path; a missed release would keep the
    // layer claimed and spin the compute's activate)
    bool claim_layer(int32_t il);
    void release_layer(int32_t il);

    config cfg_;
    llama_moe_ram & ram_;
    llama_moe_loader & loader_;
    transport tr_;
    gate gate_;
    std::vector<std::unique_ptr<moe_vram::region>> regions_;
    std::vector<layer_ctx> lctx_;
    std::vector<char> staging_; // the shared pinned host staging (one full layer)

    llama_moe_score score_;
    llama_moe_strata strata_;  // the count store (the CUSTOM ranking)
    bool strata_enabled_ = false;  // use Strata counts instead of EMA score
    double next_decay_t_ = 0.0;    // the tier time of the next count turnover
    bool ok_ = false;

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> running_{ false };
    // the per-device VRAM budgets (the main thread writes, the tick reads)
    std::vector<int64_t> vram_budget_;
    mutable std::mutex budget_mu_;
    std::atomic<bool> steady_{ false }; // the steady state (after the block fill)
    std::atomic<bool> fill_req_{ false };  // the main thread's fill request
    std::atomic<bool> fill_done_{ false }; // the one-shot fill is complete
    std::atomic<uint64_t> layer_events_{ 0 }; // the layer-done events waiting for a tick
    // the async RAM fill: the tick enqueues the candidates (score order), the
    // fill thread loads them SSD -> RAM, off the tick path. in_fill_ dedups
    // the queue (one entry per key; cleared at the pop, a failed load retries
    // at the next tick). Both guarded by fill_mu_
    std::thread fill_thread_;
    std::mutex fill_mu_;
    std::condition_variable fill_cv_;
    std::vector<uint32_t> fill_q_;
    std::vector<uint8_t> in_fill_;
    std::function<void(std::vector<uint32_t> &, std::vector<float> &)> pred_source_; // the predictive prefetch source (the stream registers it, the tick pulls it; the conf vector is the top1-top2 margin, parallel to the keys)
    // the compaction demand: the bitmask of the devices whose promotes hit
    // the region_full gate (the reconcile compacts their holey regions)
    std::atomic<int64_t> compact_req_mask_{ 0 };
    // the VRAM flush: when the pending promotes exceed the threshold, the main
    // thread blocks and the manager promotes in batch (no gate deferral)
    std::atomic<bool> flush_req_{ false };
    std::atomic<bool> flush_done_{ true };

    // the hysteresis (plan 2.8): per-key consecutive ticks on the crossing
    // side, the last move time, and the manager clock (seconds since start)
    std::vector<int> pend_;
    std::vector<double> last_move_;
    double t_ = 0.0;
    // the global divergence log: the wall time of the last logged sample (the
    // 5-second cadence), -1e9 = never logged. Single writer: the manager tick
    double div_logged_t_ = -1e9;

    // the per-layer GPU map delta queues (leva D): the worker emits (do_promote
    // / do_demote / do_swap / block fill, under the layer claim), the inference
    // thread drains at its claim. The gate serializes the producer and the
    // consumer per layer; the mutex only guards the queue structure.
    struct delta_queue {
        std::mutex mu;
        std::vector<residency_delta> q;
    };
    std::vector<std::unique_ptr<delta_queue>> deltas_;
};
