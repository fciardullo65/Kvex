#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "llama-moe-loader.h"
#include "llama-moe-ram.h"
#include "llama-moe-score.h"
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
        int      tick_period_ms = 25;  // the manager tick; the reconcile is
                                       // pure CPU (the SSD fills run on the
                                       // fill thread, off the tick path)
        int      hyst_ticks = 3;       // the hysteresis: ticks on the other side of the cutoff
        double   cooldown_s = 30.0;    // the cooldown since the last move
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

    // the compute-side claim (the main thread, at the dispatch entry): wait
    // for the manager's per-layer op on the layer to finish and mark it
    // COMPUTE. The manager defers the layer's ops while the mark is held; the
    // release is the engine's compute-stream host callback
    void activate(int32_t il);

    // the dispatch-side copy-stream sync (the main thread, after the activate):
    // the manager may have enqueued a copy to this layer's rows just before it
    // released the layer; the region read must see it complete
    bool wait_layer(int32_t il);

    // the steady-state flag (set by the block fill); the test seam
    void set_steady(bool on) { steady_.store(on, std::memory_order_release); }
    bool steady() const { return steady_.load(std::memory_order_acquire); }

    // one synchronous tick: advance the score (the decay) and reconcile the
    // current state toward the target. The background thread calls it per tick
    // (when background_thread is on); the tests call it directly with a
    // controlled dt
    void tick_once(double dt);

    // accessors for the tests and the slow rebalance (step 5+)
    llama_moe_score & score() { return score_; }
    llama_moe_ram & ram() { return ram_; }
    moe_vram::region & region(int32_t il) { return *regions_[(size_t) il]; }
    int64_t vram_budget() const; // the sum of the per-device budgets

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
    void do_block_fill();
    void block_fill_layer(int32_t il, const std::vector<uint8_t> & in_set);
    void reconcile();
    void reconcile_layer(int32_t il, const std::vector<uint8_t> & in_set);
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
    bool cross_ok(uint32_t key) const;
    void do_promote(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set);
    void do_demote(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set);
    void do_swap(int32_t il, uint32_t key_in, uint32_t key_out, const std::vector<uint8_t> & in_set);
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
    // the async RAM fill: the tick enqueues the candidates (score order), the
    // fill thread loads them SSD -> RAM, off the tick path. in_fill_ dedups
    // the queue (one entry per key; cleared at the pop, a failed load retries
    // at the next tick). Both guarded by fill_mu_
    std::thread fill_thread_;
    std::mutex fill_mu_;
    std::condition_variable fill_cv_;
    std::vector<uint32_t> fill_q_;
    std::vector<uint8_t> in_fill_;
    // the compaction demand: the bitmask of the devices whose promotes hit
    // the region_full gate (the reconcile compacts their holey regions)
    std::atomic<int64_t> compact_req_mask_{ 0 };

    // the hysteresis (plan 2.8): per-key consecutive ticks on the crossing
    // side, the last move time, and the manager clock (seconds since start)
    std::vector<int> pend_;
    std::vector<double> last_move_;
    double t_ = 0.0;
};
