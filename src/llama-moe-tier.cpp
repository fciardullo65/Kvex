#include "llama-moe-tier.h"

#include <algorithm>
#include <chrono>
#include <cmath>    // std::fabs in the global divergence change gate
#include <cstdio> // TEMP: the periodic debug log (removed before acceptance)
#include <cstdlib> // TEMP: _fullpath in the score dump (removed before acceptance)
#include <string> // TEMP: the per-device free VRAM in the debug log

#if defined(_WIN32)
// TEMP (expert-stream debug): the per-process memory in the tick (the non-pool
// overhead diagnosis: working set = the physical RAM the process holds, private
// = the pool + the CUDA context + the staging + the heap; working set - private
// = the mmap-ed model pages). Removed before the final acceptance.
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX // the windows min/max macros would break std::min/max below
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <psapi.h>
#endif

namespace {
    const size_t ALIGN = 256;
    size_t align256(size_t v) { return (v + (ALIGN - 1)) & ~(ALIGN - 1); }

    // the calibration bin of a top1-top2 logit margin (phase 1): geometric
    // bins spanning 0.1..32 (the raw logit scale is unknown, the bins are wide
    // so the offered distribution is visible even if the scale is off). Returns
    // [0, PRED_NBINS-1]; a non-positive margin (should not happen, topk_of is
    // descending) lands in bin 0
    int pred_margin_bin(float margin) {
        static constexpr float thr[llama_moe_tier::PRED_NBINS - 1] = {
            0.1f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f
        };
        if (!(margin > 0.0f)) {
            return 0;
        }
        int b = 0;
        while (b < (int) (sizeof(thr) / sizeof(thr[0])) && margin >= thr[b]) {
            ++b;
        }
        return b;
    }

#if defined(_WIN32)
    void proc_mem(size_t * working_set, size_t * private_bytes) {
        PROCESS_MEMORY_COUNTERS_EX pmc = {};
        pmc.cb = sizeof(pmc);
        if (GetProcessMemoryInfo(GetCurrentProcess(),
                (PROCESS_MEMORY_COUNTERS *) &pmc, sizeof(pmc))) {
            *working_set   = pmc.WorkingSetSize;
            *private_bytes = pmc.PrivateUsage;
        } else {
            *working_set   = 0;
            *private_bytes = 0;
        }
    }
    // TEMP (expert-stream debug): the system-wide memory pressure - the
    // available physical RAM and the commit total / limit (the pagefile is the
    // commit over the physical RAM; the thrash diagnosis)
    void sys_mem(size_t * phys_avail, size_t * commit_total, size_t * commit_limit) {
        *phys_avail = 0; *commit_total = 0; *commit_limit = 0;
        SIZE_T page = 4096;
        SYSTEM_INFO si = {};
        GetNativeSystemInfo(&si);
        if (si.dwPageSize > 0) {
            page = si.dwPageSize;
        }
        PERFORMANCE_INFORMATION pi = {};
        pi.cb = sizeof(pi);
        if (GetPerformanceInfo(&pi, sizeof(pi))) {
            *phys_avail   = (size_t) pi.PhysicalAvailable * page;
            *commit_total = (size_t) pi.CommitTotal * page;
            *commit_limit = (size_t) pi.CommitLimit * page;
        }
    }
#else
    void proc_mem(size_t * working_set, size_t * private_bytes) {
        *working_set   = 0;
        *private_bytes = 0;
    }
    void sys_mem(size_t * phys_avail, size_t * commit_total, size_t * commit_limit) {
        *phys_avail = 0; *commit_total = 0; *commit_limit = 0;
    }
#endif
}

// the region-backend adapters: forward the region hooks to the transport,
// carrying the per-layer context as the user
void * llama_moe_tier::adapt_dev_alloc(size_t bytes, void * lctx) {
    layer_ctx * c = (layer_ctx *) lctx;
    return c->mgr->tr_.dev_alloc ? c->mgr->tr_.dev_alloc(bytes, lctx) : nullptr;
}
void llama_moe_tier::adapt_dev_free(void * ptr, size_t bytes, void * lctx) {
    layer_ctx * c = (layer_ctx *) lctx;
    if (c->mgr->tr_.dev_free) {
        c->mgr->tr_.dev_free(ptr, bytes, lctx);
    }
}
bool llama_moe_tier::adapt_d2h_staging(void * dst, const void * src, size_t bytes, void * lctx) {
    layer_ctx * c = (layer_ctx *) lctx;
    return c->mgr->tr_.d2h ? c->mgr->tr_.d2h(dst, src, bytes, lctx) : false;
}
bool llama_moe_tier::adapt_h2d_staging(void * dst, const void * src, size_t bytes, void * lctx) {
    layer_ctx * c = (layer_ctx *) lctx;
    return c->mgr->tr_.h2d ? c->mgr->tr_.h2d(dst, src, bytes, lctx) : false;
}
bool llama_moe_tier::adapt_can_relocate(void * lctx) {
    layer_ctx * c = (layer_ctx *) lctx;
    return c->mgr->gate_.can_touch ? c->mgr->gate_.can_touch(c->il, c->mgr->gate_.user) : true;
}

llama_moe_tier::llama_moe_tier(llama_moe_ram & ram, llama_moe_loader & loader)
    : ram_(ram), loader_(loader) {
}

bool llama_moe_tier::init(const config & cfg, transport tr, gate gt) {
    if (cfg.n_layer < 1 || cfg.n_expert < 1 || cfg.row_bytes == nullptr) {
        return false;
    }
    cfg_ = cfg;
    tr_ = tr;
    gate_ = gt;

    lctx_.resize((size_t) cfg.n_layer);
    for (int32_t il = 0; il < cfg.n_layer; ++il) {
        lctx_[(size_t) il] = { this, il,
                                cfg.layer_user != nullptr ? cfg.layer_user(il, cfg.layer_user_arg) : nullptr };
    }

    // the shared staging buffer: the engine-allocated pinned buffer, or the
    // internal vector (the tests); one full layer of the largest rows (the
    // per-rank zero rows + the expert rows)
    char * staging_base = nullptr;
    if (cfg.staging == nullptr) {
        int32_t max_min_rows = 1;
        for (int32_t il = 0; il < cfg.n_layer; ++il) {
            if (cfg.row_bytes(il, cfg.geom_user) == 0) {
                continue; // an inert layer
            }
            if (cfg.min_rows != nullptr) {
                max_min_rows = std::max(max_min_rows, cfg.min_rows(il, cfg.geom_user));
            }
        }
        const size_t max_stride = align256(cfg.max_expert_bytes > 0 ? cfg.max_expert_bytes : 1);
        staging_.assign((size_t)(cfg.n_expert + max_min_rows) * max_stride, 0);
        staging_base = staging_.data();
    } else {
        staging_base = (char *) cfg.staging;
    }

    // the per-layer regions: the per-rank zero rows each (the standing VRAM
    // minimum); a layer with no row size (no streamed experts) is inert
    regions_.resize((size_t) cfg.n_layer);
    for (int32_t il = 0; il < cfg.n_layer; ++il) {
        const size_t rb = cfg.row_bytes(il, cfg.geom_user);
        if (rb == 0) {
            continue;
        }
        const int32_t min_rows = cfg.min_rows != nullptr ? std::max(cfg.min_rows(il, cfg.geom_user), 1) : 1;
        moe_vram::backend be = {
            adapt_dev_alloc, adapt_dev_free, adapt_d2h_staging, adapt_h2d_staging,
            staging_base, adapt_can_relocate, &lctx_[(size_t) il],
        };
        regions_[(size_t) il] = std::make_unique<moe_vram::region>();
        if (!regions_[(size_t) il]->init(il, rb, cfg.grow_rows, min_rows, be)) {
            for (auto & r : regions_) {
                if (r) {
                    r->release();
                }
            }
            return false;
        }
    }

    // the predictive evaluation (step 3): the selection stamp per key
    pred_sel_step_n_ = (size_t) cfg.n_layer * cfg.n_expert;
    pred_sel_step_.reset(new std::atomic<uint32_t>[pred_sel_step_n_]);
    for (size_t i = 0; i < pred_sel_step_n_; ++i) {
        pred_sel_step_[i].store(0, std::memory_order_relaxed);
    }
    // the calibration bins (phase 1)
    for (int i = 0; i < PRED_NBINS; ++i) {
        dbg_pred_bin_offered_[i].store(0, std::memory_order_relaxed);
        dbg_pred_bin_hit_[i].store(0, std::memory_order_relaxed);
    }

    llama_moe_score::config scfg = { cfg.n_layer, cfg.n_expert, cfg.tau };
    if (!score_.init(scfg)) {
        for (auto & r : regions_) {
            r->release();
        }
        return false;
    }

    // Strata adaptive tier: initialize if enabled (config flag, default off)
    if (cfg.use_strata) {
        llama_moe_strata::config stcfg = {
            cfg.n_layer, cfg.n_expert,
            cfg.strata_adapt_every, cfg.strata_decay_factor, cfg.strata_min_gain
        };
        if (!strata_.init(stcfg)) {
            for (auto & r : regions_) {
                r->release();
            }
            return false;
        }
        strata_enabled_ = true;
    }
    next_decay_t_ = cfg_.strata_decay_period_s; // the first turnover is after one period

    const size_t n = (size_t) cfg.n_layer * (size_t) cfg.n_expert;
    pend_.assign(n, 0);
    last_move_.assign(n, -1e300); // the cooldown always passes on the first move
    in_fill_.assign(n, 0);
    deltas_.resize((size_t) cfg.n_layer); // the GPU map delta queues (leva D)
    for (auto & d : deltas_) {
        d = std::make_unique<delta_queue>();
    }

    vram_budget_.assign((size_t) std::max(cfg.n_dev, 1), 0);
    if (vram_budget_.size() == 1) {
        vram_budget_[0] = cfg.vram_budget_bytes;
    }
    ok_ = true;
    if (cfg.background_thread) {
        running_.store(true, std::memory_order_release);
        thread_ = std::thread([this] { tick_loop(); });
        fill_thread_ = std::thread([this] { fill_loop(); });
    }
    return true;
}

void llama_moe_tier::stop() {
    if (running_.exchange(false, std::memory_order_acq_rel)) {
        cv_.notify_all();
        {
            std::lock_guard<std::mutex> fl(fill_mu_);
            fill_cv_.notify_all();
        }
        if (thread_.joinable()) {
            thread_.join();
        }
        if (fill_thread_.joinable()) {
            fill_thread_.join();
        }
    }
    // TEMP: the end-of-run score dump (the offline allocation study). The tick
    // threads are joined (the scores are stable); the regions are still alive
    // (the n_rows / n_used read below), so dump before the release
    dbg_dump_scores();
    for (auto & r : regions_) {
        if (r) {
            r->release();
        }
    }
}

llama_moe_tier::~llama_moe_tier() {
    stop();
}

void llama_moe_tier::tick_loop() {
    const auto period = std::chrono::milliseconds(cfg_.tick_period_ms);
    auto last = std::chrono::steady_clock::now();
    auto next = last + period;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            // wake early on a layer-done event (the reconcile runs on the
            // freshest scores) or on a pending fill request (the one-shot
            // block fill must not wait for the tick deadline; the request is
            // one-shot, so the predicate is false again once the fill is done),
            // or on the shutdown
            cv_.wait_until(lock, next, [this] {
                return !running_.load(std::memory_order_acquire) ||
                       layer_events_.load(std::memory_order_acquire) > 0 ||
                       (fill_req_.load(std::memory_order_acquire) &&
                        !fill_done_.load(std::memory_order_acquire));
            });
        }
        if (!running_.load(std::memory_order_acquire)) {
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last).count();
        last = now;
        // the deadline stays one period past the last tick: the early wakes
        // (the layer events) must not push it away, else the fallback timer
        // would drift and the requests waiting on a tick would stall
        next = last + period;
        tick_once(dt);
    }
}

void llama_moe_tier::tick_once(double dt) {
    // consume the layer-done events (the hits they carry fold in below); the
    // events that arrive during the tick stay pending and wake the next one
    layer_events_.store(0, std::memory_order_relaxed);
    t_ += dt;
    score_.advance(dt);
    // Strata: accumulate hits every tick; the count turnover (strata_decay on)
    // multiplies every count by strata_decay_factor every strata_decay_period_s,
    // so the experts no longer accessed fall out of the VRAM top-K faster
    if (strata_enabled_) {
        strata_.advance();
        if (cfg_.strata_decay && t_ >= next_decay_t_) {
            strata_.decay();
            next_decay_t_ = t_ + cfg_.strata_decay_period_s;
        }
    }
    // the one-shot block fill at the prefill -> decode boundary (plan 2.7):
    // the main thread posted the request, the manager runs the fill, then the
    // steady state is active
    if (!fill_done_.load(std::memory_order_acquire) && fill_req_.load(std::memory_order_acquire)) {
        do_block_fill();
        steady_.store(true, std::memory_order_release);
        fill_done_.store(true, std::memory_order_release);
        cv_.notify_all(); // release the waiting main thread
    }
    reconcile();
    // the VRAM flush: when requested, the main thread is blocked (or about to
    // block). Run another reconcile pass to promote the pending experts (the
    // gate is free for the idle layers). Then release the main thread
    if (flush_req_.load(std::memory_order_acquire)) {
        // the force pass: the main thread is blocked, so claim_layer succeeds
        // for the idle layers. Run reconcile again to promote what we can
        const std::vector<uint8_t> in_set2 = steady_.load(std::memory_order_acquire)
            ? select_vram_set() : std::vector<uint8_t>();
        if (!in_set2.empty()) {
            for (int32_t il = 0; il < cfg_.n_layer; ++il) {
                if (regions_[(size_t) il] == nullptr) {
                    continue;
                }
                if (!claim_layer(il)) {
                    continue; // the layer is still compute-active
                }
                // the force pass moves freely: it runs only when the divergence
                // gate is off (the flush trigger is gated on threshold <= 0)
                reconcile_layer(il, in_set2, true);
                release_layer(il);
            }
        }
        flush_done_.store(true, std::memory_order_release);
        flush_req_.store(false, std::memory_order_release);
        cv_.notify_all(); // release the waiting main thread
    }
    // TEMP (expert-stream debug): the periodic score dump for the offline
    // allocation study (removed before the final acceptance). The dump in
    // stop() depends on the full destructor chain running, which a hung or
    // double-CTRL+C shutdown skips; dumping every ~60 s of tier time keeps
    // the file present regardless of how the process exits. Inside
    // tick_once (not the loop) so the tier tests can drive it.
    if (t_ >= dbg_next_dump_t_) {
        dbg_dump_scores();
        dbg_next_dump_t_ = t_ + 60.0;
    }
}

void llama_moe_tier::do_block_fill() {
    // per layer: create the VRAM set rows in a single allocation (the reserve)
    // and copy the experts from the pool. A set member without a RAM copy
    // (evicted during the prefill) is skipped; the steady reconcile promotes
    // it after its next on-demand load. A compute-active or refused layer is
    // deferred to the reconcile
    const std::vector<uint8_t> in_set = select_vram_set();
    for (int32_t il = 0; il < cfg_.n_layer; ++il) {
        if (regions_[(size_t) il] == nullptr) {
            continue; // an inert layer
        }
        block_fill_layer(il, in_set);
    }
}

void llama_moe_tier::block_fill_layer(int32_t il, const std::vector<uint8_t> & in_set) {
    // the WORKER claim wraps the whole per-layer body (the reserve relocate
    // and the per-expert H2D): the compute must not read the region rows
    // mid-move. Released on every exit path
    if (!claim_layer(il)) {
        return; // the compute is active: the layer fills on the next tick
    }
    moe_vram::region & reg = *regions_[(size_t) il];
    std::vector<uint32_t> layer_keys;
    for (int32_t e = 0; e < cfg_.n_expert; ++e) {
        const uint32_t key = (uint32_t) il * (uint32_t) cfg_.n_expert + (uint32_t) e;
        if (in_set[(size_t) key] != 0 && reg.row_of(key) == 0 && loader_.in_ram(key)) {
            layer_keys.push_back(key);
        }
    }
    // the real-time cap: the budget is a target, the device must not OOM.
    // Measure the free VRAM of the layer's device now (the model load and
    // the co-tenant move it) and keep only as many rows as fit, minus the
    // per-device headroom. The cut keeps the top-score keys. 0 rows is a
    // deferral, no data loss: the keys stay in the RAM tier, the steady
    // promote retries
    if (tr_.free_bytes != nullptr) {
        size_t free_now = 0;
        if (tr_.free_bytes(&lctx_[(size_t) il], &free_now)) {
            const int64_t row = (int64_t) cfg_.row_bytes(il, cfg_.geom_user);
            const int64_t avail = (int64_t) free_now - cfg_.vram_headroom_bytes;
            if (row <= 0 || avail <= 0) {
                layer_keys.clear();
            } else if ((int64_t) layer_keys.size() > avail / row) {
                std::sort(layer_keys.begin(), layer_keys.end(), [this](uint32_t a, uint32_t b) {
                    const double sa = rank_of(a);
                    const double sb = rank_of(b);
                    return sa > sb || (sa == sb && a < b);
                });
                layer_keys.resize((size_t) (avail / row));
            }
        }
    }
    if (layer_keys.empty()) {
        release_layer(il);
        return;
    }
    if (!reg.reserve(reg.min_rows() + (int32_t) layer_keys.size())) {
        release_layer(il); // the backend refused
        return;
    }
    for (uint32_t key : layer_keys) {
        void * row = reg.row_alloc(key);
        if (row == nullptr) {
            continue;
        }
        const size_t sz = cfg_.row_bytes(il, cfg_.geom_user);
        void * rptr = loader_.ram_ptr(key);
        if (rptr == nullptr || !tr_.h2d(row, rptr, sz, &lctx_[(size_t) il])) {
            reg.row_free(key);
            continue;
        }
        wait_layer(il); // the async copy still reads the slot
        loader_.drop(key); // the pool slot returns to the free list
        mark_move(key);
        emit_delta(il, DELTA_ADD, key, reg.row_of(key)); // the GPU map: resident now
    }
    release_layer(il);
}

std::vector<uint8_t> llama_moe_tier::select_vram_set() const {
    const int32_t n_expert = cfg_.n_expert;
    const int32_t n_layer  = cfg_.n_layer;
    const size_t n = (size_t) n_layer * (size_t) n_expert;
    std::vector<uint8_t> in_set(n, 0);
    // the per-device budgets (a layer's rows count against its own device)
    std::vector<int64_t> budget;
    {
        std::lock_guard<std::mutex> lock(budget_mu_);
        budget = vram_budget_;
    }
    int64_t total = 0;
    for (const int64_t b : budget) {
        total += b;
    }
    if (total <= 0) {
        return in_set; // no budget: nothing in VRAM
    }
    // the device of a layer (the clamp matches the budget indexing)
    auto dev_of = [&](int32_t il) -> int32_t {
        int32_t dev = cfg_.dev_of != nullptr ? cfg_.dev_of(il, cfg_.geom_user) : 0;
        if (dev < 0) {
            dev = 0;
        }
        if (dev >= (int32_t) budget.size()) {
            dev = (int32_t) budget.size() - 1;
        }
        return dev;
    };
    // the fair share (plan 3.1): each live layer gets an equal slice of its
    // device budget; the global greedy starved the low-score layers even with
    // the VRAM free. The division remainder stays unused (the simple baseline)
    std::vector<int32_t> n_live(budget.size(), 0);
    for (int32_t il = 0; il < n_layer; ++il) {
        if ((int64_t) cfg_.row_bytes(il, cfg_.geom_user) > 0) {
            n_live[(size_t) dev_of(il)] += 1;
        }
    }
    // per layer: the top-score experts under the layer's slice (the tie by the
    // key, for determinism); the rows are uniform within a layer, so the byte
    // cap is the row cap
    std::vector<uint32_t> keys((size_t) n_expert);
    for (int32_t il = 0; il < n_layer; ++il) {
        const int64_t cost = (int64_t) cfg_.row_bytes(il, cfg_.geom_user);
        if (cost <= 0) {
            continue; // an inert layer
        }
        int64_t slice = budget[(size_t) dev_of(il)] / n_live[(size_t) dev_of(il)];
        if (slice < cost) {
            continue; // the slice does not hold a single row
        }
        for (int32_t e = 0; e < n_expert; ++e) {
            keys[(size_t) e] = (uint32_t) il * (uint32_t) n_expert + (uint32_t) e;
        }
        std::sort(keys.begin(), keys.end(), [this](uint32_t a, uint32_t b) {
            // the rank statistic: the counts (CUSTOM/strata) or the EMA score
            const double sa = strata_enabled_ ? strata_.count_of(a) : score_.score_of(a);
            const double sb = strata_enabled_ ? strata_.count_of(b) : score_.score_of(b);
            return sa > sb || (sa == sb && a < b);
        });
        int64_t used = 0;
        for (uint32_t key : keys) {
            if (used + cost > slice) {
                break; // uniform rows: once one does not fit, none fits
            }
            in_set[key] = 1;
            used += cost;
        }
    }
    return in_set;
}

double llama_moe_tier::rank_of(uint32_t key) const {
    return strata_enabled_ ? strata_.count_of(key) : score_.score_of(key);
}

bool llama_moe_tier::cross_ok(uint32_t key) const {
    // Strata: skip hysteresis and cooldown (faster adaptation)
    if (strata_enabled_) {
        return true;
    }
    if (pend_[(size_t) key] < cfg_.hyst_ticks) {
        return false;
    }
    if ((t_ - last_move_[(size_t) key]) < cfg_.cooldown_s) {
        return false;
    }
    return true;
}

void llama_moe_tier::mark_move(uint32_t key) {
    pend_[(size_t) key] = 0;
    last_move_[(size_t) key] = t_;
}

int32_t llama_moe_tier::dev_of_layer(int32_t il) const {
    int32_t dev = cfg_.dev_of != nullptr ? cfg_.dev_of(il, cfg_.geom_user) : 0;
    if (dev < 0 || cfg_.n_dev < 1) {
        dev = 0;
    }
    if (dev >= cfg_.n_dev) {
        dev = cfg_.n_dev - 1;
    }
    if (dev > 63) {
        dev = 63; // the demand mask is a 64-bit bitmap
    }
    return dev;
}

// the hole recovery (the demand-driven compaction): a promote hit the
// region_full gate (a layer wants to grow, the device is short of the raw
// VRAM), while the other regions hold committed-but-empty rows (the holes
// from the demote churn: the trim recovers only the tail, never called). For
// each demanding device, compact the region with the most holes (>= the
// configured minimum): the occupied rows move down, the tail returns to the
// backend, and the next grow of the starved layer sees the freed VRAM. One
// layer per device per tick (the copy cost stays bounded); the demand
// re-posts while the starvation lasts (the region_full gate fires again)
void llama_moe_tier::compact_requested() {
    const int64_t mask = compact_req_mask_.exchange(0, std::memory_order_acq_rel);
    if (mask == 0) {
        return;
    }
    const int32_t n_dev = cfg_.n_dev < 64 ? cfg_.n_dev : 64;
    for (int32_t d = 0; d < n_dev; ++d) {
        if ((mask & ((int64_t) 1 << d)) == 0) {
            continue; // no demand on this device
        }
        int32_t best = -1;
        int32_t best_holes = cfg_.compact_min_holes - 1; // the first candidate
        for (int32_t il = 0; il < cfg_.n_layer; ++il) {
            if (regions_[(size_t) il] == nullptr || dev_of_layer(il) != d) {
                continue;
            }
            const int32_t h = regions_[(size_t) il]->n_holes();
            if (h > best_holes) {
                best = il;
                best_holes = h;
            }
        }
        if (best < 0) {
            continue; // no holey region on this device
        }
        if (!claim_layer(best)) {
            continue; // compute-active: the demand re-posts at the next gate
        }
        const bool ok = regions_[(size_t) best]->compact();
        // the compact copies (the rearrange D2H/H2D and the relocate prefix
        // H2D into the new buffer) are async on the copy stream: drain before
        // the release, else the compute activates on the new base and reads
        // the rows mid-copy (uninitialized VRAM -> NaN)
        wait_layer(best);
        release_layer(best);
        if (ok) {
            dbg_compact_.fetch_add(1, std::memory_order_relaxed);
        } else {
            dbg_compact_fail_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void llama_moe_tier::reconcile() {
    const int32_t n_expert = cfg_.n_expert;
    const int32_t n_layer  = cfg_.n_layer;
    const size_t n = (size_t) n_layer * (size_t) n_expert;
    const bool steady = steady_.load(std::memory_order_acquire);
    // the VRAM set (the steady state only): during the prefill the pool
    // accumulates as the block fill source, so the RAM tier is not split by
    // the VRAM set yet
    std::vector<uint8_t> in_set(n, 0);
    if (steady) {
        in_set = select_vram_set();
        // the hysteresis: count the consecutive ticks on the crossing side
        for (size_t key = 0; key < n; ++key) {
            const int32_t il = (int32_t)(key / (uint32_t) n_expert);
            if (regions_[(size_t) il] == nullptr) {
                continue; // an inert layer
            }
            const bool resident = regions_[(size_t) il]->row_of((uint32_t) key) > 0;
            const bool target   = in_set[key] != 0;
            if (resident != target) {
                pend_[(size_t) key] += 1;
            } else {
                pend_[(size_t) key] = 0;
            }
        }
        // the GLOBAL divergence (one value for the whole engine, summed over
        // every layer): the score of the target experts not yet resident (the
        // unserved demand) over the score of the current residents (the served
        // demand). This is the value the move gate compares against the
        // threshold and the value traced on the log
        double div_add = 0.0, div_res = 0.0;
        for (size_t key = 0; key < n; ++key) {
            const int32_t il = (int32_t)(key / (uint32_t) n_expert);
            if (regions_[(size_t) il] == nullptr) {
                continue; // an inert layer
            }
            const double s = rank_of((uint32_t) key);
            if (regions_[(size_t) il]->row_of((uint32_t) key) > 0) {
                div_res += s;
            } else if (in_set[key] != 0) {
                div_add += s;
            }
        }
        double div;
        if (div_res > 0.0) {
            div = div_add / div_res;
        } else if (div_add > 0.0) {
            div = 1e18; // empty VRAM with demand: unbounded, the gate fills it
        } else {
            div = 0.0; // no demand
        }
        // trace the global divergence on the log at a fixed 5-second cadence
        // (the old 1% change gate fired in bursts, the log unreadable). The
        // empty-VRAM warm-up (div_res == 0, unbounded) is skipped: transient,
        // not a threshold signal
        if (div_res > 0.0 && t_ - div_logged_t_ >= 5.0) {
            std::fprintf(stderr, "DBG_DIV t=%.2f div=%.6f\n", t_, div);
            div_logged_t_ = t_;
        }
        // the global gate: the engine moves only when the divergence reaches the
        // threshold (gate off = the per-tick trickle)
        const bool gate_open = cfg_.move_divergence_threshold <= 0.0
            || div >= cfg_.move_divergence_threshold;
        // the per-layer reconcile (skip the inert layers; the WORKER claim
        // defers the compute-active layer to the next tick)
        for (int32_t il = 0; il < n_layer; ++il) {
            if (regions_[(size_t) il] == nullptr) {
                continue; // an inert layer
            }
            if (!claim_layer(il)) {
                continue;
            }
            reconcile_layer(il, in_set, gate_open);
            release_layer(il);
        }
        // the hole recovery: consume the compaction demands posted by the
        // promotes that hit the region_full gate (after the layer reconcile,
        // so a demand posted this tick is acted on this tick)
        compact_requested();
        // the VRAM flush: compare the average score of pending promotes (keys
        // in the target set but not yet VRAM-resident) with the average score of
        // the VRAM residents. When the pending average is higher, the swap would
        // improve the quality, so request a flush (the main thread blocks, the
        // manager promotes in batch). This avoids unnecessary flushes when the
        // pending experts are colder than the current VRAM set. The divergence
        // gate replaces it when enabled: the forced pass would move the layers
        // below the threshold, bypassing the gate
        if (cfg_.move_divergence_threshold <= 0.0) {
            double score_sum_vram = 0, score_sum_pending = 0;
            int32_t count_vram = 0, count_pending = 0;
            for (size_t key = 0; key < n; ++key) {
                const int32_t il = (int32_t)(key / (uint32_t) n_expert);
                if (regions_[(size_t) il] == nullptr) {
                    continue;
                }
                const bool resident = regions_[(size_t) il]->row_of((uint32_t) key) > 0;
                const double s = strata_enabled_ ? strata_.count_of((uint32_t) key)
                                                 : score_.score_of((uint32_t) key);
                if (resident) {
                    score_sum_vram += s;
                    ++count_vram;
                } else if (in_set[key] != 0) {
                    score_sum_pending += s;
                    ++count_pending;
                }
            }
            if (count_pending > 0 && count_vram > 0) {
                const double avg_pending = score_sum_pending / count_pending;
                const double avg_vram = score_sum_vram / count_vram;
                if (avg_pending > avg_vram && !flush_req_.load(std::memory_order_acquire)) {
                    flush_req_.store(true, std::memory_order_release);
                    cv_.notify_all();
                }
            } else if (count_pending > 0 && count_vram == 0) {
                // VRAM empty: any pending promote should flush (fill the empty VRAM)
                if (!flush_req_.load(std::memory_order_acquire)) {
                    flush_req_.store(true, std::memory_order_release);
                    cv_.notify_all();
                }
            }
        }
    }
    reconcile_ram(in_set);
    // TEMP (expert-stream debug): the residency-invariant check. This is the
    // quiescent point of the tick (every move of the tick is done): count the
    // keys bound in the RAM pool that are ALSO VRAM-resident (the same expert
    // in two tiers = a corrupt distribution). Track the current count (the
    // DBG_TICK series), the worst count and the tick of the first worst. On the
    // FIRST appearance log the context (the move counters + a few sample keys
    // with the in_set membership and the pending refs) to identify the move
    // that created it. The single writer is this thread
    {
        std::vector<uint32_t> bkeys;
        auto collect = [](uint32_t key, size_t, void * user) -> bool {
            ((std::vector<uint32_t> *) user)->push_back(key);
            return true;
        };
        ram_.for_each_bound(collect, &bkeys);
        int64_t dup = 0;
        std::vector<uint32_t> samples;
        for (uint32_t key : bkeys) {
            const int32_t il = (int32_t)(key / (uint32_t) n_expert);
            if (il >= 0 && il < n_layer && regions_[(size_t) il] != nullptr &&
                regions_[(size_t) il]->row_of(key) > 0) {
                ++dup;
                if (samples.size() < 8) {
                    samples.push_back(key);
                }
            }
        }
        const int64_t prev_max = dbg_dup_tier_.load(std::memory_order_relaxed);
        dbg_dup_now_.store(dup, std::memory_order_relaxed);
        if (dup > prev_max) {
            dbg_dup_tier_.store(dup, std::memory_order_relaxed);
            dbg_dup_max_tick_.store((int64_t) dbg_tick_n_, std::memory_order_relaxed);
        }
        if (dup > 0 && prev_max == 0) {
            std::fprintf(stderr,
                "DUP_FIRST tick=%llu t=%.1f dup=%lld prom=%llu dem=%llu swap=%llu "
                "bound=%d steady=%d\n",
                (unsigned long long) dbg_tick_n_, t_, (long long) dup,
                (unsigned long long) dbg_promote_.load(std::memory_order_relaxed),
                (unsigned long long) dbg_demote_.load(std::memory_order_relaxed),
                (unsigned long long) dbg_swap_.load(std::memory_order_relaxed),
                ram_.bound_count(), (int) steady);
            for (uint32_t k : samples) {
                const int32_t il = (int32_t)(k / (uint32_t) n_expert);
                std::fprintf(stderr, "  dup_key=%u il=%d in_set=%d pending_refs=%d\n",
                             k, il, steady ? (int) in_set[(size_t) k] : -1,
                             ram_.pending_refs(k));
            }
            std::fflush(stderr);
        }
    }
}

int64_t llama_moe_tier::ram_bound_bytes() const {
    // the RAM pool bound: the explicit tier cap when set; else the RAM pool's
    // effective cap (the dynamic percent of the available OS memory, so the
    // bound tracks the free memory and the eviction reactivates); else the
    // VRAM budget (the legacy callers that set no cap); 0 = unbounded
    if (cfg_.ram_cap_bytes > 0) {
        return cfg_.ram_cap_bytes;
    }
    const int64_t dyn = ram_.effective_cap();
    if (dyn > 0) {
        return dyn;
    }
    return vram_budget();
}

void llama_moe_tier::reconcile_ram(const std::vector<uint8_t> & in_set) {
    const int32_t n_expert = cfg_.n_expert;
    const size_t n = (size_t) cfg_.n_layer * (size_t) n_expert;
    const int64_t bound = ram_bound_bytes();
    if (bound <= 0) {
        return; // the pool is unbounded: nothing to manage
    }

    // the bound copies (the RAM tier candidates)
    std::vector<uint32_t> bound_keys;
    auto collect = [](uint32_t key, size_t /*bytes*/, void * user) -> bool {
        ((std::vector<uint32_t> *) user)->push_back(key);
        return true;
    };
    ram_.for_each_bound(collect, &bound_keys);

    // the pool footprint: the committed bytes minus the free list
    int64_t pool = ram_.committed_bytes() - ram_.free_list_bytes();

    // the RAM EVICT: while the pool is over the bound, discard the
    // lowest-score RAM tier copy (a normal cache; a VRAM tier expert has no
    // RAM copy, a stale one is never evicted)
    if (pool > bound) {
        std::sort(bound_keys.begin(), bound_keys.end(), [this](uint32_t a, uint32_t b) {
            const double sa = rank_of(a);
            const double sb = rank_of(b);
            return sa < sb || (sa == sb && a < b);
        });
        // the pending predicted fills are protected: the eviction is coldest
        // first, so an unprotected predicted fill (the rank 0, never selected
        // yet) is the first victim, dropped before the routed selection can
        // use it, which defeats the predictive prefetch
        std::unordered_set<uint32_t> protected_fills;
        {
            std::lock_guard<std::mutex> plk(pred_mu_);
            protected_fills = pred_fill_pending_;
        }
        for (uint32_t key : bound_keys) {
            if (pool <= bound) {
                break;
            }
            if (in_set[(size_t) key] != 0) {
                continue;
            }
            if (protected_fills.count(key) != 0) {
                continue;
            }
            const int64_t bytes = (int64_t) loader_.ram_bytes(key);
            if (loader_.drop(key)) {
                pool -= bytes;
                dbg_evict_recon_.fetch_add(1, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> plk(pred_mu_);
                    if (pred_fill_pending_.erase(key) != 0) {
                        dbg_pred_fill_drop_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
    }

    // recompile the true pool: a deferred unbind (a live reader ref) keeps
    // its bytes out of the free list, so the per-drop accounting above is
    // optimistic; the pending bytes still occupy the pool
    pool = ram_.committed_bytes() - ram_.free_list_bytes();

    // the RAM FILL: the RAM tier target, the (next) top-score experts under
    // the bound; enqueue the missing ones (proactive; the fill thread loads
    // them SSD -> RAM off the tick path)
    {
        std::vector<uint32_t> keys(n);
        for (size_t i = 0; i < n; ++i) {
            keys[i] = (uint32_t) i;
        }
        std::sort(keys.begin(), keys.end(), [this](uint32_t a, uint32_t b) {
            const double sa = rank_of(a);
            const double sb = rank_of(b);
            return sa > sb || (sa == sb && a < b);
        });
        int filled = 0; // the per-tick enqueue count (the cap below)
        std::vector<uint32_t> batch; // the candidates of this tick (the enqueue is one critical section)
        for (uint32_t key : keys) {
            if (rank_of(key) <= 0.0) {
                break; // the untouched experts are not loaded proactively
            }
            // The pending targets (in_set, not yet in VRAM) ARE queued here:
            // the promote is RAM -> VRAM, so an expert must be in RAM first.
            // The old code skipped the whole in_set ("the VRAM tier has no RAM
            // copy"), which starved the promote (not_in_ram) and it thrashed.
            // A VRAM-resident expert has no RAM copy (the in_set and the region
            // can disagree for a tick); the check below skips it, so there is no
            // double tier (a double tier would re-bind the key at the next demote)
            if (regions_[(size_t)(key / (uint32_t) n_expert)] != nullptr &&
                regions_[(size_t)(key / (uint32_t) n_expert)]->row_of(key) > 0) {
                continue;
            }
            if (loader_.in_ram(key)) {
                continue; // already there
            }
            const int32_t il = (int32_t)(key / (uint32_t) n_expert);
            const int64_t cost = (int64_t) cfg_.row_bytes(il, cfg_.geom_user);
            if (cost <= 0) {
                continue; // an inert layer
            }
            if (pool + cost > bound) {
                dbg_fill_blocked_.fetch_add(1, std::memory_order_relaxed);
                continue; // the bound: a smaller candidate may still fit
            }
            if (cfg_.ram_fill_per_tick > 0 && filled >= cfg_.ram_fill_per_tick) {
                break; // the per-tick cap: resume next tick
            }
            batch.push_back(key);
            pool += cost; // the optimistic estimate: the load runs on the fill
                          // thread, the next tick recompiles the pool from the
                          // committed bytes
            ++filled;
            // a failed load (the I/O error, the missing descriptor): the key
            // is re-offered at the next tick
        }
        if (!batch.empty()) {
            {
                std::lock_guard<std::mutex> fl(fill_mu_);
                for (uint32_t key : batch) {
                    if (in_fill_[key] != 0) {
                        continue; // already queued
                    }
                    if (cfg_.ram_fill_queue > 0 &&
                        fill_q_.size() >= (size_t) cfg_.ram_fill_queue) {
                        break; // the queue is full: the next tick re-offers
                    }
                    in_fill_[key] = 1;
                    fill_q_.push_back(key);
                    dbg_fill_enq_.fetch_add(1, std::memory_order_relaxed);
                }
            }
            fill_cv_.notify_one();
        }
    }

    // the PREDICTIVE PREFETCH (step 3): the head 184 predicted keys enter
    // after the score batch (the fill queue tail, the low priority: the fill
    // thread serves them only after the score candidates). The source runs on
    // the tick thread (the region/RAM reads are safe here, the tick is the only
    // mutator); the filters match the score batch (the VRAM/RAM residency, the
    // bound, the inert layer). The in_fill_ dedup coalesces the duplicates and
    // a predicted expert the router then selects needs no action: its load (if
    // any) is already queued or done, its score makes it a normal candidate
    if (pred_source_) {
        std::vector<uint32_t> pred;
        std::vector<float> pred_conf;
        pred_source_(pred, pred_conf);
        if (!pred.empty()) {
            pred_window_update(pred, pred_conf);
        }
        int filled_pred = 0;
        std::vector<uint32_t> batch;
        for (uint32_t key : pred) {
            if (regions_[(size_t)(key / (uint32_t) n_expert)] != nullptr &&
                regions_[(size_t)(key / (uint32_t) n_expert)]->row_of(key) > 0) {
                continue; // VRAM-resident
            }
            if (loader_.in_ram(key)) {
                continue; // already in RAM
            }
            const int32_t il = (int32_t)(key / (uint32_t) n_expert);
            const int64_t cost = (int64_t) cfg_.row_bytes(il, cfg_.geom_user);
            if (cost <= 0) {
                continue; // an inert layer
            }
            if (pool + cost > bound) {
                continue; // the bound: the predicted admission drops (min score)
            }
            if (cfg_.ram_fill_pred_per_tick > 0 && filled_pred >= cfg_.ram_fill_pred_per_tick) {
                break; // the per-tick cap: the next prediction re-offers
            }
            batch.push_back(key);
            pool += cost; // the optimistic estimate (the load runs on the fill thread)
            ++filled_pred;
        }
        if (!batch.empty()) {
            {
                std::lock_guard<std::mutex> fl(fill_mu_);
                for (uint32_t key : batch) {
                    if (in_fill_[key] != 0) {
                        continue; // already queued (the score batch or a prior prediction)
                    }
                    if (cfg_.ram_fill_queue > 0 &&
                        fill_q_.size() >= (size_t) cfg_.ram_fill_queue) {
                        break; // the queue is full
                    }
                    in_fill_[key] = 1;
                    fill_q_.push_back(key);
                    dbg_fill_pred_enq_.fetch_add(1, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> plk(pred_mu_);
                        pred_fill_pending_.insert(key);
                    }
                }
            }
            fill_cv_.notify_one();
        }
    }
    if (!cfg_.background_thread) {
        drain_fill_queue(); // no fill thread (the tests): the tick drains
    }
}

void llama_moe_tier::fill_loop() {
    // the async RAM fill: the tick enqueues the candidates (score order), this
    // thread loads them SSD -> RAM, off the tick path (the loader file mutex
    // is held here, not by the tick: the on-demand dispatch loads wait at most
    // one expert read). FIFO pop: the queue is kept in score order by the tick,
    // the front is the hottest candidate
    while (true) {
        uint32_t key;
        {
            std::unique_lock<std::mutex> lock(fill_mu_);
            fill_cv_.wait(lock, [this] {
                return !running_.load(std::memory_order_acquire) || !fill_q_.empty();
            });
            if (!running_.load(std::memory_order_acquire)) {
                return;
            }
            key = fill_q_.front();
            fill_q_.erase(fill_q_.begin());
            in_fill_[key] = 0;
        }
        loader_.load(key); // a failed load retries: the next tick re-offers the key
    }
}

void llama_moe_tier::drain_fill_queue() {
    // the inline drain (no fill thread: the tests drive tick_once with
    // background_thread off): the tick owns the queue, the loads run here
    while (true) {
        uint32_t key;
        {
            std::lock_guard<std::mutex> fl(fill_mu_);
            if (fill_q_.empty()) {
                return;
            }
            key = fill_q_.front();
            fill_q_.erase(fill_q_.begin());
            in_fill_[key] = 0;
        }
        loader_.load(key);
    }
}

void llama_moe_tier::reconcile_layer(int32_t il, const std::vector<uint8_t> & in_set, bool gate_open) {
    const int32_t n_expert = cfg_.n_expert;
    // the global gate is closed: the working set drifts, no move this tick
    if (!gate_open) {
        return;
    }
    // the entering (target, not resident) and the leaving (resident, not target)
    std::vector<uint32_t> to_add, to_remove;
    // the strata target boundary (the K-th count = the minimum count among the
    // target members): the demote hysteresis keeps a resident until its count
    // falls below boundary / min_gain, so a boundary expert does not oscillate
    // in and out of the set on count noise
    double boundary = 0.0;
    bool  has_target = false;
    for (int32_t e = 0; e < n_expert; ++e) {
        const uint32_t key = (uint32_t) il * (uint32_t) n_expert + (uint32_t) e;
        const bool resident = regions_[(size_t) il]->row_of(key) > 0;
        const bool target   = in_set[(size_t) key] != 0;
        if (target && !resident) {
            to_add.push_back(key);
        } else if (resident && !target) {
            to_remove.push_back(key);
        }
        if (strata_enabled_ && target) {
            const double c = strata_.count_of(key);
            if (!has_target || c < boundary) {
                boundary = c;
                has_target = true;
            }
        }
    }
    if (to_add.empty() && to_remove.empty()) {
        return;
    }
    // entering by rank desc, leaving by rank asc (the swap pairs the best in
    // with the worst out). The rank is the statistic the target is built from
    // (the strata count in strata mode, the EMA score otherwise): an order or a
    // guard that reads a different statistic converges the set to a mix of the
    // two, and the mismatch reads as a miss
    std::sort(to_add.begin(), to_add.end(), [this](uint32_t a, uint32_t b) {
        return rank_of(a) > rank_of(b);
    });
    std::sort(to_remove.begin(), to_remove.end(), [this](uint32_t a, uint32_t b) {
        return rank_of(a) < rank_of(b);
    });
    const double min_gain = strata_enabled_ ? strata_.min_gain() : 0.0;
    // the in-place swaps (no row-count change, no reallocation, plan 2.6)
    const int32_t n_swap = (int32_t) std::min(to_add.size(), to_remove.size());
    int32_t n_moved = 0; // the COMPLETED transfers this tick (the deferred attempts are not counted)
    for (int32_t i = 0; i < n_swap; ++i) {
        const uint32_t key_in  = to_add[(size_t) i];
        const uint32_t key_out = to_remove[(size_t) i];
        if (strata_enabled_) {
            // the min_gain gate: the swap needs a real count gap, not the noise
            // at the top-K boundary (a near-tie swap moves two rows and the one
            // moved out is often demanded again on the next token)
            if (strata_.count_of(key_in) < min_gain * strata_.count_of(key_out)) {
                continue;
            }
        } else if (score_.score_of(key_in) <= score_.score_of(key_out)) {
            continue; // no score-lowering swap
        }
        if (!cross_ok(key_in)) {
            continue; // the hysteresis or the cooldown is not met
        }
        if (do_swap(il, key_in, key_out, in_set)) {
            ++n_moved;
        }
    }
    // the remaining entering: promote into a hole or a grow
    for (size_t i = (size_t) n_swap; i < to_add.size(); ++i) {
        if (cross_ok(to_add[i])) {
            if (do_promote(il, to_add[i], in_set)) {
                ++n_moved;
            }
        }
    }
    // the remaining leaving: demote to a hole. The strata band hysteresis keeps
    // a resident until its count falls below boundary / min_gain, so a boundary
    // expert does not leave on count noise (the promote side is target-driven:
    // an expert enters the set when it is in the top-K, no extra gate)
    for (size_t i = (size_t) n_swap; i < to_remove.size(); ++i) {
        if (strata_enabled_ && has_target && boundary > 0.0 &&
                strata_.count_of(to_remove[i]) >= boundary / min_gain) {
            continue; // sticky: not cold enough to leave
        }
        if (cross_ok(to_remove[i])) {
            if (do_demote(il, to_remove[i], in_set)) {
                ++n_moved;
            }
        }
    }
    // trace the transfers on the log: the global gate opened and rows ACTUALLY moved
    if (n_moved > 0) {
        std::fprintf(stderr, "DBG_MOVE t=%.2f layer=%d moved=%d\n", t_, il, n_moved);
    }
}

// the promote cascade (the I1 fix): the coldest resident of the layer is the
// demote victim (the incoming expert must be strictly hotter; the rank guard
// is the ratchet, the composition only improves). The rank is the statistic the
// target is built from (the strata count in strata mode, the EMA score
// otherwise). No hysteresis gate on the make-room demote (the capacity
// constraint is real, not a cutoff crossing); the cooldown still gates the
// reverse promote, so a demoted expert does not bounce back immediately
bool llama_moe_tier::make_room(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set) {
    moe_vram::region & reg = *regions_[(size_t) il];
    const double sin = rank_of(key);
    int32_t victim = -1;
    double vscore = sin;
    for (int32_t r = reg.min_rows(); r < reg.n_rows(); ++r) {
        const uint32_t k = reg.key_at(r);
        if (k == UINT32_MAX) {
            continue; // a hole: the region is full on the gate path, none here
        }
        const double s = rank_of(k);
        if (s < vscore) {
            vscore = s;
            victim = (int32_t) k;
        }
    }
    if (victim < 0) {
        return false; // no colder resident: the defer stands
    }
    do_demote(il, (uint32_t) victim, in_set);
    return reg.row_of((uint32_t) victim) == 0; // the hole is open
}

// the RAM room for a demote or a swap: the allocate, with the coldest-RAM
// eviction fallback. The free list is exact-size only, so a dropped slot of
// the same size serves the allocate even at the cap (the committed bytes do
// not move; the physical return is the contract, a separate concern). One
// pass over the bound keys, coldest first: a dropped slot with a live reader
// ref stays pending (the bytes do not return yet), the pass moves on
void * llama_moe_tier::make_ram_room(size_t sz, const std::vector<uint8_t> & in_set) {
    void * slot = ram_.allocate(sz);
    if (slot != nullptr) {
        return slot; // the free list already holds it
    }
    std::vector<uint32_t> keys;
    auto collect = [](uint32_t key, size_t /*bytes*/, void * user) -> bool {
        ((std::vector<uint32_t> *) user)->push_back(key);
        return true;
    };
    ram_.for_each_bound(collect, &keys);
    std::sort(keys.begin(), keys.end(), [this](uint32_t a, uint32_t b) {
        const double sa = rank_of(a);
        const double sb = rank_of(b);
        return sa < sb || (sa == sb && a < b);
    });
    // the pending predicted fills are protected (the reconcile_ram note)
    std::unordered_set<uint32_t> protected_fills;
    {
        std::lock_guard<std::mutex> plk(pred_mu_);
        protected_fills = pred_fill_pending_;
    }
    for (uint32_t key : keys) {
        if (in_set[(size_t) key] != 0) {
            continue; // the VRAM target: keep its RAM copy
        }
        if (protected_fills.count(key) != 0) {
            continue;
        }
        if (loader_.drop(key)) {
            dbg_evict_room_.fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> plk(pred_mu_);
                if (pred_fill_pending_.erase(key) != 0) {
                    dbg_pred_fill_drop_.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        slot = ram_.allocate(sz);
        if (slot != nullptr) {
            return slot;
        }
    }
    return nullptr; // the eviction could not free the room (the pending refs)
}

namespace {
// the for_each_bound context of the on-demand eviction: for_each_bound takes a
// capture-less function pointer, so the tier and the output vector ride on user
struct evict_victim {
    float score;
    uint32_t key;
    size_t bytes; // the size class: a freed slot only returns to its own class
};
struct evict_collect_ctx {
    llama_moe_tier * self;
    std::vector<evict_victim> * out;
};
bool evict_collect_fn(uint32_t k, size_t bytes, void * user) {
    auto * c = (evict_collect_ctx *) user;
    c->out->push_back(evict_victim{c->self->score().score_of(k), k, bytes});
    return true;
}
} // namespace

// the on-demand RAM load with eviction (the compute-thread path). When the pool
// is at its bound the load would fail and the expert would contribute 0; instead
// drop the coldest RAM residents OF THE SAME SIZE (the lowest score) until the
// key fits, then retry. The allocator's slots are per exact size (the class of
// the requested bytes): a freed victim of another size returns to its own class
// free list and cannot host this key, so the other-size residents are not worth
// a drop here. The (score, key) pairs are collected once into a stable local
// vector so the sort has a consistent comparator (the score floats are read
// benignly: the manager is the sole writer, a stale read only shifts the
// victim choice)
bool llama_moe_tier::load_on_demand(uint32_t key) {
    if (loader_.load(key)) {
        return true;
    }
    // the deferred unbind: the key's old slot is still under a reader and a
    // rebind would break its release_ref; the refs die with the matmul, so a
    // bounded drain wait beats the eviction (the victims would not help)
    for (int i = 0; i < 64 && ram_.pending_refs(key) > 0; ++i) {
        std::this_thread::yield();
    }
    if (ram_.pending_refs(key) > 0) {
        dbg_ol_pend_.fetch_add(1, std::memory_order_relaxed);
        return false; // the reader has not drained: the next dispatch retries
    }
    const size_t bytes = loader_.alloc_bytes(key);
    if (bytes == 0) {
        return false; // no descriptor: the load cannot proceed
    }
    std::vector<evict_victim> victims; // coldest first
    evict_collect_ctx ctx{this, &victims};
    ram_.for_each_bound(evict_collect_fn, &ctx);
    std::sort(victims.begin(), victims.end(),
              [](const evict_victim & a, const evict_victim & b) { return a.score < b.score; });
    // the pending predicted fills are protected (the reconcile_ram note)
    std::unordered_set<uint32_t> protected_fills;
    {
        std::lock_guard<std::mutex> plk(pred_mu_);
        protected_fills = pred_fill_pending_;
    }
    // the drop cap: the compute thread must not stall on a long eviction; the
    // next dispatch retries (the cold cache damage stays bounded per call)
    int drops = 0;
    bool evicted = false;
    for (const auto & v : victims) {
        const uint32_t k = v.key;
        if (k == key || v.bytes != bytes) {
            continue; // the key being loaded; or another size class (unusable slot)
        }
        if (protected_fills.count(k) != 0) {
            continue;
        }
        if (++drops > 64) {
            break;
        }
        if (loader_.drop(k)) {
            evicted = true;
        }
        // reserve the freed slot BEFORE asking the loader: the fill thread
        // (mu_ held for the whole SSD read) would otherwise take it before
        // the blocked retry wakes; the reserved slot is outside the free list
        void * slot = ram_.allocate(bytes);
        if (slot == nullptr) {
            continue; // stolen between the drop and the allocate: the next victim
        }
        if (loader_.load_reserved(key, slot, bytes)) {
            if (evicted) {
                dbg_ol_evict_ok_.fetch_add(1, std::memory_order_relaxed);
            }
            return true;
        }
        dbg_ol_resfail_.fetch_add(1, std::memory_order_relaxed);
    }
    dbg_ol_room_.fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool llama_moe_tier::do_promote(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set) {
    dbg_promote_att_.fetch_add(1, std::memory_order_relaxed);
    moe_vram::region & reg = *regions_[(size_t) il];
    // the real-time grow cap: a full region's grow allocates the whole new
    // buffer (the old one is freed first), it must fit in the free VRAM now
    // minus the headroom; otherwise the promotion defers (no OOM attempt). The
    // gate runs even for a key without a RAM copy: the region_full demand is
    // what posts the compaction of the holey regions of this device (the freed
    // tail VRAM serves the next grow), so the device recovery must not depend
    // on the fill having reached this key yet
    if (tr_.free_bytes != nullptr && reg.n_used() >= reg.n_rows() - reg.min_rows()) {
        size_t free_now = 0;
        if (tr_.free_bytes(&lctx_[(size_t) il], &free_now)) {
            const int64_t need = (int64_t) reg.grow_rows() * (int64_t) reg.stride() + cfg_.vram_headroom_bytes;
            if ((int64_t) free_now < need) {
                // the promote cascade (the I1 fix): the region is full and the
                // device is short of the raw VRAM for a grow; demote the
                // coldest resident to open a hole and promote into it (no
                // grow, no raw VRAM needed). The VRAM keeps its hottest set
                // at the row capacity instead of deferring forever
                if (!make_room(il, key, in_set)) {
                    dbg_promote_full_.fetch_add(1, std::memory_order_relaxed);
                    // the compaction demand: this layer wants to grow and its
                    // device is short of the raw VRAM; the reconcile compacts
                    // the holey regions of this device (the tail VRAM returns
                    // to the backend, the grow can use it)
                    compact_req_mask_.fetch_or((int64_t) 1 << dev_of_layer(il),
                                               std::memory_order_acq_rel);
                    return false; // the device is full: defer to a later tick
                }
            }
        }
    }
    // the promote is RAM -> VRAM: the key must have a RAM copy. A target the
    // fill has not loaded yet (the fill runs after the layer reconcile and is
    // rate-capped) defers here, BEFORE the row alloc: no alloc, no grow
    // (relocate), no copy-stream drain for a key that cannot be copied. The
    // single reconcile thread holds the slot stable from here to the drop
    void * rptr = loader_.ram_ptr(key);
    if (rptr == nullptr) {
        dbg_promote_noram_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    void * row = reg.row_alloc(key); // reuses a hole or grows
    if (row == nullptr) {
        dbg_promote_row_.fetch_add(1, std::memory_order_relaxed);
        return false; // the gate or the backend refused (defer)
    }
    const size_t sz = cfg_.row_bytes(il, cfg_.geom_user);
    if (!tr_.h2d(row, rptr, sz, &lctx_[(size_t) il])) {
        dbg_promote_h2d_.fetch_add(1, std::memory_order_relaxed);
        reg.row_free(key); // roll back the row
        wait_layer(il); // the row_alloc grow may have relocated: drain the copy
        return false;
    }
    wait_layer(il); // the async copy still reads the slot
    loader_.drop(key); // free the RAM copy (a VRAM expert has no RAM copy)
    dbg_promote_.fetch_add(1, std::memory_order_relaxed);
    mark_move(key);
    emit_delta(il, DELTA_ADD, key, reg.row_of(key)); // the GPU map: resident now
    return true;
}

bool llama_moe_tier::do_demote(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set) {
    dbg_demote_att_.fetch_add(1, std::memory_order_relaxed);
    moe_vram::region & reg = *regions_[(size_t) il];
    const int32_t r0 = reg.row_of(key);
    if (r0 <= 0) {
        return false;
    }
    if (r0 >= reg.n_rows()) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            std::fprintf(stderr, "tier: do_demote: the row %d is outside the region (%d rows) at il=%d: skipped\n", r0, reg.n_rows(), il);
            std::fflush(stderr);
        }
        return false;
    }
    const size_t sz = cfg_.row_bytes(il, cfg_.geom_user);
    const void * row = reg.row_ptr(key);
    // recreate the RAM copy from the device row (the D2H), then free the row
    void * slot = make_ram_room(sz, in_set);
    if (slot == nullptr) {
        return false; // bounded, defer
    }
    // the D2H is a READ of the VRAM row and the compute reads the same row: two
    // readers do not collide, so the layer claim is dropped for the copy drain
    // and re-taken only for the row_free (the caller's claim is restored before
    // the return on every path)
    release_layer(il);
    const bool d2h_ok = tr_.d2h(slot, row, sz, &lctx_[(size_t) il]);
    if (d2h_ok) {
        wait_layer(il); // the async copy still writes the slot
    }
    while (!claim_layer(il)) {
        std::this_thread::yield(); // the compute may hold the layer: bounded wait
    }
    if (!d2h_ok) {
        ram_.free_list_put(slot, sz);
        return false;
    }
    if (!ram_.bind(key, slot, sz)) {
        ram_.free_list_put(slot, sz); // already bound: the existing slot holds the same bytes
    }
    reg.row_free(key); // the hole, reused by the next promotion
    dbg_demote_.fetch_add(1, std::memory_order_relaxed);
    mark_move(key);
    emit_delta(il, DELTA_REMOVE, key, r0); // the GPU map: not resident anymore
    return true;
}

bool llama_moe_tier::do_swap(int32_t il, uint32_t key_in, uint32_t key_out, const std::vector<uint8_t> & in_set) {
    dbg_swap_att_.fetch_add(1, std::memory_order_relaxed);
    moe_vram::region & reg = *regions_[(size_t) il];
    const int32_t r = reg.row_of(key_out);
    if (r <= 0) {
        return false; // stale: key_out is not resident
    }
    if (r >= reg.n_rows()) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            std::fprintf(stderr, "tier: do_swap: the row %d is outside the region (%d rows) at il=%d: skipped\n", r, reg.n_rows(), il);
            std::fflush(stderr);
        }
        return false;
    }
    const size_t sz = cfg_.row_bytes(il, cfg_.geom_user);
    void * row = reg.row_ptr(key_out); // the row to reuse in place
    void * rptr_in = loader_.ram_ptr(key_in);
    if (rptr_in == nullptr) {
        return false; // stale: key_in is not in RAM
    }
    // 1. D2H: key_out's row -> a fresh RAM slot (recreate its RAM copy)
    void * slot_out = make_ram_room(sz, in_set);
    if (slot_out == nullptr) {
        return false; // bounded, defer
    }
    if (!tr_.d2h(slot_out, row, sz, &lctx_[(size_t) il])) {
        ram_.free_list_put(slot_out, sz);
        return false;
    }
    wait_layer(il); // the async copy still writes the slot
    const bool bound_out = ram_.bind(key_out, slot_out, sz);
    if (!bound_out) {
        ram_.free_list_put(slot_out, sz); // already bound: the existing slot holds the same bytes
    }
    // 2. H2D: key_in's RAM slot -> the same row
    if (!tr_.h2d(row, rptr_in, sz, &lctx_[(size_t) il])) {
        if (bound_out) {
            ram_.unbind(key_out); // roll back the recreated RAM copy
        }
        return false;
    }
    wait_layer(il); // the async copy still reads the slot
    // 3. the row now holds key_in; free key_in's RAM copy (VRAM has no RAM copy)
    reg.row_rebind(r, key_in);
    loader_.drop(key_in);
    dbg_swap_.fetch_add(1, std::memory_order_relaxed);
    mark_move(key_in);
    mark_move(key_out);
    // the GPU map: key_out left row r, key_in took it (the same row, in place)
    emit_delta(il, DELTA_REMOVE, key_out, r);
    emit_delta(il, DELTA_ADD, key_in, r);
    return true;
}

// the predictive window (step 3 evaluation): the tick thread keeps the last
// gamma-1 prediction sets (the predictor predicts 4 positions, position 0 is
// stale); the set made at step s covers the selection steps s+1..s+3. On each
// new set: rotate the closed ones (their keys never selected expire), then
// rebuild the active union
void llama_moe_tier::pred_window_update(const std::vector<uint32_t> & pred, const std::vector<float> & conf) {
    std::lock_guard<std::mutex> lk(pred_mu_);
    ++pred_step_;
    dbg_pred_offered_.fetch_add((uint64_t) pred.size(), std::memory_order_relaxed);
    // the calibration binning at offer time (only when conf is parallel to pred;
    // an empty conf skips it, the window/fill logic is unaffected)
    const bool have_conf = (conf.size() == pred.size());
    if (have_conf) {
        for (size_t i = 0; i < pred.size(); ++i) {
            dbg_pred_bin_offered_[pred_margin_bin(conf[i])].fetch_add(1, std::memory_order_relaxed);
        }
    }
    while (!pred_win_.empty() && pred_win_.front().first + 3 < pred_step_) {
        const uint64_t s = pred_win_.front().first;
        for (const auto & kc : pred_win_.front().second) {
            if (pred_sel_step_[(size_t) kc.first].load(std::memory_order_relaxed) <= (uint32_t) s) {
                dbg_pred_expired_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        pred_win_.erase(pred_win_.begin());
    }
    std::vector<std::pair<uint32_t, float>> set;
    set.reserve(pred.size());
    for (size_t i = 0; i < pred.size(); ++i) {
        set.emplace_back(pred[i], have_conf ? conf[i] : 0.0f);
    }
    pred_win_.emplace_back(pred_step_, std::move(set));
    // rebuild the active union: the key -> the latest margin (the newer set wins)
    pred_active_.clear();
    for (const auto & w : pred_win_) {
        for (const auto & kc : w.second) {
            pred_active_[kc.first] = kc.second;
        }
    }
    // the un-protect: a predicted fill whose key left every live window set is
    // no longer protected, so the eviction can drop it again; a fill still in a
    // live window stays protected (this bounds the protection to the window)
    for (auto it = pred_fill_pending_.begin(); it != pred_fill_pending_.end(); ) {
        if (pred_active_.find(*it) == pred_active_.end()) {
            it = pred_fill_pending_.erase(it);
        } else {
            ++it;
        }
    }
}

void llama_moe_tier::record_hit(uint32_t key) {
    score_.record_hit(key);
    // Strata: also record in the batch-decay counts
    if (strata_enabled_) {
        strata_.record_hit(key);
    }
    // the predictive evaluation (step 3): the selection stamp and the window
    // and pending-fill membership (the counters are diagnostic, one lock per
    // routed expert). The hit is binned by the offered key's margin (the
    // calibration: does a bigger margin predict a higher hit rate)
    {
        std::lock_guard<std::mutex> lk(pred_mu_);
        if (key < pred_sel_step_n_) {
            pred_sel_step_[(size_t) key].store((uint32_t) pred_step_, std::memory_order_relaxed);
        }
        auto it = pred_active_.find(key);
        if (it != pred_active_.end()) {
            dbg_pred_hit_.fetch_add(1, std::memory_order_relaxed);
            dbg_pred_bin_hit_[pred_margin_bin(it->second)].fetch_add(1, std::memory_order_relaxed);
        }
        if (pred_fill_pending_.erase(key) != 0) {
            dbg_pred_fill_used_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

// the GPU map delta (leva D): the worker emits under the layer claim, the
// engine drains at its own claim (the gate serializes the two; the mutex only
// guards the queue). The queue is per layer so the worker's reconcile over one
// layer never blocks the engine's drain of another
void llama_moe_tier::emit_delta(int32_t il, uint8_t op, uint32_t key, int32_t row) {
    delta_queue & dq = *deltas_[(size_t) il];
    std::lock_guard<std::mutex> lock(dq.mu);
    dq.q.push_back(residency_delta{op, key, row});
}

int32_t llama_moe_tier::drain_deltas(int32_t il, std::vector<residency_delta> & out) {
    out.clear();
    delta_queue & dq = *deltas_[(size_t) il];
    std::lock_guard<std::mutex> lock(dq.mu);
    out.assign(dq.q.begin(), dq.q.end());
    dq.q.clear();
    return (int32_t) out.size();
}

// TEMP (expert-stream debug): the tier/RAM/VRAM occupancy snapshot (removed
// before the final acceptance). The region reads are lock-free (the manager is
// the only mutator); at the end-of-run dump a slightly stale value is fine
llama_moe_tier::dbg_snapshot llama_moe_tier::dbg_snap() const {
    dbg_snapshot s{};
    s.promote     = dbg_promote_.load(std::memory_order_relaxed);
    s.demote      = dbg_demote_.load(std::memory_order_relaxed);
    s.swap        = dbg_swap_.load(std::memory_order_relaxed);
    s.promote_att = dbg_promote_att_.load(std::memory_order_relaxed);
    s.demote_att  = dbg_demote_att_.load(std::memory_order_relaxed);
    s.swap_att    = dbg_swap_att_.load(std::memory_order_relaxed);
    s.promote_full  = dbg_promote_full_.load(std::memory_order_relaxed);
    s.promote_row   = dbg_promote_row_.load(std::memory_order_relaxed);
    s.promote_noram = dbg_promote_noram_.load(std::memory_order_relaxed);
    s.promote_h2d   = dbg_promote_h2d_.load(std::memory_order_relaxed);
    s.compact       = dbg_compact_.load(std::memory_order_relaxed);
    s.compact_fail  = dbg_compact_fail_.load(std::memory_order_relaxed);
    s.evict_recon   = dbg_evict_recon_.load(std::memory_order_relaxed);
    s.evict_room    = dbg_evict_room_.load(std::memory_order_relaxed);
    s.fill_enq      = dbg_fill_enq_.load(std::memory_order_relaxed);
    s.fill_blocked  = dbg_fill_blocked_.load(std::memory_order_relaxed);
    s.fill_pred_enq = dbg_fill_pred_enq_.load(std::memory_order_relaxed);
    s.pred_offered   = dbg_pred_offered_.load(std::memory_order_relaxed);
    s.pred_hit       = dbg_pred_hit_.load(std::memory_order_relaxed);
    s.pred_expired   = dbg_pred_expired_.load(std::memory_order_relaxed);
    s.pred_fill_used = dbg_pred_fill_used_.load(std::memory_order_relaxed);
    s.pred_fill_drop = dbg_pred_fill_drop_.load(std::memory_order_relaxed);
    s.ol_pend       = dbg_ol_pend_.load(std::memory_order_relaxed);
    s.ol_resfail    = dbg_ol_resfail_.load(std::memory_order_relaxed);
    s.ol_room       = dbg_ol_room_.load(std::memory_order_relaxed);
    s.ol_evict_ok   = dbg_ol_evict_ok_.load(std::memory_order_relaxed);
    s.ram_committed     = ram_.committed_bytes();
    s.ram_max_committed = ram_.max_committed_bytes();
    s.ram_block         = ram_.block_bytes();
    s.ram_avail         = ram_.available_os();
    s.ram_additional    = ram_.additional_allocatable();
    s.ram_bound         = ram_.bound_count();
    s.ram_pending       = ram_.pending_count();
    s.vram_used = 0;
    s.vram_rows = 0;
    for (int32_t il = 0; il < cfg_.n_layer; ++il) {
        if (regions_[(size_t) il] == nullptr) {
            continue;
        }
        s.vram_used += regions_[(size_t) il]->n_used();
        s.vram_rows += regions_[(size_t) il]->n_rows();
    }
    // TEMP (expert-stream debug): the residency-invariant check, the worst
    // per-tick count (the scan runs at the end of reconcile, the quiescent
    // point of the tick; 0 = no expert ever in two tiers)
    s.dup_tier = dbg_dup_tier_.load(std::memory_order_relaxed);
    return s;
}

// TEMP (expert-stream debug): the periodic occupancy log on stderr (every
// ~20 ticks), the time series of the RAM pool and the VRAM fill (removed
// before the final acceptance)
void llama_moe_tier::dbg_log_tick() {
    const dbg_snapshot s = dbg_snap();
    std::fprintf(stderr,
        "DBG_TICK t=%.1f ram_committed=%lld ram_max=%lld ram_block=%lld ram_avail=%lld ram_addl=%lld "
        "ram_experts=%d ram_pending=%d vram=%d/%d pF=%llu pR=%llu pN=%llu pH=%llu "
        "prom=%llu/%llu swap=%llu/%llu dem=%llu/%llu cmp=%llu/%llu dup=%lld",
        t_,
        (long long) s.ram_committed, (long long) s.ram_max_committed,
        (long long) s.ram_block,
        (long long) s.ram_avail, (long long) s.ram_additional,
        s.ram_bound, s.ram_pending, s.vram_used, s.vram_rows,
        (unsigned long long) s.promote_full, (unsigned long long) s.promote_row,
        (unsigned long long) s.promote_noram, (unsigned long long) s.promote_h2d,
        (unsigned long long) s.promote, (unsigned long long) s.promote_att,
        (unsigned long long) s.swap, (unsigned long long) s.swap_att,
        (unsigned long long) s.demote, (unsigned long long) s.demote_att,
        (unsigned long long) s.compact, (unsigned long long) s.compact_fail,
        (long long) dbg_dup_now_.load(std::memory_order_relaxed));
    // TEMP: the per-device budget and the real-time free VRAM (the fair-share
    // diagnosis: the budget split and the device fullness over time). The free
    // is measured on the first active layer of the device (the same device)
    std::lock_guard<std::mutex> lock(budget_mu_);
    for (int32_t d = 0; d < cfg_.n_dev && d < (int32_t) vram_budget_.size(); ++d) {
        size_t free_now = 0;
        bool have = false;
        for (int32_t il = 0; il < cfg_.n_layer; ++il) {
            if (regions_[(size_t) il] == nullptr || dev_of_layer(il) != d) {
                continue;
            }
            if (tr_.free_bytes != nullptr && tr_.free_bytes(&lctx_[(size_t) il], &free_now)) {
                have = true;
                break;
            }
        }
        std::fprintf(stderr, " dev%d=%lld/%s", d,
                     (long long) vram_budget_[(size_t) d],
                     have ? std::to_string(free_now).c_str() : "?");
    }
    // TEMP: the decode counters (the stream-owned block, written at the dispatch)
    const dbg_decode_stats & ds = dbg_decode_stats_;
    std::fprintf(stderr, " dec=pairs=%llu miss=%llu ssd=%llu",
                 (unsigned long long) ds.pairs.load(std::memory_order_relaxed),
                 (unsigned long long) ds.miss.load(std::memory_order_relaxed),
                 (unsigned long long) ds.ssd.load(std::memory_order_relaxed));
    // TEMP: the process memory (the non-pool overhead diagnosis): ws = the
    // working set (the physical RAM the process holds), priv = the private
    // bytes (the pool + the CUDA + the staging). non-pool = priv - ram_block;
    // the mmap-ed model pages = ws - priv
    size_t proc_ws = 0, proc_priv = 0;
    proc_mem(&proc_ws, &proc_priv);
    std::fprintf(stderr, " proc=ws=%llu priv=%llu",
                 (unsigned long long) proc_ws, (unsigned long long) proc_priv);
    // TEMP: the system-wide pressure (the pagefile thrash diagnosis): the
    // available physical RAM and the commit total / limit
    size_t sys_avail = 0, commit_tot = 0, commit_lim = 0;
    sys_mem(&sys_avail, &commit_tot, &commit_lim);
    std::fprintf(stderr, " sys=avail=%llu commit=%llu/%llu",
                 (unsigned long long) sys_avail,
                 (unsigned long long) commit_tot,
                 (unsigned long long) commit_lim);
    std::fprintf(stderr, "\n");
    // TEMP: the memory census (the non-pool overhead attribution): the model
    // buffers per buffer type, the stream-owned host memory, the transport
    // pinned stats, the context KV/compute (removed before the final acceptance)
    if (dbg_census_fn_) {
        std::fprintf(stderr, "DBG_MEM t=%.1f %s\n", t_, dbg_census_fn_().c_str());
    }
}

// TEMP (expert-stream debug): the end-of-run score dump for the offline
// allocation study (removed before the final acceptance). Writes the per-layer
// score vectors + the geometry (row bytes, min rows, device, current rows) +
// the decode stats to a text file, one line per layer:
//   il dev row_bytes min_rows n_rows n_used s0 s1 ... s(n_expert-1)
// The FIRST dump writes the file (the 3-line preamble + the first snapshot);
// every later dump APPENDS a snapshot block: a "# SNAP t= pairs= miss= ssd=
// ram= ram_bytes= ram_pending= vram= prom= dem= swap= fill= evict= ol=" marker
// (the cumulative decode stats + the residency + the move counters) + the
// same per-layer lines. The decay
// is exact and invertible: hits(t1..t2) = S(t2) - S(t1) * exp(-(t2-t1)/tau),
// so the snapshot series lets the offline study recover the per-window access
// counts and the per-window real hit rate (the stat deltas), and compute the
// DYNAMIC optimum (the single-snapshot replay only gives the static one).
void llama_moe_tier::dbg_dump_scores() {
    if (dbg_score_dump_path_.empty()) {
        return;
    }
    const bool first = !dbg_dump_wrote_;
    std::FILE * f = std::fopen(dbg_score_dump_path_.c_str(), first ? "w" : "a");
    if (f == nullptr) {
        std::fprintf(stderr, "DBG_SCORE_DUMP: failed to open %s\n",
                     dbg_score_dump_path_.c_str());
        return;
    }
    const int32_t n_layer  = cfg_.n_layer;
    const int32_t n_expert = cfg_.n_expert;
    if (first) {
        std::fprintf(f, "# moe score dump\n");
        std::fprintf(f, "# n_layer=%d n_expert=%d tau=%.1f t=%.1f\n",
                     n_layer, n_expert, cfg_.tau, t_);
        {
            std::lock_guard<std::mutex> lock(budget_mu_);
            std::fprintf(f, "# budget");
            for (int32_t d = 0; d < cfg_.n_dev && d < (int32_t) vram_budget_.size(); ++d) {
                std::fprintf(f, " dev%d=%lld", d, (long long) vram_budget_[d]);
            }
            std::fprintf(f, "\n");
        }
    }
    // the snapshot marker: the tier time + the cumulative decode stats (the
    // per-window deltas give the real hit rate of that window) + the
    // residency (the RAM bound experts/committed bytes, the VRAM used/rows:
    // the offline study calibrates the RAM pool size on these) + the move
    // counters (the promote/demote/swap verdict, the fill churn, the RAM
    // evictions: all cumulative, the per-window deltas give the move rate)
    const dbg_snapshot ds = dbg_snap();
    // the calibration bins (phase 1): the offered/hit per margin bin, the
    // comma-separated lists appended to the SNAP marker (the offline study
    // reads them to check the head calibration: hit rate vs the top1-top2 margin)
    char binbuf[384];
    int bino = 0;
    bino += std::snprintf(binbuf + bino, sizeof(binbuf) - (size_t) bino, " pbo=");
    for (int i = 0; i < PRED_NBINS; ++i) {
        bino += std::snprintf(binbuf + bino, sizeof(binbuf) - (size_t) bino, "%s%llu",
                              i ? "," : "", (unsigned long long) dbg_pred_bin_offered_[i].load(std::memory_order_relaxed));
    }
    bino += std::snprintf(binbuf + bino, sizeof(binbuf) - (size_t) bino, " pbh=");
    for (int i = 0; i < PRED_NBINS; ++i) {
        bino += std::snprintf(binbuf + bino, sizeof(binbuf) - (size_t) bino, "%s%llu",
                              i ? "," : "", (unsigned long long) dbg_pred_bin_hit_[i].load(std::memory_order_relaxed));
    }
    std::fprintf(f, "# SNAP t=%.1f pairs=%llu miss=%llu ssd=%llu ram=%d ram_bytes=%lld ram_pending=%d vram=%d/%d prom=%llu dem=%llu swap=%llu fill=%llu fpred=%llu evict=%llu olpend=%llu olresf=%llu olroom=%llu olok=%llu poff=%llu phit=%llu pexp=%llu puse=%llu pdrop=%llu%s\n",
                 t_,
                 (unsigned long long) dbg_decode_stats_.pairs.load(std::memory_order_relaxed),
                 (unsigned long long) dbg_decode_stats_.miss.load(std::memory_order_relaxed),
                 (unsigned long long) dbg_decode_stats_.ssd.load(std::memory_order_relaxed),
                 ds.ram_bound, (long long) ds.ram_committed, ds.ram_pending,
                 ds.vram_used, ds.vram_rows,
                 (unsigned long long) ds.promote, (unsigned long long) ds.demote,
                 (unsigned long long) ds.swap, (unsigned long long) ds.fill_enq,
                 (unsigned long long) ds.fill_pred_enq,
                 (unsigned long long) (ds.evict_recon + ds.evict_room),
                 (unsigned long long) ds.ol_pend, (unsigned long long) ds.ol_resfail,
                 (unsigned long long) ds.ol_room, (unsigned long long) ds.ol_evict_ok,
                  (unsigned long long) ds.pred_offered, (unsigned long long) ds.pred_hit,
                  (unsigned long long) ds.pred_expired, (unsigned long long) ds.pred_fill_used,
                  (unsigned long long) ds.pred_fill_drop, binbuf);
    for (int32_t il = 0; il < n_layer; ++il) {
        const int32_t dev  = dev_of_layer(il);
        const int64_t cost = (int64_t) cfg_.row_bytes(il, cfg_.geom_user);
        int32_t min_rows = 1, n_rows = 0, n_used = 0;
        if (regions_[(size_t) il] != nullptr) {
            min_rows = regions_[(size_t) il]->min_rows();
            n_rows   = regions_[(size_t) il]->n_rows();
            n_used   = regions_[(size_t) il]->n_used();
        }
        std::fprintf(f, "%d %d %lld %d %d %d", il, dev, (long long) cost,
                     min_rows, n_rows, n_used);
        for (int32_t e = 0; e < n_expert; ++e) {
            const uint32_t key = (uint32_t) il * (uint32_t) n_expert + (uint32_t) e;
            // the ranking statistic actually used (the CUSTOM counts by default)
            std::fprintf(f, " %.6g", rank_of(key));
        }
        std::fprintf(f, "\n");
    }
    std::fclose(f);
    dbg_dump_wrote_ = true;
    // the absolute path (the CWD-relative name is hard to locate afterwards)
    char abs_path[4096];
    if (_fullpath(abs_path, dbg_score_dump_path_.c_str(), sizeof(abs_path)) != nullptr) {
        std::fprintf(stderr, "DBG_SCORE_DUMP: wrote %s\n", abs_path);
    } else {
        std::fprintf(stderr, "DBG_SCORE_DUMP: wrote %s\n", dbg_score_dump_path_.c_str());
    }
    std::fflush(stderr);
}

// TEMP (expert-stream debug): the per-layer VRAM fill (removed before the
// final acceptance)
void llama_moe_tier::dbg_vram_fill(std::vector<int32_t> * used, std::vector<int32_t> * cap) const {
    used->assign((size_t) cfg_.n_layer, 0);
    cap->assign((size_t) cfg_.n_layer, 0);
    for (int32_t il = 0; il < cfg_.n_layer; ++il) {
        if (regions_[(size_t) il] == nullptr) {
            continue;
        }
        (*used)[(size_t) il] = regions_[(size_t) il]->n_used();
        (*cap)[(size_t) il]  = regions_[(size_t) il]->n_rows();
    }
}

void llama_moe_tier::set_vram_budget(int64_t bytes) {
    std::lock_guard<std::mutex> lock(budget_mu_);
    vram_budget_.assign(1, bytes);
}

void llama_moe_tier::set_vram_budget_dev(const int64_t * per_dev, int32_t n_dev) {
    std::lock_guard<std::mutex> lock(budget_mu_);
    vram_budget_.assign((size_t) n_dev, 0);
    for (int32_t d = 0; d < n_dev; ++d) {
        vram_budget_[(size_t) d] = per_dev[d];
    }
}

int64_t llama_moe_tier::vram_budget() const {
    std::lock_guard<std::mutex> lock(budget_mu_);
    int64_t total = 0;
    for (const int64_t b : vram_budget_) {
        total += b;
    }
    return total;
}

void llama_moe_tier::activate(int32_t il) {
    if (il < 0 || il >= (int32_t) cfg_.n_layer || gate_.activate == nullptr) {
        return;
    }
    gate_.activate(il, gate_.user); // waits until the layer is marked COMPUTE
}

bool llama_moe_tier::claim_layer(int32_t il) {
    if (il < 0 || il >= (int32_t) cfg_.n_layer) {
        return false;
    }
    return gate_.claim == nullptr || gate_.claim(il, gate_.user);
}

void llama_moe_tier::release_layer(int32_t il) {
    if (gate_.release != nullptr) {
        gate_.release(il, gate_.user);
    }
}

bool llama_moe_tier::wait_layer(int32_t il) {
    if (il < 0 || il >= (int32_t) regions_.size() || regions_[(size_t) il] == nullptr) {
        return true; // an inert layer
    }
    return tr_.wait ? tr_.wait(&lctx_[(size_t) il]) : true;
}

bool llama_moe_tier::in_vram(int32_t il, uint32_t key) const {
    return regions_[(size_t) il] != nullptr && regions_[(size_t) il]->row_of(key) > 0;
}

void * llama_moe_tier::vram_ptr(int32_t il, uint32_t key) const {
    return regions_[(size_t) il] != nullptr ? regions_[(size_t) il]->row_ptr(key) : nullptr;
}

int32_t llama_moe_tier::vram_row(int32_t il, uint32_t key) const {
    return regions_[(size_t) il] != nullptr ? regions_[(size_t) il]->row_of(key) : 0;
}

bool llama_moe_tier::in_ram(uint32_t key) const {
    return loader_.in_ram(key);
}

void * llama_moe_tier::ram_ptr(uint32_t key) const {
    return loader_.ram_ptr(key);
}

void llama_moe_tier::request_fill_and_wait() {
    if (fill_done_.load(std::memory_order_acquire)) {
        return; // one-shot: already filled
    }
    fill_req_.store(true, std::memory_order_release);
    cv_.notify_all(); // wake the manager, the fill runs at its next tick
    if (!thread_.joinable()) {
        return; // the background thread is off (the tests): the fill runs at
                // the next tick_once
    }
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this] {
        return fill_done_.load(std::memory_order_acquire) ||
               !running_.load(std::memory_order_acquire);
    });
}

void llama_moe_tier::wait_flush() {
    if (!thread_.joinable()) {
        return; // the background thread is off (the tests)
    }
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this] {
        return flush_done_.load(std::memory_order_acquire) ||
               !running_.load(std::memory_order_acquire);
    });
}
