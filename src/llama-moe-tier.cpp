#include "llama-moe-tier.h"

#include <algorithm>
#include <chrono>
#include <cstdio> // TEMP: the periodic debug log (removed before acceptance)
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

    llama_moe_score::config scfg = { cfg.n_layer, cfg.n_expert, cfg.tau };
    if (!score_.init(scfg)) {
        for (auto & r : regions_) {
            r->release();
        }
        return false;
    }

    const size_t n = (size_t) cfg.n_layer * (size_t) cfg.n_expert;
    pend_.assign(n, 0);
    last_move_.assign(n, -1e300); // the cooldown always passes on the first move
    in_fill_.assign(n, 0);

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
            // wake early on a pending fill request (the one-shot block fill
            // must not wait for the tick deadline; the request is one-shot,
            // so the predicate is false again once the fill is done), or on
            // the shutdown
            cv_.wait_until(lock, next, [this] {
                return !running_.load(std::memory_order_acquire) ||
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
        next += period;
        tick_once(dt);
        // TEMP: the periodic occupancy log (every ~20 ticks = ~2 s)
        if ((++dbg_tick_n_ % 20) == 0) {
            dbg_log_tick();
        }
    }
}

void llama_moe_tier::tick_once(double dt) {
    score_.advance(dt);
    t_ += dt;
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
                    const float sa = score_.score_of(a);
                    const float sb = score_.score_of(b);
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
            const float sa = score_.score_of(a);
            const float sb = score_.score_of(b);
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

bool llama_moe_tier::cross_ok(uint32_t key) const {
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
        // the per-layer reconcile (skip the inert layers; the WORKER claim
        // defers the compute-active layer to the next tick)
        for (int32_t il = 0; il < n_layer; ++il) {
            if (regions_[(size_t) il] == nullptr) {
                continue; // an inert layer
            }
            if (!claim_layer(il)) {
                continue;
            }
            reconcile_layer(il, in_set);
            release_layer(il);
        }
        // the hole recovery: consume the compaction demands posted by the
        // promotes that hit the region_full gate (after the layer reconcile,
        // so a demand posted this tick is acted on this tick)
        compact_requested();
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
            const float sa = score_.score_of(a);
            const float sb = score_.score_of(b);
            return sa < sb || (sa == sb && a < b);
        });
        for (uint32_t key : bound_keys) {
            if (pool <= bound) {
                break;
            }
            if (in_set[(size_t) key] != 0) {
                continue;
            }
            const int64_t bytes = (int64_t) loader_.ram_bytes(key);
            if (loader_.drop(key)) {
                pool -= bytes;
                dbg_evict_recon_.fetch_add(1, std::memory_order_relaxed);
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
            const float sa = score_.score_of(a);
            const float sb = score_.score_of(b);
            return sa > sb || (sa == sb && a < b);
        });
        int filled = 0; // the per-tick enqueue count (the cap below)
        std::vector<uint32_t> batch; // the candidates of this tick (the enqueue is one critical section)
        for (uint32_t key : keys) {
            if (score_.score_of(key) <= 0.0f) {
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

void llama_moe_tier::reconcile_layer(int32_t il, const std::vector<uint8_t> & in_set) {
    const int32_t n_expert = cfg_.n_expert;
    // the entering (target, not resident) and the leaving (resident, not target)
    std::vector<uint32_t> to_add, to_remove;
    for (int32_t e = 0; e < n_expert; ++e) {
        const uint32_t key = (uint32_t) il * (uint32_t) n_expert + (uint32_t) e;
        const bool resident = regions_[(size_t) il]->row_of(key) > 0;
        const bool target   = in_set[(size_t) key] != 0;
        if (target && !resident) {
            to_add.push_back(key);
        } else if (resident && !target) {
            to_remove.push_back(key);
        }
    }
    if (to_add.empty() && to_remove.empty()) {
        return;
    }
    // entering by score desc, leaving by score asc (the swap pairs the best in
    // with the worst out)
    std::sort(to_add.begin(), to_add.end(), [this](uint32_t a, uint32_t b) {
        return score_.score_of(a) > score_.score_of(b);
    });
    std::sort(to_remove.begin(), to_remove.end(), [this](uint32_t a, uint32_t b) {
        return score_.score_of(a) < score_.score_of(b);
    });
    // the in-place swaps (no row-count change, no reallocation, plan 2.6)
    const int32_t n_swap = (int32_t) std::min(to_add.size(), to_remove.size());
    for (int32_t i = 0; i < n_swap; ++i) {
        const uint32_t key_in  = to_add[(size_t) i];
        const uint32_t key_out = to_remove[(size_t) i];
        if (score_.score_of(key_in) <= score_.score_of(key_out)) {
            continue; // no score-lowering swap
        }
        if (!cross_ok(key_in)) {
            continue; // the hysteresis or the cooldown is not met
        }
        do_swap(il, key_in, key_out, in_set);
    }
    // the remaining entering: promote into a hole or a grow
    for (size_t i = (size_t) n_swap; i < to_add.size(); ++i) {
        if (cross_ok(to_add[i])) {
            do_promote(il, to_add[i], in_set);
        }
    }
    // the remaining leaving: demote to a hole
    for (size_t i = (size_t) n_swap; i < to_remove.size(); ++i) {
        if (cross_ok(to_remove[i])) {
            do_demote(il, to_remove[i], in_set);
        }
    }
}

// the promote cascade (the I1 fix): the coldest resident of the layer is the
// demote victim (the incoming expert must be strictly hotter; the score guard
// is the ratchet, the composition only improves). No hysteresis gate on the
// make-room demote (the capacity constraint is real, not a cutoff crossing);
// the cooldown still gates the reverse promote, so a demoted expert does not
// bounce back immediately
bool llama_moe_tier::make_room(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set) {
    moe_vram::region & reg = *regions_[(size_t) il];
    const float sin = score_.score_of(key);
    int32_t victim = -1;
    float vscore = sin;
    for (int32_t r = reg.min_rows(); r < reg.n_rows(); ++r) {
        const uint32_t k = reg.key_at(r);
        if (k == UINT32_MAX) {
            continue; // a hole: the region is full on the gate path, none here
        }
        const float s = score_.score_of(k);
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
        const float sa = score_.score_of(a);
        const float sb = score_.score_of(b);
        return sa < sb || (sa == sb && a < b);
    });
    for (uint32_t key : keys) {
        if (in_set[(size_t) key] != 0) {
            continue; // the VRAM target: keep its RAM copy
        }
        if (loader_.drop(key)) {
            dbg_evict_room_.fetch_add(1, std::memory_order_relaxed);
        }
        slot = ram_.allocate(sz);
        if (slot != nullptr) {
            return slot;
        }
    }
    return nullptr; // the eviction could not free the room (the pending refs)
}

void llama_moe_tier::do_promote(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set) {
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
                    return; // the device is full: defer to a later tick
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
        return;
    }
    void * row = reg.row_alloc(key); // reuses a hole or grows
    if (row == nullptr) {
        dbg_promote_row_.fetch_add(1, std::memory_order_relaxed);
        return; // the gate or the backend refused (defer)
    }
    const size_t sz = cfg_.row_bytes(il, cfg_.geom_user);
    if (!tr_.h2d(row, rptr, sz, &lctx_[(size_t) il])) {
        dbg_promote_h2d_.fetch_add(1, std::memory_order_relaxed);
        reg.row_free(key); // roll back the row
        wait_layer(il); // the row_alloc grow may have relocated: drain the copy
        return;
    }
    wait_layer(il); // the async copy still reads the slot
    loader_.drop(key); // free the RAM copy (a VRAM expert has no RAM copy)
    dbg_promote_.fetch_add(1, std::memory_order_relaxed);
    mark_move(key);
}

void llama_moe_tier::do_demote(int32_t il, uint32_t key, const std::vector<uint8_t> & in_set) {
    dbg_demote_att_.fetch_add(1, std::memory_order_relaxed);
    moe_vram::region & reg = *regions_[(size_t) il];
    const int32_t r0 = reg.row_of(key);
    if (r0 <= 0) {
        return;
    }
    const size_t sz = cfg_.row_bytes(il, cfg_.geom_user);
    const void * row = reg.row_ptr(key);
    // recreate the RAM copy from the device row (the D2H), then free the row
    void * slot = make_ram_room(sz, in_set);
    if (slot == nullptr) {
        return; // bounded, defer
    }
    if (!tr_.d2h(slot, row, sz, &lctx_[(size_t) il])) {
        ram_.free_list_put(slot, sz);
        return;
    }
    wait_layer(il); // the async copy still writes the slot
    if (!ram_.bind(key, slot, sz)) {
        ram_.free_list_put(slot, sz); // already bound: the existing slot holds the same bytes
    }
    reg.row_free(key); // the hole, reused by the next promotion
    dbg_demote_.fetch_add(1, std::memory_order_relaxed);
    mark_move(key);
}

void llama_moe_tier::do_swap(int32_t il, uint32_t key_in, uint32_t key_out, const std::vector<uint8_t> & in_set) {
    dbg_swap_att_.fetch_add(1, std::memory_order_relaxed);
    moe_vram::region & reg = *regions_[(size_t) il];
    const int32_t r = reg.row_of(key_out);
    if (r <= 0) {
        return; // stale: key_out is not resident
    }
    const size_t sz = cfg_.row_bytes(il, cfg_.geom_user);
    void * row = reg.row_ptr(key_out); // the row to reuse in place
    void * rptr_in = loader_.ram_ptr(key_in);
    if (rptr_in == nullptr) {
        return; // stale: key_in is not in RAM
    }
    // 1. D2H: key_out's row -> a fresh RAM slot (recreate its RAM copy)
    void * slot_out = make_ram_room(sz, in_set);
    if (slot_out == nullptr) {
        return; // bounded, defer
    }
    if (!tr_.d2h(slot_out, row, sz, &lctx_[(size_t) il])) {
        ram_.free_list_put(slot_out, sz);
        return;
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
        return;
    }
    wait_layer(il); // the async copy still reads the slot
    // 3. the row now holds key_in; free key_in's RAM copy (VRAM has no RAM copy)
    reg.row_rebind(r, key_in);
    loader_.drop(key_in);
    dbg_swap_.fetch_add(1, std::memory_order_relaxed);
    mark_move(key_in);
    mark_move(key_out);
}

void llama_moe_tier::record_hit(uint32_t key) {
    score_.record_hit(key);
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
