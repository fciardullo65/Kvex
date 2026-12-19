// Synthetic tests for the tier manager (the new tiered-streaming design,
// plan steps 4-7; no GPU). A host mock of the device transport records the
// alloc / free / h2d / d2h calls and fires the copies synchronously; a fake
// gate models the per-layer compute claim (the idle / compute / worker
// machine). The skeleton tests drive the
// background thread (the score advances from the recorded hits, the shutdown
// drains cleanly). The reconcile tests run with background_thread off and
// drive tick_once with a controlled dt: the promote (RAM -> VRAM, the RAM
// drop), the in-place swap (the same row, the RAM copy recreated), the
// score-guarded swap (an equal-score swap is deferred), the demote (VRAM ->
// RAM, the hole), the hysteresis (N consecutive ticks) and the cooldown, the
// active-layer gate skip, the RAM tier (the prefill fill, the eviction at
// the bound, the VRAM tier never evicted), and the one-shot block fill at
// the prefill -> decode boundary (the single-allocation reserve, the pool
// slot release, the gated-layer deferral).

#include "llama-moe-tier.h"
#include "llama-moe-loader.h"
#include "llama-moe-ram.h"
#include "llama-mmap.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

// the loader's default_read references these (the test uses a fake reader),
// so the stubs satisfy the linker without pulling in llama-mmap.cpp
void llama_file::seek(size_t, int) const {}
void llama_file::read_raw(void *, size_t) {}

static int g_checks = 0;
static int g_fail   = 0;

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

static void check_impl(bool ok, const char * what, int line) {
    g_checks += 1;
    if (!ok) {
        g_fail += 1;
        std::printf("FAIL %d %s\n", line, what);
    }
}

#define CHECK_EQ(a, b) do { \
    const auto va_ = (a); \
    const auto vb_ = (b); \
    if (!(va_ == vb_)) { \
        g_fail += 1; \
        std::printf("FAIL %d %s != %s\n", __LINE__, #a, #b); \
    } \
    g_checks += 1; \
} while (0)

static bool all_bytes(const void * p, size_t n, uint8_t c) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) {
        if (b[i] != c) {
            return false;
        }
    }
    return true;
}

// the host mock of the device transport. A global so the transport's function
// pointers (which carry the per-layer context, not the mock) reach the counters
struct mock_tr {
    int allocs = 0, frees = 0, h2ds = 0, d2hs = 0, waits = 0;
    bool fail_alloc = false;
    // the free_bytes hook: armed by the tests that exercise the region_full
    // gate (the real-time grow cap); off = the hook returns false (the cap is
    // skipped, the hook-disabled behaviour)
    bool free_ok = false;
    size_t free_now = 0;
    void reset() { allocs = frees = h2ds = d2hs = waits = 0; fail_alloc = false; free_ok = false; free_now = 0; }
};
static mock_tr g_mock;

static void * mock_dev_alloc(size_t bytes, void * /*lctx*/) {
    if (g_mock.fail_alloc) {
        return nullptr;
    }
    void * p = std::malloc(bytes);
    if (p != nullptr) {
        std::memset(p, 0, bytes);
        g_mock.allocs += 1;
    }
    return p;
}
static void mock_dev_free(void * ptr, size_t bytes, void * /*lctx*/) {
    (void) bytes;
    if (ptr != nullptr) {
        std::free(ptr);
        g_mock.frees += 1;
    }
}
static bool mock_h2d(void * dst, const void * src, size_t bytes, void * /*lctx*/) {
    if (dst == nullptr || src == nullptr) {
        return false;
    }
    std::memcpy(dst, src, bytes);
    g_mock.h2ds += 1;
    return true;
}
static bool mock_d2h(void * dst, const void * src, size_t bytes, void * /*lctx*/) {
    if (dst == nullptr || src == nullptr) {
        return false;
    }
    std::memcpy(dst, src, bytes);
    g_mock.d2hs += 1;
    return true;
}
static bool mock_wait(void * /*lctx*/) {
    g_mock.waits += 1;
    return true;
}
static bool mock_free_bytes(void * /*lctx*/, size_t * out) {
    if (!g_mock.free_ok) {
        return false; // not armed: the real-time cap is skipped
    }
    *out = g_mock.free_now;
    return true;
}

// the fake per-layer compute gate: models the idle / compute / worker
// machine the engine wires. A missed release leaves the state at worker and
// surfaces as a failed claim at the next tick
struct mock_gate {
    std::atomic<int32_t> st{ 0 }; // 0 = idle, 1 = compute, 2 = worker
    static bool can_touch(int32_t, void * user) {
        return ((mock_gate *) user)->st.load(std::memory_order_acquire) != 1;
    }
    static void activate(int32_t, void * user) {
        mock_gate * g = (mock_gate *) user;
        int32_t expected = 0;
        while (!g->st.compare_exchange_weak(expected, 1, std::memory_order_acq_rel)) {
            expected = 0;
        }
    }
    static bool claim(int32_t, void * user) {
        mock_gate * g = (mock_gate *) user;
        int32_t expected = 0;
        return g->st.compare_exchange_strong(expected, 2, std::memory_order_acq_rel);
    }
    static void release(int32_t, void * user) {
        ((mock_gate *) user)->st.store(0, std::memory_order_release);
    }
};

// the per-layer row bytes (a single size for the test)
static size_t fixed_row_bytes(int32_t, void * user) {
    return *(size_t *) user;
}

// the constant of the test min_rows callback (0 = the default, 1 row)
static int32_t g_min_rows_k = 0;
static int32_t test_min_rows(int32_t, void *) {
    return g_min_rows_k;
}

// the per-layer row bytes of the compaction test: the layer 1 rows are 3x
// the layer 0 ones, so the fair-share slice (300 bytes) holds 3 rows for
// layer 0 and 1 row for layer 1
static size_t t20_row_bytes(int32_t il, void * /*user*/) {
    return il == 0 ? 100 : 300;
}

// the fake loader source and reader (one expert, one region)
struct fake_src {
    std::vector<llama_moe_expert_desc> descs;
};
static const llama_moe_expert_desc * src_desc(uint32_t key, void * user) {
    fake_src * s = (fake_src *) user;
    for (auto & d : s->descs) {
        if (d.key == key) {
            return &d;
        }
    }
    return nullptr;
}
static size_t src_alloc(uint32_t key, void * user) {
    const llama_moe_expert_desc * d = src_desc(key, user);
    return d ? d->alloc_bytes : 0;
}
struct fake_ssd {
    std::vector<char> data;
};
static bool fake_read(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user) {
    fake_ssd * ssd = (fake_ssd *) user;
    if (file_idx != 0 || offset + length > ssd->data.size()) {
        return false;
    }
    std::memcpy(dest, ssd->data.data() + offset, length);
    return true;
}

// the reconcile-test environment: a manager with background_thread off (the
// test drives the ticks via tick_once) and a per-test config. A fake SSD (one
// region per expert) and a fake expert source back the loader, so the RAM
// fill test exercises the real load path. The reconcile tests bind the RAM
// slots directly (bind_ram). The tier is declared last so it is destroyed
// before the RAM and the loader it references.
struct env {
    size_t rb;
    int32_t n_live = 0; // the live layers (the trailing ones are inert)
    llama_moe_ram ram;
    mock_gate gate;
    std::vector<char> ssd;
    std::vector<llama_moe_expert_desc> descs;
    llama_moe_loader ld;
    llama_moe_tier tier;

    static const llama_moe_expert_desc * src_desc(uint32_t key, void * user) {
        env * e = (env *) user;
        for (auto & d : e->descs) {
            if (d.key == key) {
                return &d;
            }
        }
        return nullptr;
    }
    static size_t src_alloc(uint32_t key, void * user) {
        env * e = (env *) user;
        for (auto & d : e->descs) {
            if (d.key == key) {
                return d.alloc_bytes;
            }
        }
        return 0;
    }
    static size_t inert_row_bytes(int32_t il, void * user) {
        env * e = (env *) user;
        return il < e->n_live ? e->rb : 0;
    }
    static bool read(uint16_t /*file_idx*/, size_t offset, size_t length, void * dest, void * user) {
        env * e = (env *) user;
        if (offset + length > e->ssd.size()) {
            return false;
        }
        std::memcpy(dest, e->ssd.data() + offset, length);
        return true;
    }

    // ram_cap = the tier bound (the eviction bound); alloc_cap = the RAM
    // allocator hard cap (0 = dynamic); the pool may go over the bound (the
    // on-demand dispatch loads), the manager evicts it back
    env(int n_layer, int n_expert, size_t row_bytes, int hyst, double cooldown,
        int64_t ram_cap = 0, int64_t alloc_cap = 0, int n_inert = 0, int min_rows_k = 0,
        int fill_per_tick = 0, int pred_per_tick = 0, bool strata = false,
        double min_gain = 1.2, double move_div = 0.0, double decay_period_s = 0.0)
        : rb(row_bytes),
          n_live(n_layer - n_inert),
          ssd((size_t) n_layer * (size_t) n_expert * row_bytes, 0),
          ld({ env::src_desc, env::src_alloc, this }, ram, { env::read, this }),
          tier(ram, ld) {
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < n_expert; ++e) {
                const uint32_t key = (uint32_t) il * (uint32_t) n_expert + (uint32_t) e;
                descs.push_back({ key, { { 0, (size_t) key * row_bytes, row_bytes, 0 } }, row_bytes });
            }
        }
        llama_moe_ram::config rc;
        rc.cap_bytes = alloc_cap;
        ram.init(rc);
        llama_moe_tier::config cfg;
        cfg.n_layer = n_layer;
        cfg.n_expert = n_expert;
        cfg.tau = 1e6; // a near-infinite window: the decay is negligible in the tests
        cfg.background_thread = false;
        cfg.hyst_ticks = hyst;
        cfg.cooldown_s = cooldown;
        cfg.grow_rows = 1;
        cfg.row_bytes = n_inert > 0 ? inert_row_bytes : fixed_row_bytes;
        cfg.geom_user = n_inert > 0 ? this : (void *) &rb;
        cfg.max_expert_bytes = row_bytes;
        cfg.ram_cap_bytes = ram_cap;
        if (fill_per_tick > 0) {
            cfg.ram_fill_per_tick = fill_per_tick;
        }
        if (pred_per_tick > 0) {
            cfg.ram_fill_pred_per_tick = pred_per_tick;
        }
        if (min_rows_k > 0) {
            g_min_rows_k = min_rows_k; // the callback is only read at the region init
            cfg.min_rows = test_min_rows;
        }
        if (strata) {
            cfg.use_strata = true;
            cfg.strata_min_gain = min_gain;
            // the turnover is off by default (the counts are the exact
            // cumulative hits); decay_period_s > 0 turns it on: every
            // decay_period_s of tier time all counts multiply by 0.3
            if (decay_period_s > 0.0) {
                cfg.strata_decay = true;
                cfg.strata_decay_period_s = decay_period_s;
            }
        }
        cfg.move_divergence_threshold = move_div;
        llama_moe_tier::transport tr = { mock_dev_alloc, mock_dev_free, mock_h2d, mock_d2h, mock_wait, mock_free_bytes };
        llama_moe_tier::gate gt = { mock_gate::can_touch, mock_gate::activate, mock_gate::claim, mock_gate::release, &gate };
        tier.init(cfg, tr, gt);
    }
    // bind a RAM slot for the expert (the direct SSD -> RAM equivalent)
    void bind_ram(uint32_t key, char fill) {
        void * slot = ram.allocate(rb);
        if (slot != nullptr) {
            std::memset(slot, fill, rb);
            ram.bind(key, slot, rb);
        }
    }
};

int main() {
    const size_t RB = 200; // the per-layer row bytes

    // --- test 1: the init wires each region, the ticks advance the score ---
    {
        g_mock.reset();
        mock_gate gate;
        llama_moe_ram ram;
        ram.init({});
        fake_ssd ssd;
        ssd.data.assign(200, 0x5A);
        fake_src src;
        src.descs.push_back({ 0, { {0, 0, 200, 0} }, 200 });
        llama_moe_loader::expert_source esrc = { src_desc, src_alloc, &src };
        llama_moe_loader::range_reader    rr   = { fake_read, &ssd };
        llama_moe_loader ld(esrc, ram, rr);

        llama_moe_tier::config cfg;
        cfg.n_layer = 2;
        cfg.n_expert = 8;
        cfg.tau = 100.0;
        cfg.tick_period_ms = 10;
        cfg.grow_rows = 4;
        cfg.row_bytes = fixed_row_bytes;
        cfg.geom_user = (void *) &RB;
        cfg.max_expert_bytes = RB;

        llama_moe_tier::transport tr = { mock_dev_alloc, mock_dev_free, mock_h2d, mock_d2h, mock_wait };
        llama_moe_tier::gate gt = { mock_gate::can_touch, mock_gate::activate, mock_gate::claim, mock_gate::release, &gate };

        llama_moe_tier tier(ram, ld);
        CHECK(tier.init(cfg, tr, gt));
        CHECK(tier.ok());
        // each region was created with its zero row (one device alloc per layer)
        CHECK_EQ(g_mock.allocs, 2);
        CHECK_EQ(tier.region(0).n_rows(), 1);
        CHECK_EQ(tier.region(1).n_rows(), 1);
        // no expert is resident yet (no VRAM row, no RAM slot)
        CHECK(!tier.in_vram(0, 0));
        CHECK_EQ(tier.vram_row(0, 0), 0);
        CHECK(tier.vram_ptr(0, 0) == nullptr);
        CHECK(!tier.in_ram(0));

        // record some hits, let the ticks fold them into the score. No VRAM
        // budget (0): the reconcile is a no-op, the regions stay at the zero
        // row, so the shutdown frees only the two initial buffers
        for (int i = 0; i < 5; ++i) {
            tier.record_hit(3); // layer 0, expert 3 (key 3)
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(80)); // ~8 ticks
        CHECK(tier.score().score_of(3) > 4.0f); // the 5 hits folded (minus tiny decay)
        CHECK_EQ(tier.region(0).n_rows(), 1);   // no promotion, the budget is 0

        tier.stop();
        // the regions were released (the device buffers freed back to the mock)
        CHECK_EQ(g_mock.frees, 2);
    }

    // --- test 2: an invalid config fails without starting the thread ---
    {
        g_mock.reset();
        mock_gate gate;
        llama_moe_ram ram;
        ram.init({});
        llama_moe_loader::expert_source esrc = { src_desc, src_alloc, nullptr };
        llama_moe_loader::range_reader    rr   = { fake_read, nullptr };
        llama_moe_loader ld(esrc, ram, rr);

        llama_moe_tier::config cfg;
        cfg.n_layer = 0; // invalid
        cfg.row_bytes = fixed_row_bytes;
        llama_moe_tier::transport tr = { mock_dev_alloc, mock_dev_free, mock_h2d, mock_d2h, mock_wait };
        llama_moe_tier::gate gt = { mock_gate::can_touch, mock_gate::activate, mock_gate::claim, mock_gate::release, &gate };

        llama_moe_tier tier(ram, ld);
        CHECK(!tier.init(cfg, tr, gt));
        CHECK(!tier.ok());
        tier.stop(); // safe: the thread never started
        CHECK_EQ(g_mock.allocs, 0);
    }

    // --- test 3: a single layer, clean shutdown (no use-after-free) ---
    {
        g_mock.reset();
        mock_gate gate;
        llama_moe_ram ram;
        ram.init({});
        fake_ssd ssd;
        ssd.data.assign(200, 0);
        fake_src src;
        src.descs.push_back({ 0, { {0, 0, 200, 0} }, 200 });
        llama_moe_loader::expert_source esrc = { src_desc, src_alloc, &src };
        llama_moe_loader::range_reader    rr   = { fake_read, &ssd };
        llama_moe_loader ld(esrc, ram, rr);

        llama_moe_tier::config cfg;
        cfg.n_layer = 1;
        cfg.n_expert = 4;
        cfg.tick_period_ms = 20;
        cfg.grow_rows = 2;
        cfg.row_bytes = fixed_row_bytes;
        cfg.geom_user = (void *) &RB;
        cfg.max_expert_bytes = RB;
        llama_moe_tier::transport tr = { mock_dev_alloc, mock_dev_free, mock_h2d, mock_d2h, mock_wait };
        llama_moe_tier::gate gt = { mock_gate::can_touch, mock_gate::activate, mock_gate::claim, mock_gate::release, &gate };

        llama_moe_tier tier(ram, ld);
        CHECK(tier.init(cfg, tr, gt));
        CHECK_EQ(g_mock.allocs, 1);
        tier.record_hit(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        tier.stop();
        CHECK_EQ(g_mock.frees, 1);
    }

    // --- test 4: the promote (RAM -> VRAM, the row alloc, the H2D, the RAM drop) ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true); // the steady-state reconcile (tests 4-10)
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.score().set_score(0, 10.0f);
        e.bind_ram(0, 0x11);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0));
        CHECK_EQ(e.tier.vram_row(0, 0), 1);
        CHECK(!e.tier.in_ram(0));                        // a VRAM expert has no RAM copy
        CHECK_EQ(e.ram.free_list_bytes(), (int64_t) RB); // the dropped slot, back to the free list
        CHECK(all_bytes(e.tier.vram_ptr(0, 0), RB, 0x11)); // the H2D copied the RAM content
        CHECK_EQ(e.tier.region(0).n_rows(), 2);
        CHECK_EQ(g_mock.allocs, 2);  // the zero row + the grow
        CHECK_EQ(g_mock.frees, 1);   // the staged relocate frees the old buffer
        CHECK_EQ(g_mock.d2hs, 1);    // the staged relocate
        CHECK_EQ(g_mock.h2ds, 2);    // the staged relocate + the promote H2D
    }

    // --- test 5: the in-place swap (the same row, the RAM copy recreated) ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true); // the steady-state reconcile (tests 4-10)
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.score().set_score(0, 10.0f);
        e.bind_ram(0, 0x11);
        e.tier.tick_once(1.0); // promote key 0
        CHECK(e.tier.in_vram(0, 0));
        const int32_t row0 = e.tier.vram_row(0, 0);
        // a higher-score expert takes the place: the same row is reused
        e.tier.score().set_score(1, 20.0f);
        e.bind_ram(1, 0x22);
        e.tier.tick_once(1.0); // swap key 1 in, key 0 out
        CHECK(e.tier.in_vram(0, 1));
        CHECK_EQ(e.tier.vram_row(0, 1), row0); // the same row
        CHECK_EQ(e.tier.vram_row(0, 0), 0);
        CHECK(all_bytes(e.tier.vram_ptr(0, 1), RB, 0x22)); // the H2D overwrote the row
        CHECK(e.tier.in_ram(0)); // key 0's RAM copy was recreated by the D2H
        CHECK(all_bytes(e.tier.ram_ptr(0), RB, 0x11));
        CHECK(!e.tier.in_ram(1)); // a VRAM expert has no RAM copy
        CHECK_EQ(e.tier.region(0).n_rows(), 2); // the swap never resizes
        CHECK_EQ(g_mock.allocs, 2);
        CHECK_EQ(g_mock.frees, 1); // the grow only; the swap reuses the row
        CHECK_EQ(g_mock.d2hs, 2);  // the staged relocate + the swap D2H
        CHECK_EQ(g_mock.h2ds, 3);  // the staged relocate + the promote + the swap H2D
    }

    // --- test 5b: the GPU map deltas (leva D): promote/swap/demote emit, the
    // drain returns them and clears the queue ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget((int64_t) RB);
        std::vector<llama_moe_tier::residency_delta> ds;

        // an empty drain before any move
        CHECK_EQ(e.tier.drain_deltas(0, ds), 0);
        CHECK(ds.empty());

        // the promote of key 0: one ADD on its row
        e.tier.score().set_score(0, 10.0f);
        e.bind_ram(0, 0x11);
        e.tier.tick_once(1.0);
        CHECK_EQ(e.tier.drain_deltas(0, ds), 1);
        CHECK_EQ(ds[0].op, llama_moe_tier::DELTA_ADD);
        CHECK_EQ(ds[0].key, 0u);
        CHECK_EQ(ds[0].row, e.tier.vram_row(0, 0));
        // the drain clears the queue: a second drain is empty
        CHECK_EQ(e.tier.drain_deltas(0, ds), 0);

        // the swap (key 1 in, key 0 out): one REMOVE + one ADD on the same row
        e.tier.score().set_score(1, 20.0f);
        e.bind_ram(1, 0x22);
        e.tier.tick_once(1.0);
        CHECK_EQ(e.tier.drain_deltas(0, ds), 2);
        bool saw_remove0 = false, saw_add1 = false;
        for (const auto & d : ds) {
            if (d.op == llama_moe_tier::DELTA_REMOVE && d.key == 0) {
                saw_remove0 = true;
            }
            if (d.op == llama_moe_tier::DELTA_ADD && d.key == 1) {
                saw_add1 = true;
            }
        }
        CHECK(saw_remove0);
        CHECK(saw_add1);
        CHECK_EQ(e.tier.drain_deltas(0, ds), 0);

        // the demote (the budget drops to zero: the resident leaves the target)
        e.tier.set_vram_budget(0);
        e.tier.tick_once(1.0);
        CHECK_EQ(e.tier.drain_deltas(0, ds), 1);
        CHECK_EQ(ds[0].op, llama_moe_tier::DELTA_REMOVE);
        CHECK_EQ(ds[0].key, 1u);
        CHECK(!e.tier.in_vram(0, 1));
        CHECK_EQ(e.tier.drain_deltas(0, ds), 0);
    }

    // --- test 6: an equal-score swap is deferred (the score guard) ---
    // Two layers, uniform rows, a budget of two rows. key 4 (the higher score)
    // fills one row; in layer 0 the resident key 1 (key 1) and the entering
    // key 0 (key 0) tie on the score: the tie goes to the lower key (key 0),
    // so the swap would lower nothing and is skipped (both stay as they are)
    {
        g_mock.reset();
        env e(2, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true); // the steady-state reconcile (tests 4-10)
        e.tier.set_vram_budget(2 * (int64_t) RB);
        e.tier.score().set_score(1, 10.0f); // layer 0, expert 1
        e.tier.score().set_score(4, 50.0f); // layer 1, expert 0
        e.bind_ram(1, 0x11);
        e.bind_ram(4, 0x44);
        e.tier.tick_once(1.0); // promote key 1 (layer 0) and key 4 (layer 1)
        CHECK(e.tier.in_vram(0, 1));
        CHECK(e.tier.in_vram(1, 4));
        const int a1 = g_mock.allocs, f1 = g_mock.frees;
        const int d1 = g_mock.d2hs, h1 = g_mock.h2ds;
        // key 0 ties with the resident key 1: the tie goes to key 0 (lower key).
        // The score is pre-decayed by one tick so the two are bit-equal when
        // the reconcile runs (key 1 was already decayed by the first tick)
        const float decay = (float) std::exp(-1.0 / 1e6);
        e.tier.score().set_score(0, 10.0f * decay);
        e.bind_ram(0, 0x00);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 1)); // key 1 was not demoted (the swap was skipped)
        CHECK(!e.tier.in_vram(0, 0)); // key 0 was not promoted either
        CHECK_EQ(e.tier.region(0).n_rows(), 2);
        CHECK_EQ(g_mock.allocs, a1); // no move at all
        CHECK_EQ(g_mock.frees, f1);
        CHECK_EQ(g_mock.d2hs, d1);
        CHECK_EQ(g_mock.h2ds, h1);
    }

    // --- test 6c: the strata min_gain swap gate: a swap needs a real count gap
    // (count_in >= min_gain * count_out), so a near-tie at the top-K boundary
    // does not thrash the set ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 0, 0, 0, 0, 0, 0, true, 1.2);
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget((int64_t) RB); // one row: the target is the top-1
        auto hits = [&](uint32_t key, int n) {
            for (int i = 0; i < n; ++i) { e.tier.record_hit(key); }
        };
        // key 0 resident (count 10); key 1 enters with count 11 (ratio 1.1 < 1.2)
        hits(0, 10);
        e.bind_ram(0, 0x11);
        e.tier.tick_once(1.0); // promote key 0
        CHECK(e.tier.in_vram(0, 0));
        hits(1, 11);
        e.bind_ram(1, 0x22);
        e.tier.tick_once(1.0); // the swap is gated: 11 < 1.2 * 10
        CHECK(e.tier.in_vram(0, 0)); // key 0 stays
        CHECK(!e.tier.in_vram(0, 1)); // key 1 does not enter
        // key 1 reaches count 13 (ratio 1.3 >= 1.2): the swap runs
        hits(1, 2);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 1));
        CHECK(!e.tier.in_vram(0, 0));
    }

    // --- test 6d: the strata demote band hysteresis: a resident whose count
    // stays at or above boundary / min_gain is sticky, so it does not leave the
    // set when the target shrinks on count noise ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 0, 0, 0, 0, 0, 0, true, 1.2);
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget(2 * (int64_t) RB); // two rows: the target is the top-2
        auto hits = [&](uint32_t key, int n) {
            for (int i = 0; i < n; ++i) { e.tier.record_hit(key); }
        };
        // count_0 = 10, count_1 = 9: both in the top-2, both promoted
        hits(0, 10);
        hits(1, 9);
        e.bind_ram(0, 0x11);
        e.bind_ram(1, 0x22);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0));
        CHECK(e.tier.in_vram(0, 1));
        // the target shrinks to the top-1 (key 0): key 1 leaves the target, but
        // count_1 = 9 >= boundary / min_gain = 10 / 1.2 = 8.33, so it is sticky
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0));
        CHECK(e.tier.in_vram(0, 1)); // sticky: the demote is gated
    }

    // --- test 6e: the strata demote band hysteresis (the other side): a
    // resident whose count falls below boundary / min_gain does leave the set ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 0, 0, 0, 0, 0, 0, true, 1.2);
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget(2 * (int64_t) RB);
        auto hits = [&](uint32_t key, int n) {
            for (int i = 0; i < n; ++i) { e.tier.record_hit(key); }
        };
        // count_0 = 10, count_1 = 5: both in the top-2, both promoted
        hits(0, 10);
        hits(1, 5);
        e.bind_ram(0, 0x11);
        e.bind_ram(1, 0x22);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0));
        CHECK(e.tier.in_vram(0, 1));
        // the target shrinks to the top-1 (key 0): count_1 = 5 < 10 / 1.2 = 8.33,
        // so key 1 is not sticky and is demoted
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0));
        CHECK(!e.tier.in_vram(0, 1)); // demoted: below the band
    }

    // --- test 6f: the weighted divergence move gate: the layer moves only
    // when the unserved demand (the target counts not resident) over the
    // served demand (the resident counts) reaches the threshold ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 0, 0, 0, 0, 0, 0, true, 1.2, 0.5);
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget(3 * (int64_t) RB); // the target is the top-3
        auto hits = [&](uint32_t key, int n) {
            for (int i = 0; i < n; ++i) { e.tier.record_hit(key); }
        };
        // counts 100 / 90 / 80: keys 0-2 promoted (the VRAM was empty, the
        // divergence is unbounded, the fill runs)
        hits(0, 100);
        hits(1, 90);
        hits(2, 80);
        e.bind_ram(0, 0x11);
        e.bind_ram(1, 0x22);
        e.bind_ram(2, 0x33);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0));
        CHECK(e.tier.in_vram(0, 1));
        CHECK(e.tier.in_vram(0, 2));
        // key 3 enters the target (96 >= 80) and the swap gate would allow it
        // (96 >= 1.2 * 80), but the divergence is 96 / 270 = 0.36 < 0.5: the
        // gate blocks, the set stays frozen
        hits(3, 96);
        e.bind_ram(3, 0x44);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 2));  // still resident: no swap
        CHECK(!e.tier.in_vram(0, 3)); // not promoted: the gate holds
        // key 3 grows to 200: the divergence is 200 / 270 = 0.74 >= 0.5, the
        // gate opens and the batch swap runs
        hits(3, 104);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 3));  // promoted
        CHECK(!e.tier.in_vram(0, 2)); // the coldest resident left
    }

    // --- test 6g: CUSTOM (the strata counts with the decay off): the counts
    // are the exact cumulative hits, the decay never fires, the ranking is
    // monotone (an unused expert exits only when the active ones pass it) ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 0, 0, 0, 0, 0, 0, true, 1.2);
        CHECK(e.tier.ok());
        for (int i = 0; i < 10; ++i) { e.tier.record_hit(0); }
        for (int i = 0; i < 3; ++i) { e.tier.record_hit(1); }
        for (int t = 0; t < 50; ++t) { e.tier.tick_once(1.0); }
        CHECK_EQ(e.tier.strata().count_of(0), 10.0); // the exact cumulative hits
        CHECK_EQ(e.tier.strata().count_of(1), 3.0);  // no decay: they never shrink
        CHECK_EQ(e.tier.strata().count_of(2), 0.0);
        CHECK_EQ(e.tier.strata().count_of(3), 0.0);
        // the ranking is stable: key 0 stays above key 1 across the ticks
        CHECK(e.tier.strata().count_of(0) > e.tier.strata().count_of(1));
    }

    // --- test 6h: the count turnover (every period all counts multiply by
    // 0.3): the period is the tier time, the ranking is preserved (a uniform
    // multiply), the never-hit counts stay zero ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 0, 0, 0, 0, 0, 0, true, 1.2, 0.0, 2.0);
        CHECK(e.tier.ok());
        for (int i = 0; i < 10; ++i) { e.tier.record_hit(0); }
        for (int i = 0; i < 3; ++i) { e.tier.record_hit(1); }
        e.tier.tick_once(1.0); // t = 1.0: before the first turnover
        CHECK_EQ(e.tier.strata().count_of(0), 10.0);
        CHECK_EQ(e.tier.strata().count_of(1), 3.0);
        e.tier.tick_once(1.0); // t = 2.0: the first turnover
        CHECK(std::fabs(e.tier.strata().count_of(0) - 3.0) < 1e-9);
        CHECK(std::fabs(e.tier.strata().count_of(1) - 0.9) < 1e-9);
        e.tier.tick_once(1.0); // t = 3.0: between the turnovers the counts hold
        CHECK(std::fabs(e.tier.strata().count_of(0) - 3.0) < 1e-9);
        e.tier.tick_once(1.0); // t = 4.0: the second turnover
        CHECK(std::fabs(e.tier.strata().count_of(0) - 0.9) < 1e-9);
        CHECK_EQ(e.tier.strata().count_of(2), 0.0);
        CHECK(e.tier.strata().count_of(0) > e.tier.strata().count_of(1));
    }

    // --- test 7: the demote (VRAM -> RAM, the hole, no trim) ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true); // the steady-state reconcile (tests 4-10)
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.score().set_score(0, 10.0f);
        e.bind_ram(0, 0x11);
        e.tier.tick_once(1.0); // promote key 0
        CHECK(e.tier.in_vram(0, 0));
        // the budget drops to zero: key 0 leaves VRAM and back to RAM
        e.tier.set_vram_budget(0);
        e.tier.tick_once(1.0);
        CHECK(!e.tier.in_vram(0, 0));
        CHECK_EQ(e.tier.vram_row(0, 0), 0);
        CHECK(e.tier.in_ram(0));
        CHECK(all_bytes(e.tier.ram_ptr(0), RB, 0x11)); // the D2H recreated the RAM copy
        CHECK_EQ(e.tier.region(0).n_rows(), 2); // the hole; the trim is explicit
        CHECK_EQ(g_mock.d2hs, 2);  // the staged relocate + the demote D2H
        CHECK_EQ(g_mock.frees, 1); // the demote never resizes
    }

    // --- test 8: the hysteresis (N consecutive ticks, the pend reset) ---
    {
        g_mock.reset();
        env e(1, 4, RB, 3, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true); // the steady-state reconcile (tests 4-10)
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.score().set_score(0, 10.0f);
        e.bind_ram(0, 0x11);
        e.tier.tick_once(1.0); // pend 1 of 3
        CHECK(!e.tier.in_vram(0, 0));
        e.tier.set_vram_budget(0); // the target clears: the pend resets
        e.tier.tick_once(1.0);
        CHECK(!e.tier.in_vram(0, 0));
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.tick_once(1.0); // pend 1 of 3 (again)
        CHECK(!e.tier.in_vram(0, 0));
        e.tier.tick_once(1.0); // pend 2 of 3
        CHECK(!e.tier.in_vram(0, 0));
        e.tier.tick_once(1.0); // pend 3 of 3: the promotion
        CHECK(e.tier.in_vram(0, 0));
        CHECK(all_bytes(e.tier.vram_ptr(0, 0), RB, 0x11));
        CHECK_EQ(g_mock.allocs, 2); // the grow happened once, on the third tick
    }

    // --- test 9: the cooldown (no move before the window since the last move) ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 100.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true); // the steady-state reconcile (tests 4-10)
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.score().set_score(0, 10.0f);
        e.bind_ram(0, 0x11);
        e.tier.tick_once(1.0); // promote at t = 1
        CHECK(e.tier.in_vram(0, 0));
        e.tier.set_vram_budget(0); // target key 0 out
        for (int i = 0; i < 50; ++i) {
            e.tier.tick_once(1.0);
        }
        CHECK(e.tier.in_vram(0, 0)); // t = 51: still inside the cooldown
        for (int i = 0; i < 51; ++i) {
            e.tier.tick_once(1.0);
        }
        CHECK(!e.tier.in_vram(0, 0)); // t = 102: the cooldown passed, the demote
        CHECK(e.tier.in_ram(0));
        CHECK(all_bytes(e.tier.ram_ptr(0), RB, 0x11));
    }

    // --- test 10: the active-layer gate skip ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true); // the steady-state reconcile (tests 4-10)
        e.tier.set_vram_budget((int64_t) RB);
        e.tier.score().set_score(0, 10.0f);
        e.bind_ram(0, 0x11);
        e.gate.st.store(1); // the layer is active (the compute mark)
        e.tier.tick_once(1.0);
        CHECK(!e.tier.in_vram(0, 0)); // the gated layer was skipped
        CHECK_EQ(g_mock.allocs, 1); // no move at all
        CHECK_EQ(g_mock.h2ds, 0);
        CHECK_EQ(g_mock.d2hs, 0);
        e.gate.st.store(0);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0)); // the retry, once the gate clears
        CHECK(all_bytes(e.tier.vram_ptr(0, 0), RB, 0x11));
    }

    // --- test 11: the proactive RAM fill (the prefill, the pool accumulates) ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 4 * (int64_t) RB); // the RAM cap 800
        CHECK(e.tier.ok());
        e.tier.set_vram_budget(4 * (int64_t) RB); // the bound = min(800, 800)
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 5.0f);
        e.tier.score().set_score(2, 1.0f);
        e.tier.tick_once(1.0); // the prefill: the RAM fill only, no promotion
        CHECK(e.tier.in_ram(0));
        CHECK(e.tier.in_ram(1));
        CHECK(e.tier.in_ram(2));
        CHECK(!e.tier.in_ram(3)); // score 0: untouched, not loaded
        CHECK_EQ(e.ram.committed_bytes() - e.ram.free_list_bytes(), 3 * (int64_t) RB);
        CHECK(!e.tier.in_vram(0, 0)); // the prefill: no VRAM activity
    }

    // --- test 12: the RAM eviction at the bound ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 2 * (int64_t) RB); // the RAM cap 400
        CHECK(e.tier.ok());
        e.tier.set_vram_budget(4 * (int64_t) RB); // the bound = min(800, 400)
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 5.0f);
        e.tier.score().set_score(2, 1.0f);
        e.tier.tick_once(1.0); // the fill: key 0 + key 1 (the pool at the bound)
        CHECK(e.tier.in_ram(0) && e.tier.in_ram(1));
        CHECK(!e.tier.in_ram(2));
        // the main thread loads key 2 on demand (the pool goes over the bound)
        e.tier.score().set_score(2, 50.0f);
        CHECK(e.ld.load(2));
        e.tier.tick_once(1.0); // the evict: the lowest-score copy (key 1) goes
        CHECK(!e.tier.in_ram(1));
        CHECK(e.tier.in_ram(0));
        CHECK(e.tier.in_ram(2));
        CHECK_EQ(e.ram.committed_bytes() - e.ram.free_list_bytes(), 2 * (int64_t) RB);
    }

    // --- test 13: a VRAM tier expert is never evicted from the RAM tier ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, RB); // the RAM cap 200
        CHECK(e.tier.ok());
        e.tier.set_vram_budget(RB); // the bound = min(200, 200)
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 5.0f);
        e.bind_ram(0, 0x11);
        e.bind_ram(1, 0x22);
        e.tier.set_steady(true);
        e.tier.tick_once(1.0);
        // key 0 (the top score under the budget) is promoted: no RAM copy
        CHECK(e.tier.in_vram(0, 0));
        CHECK(!e.tier.in_ram(0));
        // the pool (key 1, 200 = the bound) is not evicted
        CHECK(e.tier.in_ram(1));
        // a stale VRAM mirror (an invariant violation) is never evicted by
        // the RAM tier (1.4): the bound evicts the RAM tier copy instead
        e.bind_ram(0, 0x33);
        e.tier.tick_once(1.0);
        CHECK(!e.tier.in_ram(1)); // the bound: the RAM tier copy goes
        CHECK(e.tier.in_ram(0));  // the stale mirror is kept
        CHECK(e.tier.in_vram(0, 0));
    }

    // --- test 14: the block fill (the prefill -> decode boundary) ---
    // The pool accumulated four experts during the prefill; the budget fits
    // two rows. The fill creates the layer region with exactly its VRAM-set
    // experts (the top-score ones) in one allocation, frees their pool slots,
    // leaves the rest of the pool in RAM, and activates the steady state. A
    // second request is a no-op (the fill is one-shot)
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_vram_budget(2 * (int64_t) RB); // the budget: two rows
        e.bind_ram(0, 0x11); // the pool accumulated during the prefill
        e.bind_ram(1, 0x22);
        e.bind_ram(2, 0x33);
        e.bind_ram(3, 0x44);
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 5.0f);
        e.tier.score().set_score(2, 1.0f);
        e.tier.score().set_score(3, 0.5f);
        CHECK(!e.tier.fill_done());
        e.tier.request_fill_and_wait(); // the background thread is off: flag only
        e.tier.tick_once(1.0);          // the manager: the block fill
        CHECK(e.tier.fill_done());
        CHECK(e.tier.steady());
        CHECK(e.tier.in_vram(0, 0));
        CHECK(e.tier.in_vram(0, 1));
        CHECK(!e.tier.in_vram(0, 2)); // pool > budget: only the top-score enter
        CHECK(!e.tier.in_vram(0, 3));
        CHECK(all_bytes(e.tier.vram_ptr(0, 0), RB, 0x11));
        CHECK(all_bytes(e.tier.vram_ptr(0, 1), RB, 0x22));
        CHECK(!e.tier.in_ram(0)); // the filled experts' pool slots are freed
        CHECK(!e.tier.in_ram(1));
        CHECK(e.tier.in_ram(2));  // the rest of the pool stays in RAM
        CHECK(e.tier.in_ram(3));
        CHECK_EQ(e.ram.committed_bytes() - e.ram.free_list_bytes(), 2 * (int64_t) RB);
        CHECK_EQ(e.tier.region(0).n_rows(), 3); // the zero row + the two experts
        CHECK_EQ(g_mock.allocs, 2);  // the zero row + the reserve (one allocation)
        CHECK_EQ(g_mock.frees, 1);   // the staged relocate frees the old buffer
        CHECK_EQ(g_mock.d2hs, 1);    // the staged relocate
        CHECK_EQ(g_mock.h2ds, 3);    // the staged relocate + the two experts
        CHECK_EQ(g_mock.waits, 2);   // the stream sync before each slot drop
        // a second request is a no-op: no move at the next tick either
        const int a2 = g_mock.allocs, f2 = g_mock.frees;
        const int h2 = g_mock.h2ds, d2 = g_mock.d2hs;
        const int w2 = g_mock.waits;
        e.tier.request_fill_and_wait();
        e.tier.tick_once(1.0);
        CHECK_EQ(g_mock.allocs, a2);
        CHECK_EQ(g_mock.frees, f2);
        CHECK_EQ(g_mock.h2ds, h2);
        CHECK_EQ(g_mock.d2hs, d2);
        CHECK_EQ(g_mock.waits, w2);
    }

    // --- test 15: the block fill with a gated layer is deferred to the
    // steady reconcile ---
    // The gate is closed at the boundary: the fill skips the layer, the
    // steady state is active, the first steady tick after the gate clears
    // promotes the set (the promote path, the same rows)
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_vram_budget(2 * (int64_t) RB);
        e.bind_ram(0, 0x11);
        e.bind_ram(1, 0x22);
        e.bind_ram(2, 0x33);
        e.bind_ram(3, 0x44);
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 5.0f);
        e.tier.score().set_score(2, 1.0f);
        e.tier.score().set_score(3, 0.5f);
        e.gate.st.store(1); // the layer is active at the boundary
        e.tier.request_fill_and_wait();
        e.tier.tick_once(1.0); // the fill skips the gated layer
        CHECK(e.tier.fill_done());
        CHECK(e.tier.steady());
        CHECK(!e.tier.in_vram(0, 0)); // nothing filled
        CHECK(!e.tier.in_vram(0, 1));
        CHECK(e.tier.in_ram(0)); // the pool is untouched
        CHECK(e.tier.in_ram(1));
        e.gate.st.store(0);
        e.tier.tick_once(1.0); // the steady reconcile promotes the set
        CHECK(e.tier.in_vram(0, 0));
        CHECK(e.tier.in_vram(0, 1));
        CHECK(!e.tier.in_ram(0));
        CHECK(!e.tier.in_ram(1));
        CHECK(all_bytes(e.tier.vram_ptr(0, 0), RB, 0x11));
        CHECK(all_bytes(e.tier.vram_ptr(0, 1), RB, 0x22));
        CHECK_EQ(g_mock.waits, 2); // the stream sync before each slot drop
    }

    // --- test 16: the inert layer (no streamed experts) ---
    // The trailing layer has row_bytes == 0: no region is created for it (one
    // buffer alloc only for the live layer), its keys are never selected or
    // promoted, and the live layer still reconciles
    {
        g_mock.reset();
        env e(2, 4, RB, 1, 0.0, 0, 0, 1); // the last layer is inert
        CHECK(e.tier.ok());
        CHECK_EQ(g_mock.allocs, 1); // the zero row of the live layer only
        CHECK_EQ(e.tier.region(0).n_rows(), 1);
        e.tier.set_vram_budget(RB);
        e.tier.score().set_score(0, 10.0f);
        e.bind_ram(0, 0x11);
        e.tier.set_steady(true);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0)); // the live layer promotes
        CHECK(!e.tier.in_vram(1, 0)); // the inert layer is never promoted
        CHECK_EQ(e.tier.vram_row(1, 0), 0);
        CHECK(e.tier.vram_ptr(1, 0) == nullptr);
    }

    // --- test 17: the per-rank zero rows (the min_rows callback) ---
    // The region keeps the per-rank zero rows (rows 0..k-1): the expert rows
    // start at k, the block fill reserves from the zero-row count (one alloc),
    // and the dispatch ids stay unique per (row, token)
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 0, 0, 0, 2); // k = 2 zero rows
        g_min_rows_k = 0;
        CHECK(e.tier.ok());
        CHECK_EQ(e.tier.region(0).min_rows(), 2);
        CHECK_EQ(e.tier.region(0).n_rows(), 2); // the per-rank zero rows
        CHECK_EQ(e.tier.region(0).n_used(), 0);
        // the block fill: the experts land at rows 2..3 (after the zero rows)
        e.tier.set_vram_budget(2 * (int64_t) RB);
        e.bind_ram(0, 0x11);
        e.bind_ram(1, 0x22);
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 5.0f);
        e.tier.request_fill_and_wait(); // the background thread is off: flag only
        e.tier.tick_once(1.0);          // the manager: the block fill
        CHECK(e.tier.fill_done());
        CHECK(e.tier.in_vram(0, 0));
        CHECK(e.tier.in_vram(0, 1));
        CHECK_EQ(e.tier.vram_row(0, 0), 2); // the zero rows are rows 0..1
        CHECK_EQ(e.tier.vram_row(0, 1), 3);
        CHECK_EQ(e.tier.region(0).n_rows(), 4); // the reserve from the zero rows
        CHECK_EQ(g_mock.allocs, 2);  // the zero rows + the reserve (one alloc)
        CHECK(all_bytes(e.tier.vram_ptr(0, 0), RB, 0x11));
        CHECK(all_bytes(e.tier.vram_ptr(0, 1), RB, 0x22));
        CHECK(!e.tier.in_ram(0)); // the filled experts' pool slots are freed
        CHECK(!e.tier.in_ram(1));
        CHECK_EQ(g_mock.waits, 2); // the stream sync before each slot drop
    }

    // --- test 18: the fair share (no starvation: each layer gets its slice) ---
    // Two layers on one device, a budget of two rows. Layer 0's experts
    // outscore layer 1's: the global greedy would give both rows to layer 0
    // and starve layer 1; the fair share slices the budget per layer (one row
    // each), so every layer holds its own top-score expert
    {
        g_mock.reset();
        env e(2, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget(2 * (int64_t) RB);
        e.tier.score().set_score(0, 100.0f); // layer 0, the hot expert
        e.tier.score().set_score(1, 90.0f);  // layer 0, the second (over the slice)
        e.tier.score().set_score(4, 10.0f);  // layer 1, cold but not starved
        e.bind_ram(0, 0x11);
        e.bind_ram(1, 0x22);
        e.bind_ram(4, 0x44);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0));  // layer 0 keeps its top expert
        CHECK(!e.tier.in_vram(0, 1)); // the slice holds one row: the second stays out
        CHECK(e.tier.in_vram(1, 4));  // layer 1 is NOT starved
        CHECK(!e.tier.in_vram(1, 5));
        CHECK(all_bytes(e.tier.vram_ptr(1, 4), RB, 0x44));
    }

    // --- test 19: the proactive RAM fill is capped per tick (the loader is
    // not held for seconds) ---
    // 40 scored experts, a bound that fits them all, but the cap is 4: one tick
    // loads the top 4 only, the rest stay for the next ticks. Without the cap
    // the bulk fill would starve the on-demand dispatch loads behind the
    // serialized loader mutex
    {
        g_mock.reset();
        env e(1, 64, RB, 1, 0.0, 64 * (int64_t) RB, 0, 0, 0, 4); // the cap 4
        CHECK(e.tier.ok());
        e.tier.set_vram_budget(64 * (int64_t) RB); // the bound = min(12800, 12800)
        for (int32_t i = 0; i < 40; ++i) {
            e.tier.score().set_score((uint32_t) i, (float) (40 - i)); // descending
        }
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_ram(0)); // the top score
        CHECK(e.tier.in_ram(3));
        CHECK(!e.tier.in_ram(4)); // the cap stops here
        CHECK_EQ(g_mock.h2ds, 0); // the fill is SSD -> RAM only, no device copy
        // the next ticks converge: the cap bounds the per-tick hold, not the total
        e.tier.tick_once(1.0);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_ram(11)); // 3 ticks * 4 = the top 12 loaded
        CHECK(!e.tier.in_ram(12));
    }

    // --- test 20: the demand-driven compaction (the hole recovery) ---
    // Layer 0's region is full and a promote is requested, but the device VRAM
    // is short (the free_bytes mock): the promote hits the region_full gate
    // and posts the compaction demand. Layer 1 holds holes (>= the minimum):
    // the reconcile compacts it (the rows move down, the tail VRAM returns),
    // so the next grow of layer 0 sees the freed VRAM. The starved layer is
    // untouched by the compaction (it has no holes)
    {
        g_mock.reset();
        g_mock.free_ok = true; // the hook measures: 0 bytes free (the grow cap fires)
        llama_moe_ram ram;
        ram.init({});
        fake_ssd ssd;
        ssd.data.assign(64, 0);
        fake_src src; // no descriptors: the RAM fill finds nothing to load
        llama_moe_loader::expert_source esrc = { src_desc, src_alloc, &src };
        llama_moe_loader::range_reader    rr   = { fake_read, &ssd };
        llama_moe_loader ld(esrc, ram, rr);
        mock_gate gate;
        llama_moe_tier tier(ram, ld);
        llama_moe_tier::config cfg;
        cfg.n_layer = 2;
        cfg.n_expert = 8;
        cfg.tau = 1e6;
        cfg.background_thread = false;
        cfg.hyst_ticks = 1;
        cfg.cooldown_s = 0.0;
        cfg.grow_rows = 1;
        cfg.max_expert_bytes = 300;
        cfg.row_bytes = t20_row_bytes;
        cfg.compact_min_holes = 2;
        llama_moe_tier::transport tr = { mock_dev_alloc, mock_dev_free, mock_h2d, mock_d2h, mock_wait, mock_free_bytes };
        llama_moe_tier::gate gt = { mock_gate::can_touch, mock_gate::activate, mock_gate::claim, mock_gate::release, &gate };
        CHECK(tier.init(cfg, tr, gt));

        tier.set_steady(true);
        tier.set_vram_budget(600); // the slice 300: layer 0 -> 3 rows, layer 1 -> 1 row
        tier.score().set_score(0, 100.0f); // layer 0: the top 3 (the slice)
        tier.score().set_score(1, 90.0f);
        tier.score().set_score(2, 80.0f);
        tier.score().set_score(8, 50.0f);  // layer 1: the only row (the slice)
        // layer 0: one row resident, the region full at 2 rows (zero + expert)
        CHECK(tier.region(0).row_alloc(0) != nullptr);
        std::memset(tier.region(0).row_ptr(0), 0xA0, 100);
        CHECK_EQ(tier.region(0).n_rows(), 2);
        // layer 1: three rows allocated, the last two freed (the 2 holes)
        CHECK(tier.region(1).row_alloc(8) != nullptr);
        std::memset(tier.region(1).row_ptr(8), 0x88, 300);
        CHECK(tier.region(1).row_alloc(9) != nullptr);
        CHECK(tier.region(1).row_alloc(10) != nullptr);
        tier.region(1).row_free(9);
        tier.region(1).row_free(10);
        CHECK_EQ(tier.region(1).n_rows(), 4);
        CHECK_EQ(tier.region(1).n_holes(), 2);

        tier.tick_once(1.0);
        // the promotes of keys 1 and 2 hit the region_full gate (the device is
        // short); layer 1 (2 holes >= the minimum) was compacted: the tail
        // returned, the rows dense, the data intact, the zero row untouched
        const llama_moe_tier::dbg_snapshot snap = tier.dbg_snap();
        CHECK(snap.promote_full >= 2);
        CHECK_EQ(snap.compact, (uint64_t) 1);
        CHECK_EQ(tier.region(0).n_rows(), 2); // the starved layer: untouched
        CHECK_EQ(tier.region(0).n_used(), 1);
        CHECK_EQ(tier.region(1).n_rows(), 2); // was 4: the 2 holes returned
        CHECK_EQ(tier.region(1).n_holes(), 0);
        CHECK_EQ(tier.region(1).row_of(8), 1);
        {
            const std::vector<char> p8(300, (char) 0x88);
            CHECK(std::memcmp(tier.region(1).row_ptr(8), p8.data(), 300) == 0);
        }
        {
            const std::vector<char> z(512, 0); // the zero row (the stride)
            CHECK(std::memcmp(tier.region(1).base(), z.data(), z.size()) == 0);
        }
    }

    // --- test 20b: no demand, no compaction (the holes are left alone) ---
    // The same state, but the free_bytes hook is off: no promote hits the
    // region_full gate, no demand is posted, and the holey region is not
    // compacted (the compaction is demand-driven, not proactive)
    {
        g_mock.reset(); // free_ok = false
        llama_moe_ram ram;
        ram.init({});
        fake_ssd ssd;
        ssd.data.assign(64, 0);
        fake_src src;
        llama_moe_loader::expert_source esrc = { src_desc, src_alloc, &src };
        llama_moe_loader::range_reader    rr   = { fake_read, &ssd };
        llama_moe_loader ld(esrc, ram, rr);
        mock_gate gate;
        llama_moe_tier tier(ram, ld);
        llama_moe_tier::config cfg;
        cfg.n_layer = 2;
        cfg.n_expert = 8;
        cfg.tau = 1e6;
        cfg.background_thread = false;
        cfg.hyst_ticks = 1;
        cfg.cooldown_s = 0.0;
        cfg.grow_rows = 1;
        cfg.max_expert_bytes = 300;
        cfg.row_bytes = t20_row_bytes;
        cfg.compact_min_holes = 2;
        llama_moe_tier::transport tr = { mock_dev_alloc, mock_dev_free, mock_h2d, mock_d2h, mock_wait, mock_free_bytes };
        llama_moe_tier::gate gt = { mock_gate::can_touch, mock_gate::activate, mock_gate::claim, mock_gate::release, &gate };
        CHECK(tier.init(cfg, tr, gt));

        tier.set_steady(true);
        tier.set_vram_budget(600);
        tier.score().set_score(0, 100.0f);
        tier.score().set_score(1, 90.0f);
        tier.score().set_score(2, 80.0f);
        tier.score().set_score(8, 50.0f);
        CHECK(tier.region(0).row_alloc(0) != nullptr);
        CHECK(tier.region(1).row_alloc(8) != nullptr);
        CHECK(tier.region(1).row_alloc(9) != nullptr);
        CHECK(tier.region(1).row_alloc(10) != nullptr);
        tier.region(1).row_free(9);
        tier.region(1).row_free(10);
        CHECK_EQ(tier.region(1).n_holes(), 2);

        tier.tick_once(1.0);
        // the promotes fail on the missing RAM copy (no region_full gate: the
        // hook is off), no demand is posted, the holes stay
        CHECK_EQ(tier.dbg_snap().promote_full, (uint64_t) 0);
        CHECK_EQ(tier.dbg_snap().compact, (uint64_t) 0);
        CHECK_EQ(tier.region(1).n_rows(), 4);
        CHECK_EQ(tier.region(1).n_holes(), 2);
    }

    // --- test 21: the promote cascade (the I1 fix): a full region and a
    // device short of the raw VRAM; the coldest resident is demoted to open a
    // hole and the hotter incoming expert promotes into it (no grow) ---
    {
        g_mock.reset();
        g_mock.free_ok = true; // the grow cap fires (0 bytes free)
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget(3 * (int64_t) RB); // the slice: the top 3 experts
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 5.0f);  // the coldest resident (the victim)
        e.tier.score().set_score(2, 8.0f);  // the incoming (hotter than the victim)
        // the region: keys 0, 1 resident (2 rows, no holes = full)
        CHECK(e.tier.region(0).row_alloc(0) != nullptr);
        CHECK(e.tier.region(0).row_alloc(1) != nullptr);
        std::memset(e.tier.region(0).row_ptr(1), 0x11, RB);
        e.bind_ram(2, 0x22); // the incoming expert's RAM copy (the H2D source)
        e.tier.tick_once(1.0);
        // the cascade: key 1 demoted (the RAM copy recreated), key 2 promoted
        CHECK(e.tier.in_vram(0, 2));
        CHECK(!e.tier.in_vram(0, 1));
        CHECK(e.tier.in_vram(0, 0)); // the hotter resident stays
        CHECK(all_bytes(e.tier.vram_ptr(0, 2), RB, 0x22));
        CHECK(e.tier.in_ram(1)); // the victim's RAM copy (the D2H)
        CHECK(all_bytes(e.tier.ram_ptr(1), RB, 0x11));
        CHECK(!e.tier.in_ram(2)); // the promoted expert's copy is freed
        const llama_moe_tier::dbg_snapshot snap = e.tier.dbg_snap();
        CHECK_EQ(snap.promote, (uint64_t) 1);
        CHECK_EQ(snap.demote, (uint64_t) 1);
        CHECK_EQ(snap.promote_full, (uint64_t) 0); // the cascade worked, no defer
        CHECK_EQ(snap.compact, (uint64_t) 0);
        CHECK_EQ(e.tier.region(0).n_rows(), 3); // no grow (the hole was reused)
        CHECK_EQ(e.tier.region(0).n_used(), 2);
    }

    // --- test 22: the cascade with no colder resident defers (the region
    // keeps its hottest set) and posts the compaction demand ---
    {
        g_mock.reset();
        g_mock.free_ok = true;
        env e(1, 4, RB, 1, 0.0);
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget(3 * (int64_t) RB);
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 9.0f); // both residents hotter than the incoming
        e.tier.score().set_score(2, 8.0f);
        CHECK(e.tier.region(0).row_alloc(0) != nullptr);
        CHECK(e.tier.region(0).row_alloc(1) != nullptr);
        e.bind_ram(2, 0x22);
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_vram(0, 0));
        CHECK(e.tier.in_vram(0, 1)); // the coldest resident stays (it is hotter)
        CHECK(!e.tier.in_vram(0, 2)); // the incoming defers
        CHECK(e.tier.in_ram(2)); // its copy untouched
        const llama_moe_tier::dbg_snapshot snap = e.tier.dbg_snap();
        CHECK_EQ(snap.promote, (uint64_t) 0);
        CHECK_EQ(snap.demote, (uint64_t) 0);
        CHECK_EQ(snap.promote_full, (uint64_t) 1); // the defer stands
        CHECK_EQ(snap.compact, (uint64_t) 0); // no holes: the demand found no candidate
        CHECK_EQ(e.tier.region(0).n_used(), 2);
    }

    // --- test 23: the demote/swap RAM room at the cap (make_ram_room): the
    // coldest RAM copy (not a VRAM target) is evicted so the demoted expert's
    // slot fits; without the eviction the swap would defer ---
    {
        g_mock.reset();
        env e(1, 4, RB, 1, 0.0, 0, 2 * (int64_t) RB); // the RAM hard cap: 2 slots
        CHECK(e.tier.ok());
        e.tier.set_steady(true);
        e.tier.set_vram_budget(2 * (int64_t) RB); // the slice: the top 2 experts
        e.tier.score().set_score(0, 10.0f);
        e.tier.score().set_score(1, 1.0f);  // the resident out (the swap victim)
        e.tier.score().set_score(2, 9.0f);  // the incoming (the VRAM target)
        e.tier.score().set_score(3, 8.0f);  // the coldest RAM copy (the eviction)
        CHECK(e.tier.region(0).row_alloc(0) != nullptr);
        CHECK(e.tier.region(0).row_alloc(1) != nullptr);
        e.bind_ram(2, 0x22); // committed = cap (2 slots)
        e.bind_ram(3, 0x33);
        e.tier.tick_once(1.0);
        // the swap ran despite the cap: key 3's slot (the coldest, not a
        // target) served key 1's RAM copy
        CHECK(e.tier.in_vram(0, 2));
        CHECK(!e.tier.in_vram(0, 1));
        CHECK(e.tier.in_ram(1)); // the demoted expert's RAM copy exists
        CHECK(e.tier.ram().committed_bytes() <= 2 * (int64_t) RB); // the cap held
        const llama_moe_tier::dbg_snapshot snap = e.tier.dbg_snap();
        CHECK_EQ(snap.swap, (uint64_t) 1);
        CHECK_EQ(snap.promote, (uint64_t) 0);
        CHECK_EQ(snap.demote, (uint64_t) 0);
    }

    // --- test 24: the end-of-run score dump (the offline allocation study) ---
    // The dump path set, the tick runs, the dtor fires the dump (stop ->
    // dbg_dump_scores); the file must hold the header lines + one line per
    // layer with the geometry (il dev cost min_rows n_rows n_used) + n_expert
    // scores. Verified by reading it back (the dump runs in the tier dtor, the
    // first member destroyed, so the geometry callbacks are still alive)
    {
        g_mock.reset();
        const char * dump_path = "test-dump.txt";
        std::remove(dump_path);
        {
            env e(2, 4, RB, 1, 0.0);
            CHECK(e.tier.ok());
            e.tier.set_steady(true);
            e.tier.set_vram_budget(2 * (int64_t) RB);
            e.tier.score().set_score(0, 10.0f);
            e.tier.score().set_score(4, 5.0f);
            e.tier.dbg_set_score_dump_path(dump_path);
            e.tier.tick_once(1.0);
            // the scope ends: the env dtor destroys the tier first -> the dump
        }
        std::FILE * f = std::fopen(dump_path, "r");
        CHECK(f != nullptr);
        if (f != nullptr) {
            char line[8192];
            int n_hdr = 0, n_layer = 0;
            while (std::fgets(line, sizeof(line), f) != nullptr) {
                if (line[0] == '#') {
                    ++n_hdr;
                    continue;
                }
                ++n_layer;
                int il = -1, dev = -1, minr = -1, nrows = -1, nused = -1;
                long long cost = -1;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                const int got = std::sscanf(line, "%d %d %lld %d %d %d %g %g %g %g",
                                            &il, &dev, &cost, &minr, &nrows, &nused,
                                            &s0, &s1, &s2, &s3);
                CHECK_EQ(got, 10);
                CHECK(il >= 0 && il < 2);
                CHECK(cost == (long long) RB);
            }
            std::fclose(f);
            CHECK_EQ(n_hdr, 4);  // dump, n_layer/tau, budget, SNAP marker
            CHECK_EQ(n_layer, 2); // one line per layer
        }
        std::remove(dump_path);
    }

    // --- test 25: the periodic dump appends a snapshot series ---
    // The dump check lives in tick_once (the first at t=60 s, then every
    // 60 s); the first dump writes the file, the later ones append a "# SNAP"
    // block. The decay is exact (S(t2) = S(t1) * exp(-dt/tau) + hits), so the
    // recorded hits make the last snapshot's score higher than the decayed
    // first one. The dtor adds the third snapshot.
    {
        g_mock.reset();
        const char * dump_path = "test-dump2.txt";
        std::remove(dump_path);
        {
            env e(2, 4, RB, 1, 0.0);
            CHECK(e.tier.ok());
            e.tier.set_steady(true);
            e.tier.set_vram_budget(2 * (int64_t) RB);
            e.tier.score().set_score(0, 10.0f);
            e.tier.dbg_set_score_dump_path(dump_path);
            e.tier.tick_once(61.0);           // t_=61: the first dump (write)
            for (int i = 0; i < 5; ++i) {
                e.tier.score().record_hit(0); // 5 hits on key 0
            }
            e.tier.tick_once(61.0);           // t_=122: the second dump (append)
            // the scope ends: the env dtor destroys the tier -> the third dump
        }
        std::FILE * f = std::fopen(dump_path, "r");
        CHECK(f != nullptr);
        if (f != nullptr) {
            char line[8192];
            int n_snap = 0, n_layer = 0;
            float s0_first = 0.0f, s0_last = 0.0f;
            bool seen_first = false;
            while (std::fgets(line, sizeof(line), f) != nullptr) {
                if (line[0] == '#') {
                    if (std::strncmp(line, "# SNAP", 6) == 0) {
                        ++n_snap;
                    }
                    continue;
                }
                ++n_layer;
                int il = -1, dev = -1, minr = -1, nrows = -1, nused = -1;
                long long cost = -1;
                float s0 = 0.0f;
                const int got = std::sscanf(line, "%d %d %lld %d %d %d %g",
                                            &il, &dev, &cost, &minr, &nrows, &nused, &s0);
                CHECK_EQ(got, 7);
                if (il == 0) {
                    if (!seen_first) { s0_first = s0; seen_first = true; }
                    else              { s0_last  = s0; }
                }
            }
            std::fclose(f);
            CHECK_EQ(n_snap, 3);   // the two periodic dumps + the dtor dump
            CHECK_EQ(n_layer, 6);  // 3 snapshots x 2 layers
            // the hits dominate the decay: the last score is higher
            CHECK(s0_last > s0_first);
        }
        std::remove(dump_path);
    }

    // --- test 26: the predictive prefetch (step 3): the predicted keys enter
    // the fill queue after the score batch and load SSD -> RAM (the low
    // priority tail). The resident filter skips a key already in RAM, the
    // in_fill_ dedup skips a duplicate of a queued key ---
    {
        g_mock.reset();
        env e(1, 8, RB, 1, 0.0, 8 * (int64_t) RB); // the RAM cap fits all 8
        CHECK(e.tier.ok());
        // no score: the score batch is empty, only the predictive keys enqueue
        e.bind_ram(2, 0x11); // key 2 already in RAM
        e.tier.set_pred_source([](std::vector<uint32_t> & out, std::vector<float> & conf) {
            out.push_back(2); conf.push_back(1.0f); // resident: the filter skips
            out.push_back(5); conf.push_back(1.0f); // fresh: the fill loads it
            out.push_back(5); conf.push_back(1.0f); // duplicate: the in_fill_ dedup skips
        });
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_ram(5));  // the predicted key loaded
        CHECK(e.tier.in_ram(2));  // the resident key untouched
        CHECK(!e.tier.in_ram(3)); // not predicted: not loaded
        CHECK_EQ(e.tier.dbg_snap().fill_pred_enq, (uint64_t) 1); // only key 5
    }

    // --- test 27: the predictive prefetch per-tick cap: the cap bounds the
    // enqueue per tick, the rest drops (the next prediction re-offers) ---
    {
        g_mock.reset();
        env e(1, 16, RB, 1, 0.0, 16 * (int64_t) RB, 0, 0, 0, 0, 4); // the pred cap 4
        CHECK(e.tier.ok());
        // 8 distinct fresh predicted keys; the cap 4 enqueues the first 4 only
        e.tier.set_pred_source([](std::vector<uint32_t> & out, std::vector<float> & conf) {
            for (uint32_t k = 0; k < 8; ++k) {
                out.push_back(k);
                conf.push_back(1.0f);
            }
        });
        e.tier.tick_once(1.0);
        CHECK(e.tier.in_ram(0));
        CHECK(e.tier.in_ram(3));
        CHECK(!e.tier.in_ram(4)); // the cap stops here
        CHECK_EQ(e.tier.dbg_snap().fill_pred_enq, (uint64_t) 4);
    }

    // --- test 28: the predicted fill is protected from the eviction while its
    // window is open (the eviction is coldest first, so an unprotected predicted
    // fill, the rank 0, would be the first victim); once the window expires the
    // fill leaves the pending set and the eviction can drop it again ---
    {
        g_mock.reset();
        env e(1, 8, RB, 1, 0.0, 3 * (int64_t) RB); // the cap fits 3
        CHECK(e.tier.ok());
        int call = 0;
        e.tier.set_pred_source([&call](std::vector<uint32_t> & out, std::vector<float> & conf) {
            if (call == 0) { out.push_back(0); conf.push_back(1.0f); } // the first prediction: key 0
            else            { out.push_back(4); conf.push_back(1.0f); } // the rest: key 4, the window turns
            ++call;
        });
        e.tier.tick_once(1.0); // the predicted fill loads key 0 (the pending set)
        CHECK(e.tier.in_ram(0));
        e.bind_ram(1, 0x22);
        e.bind_ram(2, 0x33);
        e.bind_ram(3, 0x44); // the pool is 4 * RB, over the cap
        e.tier.tick_once(1.0); // the reconcile evicts: key 0 protected, key 1 the victim
        CHECK(e.tier.in_ram(0));  // the protected predicted fill survived
        CHECK(!e.tier.in_ram(1)); // the unprotected cold key was evicted
        CHECK(e.tier.in_ram(2));
        CHECK(e.tier.in_ram(3));
        CHECK_EQ(e.tier.dbg_snap().pred_fill_drop, (uint64_t) 0);
        // the window turns: 3 more predictions with key 4 rotate the set {0} out
        e.tier.tick_once(1.0);
        e.tier.tick_once(1.0);
        e.tier.tick_once(1.0); // the set {0} is out, key 0 left pred_active_ (un-protected)
        e.bind_ram(5, 0x55);   // the pool is over the cap again
        e.tier.tick_once(1.0); // the eviction: key 0 is no longer protected
        CHECK(!e.tier.in_ram(0)); // the expired fill was evicted
    }

    std::printf("test_tier: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
