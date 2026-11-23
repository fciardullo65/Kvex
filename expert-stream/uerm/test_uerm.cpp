// UERM core unit tests (design section 20.3, implementation step 2, no GPU)
//
// Drives the state machine with scripted routing events and asserts the
// policy invariants after every event: the exact ordering (D3), the window
// adjacency (D4), the boundary-crossing governance (D5, D6), the tail
// release (D9), the admission rules (7.6), the cooldown (7.7), the edge
// cases (7.8) and the determinism (7.9).
//
// The test worker models the FLOW 2 single-stream worker (18.4): the real
// read for the SSD / RAM_PARTIAL experts, the trivial completion for the
// already-in-RAM source (18.2 partition, trace I), and the wake of the
// waiting MISSING units at the load completion (18.3).

#include "llama-uerm.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>

static int g_checks = 0;
static int g_fail   = 0;

#define CHECK(cond) check_impl((cond), #cond, __FILE__, __LINE__)

static void check_impl(bool ok, const char * what, const char * file, int line) {
    g_checks += 1;
    if (!ok) {
        g_fail += 1;
        std::printf("FAIL %s:%d %s\n", file, line, what);
    }
}

#define CHECK_EQ(a, b) do { \
    const auto va_ = (a); \
    const auto vb_ = (b); \
    if (!(va_ == vb_)) { \
        g_fail += 1; \
        std::printf("FAIL %s:%d %s != %s\n", __FILE__, __LINE__, #a, #b); \
    } \
    g_checks += 1; \
} while (0)

// the D3 invariant: the full walk, not a sample
static void assert_ranking_exact(const llama_uerm & u) {
    const auto r = u.ranking();
    for (size_t i = 0; i + 1 < r.size(); ++i) {
        const int32_t a = (int32_t) r[i];
        const int32_t b = (int32_t) r[i + 1];
        const int32_t ha = u.hits(a / u.n_expert(), a % u.n_expert());
        const int32_t hb = u.hits(b / u.n_expert(), b % u.n_expert());
        CHECK(ha > hb || (ha == hb && a < b));
    }
    for (size_t i = 0; i < r.size(); ++i) {
        CHECK_EQ((int) u.rank(r[i]), (int) i);
    }
}

// the object is not copyable (the critical-section mutex): the budgets are
// set in place after the constructor at the call site
static void make_uerm(llama_uerm & u, int64_t expert_bytes, int64_t vram_budget, int64_t ram_budget) {
    for (int l = 0; l < u.n_layer(); ++l) {
        u.set_layer_device(l, l % u.n_device());
    }
    for (uint32_t e = 0; e < (uint32_t) u.n_layer() * u.n_expert(); ++e) {
        u.set_expert_size(e, expert_bytes);
    }
    for (int d = 0; d < u.n_device(); ++d) {
        u.set_vram_budget(d, vram_budget);
    }
    u.set_ram_budget(ram_budget);
}

static void cycle(llama_uerm & u, int32_t layer, uint64_t token, const std::initializer_list<int32_t> & sel) {
    assert(sel.size() == (size_t) u.n_expert_used());
    std::vector<int32_t> v(sel);
    u.observe_routing(layer, token, 0, v.data());
}

// the FLOW 2 read for one request: admission, reserve, delivery (18.4)
static llama_uerm::grant worker_load(llama_uerm & u, uint32_t key, llama_uerm::load_class cls) {
    const auto g = u.admit_ram(key, cls);
    if (g == llama_uerm::grant::GRANTED) {
        u.begin_load(key);
        u.notify_loaded(key);
    }
    return g;
}

// the test worker: process the queued requests like the FLOW 2 worker
// (18.4), then wake the waiting MISSING units
static void worker_step(llama_uerm & u) {
    for (const auto & r : u.take_load_requests()) {
        const auto p = u.residency(r.key);
        if (p == llama_uerm::phys::SSD || p == llama_uerm::phys::RAM_PARTIAL) {
            worker_load(u, r.key, r.cls);
        } else if (p != llama_uerm::phys::RAM_READING) {
            // TRANSFERRING / RAM / VRAM: the copy is already valid in RAM
            // (the transfer source, trace I): the waiting units start now
            while (u.refs(r.key).execution > 0) {
                u.release_execution(r.key);
            }
        }
        // RAM_READING: the read is in flight; the completion wakes the units
    }
    for (uint32_t key : u.take_loaded_notifications()) {
        while (u.refs(key).execution > 0) {
            u.release_execution(key);
        }
    }
}

static void complete_transfers(llama_uerm & u) {
    for (uint32_t key = 0; key < (uint32_t) u.n_layer() * u.n_expert(); ++key) {
        if (u.residency(key) == llama_uerm::phys::TRANSFERRING) {
            const int32_t dev = u.layer_device((int32_t) (key / (uint32_t) u.n_expert()));
            u.notify_transferred(key, dev, true);
        }
    }
}

static int count_events(const llama_uerm & u, llama_uerm::ev type, uint32_t key) {
    int n = 0;
    for (const auto & e : u.events()) {
        if (e.type == type && e.key == key) {
            n += 1;
        }
    }
    return n;
}

// 7.1: the hit counters, the oldest-cycle expiration, the cold cache, the
// per-layer isolation
static void t1_score_window() {
    llama_uerm u(2, 8, 2, 1, 4, 0);
    make_uerm(u, 100, 1000000, 1000000);
    const int L = 0;
    // cold: no expiration below W cycles, the denominator stays W
    for (int t = 0; t < 3; ++t) {
        cycle(u, L, (uint64_t) t, {0, 1});
        assert_ranking_exact(u);
    }
    CHECK_EQ(u.hits(L, 0), 3);
    CHECK_EQ(u.hits(L, 1), 3);
    // the hits cap at W
    cycle(u, L, 3, {0, 1});
    cycle(u, L, 4, {0, 1});
    assert_ranking_exact(u);
    CHECK_EQ(u.hits(L, 0), 4);
    CHECK_EQ(u.hits(L, 1), 4);
    // a different selection: the expired ones drop
    cycle(u, L, 5, {2, 3});
    assert_ranking_exact(u);
    CHECK_EQ(u.hits(L, 0), 3);
    CHECK_EQ(u.hits(L, 1), 3);
    CHECK_EQ(u.hits(L, 2), 1);
    CHECK_EQ(u.hits(L, 3), 1);
    // per-layer isolation: the cycles of layer 0 change only layer 0
    for (int e = 0; e < 8; ++e) {
        CHECK_EQ(u.hits(1, e), 0);
    }
}

// D3: the exact ordering after every event of a scripted sequence
static void t2_exact_ordering() {
    llama_uerm u(3, 16, 3, 2, 32, 0);
    make_uerm(u, 100, 1000000, 1000000);
    uint64_t seed = 1234;
    for (uint64_t t = 0; t < 500; ++t) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t layer = (int32_t) ((seed >> 32) % 3);
        std::vector<int32_t> sel(3);
        for (int i = 0; i < 3; ++i) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            sel[i] = (int32_t) ((seed >> 33) % 16);
        }
        u.observe_routing(layer, t, 0, sel.data());
        assert_ranking_exact(u);
    }
}

// the equal scores order by the (layer, expert) index; a new expert sits at
// the low end (7.8)
static void t3_tie_break() {
    llama_uerm u(2, 8, 1, 1, 16, 0);
    make_uerm(u, 100, 1000000, 1000000);
    auto r0 = u.ranking();
    for (size_t i = 0; i + 1 < r0.size(); ++i) {
        CHECK(r0[i] < r0[i + 1]);
    }
    cycle(u, 1, 0, {7});
    assert_ranking_exact(u);
    CHECK_EQ((int) u.ranking()[0], 15); // layer 1, expert 7
    // the rest keeps the index order
    for (size_t i = 1; i + 1 < u.ranking().size(); ++i) {
        CHECK(u.ranking()[i] < u.ranking()[i + 1]);
    }
}

// 7.3/8.2/8.3: the per-GPU greedy fill, the stop-at-first-that-does-not-fit,
// the adjacency, the per-device independence
static void t4_windows() {
    llama_uerm u(2, 6, 2, 2, 16, 0);
    make_uerm(u, 100, 0, 1000000);
    u.set_layer_device(0, 0);
    u.set_layer_device(1, 1);
    u.set_vram_budget(0, 550);
    u.set_vram_budget(1, 1000000);
    u.set_expert_size(0, 300);
    u.set_expert_size(1, 200);
    u.set_expert_size(2, 100);
    // hits: E0 = 3, E1 = 2, E2 = 1 (layer 0)
    cycle(u, 0, 0, {0, 1});
    cycle(u, 0, 1, {0, 2});
    cycle(u, 0, 2, {0, 1});
    assert_ranking_exact(u);
    CHECK_EQ(u.hits(0, 0), 3);
    CHECK_EQ(u.hits(0, 1), 2);
    CHECK_EQ(u.hits(0, 2), 1);
    // dev 0: E0 (300) + E1 (200) fit, E2 (100) does not -> stop, no lookahead
    auto w0 = u.window(0);
    CHECK_EQ((int) w0.size(), 2);
    CHECK(w0[0] == 0 && w0[1] == 1);
    // dev 1: all of its experts fit
    auto w1 = u.window(1);
    CHECK_EQ((int) w1.size(), 6);
    // adjacency: no expert in two windows (the complement is the RAM slice)
    for (uint32_t key = 0; key < 12; ++key) {
        const bool in0 = std::find(w0.begin(), w0.end(), key) != w0.end();
        const bool in1 = std::find(w1.begin(), w1.end(), key) != w1.end();
        CHECK(!(in0 && in1));
    }
    // per-device independence: a score change of dev 1 does not reshuffle
    // dev 0 while its relative order is unchanged
    cycle(u, 1, 3, {0, 1});
    assert_ranking_exact(u);
    auto w0b = u.window(0);
    CHECK_EQ((int) w0b.size(), 2);
    CHECK(w0b[0] == 0 && w0b[1] == 1);
}

// D5/D6: the promotion and demotion only on the boundary crossing, the D14
// zero-transfer steady state, no victim selection, no VRAM membership by
// prediction
static void t5_promo_demo() {
    llama_uerm u(1, 6, 2, 1, 8, 0);
    make_uerm(u, 100, 200, 1000000);
    // t0: E0, E1 enter the window (the budget holds the top 2)
    cycle(u, 0, 0, {0, 1});
    assert_ranking_exact(u);
    CHECK_EQ((int) u.window(0).size(), 2);
    worker_step(u); // the P0 loads of the reconcile and the partition (coalesced)
    CHECK_EQ((int) u.population().size(), 2);
    CHECK(u.residency(0) == llama_uerm::phys::RAM);
    CHECK(u.residency(1) == llama_uerm::phys::RAM);
    CHECK_EQ((int) u.pending_promotions(0).size(), 2);
    // t1: the drain starts the promotions
    cycle(u, 0, 1, {0, 1});
    CHECK_EQ((int) u.pending_promotions(0).size(), 0);
    worker_step(u);
    complete_transfers(u);
    CHECK_EQ((int) u.vram_resident(0).size(), 2);
    CHECK_EQ((int) u.population().size(), 0); // the single copy: the RAM is released
    CHECK_EQ(u.vram_used(0), 200);
    // t2: steady state - D14: no transfer without a membership change
    cycle(u, 0, 2, {0, 1});
    CHECK_EQ((int) u.pending_promotions(0).size(), 0);
    CHECK_EQ((int) u.pending_demotions(0).size(), 0);
    CHECK(count_events(u, llama_uerm::ev::PROMOTE, 0) == 1);
    CHECK(count_events(u, llama_uerm::ev::PROMOTE, 1) == 1);
    // t3: E2, E3 are selected; the loads proceed, the window is unchanged
    cycle(u, 0, 3, {2, 3});
    assert_ranking_exact(u);
    auto w = u.window(0);
    CHECK(w[0] == 0 && w[1] == 1);
    worker_step(u);
    CHECK(u.residency(2) == llama_uerm::phys::RAM);
    CHECK(u.residency(3) == llama_uerm::phys::RAM);
    // t4-t5: E2, E3 catch up, but the tie-break keeps E0, E1 in the window
    cycle(u, 0, 4, {2, 3});
    assert_ranking_exact(u);
    w = u.window(0);
    CHECK(w[0] == 0 && w[1] == 1);
    cycle(u, 0, 5, {2, 3});
    assert_ranking_exact(u);
    w = u.window(0);
    CHECK(w[0] == 0 && w[1] == 1);
    // t6: E2, E3 overtake: the boundary crossing - the demotion of E0, E1,
    // the promotion of E2, E3
    cycle(u, 0, 6, {2, 3});
    assert_ranking_exact(u);
    w = u.window(0);
    CHECK(w[0] == 2 && w[1] == 3);
    CHECK_EQ((int) u.pending_demotions(0).size(), 0); // the demotion drained immediately
    CHECK(count_events(u, llama_uerm::ev::DEMOTE, 0) == 1);
    CHECK(count_events(u, llama_uerm::ev::DEMOTE, 1) == 1);
    CHECK(count_events(u, llama_uerm::ev::PROMOTE, 2) == 1);
    CHECK(count_events(u, llama_uerm::ev::PROMOTE, 3) == 1);
    CHECK(u.residency(0) == llama_uerm::phys::SSD);
    CHECK(u.residency(1) == llama_uerm::phys::SSD);
    worker_step(u);
    complete_transfers(u);
    CHECK_EQ((int) u.vram_resident(0).size(), 2);
    CHECK_EQ(u.vram_used(0), 200);
    CHECK_EQ((int) u.population().size(), 0);
    // no tail release anywhere: the demotion is the ordinary removal (D9)
    CHECK(count_events(u, llama_uerm::ev::TAIL_RELEASE, 0) == 0);
    CHECK(count_events(u, llama_uerm::ev::TAIL_RELEASE, 1) == 0);
    // t7: steady state again
    cycle(u, 0, 7, {2, 3});
    CHECK_EQ((int) u.pending_promotions(0).size(), 0);
    CHECK_EQ((int) u.pending_demotions(0).size(), 0);
    // a predicted load never earns VRAM membership (D5): E5 is outside the
    // window and stays in the RAM population
    u.request_load(5, llama_uerm::load_class::P1);
    worker_step(u);
    CHECK(u.residency(5) == llama_uerm::phys::RAM);
    cycle(u, 0, 8, {2, 3});
    CHECK(u.residency(5) == llama_uerm::phys::RAM);
    CHECK(count_events(u, llama_uerm::ev::PROMOTE, 5) == 0);
    CHECK_EQ((int) u.pending_promotions(0).size(), 0);
}

// 7.6: the mandatory precedence, the minimum-score rule for the predicted
// admission, the protected skip, the event-driven wait
static void t6_admission() {
    llama_uerm u(1, 6, 2, 1, 8, 0);
    make_uerm(u, 100, 0, 300); // the RAM budget holds 3
    cycle(u, 0, 0, {0, 1});
    cycle(u, 0, 1, {0, 2});
    cycle(u, 0, 2, {0, 1});
    assert_ranking_exact(u);
    // hits: E0 = 3, E1 = 2, E2 = 1
    CHECK_EQ(u.hits(0, 0), 3);
    CHECK_EQ(u.hits(0, 1), 2);
    CHECK_EQ(u.hits(0, 2), 1);
    worker_step(u); // the P0 loads of E0, E1, E2 (the partition, coalesced)
    CHECK_EQ((int) u.population().size(), 3);
    CHECK_EQ(u.population_bytes(), 300);
    // a P0 admission of E3: the mandatory releases the tail (E2, the lowest
    // rank)
    u.request_load(3, llama_uerm::load_class::P0);
    worker_step(u);
    auto pop = u.population();
    CHECK_EQ((int) pop.size(), 3);
    CHECK(std::find(pop.begin(), pop.end(), (uint32_t) 2) == pop.end());
    CHECK(std::find(pop.begin(), pop.end(), (uint32_t) 3) != pop.end());
    CHECK(u.residency(2) == llama_uerm::phys::SSD);
    CHECK_EQ(u.cooldown(2), 2u);
    // the minimum-score rule: E0 and E1 score more than the admitted expert
    // (0 hits); E3 (0 hits) is protected -> no releasable candidate ->
    // deferred
    u.acquire_computation(3);
    CHECK_EQ((int) u.admit_ram(4, llama_uerm::load_class::P1), (int) llama_uerm::grant::DEFERRED);
    CHECK_EQ((int) u.population().size(), 3);
    CHECK(count_events(u, llama_uerm::ev::TAIL_RELEASE, 0) == 0);
    CHECK(count_events(u, llama_uerm::ev::TAIL_RELEASE, 1) == 0);
    CHECK(count_events(u, llama_uerm::ev::TAIL_RELEASE, 3) == 0);
    // the protected skip: E3 (the tail) keeps the compute reference; the P0
    // of E5 releases E1, never E3
    u.request_load(5, llama_uerm::load_class::P0);
    worker_step(u);
    pop = u.population();
    CHECK(std::find(pop.begin(), pop.end(), (uint32_t) 1) == pop.end());
    CHECK(std::find(pop.begin(), pop.end(), (uint32_t) 3) != pop.end());
    CHECK(count_events(u, llama_uerm::ev::TAIL_RELEASE, 1) == 1);
    CHECK(count_events(u, llama_uerm::ev::TAIL_RELEASE, 3) == 0);
    // the event-driven wait: all the candidates protected -> WAIT, no release
    u.acquire_computation(0);
    u.acquire_computation(5);
    CHECK_EQ((int) u.admit_ram(4, llama_uerm::load_class::P0), (int) llama_uerm::grant::WAIT);
    CHECK_EQ((int) u.population().size(), 3);
    u.release_computation(0, 0);
    u.release_computation(3, 0);
    u.release_computation(5, 0);
    // the release resumes: the P0 of E4 releases from the tail (E5, the
    // lowest rank)
    u.request_load(4, llama_uerm::load_class::P0);
    worker_step(u);
    pop = u.population();
    CHECK_EQ((int) pop.size(), 3);
    CHECK(std::find(pop.begin(), pop.end(), (uint32_t) 4) != pop.end());
}

// 7.7: the cooldown gates the predicted re-admission and the score-driven
// re-promotion, never the router-selected P0 load; the coalescing
static void t7_cooldown() {
    llama_uerm u(1, 2, 1, 1, 8, 4);
    make_uerm(u, 100, 100, 1000000);
    // the window holds the top 1
    cycle(u, 0, 0, {0});
    assert_ranking_exact(u);
    CHECK_EQ((int) u.window(0).size(), 1);
    worker_step(u); // the reconcile P0 + the partition P0 coalesced
    CHECK_EQ((int) u.population().size(), 1);
    CHECK_EQ((int) u.pending_promotions(0).size(), 1);
    cycle(u, 0, 1, {0}); // the drain starts the promotion
    worker_step(u);
    complete_transfers(u);
    CHECK(u.residency(0) == llama_uerm::phys::VRAM);
    cycle(u, 0, 2, {1}); // E1 gains a hit; E0 is still top
    worker_step(u);
    CHECK(u.residency(0) == llama_uerm::phys::VRAM); // D14: no transfer
    cycle(u, 0, 3, {1}); // the tie keeps E0 top (the index tie-break)
    CHECK(u.residency(0) == llama_uerm::phys::VRAM);
    // t4: E1 overtakes: the demotion of E0, the promotion of E1
    cycle(u, 0, 4, {1});
    assert_ranking_exact(u);
    worker_step(u);
    complete_transfers(u);
    CHECK(u.residency(0) == llama_uerm::phys::SSD);
    CHECK_EQ(u.cooldown(0), 4u);
    CHECK(u.residency(1) == llama_uerm::phys::VRAM);
    // the predicted re-admission of E0 is gated within Tc
    u.request_load(0, llama_uerm::load_class::P1);
    CHECK_EQ((int) u.pending_loads().size(), 0);
    // t5: E0 back at the top by the tie-break; the router-selected P0 load
    // is never gated, the promotion is gated until 4 + Tc
    cycle(u, 0, 5, {0});
    assert_ranking_exact(u);
    worker_step(u);
    CHECK(u.residency(0) == llama_uerm::phys::RAM);
    CHECK_EQ((int) u.pending_promotions(0).size(), 0); // 5 - 4 < 4
    cycle(u, 0, 6, {0});
    CHECK_EQ((int) u.pending_promotions(0).size(), 0); // 6 - 4 < 4
    cycle(u, 0, 7, {0});
    CHECK_EQ((int) u.pending_promotions(0).size(), 0); // 7 - 4 < 4
    // t8: 8 - 4 >= 4: the promotion runs
    cycle(u, 0, 8, {0});
    CHECK(u.residency(0) == llama_uerm::phys::TRANSFERRING);
    worker_step(u);
    complete_transfers(u);
    CHECK(u.residency(0) == llama_uerm::phys::VRAM);
    // t9: steady state; the predicted re-admission of E1 is allowed
    // (9 - 5 >= 4)
    cycle(u, 0, 9, {0});
    CHECK_EQ((int) u.pending_promotions(0).size(), 0);
    CHECK_EQ((int) u.pending_demotions(0).size(), 0);
    u.request_load(1, llama_uerm::load_class::P1);
    worker_step(u);
    CHECK(u.residency(1) == llama_uerm::phys::RAM);
    // the schedule: the router-selected P0 loads (never gated) plus the
    // trivial completions of the in-flight transfer; the promotions only on
    // the crossing
    CHECK(count_events(u, llama_uerm::ev::PROMOTE, 0) == 2);
    CHECK(count_events(u, llama_uerm::ev::PROMOTE, 1) == 1);
    CHECK(count_events(u, llama_uerm::ev::DEMOTE, 0) == 1);
    CHECK(count_events(u, llama_uerm::ev::DEMOTE, 1) == 1);
    CHECK(count_events(u, llama_uerm::ev::LOAD, 0) == 4);
    CHECK(count_events(u, llama_uerm::ev::LOAD, 1) == 3);
}

// 7.8: the all-protected device (the promotion defers, the CPU execution is
// chosen), the zero-expert budget
static void t8_edge() {
    // the all-protected demotion: the promotion defers until the release
    llama_uerm u(1, 2, 1, 1, 8, 0);
    make_uerm(u, 100, 100, 1000000);
    cycle(u, 0, 0, {0});
    worker_step(u);
    cycle(u, 0, 1, {0});
    worker_step(u);
    complete_transfers(u);
    CHECK(u.residency(0) == llama_uerm::phys::VRAM);
    u.acquire_computation(0); // the planner runs the GPU unit of E0
    cycle(u, 0, 2, {1});
    worker_step(u);
    cycle(u, 0, 3, {1}); // the tie keeps E0 top
    CHECK_EQ((int) u.pending_demotions(0).size(), 0);
    CHECK_EQ((int) u.pending_promotions(0).size(), 0);
    // t4: E1 overtakes: the demotion is protected, the promotion defers on
    // the budget
    cycle(u, 0, 4, {1});
    assert_ranking_exact(u);
    CHECK_EQ((int) u.pending_demotions(0).size(), 1);
    CHECK_EQ((int) u.pending_promotions(0).size(), 1);
    CHECK_EQ((int) u.vram_resident(0).size(), 1); // E0 keeps its copy
    CHECK(u.residency(0) == llama_uerm::phys::VRAM);
    CHECK(u.residency(1) == llama_uerm::phys::RAM); // the CPU execution
    CHECK_EQ(u.vram_used(0), 100);
    u.release_computation(0, 0);
    // t5: the release: the demotion runs, the promotion starts
    cycle(u, 0, 5, {1});
    CHECK(u.residency(0) == llama_uerm::phys::SSD);
    CHECK(u.residency(1) == llama_uerm::phys::TRANSFERRING);
    worker_step(u);
    complete_transfers(u);
    CHECK(u.residency(1) == llama_uerm::phys::VRAM);
    // the zero-expert budget: the window is empty, FLOW 1 is idle
    llama_uerm v(1, 2, 1, 1, 8, 0);
    make_uerm(v, 100, 0, 1000000);
    cycle(v, 0, 0, {0});
    CHECK_EQ((int) v.window(0).size(), 0);
    worker_step(v);
    cycle(v, 0, 1, {0});
    CHECK_EQ((int) v.window(0).size(), 0);
    for (const auto & e : v.events()) {
        CHECK(e.type != llama_uerm::ev::PROMOTE);
        CHECK(e.type != llama_uerm::ev::DEMOTE);
    }
}

// 7.9: two runs on the same input sequence produce identical state traces
static void t9_determinism() {
    auto run = [](std::vector<uint64_t> & trace) {
        llama_uerm u(4, 32, 4, 2, 64, 8);
        make_uerm(u, 100, 2500, 5000);
        uint64_t seed = 42;
        for (uint64_t t = 0; t < 3000; ++t) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            const int32_t layer = (int32_t) ((seed >> 32) % 4);
            std::vector<int32_t> sel(4);
            for (int i = 0; i < 4; ++i) {
                seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
                sel[i] = (int32_t) ((seed >> 33) % 32);
            }
            u.observe_routing(layer, t, 0, sel.data());
            // drive the flows to completion so the full state machine cycles
            worker_step(u);
            complete_transfers(u);
            trace.push_back(u.state_hash());
        }
    };
    std::vector<uint64_t> a;
    std::vector<uint64_t> b;
    run(a);
    run(b);
    CHECK_EQ((int) a.size(), (int) b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i] == b[i]);
    }
}

int main() {
    t1_score_window();
    t2_exact_ordering();
    t3_tie_break();
    t4_windows();
    t5_promo_demo();
    t6_admission();
    t7_cooldown();
    t8_edge();
    t9_determinism();
    std::printf("test_uerm: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
