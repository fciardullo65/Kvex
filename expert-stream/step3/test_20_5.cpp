// test_20_5: design section 20.5 - the FLOW 1 (RAM -> VRAM) executor wired
// to the UERM core and the RAM substrate, the mock transport: the single-
// copy rule, the readback re-validation, the recovery paths. No GPU.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "llama-moe-flow1.h"
#include "llama-moe-flow2.h"
#include "llama-moe-index.h"
#include "llama-moe-ram.h"
#include "llama-uerm.h"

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

// the split naming (copied from src/llama.cpp; the llama target is not
// linked into this harness)
extern "C" {

int32_t llama_split_path(
    char * split_path,
    size_t maxlen,
    const char * path_prefix,
    int32_t split_no,
    int32_t split_count) {

    static const char * const SPLIT_PATH_FORMAT = "%s-%05d-of-%05d.gguf";

    const int written = snprintf(
        split_path,
        maxlen,
        SPLIT_PATH_FORMAT,
        path_prefix,
        split_no + 1,
        split_count
    );

    if (written < 0 || (size_t) written >= maxlen) {
        return 0;
    }

    return (int32_t) written;
}

int32_t llama_split_prefix(
    char * split_prefix,
    size_t maxlen,
    const char * split_path,
    int32_t split_no,
    int32_t split_count) {

    const std::string str_split_path(split_path);

    char postfix[32];
    snprintf(postfix, sizeof(postfix), "-%05d-of-%05d.gguf", split_no + 1, split_count);

    const std::string str_postfix(postfix);
    if (str_split_path.size() <= str_postfix.size()) {
        return 0;
    }

    const size_t size_prefix = str_split_path.size() - str_postfix.size();

    if (str_split_path.compare(size_prefix, std::string::npos, str_postfix) == 0) {
        const size_t copy_len = std::min(size_prefix + 1, maxlen);
        snprintf(split_prefix, copy_len, "%s", split_path);

        return (int32_t) size_prefix;
    }

    return 0;
}

} // extern "C"

static void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

static bool wait_until(const std::function<bool()> & pred, int timeout_ms = 5000) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!pred()) {
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count() > timeout_ms) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// the one selected expert (k = 1 in this test)
static int g_sel[1] = { 0 };
static const int32_t * sel_one(int expert) {
    g_sel[0] = expert;
    return g_sel;
}

// ---------------------------------------------------------------------------
// the fake store: 32 experts, 2 regions of 1000 bytes, deterministic content
// ---------------------------------------------------------------------------

struct fake_store {
    static const size_t REGION  = 1000;
    static const int    REGIONS = 2;

    llama_moe_expert_desc descs[32];

    void init() {
        for (uint32_t k = 0; k < 32; ++k) {
            descs[k].key = k;
            descs[k].alloc_bytes = 2000;
            for (int r = 0; r < REGIONS; ++r) {
                llama_moe_expert_region reg;
                reg.file_idx = 0;
                reg.offset   = (size_t) k * 100000 + (size_t) r * REGION;
                reg.length   = REGION;
                reg.dest     = (size_t) r * REGION;
                descs[k].regions.push_back(reg);
            }
        }
    }

    static const llama_moe_expert_desc * desc_of(uint32_t key, void * user) {
        fake_store * s = (fake_store *) user;
        return &s->descs[key];
    }

    static bool read(uint16_t, size_t offset, size_t length, void * dest, void *) {
        const uint32_t key    = (uint32_t) (offset / 100000);
        const uint32_t region = (uint32_t) ((offset % 100000) / 1000);
        auto * d = (uint8_t *) dest;
        for (size_t i = 0; i < length; ++i) {
            d[i] = (uint8_t) ((i * 31 + key * 100 + region * 7) & 0xFF);
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// the mock transport: the copy stream is a FIFO of host callbacks; drain()
// fires them in submission order
// ---------------------------------------------------------------------------

struct mock_tp {
    struct blk {
        std::vector<uint8_t> data;
        int32_t dev;
    };
    struct op {
        enum kind_e { FREE, CB } kind;
        llama_moe_flow1::host_fn fn;
    };

    mutable std::mutex mu;
    int slot_alloc_calls = 0;
    int map_h2d_calls = 0;
    bool corrupt_next = false; // the next h2d flips the first destination byte
    std::vector<blk> blks;
    std::vector<int32_t> last_map;
    std::vector<op> pending;

    static void * slot_alloc(size_t bytes, int32_t dev, void * user) {
        mock_tp & m = *(mock_tp *) user;
        std::lock_guard<std::mutex> l(m.mu);
        ++m.slot_alloc_calls;
        m.blks.push_back({ std::vector<uint8_t>(bytes, 0), dev });
        return m.blks.back().data.data();
    }

    static void slot_free(void *, size_t, int32_t, llama_moe_flow1::host_fn on_free, void * user) {
        mock_tp & m = *(mock_tp *) user;
        std::lock_guard<std::mutex> l(m.mu);
        m.pending.push_back({ op::FREE, on_free });
    }

    static bool h2d(const void * src, void * dst, size_t bytes, int32_t, void * user) {
        mock_tp & m = *(mock_tp *) user;
        bool corrupt = false;
        {
            std::lock_guard<std::mutex> l(m.mu);
            corrupt = m.corrupt_next;
            m.corrupt_next = false;
        }
        std::memcpy(dst, src, bytes);
        if (corrupt) {
            ((uint8_t *) dst)[0] ^= 0xFF;
        }
        return true;
    }

    static bool d2h(const void * src, void * dst, size_t bytes, int32_t, void *) {
        std::memcpy(dst, src, bytes);
        return true;
    }

    static void on_complete(int32_t, llama_moe_flow1::host_fn fn, void * user) {
        mock_tp & m = *(mock_tp *) user;
        std::lock_guard<std::mutex> l(m.mu);
        m.pending.push_back({ op::CB, fn });
    }

    static void map_h2d(int32_t, const int32_t * map, size_t n, void * user) {
        mock_tp & m = *(mock_tp *) user;
        std::lock_guard<std::mutex> l(m.mu);
        ++m.map_h2d_calls;
        m.last_map.assign(map, map + n);
    }

    void drain() {
        for (;;) {
            op o;
            {
                std::lock_guard<std::mutex> l(mu);
                if (pending.empty()) {
                    break;
                }
                o = pending.front();
                pending.erase(pending.begin());
            }
            o.fn.fn(o.fn.user);
        }
    }

    bool pending_empty() const {
        std::lock_guard<std::mutex> l(mu);
        return pending.empty();
    }

    llama_moe_flow1::transport transport() {
        llama_moe_flow1::transport t;
        t.slot_alloc  = &mock_tp::slot_alloc;
        t.slot_free   = &mock_tp::slot_free;
        t.h2d         = &mock_tp::h2d;
        t.d2h         = &mock_tp::d2h;
        t.on_complete = &mock_tp::on_complete;
        t.map_h2d     = &mock_tp::map_h2d;
        t.user        = this;
        return t;
    }
};

// ---------------------------------------------------------------------------
// the environment: the UERM core, the RAM substrate, the fake store, the
// FLOW 2 worker, the mock transport and the FLOW 1 executor
// ---------------------------------------------------------------------------

struct env {
    llama_uerm uerm;
    llama_moe_ram ram;
    fake_store store;
    std::unique_ptr<llama_moe_flow2> f2;
    mock_tp tp;
    std::unique_ptr<llama_moe_flow1> f1;

    size_t ev_seen = 0;
    std::vector<std::string> errors;
    std::map<uint32_t, uint64_t> checksums;
    bool record_checksums = true;

    env()
        : uerm(1, 32, 1, 1, 4, 0) {
        uerm.set_layer_device(0, 0);
        for (uint32_t k = 0; k < 32; ++k) {
            uerm.set_expert_size(k, 2000);
        }
        uerm.set_ram_budget(1LL << 40);
        uerm.set_vram_budget(0, 2000);
        store.init();
        ram.init({});
        llama_moe_flow2::expert_source src { &fake_store::desc_of, &store };
        llama_moe_flow2::range_reader reader { &fake_store::read, &store };
        llama_moe_flow2::config cfg {};
        f2 = std::make_unique<llama_moe_flow2>(uerm, ram, src, reader, cfg);
        f2->set_on_error([this](uint32_t, const char * m) {
            errors.push_back(m);
        });
        // the load-time checksum to FLOW 1 (the re-validation reference)
        f2->set_checksum_sink([this](uint32_t key, uint64_t sum) {
            if (!record_checksums) {
                return;
            }
            checksums[key] = sum;
            if (f1) {
                f1->set_checksum(key, sum);
            }
        });
        f1 = std::make_unique<llama_moe_flow1>(uerm, ram, 1, 32, tp.transport());
        f1->set_on_error([this](const char * m) {
            errors.push_back(m);
        });
    }

    // the UERM events to the physical executors, one by one; the transport
    // drains after each DMA event so the host callbacks run in order
    void dispatch() {
        for (;;) {
            auto evs = uerm.events();
            if (evs.size() <= ev_seen) {
                break;
            }
            for (size_t i = ev_seen; i < evs.size(); ++i) {
                const auto & e = evs[i];
                if (e.type == llama_uerm::ev::PROMOTE) {
                    f1->on_promote(e.key, e.dev);
                    tp.drain();
                } else if (e.type == llama_uerm::ev::DEMOTE) {
                    f1->on_demote(e.key, e.dev);
                    tp.drain();
                } else if (e.type == llama_uerm::ev::TAIL_RELEASE) {
                    f2->on_tail_release(e.key);
                }
            }
            ev_seen = evs.size();
        }
    }

    // one token: the routing, the load dispatch (the worker thread or the
    // synchronous drain); the event dispatch stays separate
    std::vector<llama_uerm::unit_partition> observe(uint64_t token, const int32_t * sel) {
        auto part = uerm.observe_routing(0, token, 0, sel);
        f2->push(uerm.take_load_requests());
        if (!f2->running()) {
            f2->run_pending();
        }
        return part;
    }

    // the unit execution: the MISSING unit waits for the load, the CPU unit
    // takes the compute reference around the run
    void run_units(const std::vector<llama_uerm::unit_partition> & part, const int32_t * sel) {
        for (int i = 0; i < uerm.n_expert_used(); ++i) {
            const uint32_t key = (uint32_t) sel[i];
            if (part[i] == llama_uerm::unit_partition::GPU) {
                continue; // the kernel runs from the slot
            }
            if (part[i] == llama_uerm::unit_partition::CPU) {
                uerm.acquire_computation(key);
                uerm.release_computation(key, 0);
                continue;
            }
            bool ready = false;
            for (uint32_t k : uerm.take_loaded_notifications()) {
                if (k == key) {
                    ready = true;
                }
            }
            if (!ready) {
                CHECK(wait_until([&] {
                    const auto p = uerm.residency(key);
                    return p == llama_uerm::phys::VRAM || p == llama_uerm::phys::RAM;
                }));
            }
            uerm.release_execution(key);
        }
    }

    // the single-copy invariant: exactly one physical copy at any moment
    void check_single_copy(uint32_t key) {
        int n = 0;
        if (ram.ptr_of(key) != nullptr) {
            n += 1;
        }
        const int32_t s = f1->slot_of(key);
        if (s >= 0 && f1->slot_state_of(s) == llama_moe_flow1::slot_state::VRAM) {
            n += 1;
        }
        const auto p = uerm.residency(key);
        if (p == llama_uerm::phys::VRAM || p == llama_uerm::phys::RAM || p == llama_uerm::phys::TRANSFERRING) {
            CHECK(n == 1);
        } else {
            CHECK(n == 0);
        }
    }

    // the scenario end: the copy stream is empty
    void teardown() {
        tp.drain();
        CHECK(tp.pending_empty());
    }
};

// ---------------------------------------------------------------------------
// A: the full path SSD -> RAM -> VRAM, the single copy, the trace I
// ---------------------------------------------------------------------------

static void test_a_full_path() {
    env e;
    const int32_t * sel = sel_one(0);

    // token 0: the window is {e0} (the budget is one expert); the
    // reconciliation loads it
    auto part = e.observe(0, sel);
    CHECK(part[0] == llama_uerm::unit_partition::MISSING);
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    void * p0 = e.ram.ptr_of(0);
    CHECK(p0 != nullptr);
    CHECK(e.uerm.population_bytes() == 2000);
    e.check_single_copy(0);
    e.run_units(part, sel);

    // token 1: the drain promotes e0; the partition path requests a stale
    // P0 (the transfer is in flight)
    part = e.observe(1, sel);
    CHECK(part[0] == llama_uerm::unit_partition::MISSING);
    auto evs = e.uerm.events();
    CHECK(evs.size() == 3);
    CHECK(evs[1].type == llama_uerm::ev::PROMOTE);
    // the DMA is submitted, the readback not run yet: the RAM copy is the
    // single valid copy (trace I)
    e.f1->on_promote(0, 0);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::TRANSFERRING);
    CHECK(e.f1->slot_state_of(0) == llama_moe_flow1::slot_state::TRANSFERRING);
    CHECK(e.ram.ptr_of(0) == p0);
    e.tp.drain();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    CHECK(e.f1->slot_state_of(0) == llama_moe_flow1::slot_state::VRAM);
    CHECK(e.ram.ptr_of(0) == nullptr);
    CHECK(e.uerm.vram_used(0) == 2000);
    e.check_single_copy(0);
    e.ev_seen = 2;
    e.dispatch(); // the stale LOAD: no action
    auto st = e.f2->get_stats();
    CHECK(st.drops == 1);
    e.run_units(part, sel);
    CHECK(e.uerm.events().size() == 3);
    auto st1 = e.f1->get_stats();
    CHECK(st1.promotions == 1);
    CHECK(st1.transfer_failures == 0);
    CHECK(e.f1->slot_of(0) == 0);
    e.teardown();
}

// ---------------------------------------------------------------------------
// B: the RAM tail release, the compute-protected victim, the max-rank tie
// ---------------------------------------------------------------------------

static void test_b_tail_release() {
    env e;
    e.uerm.set_vram_budget(0, 0); // no promotion: everything stays RAM
    e.uerm.set_ram_budget(4000);  // two experts

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    void * p0 = e.ram.ptr_of(0);
    CHECK(p0 != nullptr);
    e.run_units(part, sel_one(0));

    part = e.observe(1, sel_one(1));
    e.dispatch();
    CHECK(e.uerm.residency(1) == llama_uerm::phys::RAM);
    e.run_units(part, sel_one(1));

    // e1 runs: the compute reference protects it from the tail release
    e.uerm.acquire_computation(1);
    part = e.observe(2, sel_one(2));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::SSD);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::RAM);
    CHECK(e.uerm.residency(2) == llama_uerm::phys::RAM);
    e.run_units(part, sel_one(2));
    e.uerm.release_computation(1, 0);
    e.check_single_copy(0);
    e.check_single_copy(1);
    e.check_single_copy(2);

    // the tie (e1 and e2 both hits 1): the max-rank member e2 is evicted
    part = e.observe(3, sel_one(3));
    e.dispatch();
    CHECK(e.uerm.residency(2) == llama_uerm::phys::SSD);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::RAM);
    CHECK(e.ram.ptr_of(3) == p0); // the free-list exact-size reuse
    e.run_units(part, sel_one(3));
    e.teardown();
}

// ---------------------------------------------------------------------------
// C: the admission budget and the free-list exact pointer reuse
// ---------------------------------------------------------------------------

static void test_c_free_list_reuse() {
    env e;
    e.uerm.set_vram_budget(0, 0);
    e.uerm.set_ram_budget(2000); // one expert

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    void * p0 = e.ram.ptr_of(0);
    CHECK(p0 != nullptr);
    CHECK(e.ram.committed_bytes() == 2000);
    e.run_units(part, sel_one(0));

    part = e.observe(1, sel_one(1));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::SSD);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::RAM);
    CHECK(e.ram.committed_bytes() == 4000);
    CHECK(e.ram.free_list_bytes() == 2000);
    e.run_units(part, sel_one(1));

    part = e.observe(2, sel_one(0));
    e.dispatch();
    CHECK(e.ram.ptr_of(0) == p0); // the exact-size block is reused
    CHECK(e.uerm.residency(1) == llama_uerm::phys::SSD);
    e.run_units(part, sel_one(0));
    e.teardown();
}

// ---------------------------------------------------------------------------
// D: the substrate cap, the pressure release, the exact reuse, the floor
// ---------------------------------------------------------------------------

static void test_d_cap_pressure() {
    env e;
    e.uerm.set_vram_budget(0, 0);
    e.ram.init({ 4000, 0, 2000 }); // the cap and the floor

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    e.run_units(part, sel_one(0));

    part = e.observe(1, sel_one(1));
    e.dispatch();
    void * p1 = e.ram.ptr_of(1);
    CHECK(p1 != nullptr);
    CHECK(e.ram.committed_bytes() == 4000); // the cap
    e.run_units(part, sel_one(1));

    // e2: the cap blocks the commit; the pressure release unbinds e1 and
    // the exact block is reused
    part = e.observe(2, sel_one(2));
    e.dispatch();
    CHECK(e.uerm.residency(1) == llama_uerm::phys::SSD);
    CHECK(e.ram.ptr_of(2) == p1);
    CHECK(e.ram.committed_bytes() == 4000);
    CHECK(e.ram.free_list_bytes() == 0);
    e.run_units(part, sel_one(2));

    // e3: the same path, the victim is e2
    part = e.observe(3, sel_one(3));
    e.dispatch();
    CHECK(e.uerm.residency(2) == llama_uerm::phys::SSD);
    CHECK(e.ram.ptr_of(3) == p1);
    e.run_units(part, sel_one(3));

    // the floor: the contraction releases the free list down to the floor
    // only
    e.ram.unbind(0);
    e.ram.unbind(3);
    CHECK(e.ram.free_list_bytes() == 4000);
    e.ram.contract(0);
    CHECK(e.ram.free_list_bytes() == 2000); // the floor
    CHECK(e.ram.committed_bytes() == 2000);
    e.teardown();
}

// ---------------------------------------------------------------------------
// D12: the compute-protected VRAM survives the demotion attempt; the pending
// demotion and the promotion run after the release
// ---------------------------------------------------------------------------

static void test_d12_protected_vram() {
    env e;
    e.uerm.set_vram_budget(0, 4000);

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    e.run_units(part, sel_one(0));

    part = e.observe(1, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.vram_used(0) == 4000);
    e.run_units(part, sel_one(0));

    // the GPU unit of e0 is in flight: the compute reference
    e.uerm.acquire_computation(0);

    // e2 enters the window: the unprotected e1 is demoted
    part = e.observe(2, sel_one(2));
    e.dispatch();
    CHECK(e.uerm.residency(1) == llama_uerm::phys::SSD);
    CHECK(e.uerm.vram_used(0) == 2000);
    e.run_units(part, sel_one(2));

    // e2 is promoted (the slot of e1 is reused)
    part = e.observe(3, sel_one(2));
    e.dispatch();
    CHECK(e.uerm.residency(2) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.vram_used(0) == 4000);
    e.run_units(part, sel_one(2));

    // e3 enters the RAM: the window is still {e2, e0}
    part = e.observe(4, sel_one(3));
    e.dispatch();
    CHECK(e.uerm.residency(3) == llama_uerm::phys::RAM);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.vram_used(0) == 4000);
    e.run_units(part, sel_one(3));

    // e3 takes the window: e0 would be demoted but is protected by the
    // compute ref; the promotion of e3 waits for the space
    part = e.observe(5, sel_one(3));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.residency(3) == llama_uerm::phys::RAM);
    CHECK(e.uerm.vram_used(0) == 4000);
    auto pd = e.uerm.pending_demotions(0);
    CHECK(pd.size() == 1 && pd[0] == 0);
    e.run_units(part, sel_one(3));

    // the protected state persists: e0 keeps the demotion pending, e3 the
    // promotion (the window is still {e2, e3})
    part = e.observe(6, sel_one(2));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.residency(3) == llama_uerm::phys::RAM);
    CHECK(e.uerm.vram_used(0) == 4000);
    pd = e.uerm.pending_demotions(0);
    CHECK(pd.size() == 1 && pd[0] == 0);
    e.run_units(part, sel_one(3));

    // the unit finishes: the pending demotion runs, the deferred promotion
    // takes the freed space
    e.uerm.release_computation(0, 0);
    part = e.observe(7, sel_one(3));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::SSD);
    CHECK(e.uerm.residency(3) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.vram_used(0) == 4000);
    pd = e.uerm.pending_demotions(0);
    CHECK(pd.empty());
    e.run_units(part, sel_one(3));
    e.teardown();
}

// ---------------------------------------------------------------------------
// D14: the stable window membership produces no new schedule events
// ---------------------------------------------------------------------------

static void test_d14_stable_window() {
    env e;
    e.uerm.set_vram_budget(0, 4000); // two experts

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::RAM); // the window member
    e.run_units(part, sel_one(0));

    part = e.observe(1, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::VRAM);
    CHECK(e.uerm.vram_used(0) == 4000);
    CHECK(e.uerm.population_bytes() == 0);
    e.check_single_copy(0);
    e.check_single_copy(1);
    e.run_units(part, sel_one(0));

    // the stable window: the repeated routing adds no event
    for (uint64_t t = 2; t < 5; ++t) {
        const size_t before = e.uerm.events().size();
        part = e.observe(t, sel_one(0));
        e.dispatch();
        CHECK(part[0] == llama_uerm::unit_partition::GPU);
        CHECK(e.uerm.events().size() == before);
    }

    int schedule = 0;
    for (const auto & ev : e.uerm.events()) {
        if (ev.type == llama_uerm::ev::PROMOTE || ev.type == llama_uerm::ev::DEMOTE) {
            schedule += 1;
        }
    }
    CHECK(schedule == 2); // the two promotions of token 1 only
    e.teardown();
}

// ---------------------------------------------------------------------------
// F: the threaded worker, the mandatory WAIT on the full budget, the
// re-admission only on the release event
// ---------------------------------------------------------------------------

static void test_f_threaded_wait() {
    env e;
    e.uerm.set_vram_budget(0, 4000);
    e.uerm.set_ram_budget(2000); // one expert: the second must wait

    e.f2->start();
    auto part = e.observe(0, sel_one(0));
    e.dispatch();

    // the worker loads e0 and meets the full budget on e1 (the window
    // reconciliation): the mandatory WAIT; the waits bump and the requeue
    // are one critical section
    CHECK(wait_until([&] {
        const auto s = e.f2->get_stats();
        return e.f2->queue_size() == 1 && s.waits == 1;
    }));
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::SSD);
    auto st = e.f2->get_stats();
    CHECK(st.waits == 1);
    CHECK(st.reads == 2);

    // no re-admission without a release event
    sleep_ms(150);
    st = e.f2->get_stats();
    CHECK(st.waits == 1);
    CHECK(st.reads == 2);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::SSD);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);

    // the unit of e0 finishes: the release event re-evaluates e1; the tail
    // release of e0 makes the room
    e.run_units(part, sel_one(0));
    CHECK(wait_until([&] {
        return e.uerm.residency(1) == llama_uerm::phys::RAM;
    }));
    CHECK(e.uerm.residency(0) == llama_uerm::phys::SSD);
    st = e.f2->get_stats();
    CHECK(st.waits == 1);
    CHECK(st.retries == 0);
    CHECK(st.reads == 4);
    e.dispatch();
    CHECK(e.ram.free_list_bytes() == 2000);
    CHECK(e.ram.committed_bytes() == 4000);
    CHECK(e.uerm.population_bytes() == 2000);
    e.check_single_copy(0);
    e.check_single_copy(1);
    e.teardown();
}

// ---------------------------------------------------------------------------
// the FLOW 1 readback re-validation: the mismatch paths and the recovery
// ---------------------------------------------------------------------------

static bool has_error(const std::vector<std::string> & v, const char * msg) {
    for (const auto & s : v) {
        if (std::strcmp(s.c_str(), msg) == 0) {
            return true;
        }
    }
    return false;
}

// the corrupted H2D: the RAM copy survives the mismatch, the slot is freed,
// the re-validation confirms the RAM source, the reconciliation re-promotes
static void test_mismatch_ram_ok() {
    env e;
    void * p0 = nullptr;

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    p0 = e.ram.ptr_of(0);
    CHECK(p0 != nullptr);
    CHECK(e.f1->checksum(0) != 0); // the load-time checksum is recorded
    e.run_units(part, sel_one(0));

    // the promotion with a corrupted H2D: the manual dispatch keeps the
    // readback out of order
    part = e.observe(1, sel_one(0));
    CHECK(part[0] == llama_uerm::unit_partition::MISSING);
    e.tp.corrupt_next = true;
    e.f1->on_promote(0, 0);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::TRANSFERRING);
    e.tp.drain();
    auto st = e.f1->get_stats();
    CHECK(st.transfer_failures == 1);
    CHECK(st.ram_revalidated == 1);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM); // the rollback
    CHECK(e.ram.ptr_of(0) == p0); // the RAM copy is intact
    CHECK(e.f1->slot_of(0) == -1);
    CHECK(e.f1->slot_state_of(0) == llama_moe_flow1::slot_state::EMPTY);
    CHECK(e.uerm.vram_used(0) == 0);
    CHECK(e.uerm.population_bytes() == 2000);
    CHECK(e.errors.empty());
    e.ev_seen = e.uerm.events().size();
    e.check_single_copy(0);
    e.run_units(part, sel_one(0));

    // the reconciliation re-promotes: the freed slot is reused
    part = e.observe(2, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    st = e.f1->get_stats();
    CHECK(st.promotions == 2);
    CHECK(st.transfer_failures == 1);
    CHECK(st.ram_revalidated == 1);
    CHECK(e.f1->slot_of(0) == 0);
    CHECK(e.f1->n_slots() == 1);
    CHECK(e.tp.slot_alloc_calls == 1);
    CHECK(e.tp.map_h2d_calls == 3); // promote, the mismatch, the re-promote
    CHECK(e.tp.last_map[0] == 0);
    e.check_single_copy(0);
    e.run_units(part, sel_one(0));
    e.teardown();
}

// the corrupted H2D and the RAM copy gone: the SSD-backed state, the
// mandatory reload, the freed block is reused
static void test_ram_gone() {
    env e;
    void * p0 = nullptr;

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    p0 = e.ram.ptr_of(0);
    CHECK(p0 != nullptr);
    CHECK(e.f1->checksum(0) != 0);
    e.run_units(part, sel_one(0));

    part = e.observe(1, sel_one(0));
    CHECK(part[0] == llama_uerm::unit_partition::MISSING);
    e.tp.corrupt_next = true;
    e.f1->on_promote(0, 0);
    CHECK(e.ram.unbind(0)); // the RAM copy vanishes mid-DMA
    e.tp.drain();
    auto st = e.f1->get_stats();
    CHECK(st.transfer_failures == 1);
    CHECK(st.ram_corrupt == 1);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::SSD);
    CHECK(e.ram.ptr_of(0) == nullptr);
    CHECK(e.f1->slot_of(0) == -1);
    CHECK(e.f1->slot_state_of(0) == llama_moe_flow1::slot_state::EMPTY);
    CHECK(e.uerm.population_bytes() == 0);
    CHECK(has_error(e.errors, "flow1: the mismatch without a RAM source"));
    e.ev_seen = e.uerm.events().size();

    // the mandatory reload: the P0 request, the freed block is reused
    auto reqs = e.uerm.take_load_requests();
    CHECK(reqs.size() == 1);
    CHECK(reqs[0].key == 0);
    CHECK(reqs[0].cls == llama_uerm::load_class::P0);
    e.f2->push(reqs);
    e.f2->run_pending();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    CHECK(e.ram.ptr_of(0) == p0);
    auto f2st = e.f2->get_stats();
    CHECK(f2st.reads == 4);
    CHECK(f2st.drops == 1); // the stale LOAD of the transfer in flight
    e.check_single_copy(0);
    e.run_units(part, sel_one(0));
    e.teardown();
}

// the mismatch without a recorded checksum: the explicit error, the RAM
// copy is left intact, no re-validation
static void test_no_checksum() {
    env e;
    e.record_checksums = false;
    void * p0 = nullptr;

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    p0 = e.ram.ptr_of(0);
    CHECK(p0 != nullptr);
    CHECK(e.f1->checksum(0) == 0); // the checksum was never recorded
    e.run_units(part, sel_one(0));

    part = e.observe(1, sel_one(0));
    CHECK(part[0] == llama_uerm::unit_partition::MISSING);
    e.tp.corrupt_next = true;
    e.f1->on_promote(0, 0);
    e.tp.drain();
    auto st = e.f1->get_stats();
    CHECK(st.transfer_failures == 1);
    CHECK(st.ram_revalidated == 0);
    CHECK(st.ram_corrupt == 0);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM); // the rollback
    CHECK(e.ram.ptr_of(0) == p0);
    CHECK(e.f1->slot_of(0) == -1);
    CHECK(e.f1->slot_state_of(0) == llama_moe_flow1::slot_state::EMPTY);
    CHECK(e.uerm.vram_used(0) == 0);
    CHECK(e.uerm.population_bytes() == 2000);
    CHECK(has_error(e.errors, "flow1: re-validation without a checksum"));
    e.ev_seen = e.uerm.events().size();
    e.run_units(part, sel_one(0));
    e.teardown();
}

// ---------------------------------------------------------------------------
// the slot pool: the exact-size reuse across the demote/promote cycle
// ---------------------------------------------------------------------------

static void test_slot_reuse() {
    env e; // the vram budget is one slot

    auto part = e.observe(0, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::RAM);
    e.run_units(part, sel_one(0));

    // e0 is promoted: the first slot allocation
    part = e.observe(1, sel_one(0));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    CHECK(e.f1->slot_of(0) == 0);
    CHECK(e.tp.slot_alloc_calls == 1);
    e.run_units(part, sel_one(0));

    // e1 enters the RAM; e0 keeps the window
    part = e.observe(2, sel_one(1));
    e.dispatch();
    CHECK(e.uerm.residency(1) == llama_uerm::phys::RAM);
    CHECK(e.uerm.residency(0) == llama_uerm::phys::VRAM);
    e.run_units(part, sel_one(1));

    // the tie (e0 and e1 both hits 2): e0 keeps the window by the index
    part = e.observe(3, sel_one(1));
    e.dispatch();
    CHECK(part[0] == llama_uerm::unit_partition::CPU);
    e.run_units(part, sel_one(1));

    // e1 takes the window: e0 is demoted, e1 is promoted into the freed slot
    part = e.observe(4, sel_one(1));
    e.dispatch();
    CHECK(e.uerm.residency(0) == llama_uerm::phys::SSD);
    CHECK(e.uerm.residency(1) == llama_uerm::phys::VRAM);
    CHECK(e.f1->slot_of(1) == 0);
    CHECK(e.f1->n_slots() == 1);
    CHECK(e.tp.slot_alloc_calls == 1); // the exact-size reuse
    CHECK(e.uerm.vram_used(0) == 2000);
    e.check_single_copy(0);
    e.check_single_copy(1);
    e.run_units(part, sel_one(1));
    e.teardown();
}

// ---------------------------------------------------------------------------
// the pinned allocation path: the allocation hook is wired, the physical
// release goes through the hook
// ---------------------------------------------------------------------------

static int g_pin_allocs = 0;
static int g_pin_frees  = 0;

static void * pin_alloc(size_t, void *) {
    g_pin_allocs += 1;
    return std::malloc(2048);
}

static void pin_free(void * ptr, size_t, void *) {
    g_pin_frees += 1;
    std::free(ptr);
}

static void test_pinned() {
    // the wired hook: the pinned path
    {
        llama_moe_ram ram;
        ram.init({});
        llama_moe_ram::alloc_fn af { &pin_alloc, &pin_free, nullptr };
        ram.set_alloc_fn(af);
        CHECK(ram.pinned());
        void * p = ram.allocate(2000);
        CHECK(p != nullptr);
        CHECK(g_pin_allocs == 1);
        ram.free_list_put(p, 2000);
        const int64_t released = ram.contract(0);
        CHECK(released == 2000);
        CHECK(g_pin_frees == 1);
    }
    // the default: the aligned host allocation, not pinned
    {
        llama_moe_ram ram;
        ram.init({});
        CHECK(!ram.pinned());
        void * p = ram.allocate(2000);
        CHECK(p != nullptr);
        ram.free_list_put(p, 2000);
        CHECK(ram.contract(0) == 2000);
    }
}

// ---------------------------------------------------------------------------

int main() {
    test_a_full_path();
    test_b_tail_release();
    test_c_free_list_reuse();
    test_d_cap_pressure();
    test_d12_protected_vram();
    test_d14_stable_window();
    test_f_threaded_wait();
    test_mismatch_ram_ok();
    test_ram_gone();
    test_no_checksum();
    test_slot_reuse();
    test_pinned();
    std::printf("test_20_5: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
