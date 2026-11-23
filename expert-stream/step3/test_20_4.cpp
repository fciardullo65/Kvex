// Step 3 SSD I/O correctness (design section 20.4): the byte-exact expert
// reconstruction from the GGUF shards and the safe FLOW 2 reads. No GPU:
// host I/O and host memory only.
//
// t1: the split naming round-trip (the loader stubs).
// t2: the synthetic 2-shard suite: the loader, the expert location index,
//     the FLOW 2 full load (byte-exact, the per-expert checksums).
// t3: the FLOW 2 I/O behavior on the fake store: the preemption and the
//     partial resume, the coalescing, the class upgrade, the bounded
//     retries, the mandatory and the predicted failures, the admission
//     deferral and wait, the queue overflow.
// t4: the real 3-shard model: the metadata path, the index invariants over
//     all the expert keys, the offset cross-check, the real FLOW 2 reads.

#include "llama-model-loader.h"
#include "llama-moe-index.h"
#include "llama-moe-ram.h"
#include "llama-moe-flow2.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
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

static void null_log(ggml_log_level, const char *, void *) {}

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

// ---------------------------------------------------------------------------
// t1: the split naming round-trip
// ---------------------------------------------------------------------------

static void test_split_naming() {
    char path[256];
    const int32_t n = llama_split_path(path, sizeof(path), "D:/Temp/opencode/step3_test/synth", 1, 2);
    CHECK(n > 0);
    CHECK(strcmp(path, "D:/Temp/opencode/step3_test/synth-00002-of-00002.gguf") == 0);

    char prefix[256];
    const int32_t m = llama_split_prefix(prefix, sizeof(prefix), path, 1, 2);
    CHECK(m > 0);
    CHECK(m == (int32_t) std::string("D:/Temp/opencode/step3_test/synth").size());
    CHECK(strncmp(prefix, "D:/Temp/opencode/step3_test/synth", m) == 0);

    // the non-matching split_no does not extract a prefix
    const int32_t m2 = llama_split_prefix(prefix, sizeof(prefix), path, 0, 3);
    CHECK(m2 == 0);
}

// ---------------------------------------------------------------------------
// the synthetic GGUF writer (t2)
//
// 2 layers x 4 experts, 6 tensors, 2 shards:
//   shard 0: blk.0 gate (IQ3_S 256x512x4) + up (IQ4_XS 256x1024x4),
//            blk.1 gate_up (IQ4_XS 256x512x4), token_embd (F32 256)
//   shard 1: blk.0 down (IQ4_NL 32x4096x4) + blk.1 down (IQ4_NL 32x4096x4)
// every expert of a layer spans both shards (the down tensors are in shard 1)
// ---------------------------------------------------------------------------

struct synth_tensor {
    std::string name;
    ggml_type   type;
    int64_t     ne[4];
    std::vector<uint8_t> data;
};

// the deterministic content: the byte i of the tensor seed
static uint8_t synth_byte(size_t i, uint32_t seed) {
    return (uint8_t) ((i * 31u + seed * 1000u) & 0xFFu);
}

static synth_tensor make_tensor(const char * name, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2,
                                uint32_t seed) {
    synth_tensor t;
    t.name = name;
    t.type = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = 1;
    const size_t n = ggml_row_size(type, ne0) * (size_t) ne1 * (size_t) ne2;
    t.data.resize(n);
    for (size_t i = 0; i < n; ++i) {
        t.data[i] = synth_byte(i, seed);
    }
    return t;
}

static bool write_shard(const std::string & path, uint16_t split_no, uint16_t split_count, uint32_t n_tensors_total,
                        const std::vector<synth_tensor> & ts) {
    ggml_init_params p;
    p.mem_size   = 16 * 1024 * 1024;
    p.mem_buffer = nullptr;
    p.no_alloc   = true;
    ggml_context * ctx = ggml_init(p);
    if (ctx == nullptr) {
        return false;
    }
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "testmoe");
    gguf_set_val_u16(g, "split.no", split_no);
    gguf_set_val_u16(g, "split.count", split_count);
    gguf_set_val_i32(g, "split.tensors.count", (int32_t) n_tensors_total);
    for (const auto & t : ts) {
        ggml_tensor * gt = ggml_new_tensor(ctx, t.type, 3, t.ne);
        if (gt == nullptr) {
            gguf_free(g);
            ggml_free(ctx);
            return false;
        }
        ggml_set_name(gt, t.name.c_str());
        gguf_add_tensor(g, gt);
        // the data buffers must outlive the write
        gguf_set_tensor_data(g, t.name.c_str(), t.data.data());
    }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

static const std::string SYNTH_DIR  = "D:/Temp/opencode/step3_test";
static const std::string SHARD_PATHS[2] = {
    SYNTH_DIR + "/synth-00001-of-00002.gguf",
    SYNTH_DIR + "/synth-00002-of-00002.gguf",
};

static const size_t SLAB_GATE   = 56320;  // IQ3_S:  256x512 elements
static const size_t SLAB_UP     = 139264; // IQ4_XS: 256x1024 elements
static const size_t SLAB_DOWN   = 73728;  // IQ4_NL: 32x4096 elements
static const size_t SLAB_GATEUP = 69632;  // IQ4_XS: 256x512 elements

// the per-expert allocations and the load totals
static const size_t EXPERT_L0 = SLAB_GATE + SLAB_UP + SLAB_DOWN; // 269312
static const size_t EXPERT_L1 = SLAB_GATEUP + SLAB_DOWN;         // 143360
static const size_t TOTAL_BYTES = 4 * EXPERT_L0 + 4 * EXPERT_L1; // 1650688

// ---------------------------------------------------------------------------
// t2: the synthetic suite: the loader + the index + the FLOW 2 full load
// ---------------------------------------------------------------------------

static const llama_moe_expert_desc * idx_desc(uint32_t key, void * user) {
    return ((llama_moe_expert_index *) user)->get(key);
}

static void test_synthetic() {
    std::error_code ec;
    std::filesystem::create_directories(SYNTH_DIR, ec);

    std::vector<synth_tensor> s0 = {
        make_tensor("blk.0.ffn_gate_exps.weight",   GGML_TYPE_IQ3_S,  256, 512,  4, 0),
        make_tensor("blk.0.ffn_up_exps.weight",     GGML_TYPE_IQ4_XS, 256, 1024, 4, 1),
        make_tensor("blk.1.ffn_gate_up_exps.weight", GGML_TYPE_IQ4_XS, 256, 512,  4, 2),
        make_tensor("token_embd.weight",            GGML_TYPE_F32,    256, 1,    1, 3),
    };
    std::vector<synth_tensor> s1 = {
        make_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_IQ4_NL, 32, 4096, 4, 4),
        make_tensor("blk.1.ffn_down_exps.weight", GGML_TYPE_IQ4_NL, 32, 4096, 4, 5),
    };
    CHECK(write_shard(SHARD_PATHS[0], 0, 2, 6, s0));
    CHECK(write_shard(SHARD_PATHS[1], 1, 2, 6, s1));
    // the shards are kept for the rerun: the writer is idempotent

    // the loader: the empty splits are generated from the naming scheme
    std::vector<std::string> splits;
    llama_model_loader ml(nullptr, nullptr, nullptr, SHARD_PATHS[0], splits, nullptr,
                          LLAMA_LOAD_MODE_NONE, false, true, false, nullptr, nullptr);
    CHECK(ml.n_tensors == 6);
    CHECK((int) ml.files.size() == 2);
    CHECK((int) ml.weights_map.size() == 6);
    CHECK(splits.size() == 2);
    CHECK(splits[1] == SHARD_PATHS[1]);

    // the expert location index
    const std::vector<std::vector<std::string>> lt = {
        { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight" },
        { "blk.1.ffn_gate_up_exps.weight", "blk.1.ffn_down_exps.weight" },
    };
    llama_moe_expert_index idx;
    CHECK(idx.build(ml, 2, 4, lt));
    CHECK(idx.ok());
    for (int32_t e = 0; e < 4; ++e) {
        CHECK(idx.alloc_bytes((uint32_t) e) == EXPERT_L0);
        CHECK(idx.alloc_bytes((uint32_t) (4 + e)) == EXPERT_L1);
    }
    CHECK(idx.max_expert_bytes() == EXPERT_L0);

    // the region invariants: the pack order, the file bounds
    for (uint32_t key = 0; key < 8; ++key) {
        const llama_moe_expert_desc * d = idx.get(key);
        CHECK(d->key == key);
        size_t dest = 0;
        for (const auto & r : d->regions) {
            CHECK(r.dest == dest);
            CHECK(r.file_idx < (uint16_t) ml.files.size());
            CHECK(r.offset + r.length <= ml.files[r.file_idx]->size());
            dest += r.length;
        }
        CHECK(dest == d->alloc_bytes);
    }

    // the offset cross-check: the loader materialized offset against a fresh
    // gguf read of the shard (the data offset + the tensor offset)
    for (int32_t l = 0; l < 2; ++l) {
        for (const auto & tn : lt[l]) {
            const auto * w = ml.get_weight(tn.c_str());
            CHECK(w != nullptr);
            struct ggml_context * ctx = nullptr;
            gguf_init_params gp;
            gp.no_alloc = true;
            gp.ctx      = &ctx;
            struct gguf_context * g = gguf_init_from_file(SHARD_PATHS[w->idx].c_str(), gp);
            CHECK(g != nullptr);
            const int64_t ti = gguf_find_tensor(g, tn.c_str());
            CHECK(ti >= 0);
            CHECK(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti) == w->offs);
            CHECK(gguf_get_tensor_ne(g, ti)[2] == 4); // the expert axis
            gguf_free(g);
            ggml_free(ctx);
        }
    }

    // the FLOW 2 full load: all 8 experts, the byte-exactness
    llama_uerm u(2, 4, 1, 0, 4, 0);
    for (uint32_t key = 0; key < 8; ++key) {
        u.set_expert_size(key, idx.alloc_bytes(key));
    }
    u.set_ram_budget(1LL << 40);
    llama_moe_ram ram;
    ram.init({});
    llama_moe_flow2::config fc;
    llama_moe_flow2 f2(u, ram, { idx_desc, &idx }, { llama_moe_flow2::default_read, &ml.files }, fc);
    std::map<uint32_t, uint64_t> sums;
    f2.set_checksum_sink([&](uint32_t k, uint64_t s) {
        sums[k] = s;
    });

    for (uint32_t key = 0; key < 8; ++key) {
        u.request_load(key, llama_uerm::load_class::P0);
    }
    f2.push(u.take_load_requests());
    const int n = f2.run_pending();
    CHECK(n == 8);

    const auto st = f2.get_stats();
    CHECK(st.reads == 20); // 4 experts x 3 regions + 4 experts x 2 regions
    CHECK(st.bytes == TOTAL_BYTES);
    CHECK(st.drops == 0);
    CHECK(st.failures == 0);
    CHECK(ram.committed_bytes() == (int64_t) TOTAL_BYTES);

    // the per-expert byte-exactness against the writer content, and the
    // load-time checksum
    const std::vector<std::vector<synth_tensor>> shards = { s0, s1 };
    for (int32_t l = 0; l < 2; ++l) {
        for (int32_t e = 0; e < 4; ++e) {
            const uint32_t key = (uint32_t) (l * 4 + e);
            CHECK(u.residency(key) == llama_uerm::phys::RAM);
            const auto * d = idx.get(key);
            const uint8_t * p = (const uint8_t *) ram.ptr_of(key);
            CHECK(p != nullptr);
            CHECK(ram.bytes_of(key) == d->alloc_bytes);
            for (size_t t = 0; t < lt[l].size(); ++t) {
                const auto * w = ml.get_weight(lt[l][t].c_str());
                // the region t owns the tensor lt[l][t] of the shard w->idx
                const synth_tensor * tensor = nullptr;
                for (const auto & x : shards[w->idx]) {
                    if (x.name == lt[l][t]) {
                        tensor = &x;
                    }
                }
                CHECK(tensor != nullptr);
                if (tensor == nullptr) {
                    continue;
                }
                const size_t slab = d->regions[t].length;
                CHECK(slab == tensor->data.size() / 4); // 4 experts per tensor
                const uint8_t * expect = tensor->data.data() + (size_t) e * slab;
                CHECK(memcmp(p + d->regions[t].dest, expect, slab) == 0);
            }
            CHECK(sums[key] == llama_moe_checksum(p, ram.bytes_of(key)));
        }
    }
}

// ---------------------------------------------------------------------------
// the fake store (t3): the range read seam with the gates, the failures and
// the descriptors. 1 layer x 32 experts, 2 regions of 1000 bytes per expert.
// ---------------------------------------------------------------------------

struct fake_store {
    static const size_t REGION  = 1000;
    static const int    REGIONS = 2;

    struct gate {
        std::mutex mu;
        std::condition_variable cv;
        bool open = true;
    };
    gate gates[32 * REGIONS];
    int fail_left[32] = {0};
    bool always_fail[32] = {false};
    llama_moe_expert_desc descs[32];
    std::map<std::pair<uint16_t, size_t>, std::pair<uint32_t, int>> rev;

    void init() {
        for (uint32_t k = 0; k < 32; ++k) {
            descs[k].key = k;
            descs[k].alloc_bytes = 0;
            for (int r = 0; r < REGIONS; ++r) {
                llama_moe_expert_region reg;
                reg.file_idx = 0;
                reg.offset   = (size_t) k * 100000 + (size_t) r * REGION;
                reg.length   = REGION;
                reg.dest     = (size_t) r * REGION;
                descs[k].regions.push_back(reg);
                descs[k].alloc_bytes += REGION;
                rev[{0, reg.offset}] = {k, r};
            }
        }
    }

    uint8_t content(uint32_t key, int region, size_t i) const {
        return (uint8_t) ((i * 31u + key * 100u + (uint32_t) region * 7u) & 0xFFu);
    }

    void gate_region(uint32_t key, int r) {
        auto & g = gates[key * REGIONS + r];
        std::lock_guard<std::mutex> lk(g.mu);
        g.open = false;
    }

    void open_region(uint32_t key, int r) {
        auto & g = gates[key * REGIONS + r];
        std::lock_guard<std::mutex> lk(g.mu);
        g.open = true;
        g.cv.notify_all();
    }

    bool read(uint16_t file_idx, size_t offset, size_t length, void * dest) {
        const auto it = rev.find({file_idx, offset});
        if (it == rev.end() || length != REGION) {
            return false;
        }
        const uint32_t key   = it->second.first;
        const int      region = it->second.second;
        {
            auto & g = gates[key * REGIONS + region];
            std::unique_lock<std::mutex> lk(g.mu);
            while (!g.open) {
                g.cv.wait(lk);
            }
        }
        if (always_fail[key]) {
            return false;
        }
        if (fail_left[key] > 0) {
            --fail_left[key];
            return false;
        }
        uint8_t * d = (uint8_t *) dest;
        for (size_t i = 0; i < length; ++i) {
            d[i] = content(key, region, i);
        }
        return true;
    }

    static const llama_moe_expert_desc * desc_fn(uint32_t key, void * user) {
        return &((fake_store *) user)->descs[key];
    }

    static bool read_fn(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user) {
        return ((fake_store *) user)->read(file_idx, offset, length, dest);
    }
};

struct f2env {
    llama_uerm uerm;
    llama_moe_ram ram;
    fake_store store;
    std::unique_ptr<llama_moe_flow2> f2;
    std::vector<std::string> errors;

    f2env(int64_t ram_budget, size_t queue_cap = 256)
        : uerm(1, 32, 1, 0, 4, 0) {
        for (uint32_t e = 0; e < 32; ++e) {
            uerm.set_expert_size(e, 2 * fake_store::REGION);
        }
        uerm.set_ram_budget(ram_budget);
        ram.init({});
        store.init();
        llama_moe_flow2::config fc;
        fc.queue_cap = queue_cap;
        f2.reset(new llama_moe_flow2(uerm, ram, { &fake_store::desc_fn, &store }, { &fake_store::read_fn, &store }, fc));
        f2->set_on_error([this](uint32_t k, const char * m) {
            errors.push_back(std::to_string(k) + ": " + m);
        });
    }

    // the synchronous load: the request, the push, the drain
    void load(uint32_t key, llama_uerm::load_class cls) {
        uerm.request_load(key, cls);
        f2->push(uerm.take_load_requests());
        while (f2->run_pending() > 0) {
        }
    }
};

// ---------------------------------------------------------------------------
// t3: the FLOW 2 I/O behavior
// ---------------------------------------------------------------------------

static void test_flow2() {
    const auto P0 = llama_uerm::load_class::P0;
    const auto P1 = llama_uerm::load_class::P1;
    const auto RAM = llama_uerm::phys::RAM;
    const auto SSD = llama_uerm::phys::SSD;

    // F2-1 (threaded): the preemption of the predicted by the mandatory, the
    // partial resume (the completed ranges are untouched)
    {
        f2env e(1LL << 40);
        const uint32_t A = 0, B = 1;
        e.store.gate_region(A, 0);
        e.store.gate_region(B, 0);
        e.f2->start();
        e.f2->push({ {A, P1} });
        CHECK(wait_until([&] { return e.f2->in_flight(A); }));
        e.f2->push({ {B, P0} });
        // A completes r0, sees the queued P0, preempts; B starts, gates
        e.store.open_region(A, 0);
        CHECK(wait_until([&] { return e.f2->in_flight(B); }));
        CHECK(e.f2->partial_completed(A, 0));
        void * pa = e.f2->partial_alloc(A);
        CHECK(pa != nullptr);
        memset(pa, 0xEE, fake_store::REGION); // poison the completed range
        e.store.open_region(B, 0);
        CHECK(wait_until([&] { return e.uerm.residency(B) == RAM; }));
        CHECK(wait_until([&] { return e.uerm.residency(A) == RAM; }));
        const auto st = e.f2->get_stats();
        CHECK(st.preemptions == 1);
        CHECK(st.reads == 4); // A r0 + B r0 + B r1 + A r1
        CHECK(st.drops == 0);
        CHECK(e.ram.committed_bytes() == 2 * 2 * (int64_t) fake_store::REGION);
        const uint8_t * da = (const uint8_t *) e.ram.ptr_of(A);
        bool r0_poison = true, r1_ok = true;
        for (size_t i = 0; i < fake_store::REGION; ++i) {
            if (da[i] != 0xEE) {
                r0_poison = false;
            }
            if (da[fake_store::REGION + i] != e.store.content(A, 1, i)) {
                r1_ok = false;
            }
        }
        CHECK(r0_poison);
        CHECK(r1_ok);
        const uint8_t * db = (const uint8_t *) e.ram.ptr_of(B);
        bool b_ok = true;
        for (int r = 0; r < fake_store::REGIONS; ++r) {
            for (size_t i = 0; i < fake_store::REGION; ++i) {
                if (db[(size_t) r * fake_store::REGION + i] != e.store.content(B, r, i)) {
                    b_ok = false;
                }
            }
        }
        CHECK(b_ok);
        e.f2->stop();
    }

    // F2-2 (sync): the repeated requests coalesce to one queue entry
    {
        f2env e(1LL << 40);
        const uint32_t A = 0;
        e.f2->push({ {A, P1} });
        e.f2->push({ {A, P1} });
        CHECK(e.f2->queue_size() == 1);
        const int n = e.f2->run_pending();
        CHECK(n == 1);
        CHECK(e.uerm.residency(A) == RAM);
        CHECK(e.f2->get_stats().reads == 2);
        CHECK(e.ram.committed_bytes() == 2 * (int64_t) fake_store::REGION);
    }

    // F2-3 (threaded): the predicted -> mandatory upgrade disables the
    // preemption (the push path and the promote path)
    {
        f2env e(1LL << 40);
        const uint32_t A = 0, B = 1, C = 2;
        e.store.gate_region(A, 0);
        e.f2->start();
        e.f2->push({ {A, P1} });
        CHECK(wait_until([&] { return e.f2->in_flight(A); }));
        // the push path: a higher class for the in-flight key upgrades it
        e.f2->push({ {A, P0} });
        CHECK(e.f2->in_flight_class() == P0);
        e.f2->push({ {B, P0} });
        e.store.open_region(A, 0);
        CHECK(wait_until([&] { return e.uerm.residency(A) == RAM; }));
        CHECK(wait_until([&] { return e.uerm.residency(B) == RAM; }));
        // the promote path: the router selects the in-flight expert
        e.store.gate_region(C, 0);
        e.f2->push({ {C, P1} });
        CHECK(wait_until([&] { return e.f2->in_flight(C); }));
        e.f2->promote(C);
        CHECK(e.f2->in_flight_class() == P0);
        e.store.open_region(C, 0);
        CHECK(wait_until([&] { return e.uerm.residency(C) == RAM; }));
        CHECK(e.f2->get_stats().preemptions == 0);
        e.f2->stop();
    }

    // F2-4 (sync): the bounded mandatory retries, then the success
    {
        f2env e(1LL << 40);
        const uint32_t A = 0;
        e.store.fail_left[A] = 2;
        e.f2->push({ {A, P0} });
        const int n = e.f2->run_pending();
        CHECK(n == 3); // the attempt, the two retries
        const auto st = e.f2->get_stats();
        CHECK(st.reads == 4); // r0 x3 + r1
        CHECK(st.retries == 2);
        CHECK(st.failures == 0);
        CHECK(e.uerm.residency(A) == RAM);
    }

    // F2-5 (sync): the mandatory failure after the retries: the explicit
    // error, the release, no silent drop
    {
        f2env e(1LL << 40);
        const uint32_t A = 0;
        e.store.always_fail[A] = true;
        e.f2->push({ {A, P0} });
        const int n = e.f2->run_pending();
        CHECK(n == 4); // the attempt + the 3 retries
        const auto st = e.f2->get_stats();
        CHECK(st.reads == 4);
        CHECK(st.retries == 3);
        CHECK(st.failures == 1);
        CHECK(e.uerm.residency(A) == SSD);
        // the block returns to the free list: the commit stays
        CHECK(e.ram.committed_bytes() == 2 * (int64_t) fake_store::REGION);
        CHECK(e.ram.free_list_bytes() == 2 * (int64_t) fake_store::REGION);
        CHECK(e.errors.size() == 1);
        CHECK(e.errors[0] == "0: flow2: mandatory read failed after retries");
    }

    // F2-6 (sync): the predicted deferral at the minimum score, the
    // re-evaluation at the release event
    {
        f2env e(2 * (int64_t) fake_store::REGION); // the budget fits one expert
        const uint32_t A = 0, B = 1;
        e.load(A, P1);
        CHECK(e.uerm.residency(A) == RAM);
        // A hits 2 (in RAM: the CPU partition, no side effects)
        const int32_t sel_a = 0;
        e.uerm.observe_routing(0, 10, 0, &sel_a);
        e.uerm.observe_routing(0, 11, 0, &sel_a);
        CHECK(e.uerm.hits(0, 0) == 2);
        // B hits 2 (in SSD: the MISSING partition adds the execution
        // reference and the P0 request; both are consumed here)
        const int32_t sel_b = 1;
        e.uerm.observe_routing(0, 12, 0, &sel_b);
        e.uerm.observe_routing(0, 13, 0, &sel_b);
        CHECK(e.uerm.hits(0, 1) == 2);
        e.uerm.release_execution(B);
        e.uerm.release_execution(B);
        const auto discarded = e.uerm.take_load_requests();
        CHECK(discarded.size() == 1 && discarded[0].key == B);
        e.uerm.request_load(B, P1);
        e.uerm.acquire_computation(A);
        e.f2->push(e.uerm.take_load_requests());
        int n = e.f2->run_pending();
        CHECK(n == 0);
        CHECK(e.f2->get_stats().deferrals == 1);
        CHECK(e.uerm.residency(B) == SSD);
        // the release event re-evaluates: A is released, B is admitted
        e.uerm.release_computation(A, 0);
        n = e.f2->run_pending();
        CHECK(n == 1);
        CHECK(e.uerm.residency(B) == RAM);
        // A: the SSD state, the cooldown, the counters unchanged (D9)
        CHECK(e.uerm.residency(A) == SSD);
        CHECK(e.uerm.cooldown(A) != 0);
        CHECK(e.uerm.hits(0, 0) == 2);
        bool found = false;
        for (const auto & ev : e.uerm.events()) {
            if (ev.type == llama_uerm::ev::TAIL_RELEASE && ev.key == A) {
                found = true;
            }
        }
        CHECK(found);
        // the TAIL_RELEASE dispatch: the allocation returns to the free list
        e.f2->on_tail_release(A);
        CHECK(e.ram.committed_bytes() == 4 * (int64_t) fake_store::REGION);
        CHECK(e.ram.free_list_bytes() == 2 * (int64_t) fake_store::REGION);
    }

    // F2-7 (sync): the mandatory wait on the protected tail
    {
        f2env e(2 * (int64_t) fake_store::REGION); // the budget fits one expert
        const uint32_t A = 0, B = 1;
        e.load(A, P1);
        e.uerm.acquire_computation(A);
        e.f2->push({ {B, P0} });
        int n = e.f2->run_pending();
        CHECK(n == 0);
        CHECK(e.f2->get_stats().waits == 1);
        CHECK(e.uerm.residency(B) == SSD);
        e.uerm.release_computation(A, 0);
        n = e.f2->run_pending();
        CHECK(n == 1);
        CHECK(e.uerm.residency(B) == RAM);
        CHECK(e.uerm.residency(A) == SSD);
        e.f2->on_tail_release(A);
    }

    // F2-8 (sync): the queue overflow drops the predicted, never the
    // mandatory; the all-P0 overflow appends
    {
        f2env e(1LL << 40, 3);
        std::vector<llama_uerm::load_request> reqs;
        for (uint32_t k = 0; k < 5; ++k) {
            reqs.push_back({k, P1});
        }
        e.f2->push(reqs);
        CHECK(e.f2->queue_size() == 3);
        CHECK(e.f2->get_stats().drops == 2); // the keys 3 and 4
        const int n = e.f2->run_pending();
        CHECK(n == 3);
        for (uint32_t k = 0; k < 5; ++k) {
            CHECK(e.uerm.residency(k) == (k < 3 ? RAM : SSD));
        }
    }
    {
        f2env e(1LL << 40, 2);
        std::vector<llama_uerm::load_request> reqs;
        for (uint32_t k = 0; k < 4; ++k) {
            reqs.push_back({k, P0});
        }
        e.f2->push(reqs);
        CHECK(e.f2->queue_size() == 4);
        CHECK(e.f2->get_stats().drops == 0);
        const int n = e.f2->run_pending();
        CHECK(n == 4);
        for (uint32_t k = 0; k < 4; ++k) {
            CHECK(e.uerm.residency(k) == RAM);
        }
    }

    // F2-9 (sync): the predicted failure: the drop and the release, the
    // request is consumed (no requeue)
    {
        f2env e(1LL << 40);
        const uint32_t A = 0;
        e.store.always_fail[A] = true;
        e.f2->push({ {A, P1} });
        const int n = e.f2->run_pending();
        CHECK(n == 1);
        const auto st = e.f2->get_stats();
        CHECK(st.drops == 1);
        CHECK(st.failures == 0);
        CHECK(st.reads == 1);
        CHECK(e.uerm.residency(A) == SSD);
        CHECK(e.f2->queue_size() == 0);
    }

    // F2-10 (threaded): the 26 gated mandatory reads ahead of the 2
    // failing predicted (the priority order, the bounded queue)
    {
        f2env e(1LL << 40);
        for (uint32_t k = 0; k < 26; ++k) {
            e.store.gate_region(k, 0);
        }
        e.store.always_fail[26] = true;
        e.store.always_fail[27] = true;
        std::vector<llama_uerm::load_request> reqs;
        for (uint32_t k = 0; k < 26; ++k) {
            reqs.push_back({k, P0});
        }
        reqs.push_back({26, P1});
        reqs.push_back({27, P1});
        e.f2->start();
        e.f2->push(reqs);
        for (uint32_t k = 0; k < 26; ++k) {
            CHECK(wait_until([&] { return e.f2->in_flight(k); }));
            e.store.open_region(k, 0);
        }
        CHECK(wait_until([&] { return e.f2->get_stats().drops == 2; }));
        for (uint32_t k = 0; k < 26; ++k) {
            CHECK(e.uerm.residency(k) == RAM);
        }
        CHECK(e.uerm.residency(26) == SSD);
        CHECK(e.uerm.residency(27) == SSD);
        // the 2nd failed predicted reuses the 1st's freed block (the exact-size
        // free-list reuse): 27 fresh commits, 1 block left on the free list
        CHECK(wait_until([&] { return e.ram.free_list_bytes() == (int64_t) 2 * fake_store::REGION; }));
        CHECK(e.ram.committed_bytes() == (int64_t) 27 * 2 * fake_store::REGION);
        e.f2->stop();
    }
}

// ---------------------------------------------------------------------------
// t4: the real 3-shard model: the metadata path + the real FLOW 2 reads
// ---------------------------------------------------------------------------

static void test_real() {
    const char * dir = "D:/models/unsloth-UD-IQ4_XS";
    std::vector<std::string> paths = {
        std::string(dir) + "/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
        std::string(dir) + "/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf",
        std::string(dir) + "/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf",
    };
    llama_model_loader ml(nullptr, nullptr, nullptr, paths[0], paths, nullptr,
                          LLAMA_LOAD_MODE_NONE, false, true, false, nullptr, nullptr);
    CHECK(ml.n_tensors == 1224);
    CHECK((int) ml.files.size() == 3);
    CHECK(ml.get_arch() != LLM_ARCH_UNKNOWN); // qwen4exp is a known arch

    const int32_t n_layer  = 48;
    const int32_t n_expert = 512;
    const auto name = [](const char * fmt, int32_t l) {
        char buf[128];
        snprintf(buf, sizeof(buf), fmt, l);
        return std::string(buf);
    };

    // the per-layer layout probe: the fused pair or the split trio
    std::vector<std::vector<std::string>> lt(n_layer);
    for (int32_t l = 0; l < n_layer; ++l) {
        const std::string gu = name("blk.%d.ffn_gate_up_exps.weight", l);
        const std::string dn = name("blk.%d.ffn_down_exps.weight", l);
        const std::string ga = name("blk.%d.ffn_gate_exps.weight", l);
        const std::string up = name("blk.%d.ffn_up_exps.weight", l);
        if (ml.get_weight(gu.c_str()) && ml.get_weight(dn.c_str())) {
            lt[l] = {gu, dn};
        } else if (ml.get_weight(ga.c_str()) && ml.get_weight(up.c_str()) && ml.get_weight(dn.c_str())) {
            lt[l] = {ga, up, dn};
        } else {
            CHECK(false);
        }
    }
    for (int32_t l = 1; l < n_layer; ++l) {
        CHECK(lt[l].size() == lt[0].size()); // the consistent layout
    }

    llama_moe_expert_index idx;
    CHECK(idx.build(ml, n_layer, n_expert, lt));
    CHECK(idx.ok());
    CHECK(idx.max_expert_bytes() > 0);

    // the region invariants over all the expert keys
    for (uint32_t key = 0; key < (uint32_t) n_layer * n_expert; ++key) {
        const auto * d = idx.get(key);
        CHECK(d->key == key);
        size_t dest = 0;
        for (const auto & r : d->regions) {
            CHECK(r.dest == dest);
            CHECK(r.file_idx < (uint16_t) ml.files.size());
            CHECK(r.offset + r.length <= ml.files[r.file_idx]->size());
            dest += r.length;
        }
        CHECK(dest == d->alloc_bytes);
    }

    // the offset cross-check: the loader offset against a fresh gguf read,
    // the expert axis, the L47 down ground-truth type
    for (int32_t l : {0, 14, 47}) {
        for (const auto & tn : lt[l]) {
            const auto * w = ml.get_weight(tn.c_str());
            CHECK(w != nullptr);
            struct ggml_context * ctx = nullptr;
            gguf_init_params gp;
            gp.no_alloc = true;
            gp.ctx      = &ctx;
            struct gguf_context * g = gguf_init_from_file(paths[w->idx].c_str(), gp);
            CHECK(g != nullptr);
            const int64_t ti = gguf_find_tensor(g, tn.c_str());
            CHECK(ti >= 0);
            CHECK(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti) == w->offs);
            CHECK(gguf_get_tensor_ne(g, ti)[2] == n_expert); // the expert axis
            gguf_free(g);
            ggml_free(ctx);
        }
        if (l == 47) {
            const std::string dn = name("blk.%d.ffn_down_exps.weight", 47);
            const auto * w = ml.get_weight(dn.c_str());
            CHECK(w != nullptr && w->tensor->type == GGML_TYPE_Q8_0);
        }
    }

    // the (14,0) regions span both data shards (shard 0 is metadata only)
    {
        const auto * d = idx.get((uint32_t) (14 * n_expert + 0));
        bool has1 = false, has2 = false;
        for (const auto & r : d->regions) {
            if (r.file_idx == 1) {
                has1 = true;
            }
            if (r.file_idx == 2) {
                has2 = true;
            }
        }
        CHECK(has1 && has2);
    }

    // the real FLOW 2 reads: two experts, the byte-exactness against the
    // files, the load-time checksums
    llama_uerm u(n_layer, n_expert, 8, 0, 4, 0);
    for (uint32_t key = 0; key < (uint32_t) n_layer * n_expert; ++key) {
        u.set_expert_size(key, idx.alloc_bytes(key));
    }
    u.set_ram_budget(1LL << 40);
    llama_moe_ram ram;
    ram.init({});
    llama_moe_flow2::config fc;
    llama_moe_flow2 f2(u, ram, { idx_desc, &idx }, { llama_moe_flow2::default_read, &ml.files }, fc);
    std::map<uint32_t, uint64_t> sums;
    f2.set_checksum_sink([&](uint32_t k, uint64_t s) {
        sums[k] = s;
    });

    const uint32_t k14 = (uint32_t) (14 * n_expert + 0);
    const uint32_t k47 = (uint32_t) (47 * n_expert + 3);
    u.request_load(k14, llama_uerm::load_class::P0);
    u.request_load(k47, llama_uerm::load_class::P0);
    f2.push(u.take_load_requests());
    const int n = f2.run_pending();
    CHECK(n == 2);

    const auto * d14 = idx.get(k14);
    const auto * d47 = idx.get(k47);
    const auto st = f2.get_stats();
    CHECK(st.reads == d14->regions.size() + d47->regions.size());
    CHECK(st.reads == 6); // the ground truth: two trio experts
    CHECK(st.bytes == d14->alloc_bytes + d47->alloc_bytes);
    CHECK(st.failures == 0);

    for (const uint32_t key : {k14, k47}) {
        CHECK(u.residency(key) == llama_uerm::phys::RAM);
        const auto * d = idx.get(key);
        const uint8_t * p = (const uint8_t *) ram.ptr_of(key);
        CHECK(p != nullptr);
        CHECK(ram.bytes_of(key) == d->alloc_bytes);
        for (const auto & r : d->regions) {
            std::vector<uint8_t> buf(r.length);
            bool ok = true;
            try {
                ml.files[r.file_idx]->seek(r.offset, SEEK_SET);
                ml.files[r.file_idx]->read_raw(buf.data(), r.length);
            } catch (const std::exception &) {
                ok = false;
            }
            CHECK(ok);
            CHECK(ok && memcmp(p + r.dest, buf.data(), r.length) == 0);
        }
        CHECK(sums[key] == llama_moe_checksum(p, ram.bytes_of(key)));
    }
}

int main() {
    llama_log_set(null_log, nullptr);
    test_split_naming();
    test_synthetic();
    test_flow2();
    test_real();
    std::printf("test_20_4: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
