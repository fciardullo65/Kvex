// Synthetic tests for the SSD reader (the new tiered-streaming design,
// plan section 2; no GPU, no model). A fake SSD (an in-memory file) is read
// through a fake range reader, a fake expert source provides the region
// descriptors, and the real llama_moe_ram (dynamic cap, host alloc) is the
// destination. Verifies the region dest packing, the bind, the reader-failure
// rollback (the allocation returns to the free list, not the OS), the drop
// and the transient read (the no-VRAM dispatch path, plan step 8: the caller
// buffer, the pool untouched).

#include "llama-moe-loader.h"
#include "llama-moe-ram.h"
#include "llama-mmap.h"

#include <cstdio>
#include <cstring>
#include <vector>

// the loader's default_read references these two methods (defined in
// llama-mmap.cpp). The test never calls default_read (it uses a fake reader),
// so the stubs only satisfy the linker without pulling in llama-mmap.cpp.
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

// the fake SSD: a single in-memory file (file 0)
struct fake_ssd {
    std::vector<char> data;
    int reads = 0;
    bool fail_next = false; // the next read fails (I/O error simulation)
};

static bool fake_read(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user) {
    fake_ssd * ssd = (fake_ssd *) user;
    if (file_idx != 0) {
        return false;
    }
    if (offset + length > ssd->data.size()) {
        return false;
    }
    if (ssd->fail_next) {
        ssd->fail_next = false;
        return false; // the failed read is not counted
    }
    std::memcpy(dest, ssd->data.data() + offset, length);
    ssd->reads += 1;
    return true;
}

// the fake expert source: a small table of descriptors
struct fake_source {
    std::vector<llama_moe_expert_desc> descs;
};

static const llama_moe_expert_desc * fake_desc(uint32_t key, void * user) {
    fake_source * s = (fake_source *) user;
    for (auto & d : s->descs) {
        if (d.key == key) {
            return &d;
        }
    }
    return nullptr;
}

static size_t fake_alloc(uint32_t key, void * user) {
    const llama_moe_expert_desc * d = fake_desc(key, user);
    return d ? d->alloc_bytes : 0;
}

static void fill(std::vector<char> & v, size_t off, size_t len, char c) {
    for (size_t i = 0; i < len; ++i) {
        v[off + i] = c;
    }
}

int main() {
    // build the fake SSD with the expert regions at known offsets
    fake_ssd ssd;
    ssd.data.assign(4096, 0);
    fill(ssd.data,    0,  80,  0xAA); // expert A region 0
    fill(ssd.data, 1000, 120,  0xBB); // expert A region 1
    fill(ssd.data, 2000, 100,  0xCC); // expert B
    fill(ssd.data, 3000,  50,  0xDD); // expert C

    fake_source src;
    // expert A (key 0): two regions, packed at dest 0 and dest 80
    src.descs.push_back({ 0, { {0,    0,  80,   0}, {0, 1000, 120,  80} }, 200 });
    // expert B (key 1): one region
    src.descs.push_back({ 1, { {0, 2000, 100,   0} }, 100 });
    // expert C (key 2): one region
    src.descs.push_back({ 2, { {0, 3000,  50,   0} },  50 });

    llama_moe_loader::expert_source esrc = { fake_desc, fake_alloc, &src };
    llama_moe_loader::range_reader    rr   = { fake_read, &ssd };

    llama_moe_ram ram;
    ram.init({}); // cap_bytes = 0 (dynamic), the default host allocation

    llama_moe_loader ld(esrc, ram, rr);

    // --- test 1: the basic load and the region dest packing ---
    CHECK(ld.load(0));
    CHECK(ld.in_ram(0));
    CHECK_EQ(ld.ram_bytes(0), (size_t) 200);
    {
        const uint8_t * p = (const uint8_t *) ld.ram_ptr(0);
        bool ok = true;
        for (size_t i = 0; i < 80; ++i) {
            ok = ok && (p[i] == 0xAA);
        }
        for (size_t i = 80; i < 200; ++i) {
            ok = ok && (p[i] == 0xBB);
        }
        CHECK(ok); // region 0 at [0,80), region 1 at [80,200)
    }
    CHECK_EQ(ssd.reads, 2); // both regions read

    // --- test 2: a second expert, bound alongside the first ---
    CHECK(ld.load(1));
    CHECK(ld.in_ram(0) && ld.in_ram(1));
    {
        const uint8_t * p = (const uint8_t *) ld.ram_ptr(1);
        bool ok = true;
        for (size_t i = 0; i < 100; ++i) {
            ok = ok && (p[i] == 0xCC);
        }
        CHECK(ok);
    }
    CHECK_EQ(ssd.reads, 3);

    // --- test 3: the unknown key (no descriptor) ---
    CHECK(!ld.load(999));
    CHECK(!ld.in_ram(999));

    // --- test 4: the reader failure -> the slot goes back to the free list, not the OS ---
    const int64_t committed_before = ram.committed_bytes();
    const int64_t free_before      = ram.free_list_bytes();
    ssd.fail_next = true;
    CHECK(!ld.load(2));
    CHECK(!ld.in_ram(2));
    CHECK_EQ(ram.committed_bytes(), committed_before + 50); // the slot was committed
    CHECK_EQ(ram.free_list_bytes(), free_before + 50);      // and rolled back to the free list
    CHECK_EQ(ssd.reads, 3);                                 // the failed read is not counted

    // --- test 5: a later same-size load reuses the free-listed slot ---
    CHECK(ld.load(2));
    CHECK(ld.in_ram(2));
    {
        const uint8_t * p = (const uint8_t *) ld.ram_ptr(2);
        bool ok = true;
        for (size_t i = 0; i < 50; ++i) {
            ok = ok && (p[i] == 0xDD);
        }
        CHECK(ok);
    }
    CHECK_EQ(ram.committed_bytes(), committed_before + 50); // reused, no new commit

    // --- test 6: the drop (the eviction) -> back to the free list ---
    CHECK(ld.drop(0));
    CHECK(!ld.in_ram(0));
    CHECK_EQ(ram.free_list_bytes(), (int64_t) 200); // the 50 was reused above, only the 200 remains
    CHECK(!ld.drop(0)); // double drop is false

    // --- test 7: the transient read (the no-VRAM dispatch path, plan step 8) ---
    // read_expert packs the regions into the caller buffer: no RAM slot, no
    // binding, the pool is untouched; the buffer is reused per expert
    {
        const int64_t committed = ram.committed_bytes();
        const int64_t free_list = ram.free_list_bytes();
        std::vector<char> buf(200, 0);
        CHECK(ld.read_expert(0, buf.data()));
        CHECK(!ld.in_ram(0));
        CHECK_EQ(ram.committed_bytes(), committed); // the pool is untouched
        CHECK_EQ(ram.free_list_bytes(), free_list);
        const uint8_t * p = (const uint8_t *) buf.data();
        bool ok = true;
        for (size_t i = 0; i < 80; ++i) {
            ok = ok && (p[i] == 0xAA);
        }
        for (size_t i = 80; i < 200; ++i) {
            ok = ok && (p[i] == 0xBB);
        }
        CHECK(ok);
        CHECK_EQ(ssd.reads, 6); // the 4 of the tiered loads + the two regions
        // the next expert reuses the same buffer (transient)
        std::vector<char> buf2(100, 0);
        CHECK(ld.read_expert(1, buf2.data()));
        const uint8_t * p2 = (const uint8_t *) buf2.data();
        ok = true;
        for (size_t i = 0; i < 100; ++i) {
            ok = ok && (p2[i] == 0xCC);
        }
        CHECK(ok);
        CHECK_EQ(ram.committed_bytes(), committed);
    }

    // --- test 8: the read_expert failure paths ---
    {
        const int64_t committed = ram.committed_bytes();
        const int64_t free_list = ram.free_list_bytes();
        std::vector<char> buf(50, 0);
        CHECK(!ld.read_expert(999, buf.data())); // the unknown key
        ssd.fail_next = true;
        CHECK(!ld.read_expert(2, buf.data()));  // the reader failure
        CHECK_EQ(ram.committed_bytes(), committed); // still untouched
        CHECK_EQ(ram.free_list_bytes(), free_list);
    }

    // --- test 9: the reader ref (the dispatch read vs the worker eviction) ---
    {
        const int64_t committed = ram.committed_bytes();
        const int64_t free_list = ram.free_list_bytes();
        // acquire fetches and refs in one critical section
        void * p = ram.acquire_ptr(2);
        CHECK(p != nullptr);
        CHECK(p == ld.ram_ptr(2)); // the same slot as the un-refed fetch
        CHECK(ram.acquire_ptr(999) == nullptr); // the unknown key
        CHECK(ram.acquire_ptr(0) == nullptr);  // the dropped key
        // the drop with the live ref defers the free-list return
        CHECK(ld.drop(2));
        CHECK(!ld.in_ram(2));
        CHECK_EQ(ram.pending_refs(2), 1);
        CHECK_EQ(ram.free_list_bytes(), free_list);      // still pending
        CHECK_EQ(ram.committed_bytes(), committed);      // the slot is not freed
        // the slot stays readable while the ref is held
        const uint8_t * q = (const uint8_t *) p;
        bool ok = true;
        for (size_t i = 0; i < 50; ++i) {
            ok = ok && (q[i] == 0xDD);
        }
        CHECK(ok);
        // the last release returns the slot to the free list
        ram.release_ref(2);
        CHECK_EQ(ram.pending_refs(2), 0);
        CHECK_EQ(ram.free_list_bytes(), free_list + 50);
        // a release on an unbound key is a no-op
        ram.release_ref(2);
        ram.release_ref(999);
        CHECK_EQ(ram.free_list_bytes(), free_list + 50);
        CHECK_EQ(ram.committed_bytes(), committed);
    }

    // --- test 10: the rebind refusal (the pending slot keeps the key busy) ---
    {
        const int64_t committed = ram.committed_bytes();
        const int64_t free_list = ram.free_list_bytes();
        void * p_old = ram.acquire_ptr(1);
        CHECK(p_old != nullptr);
        CHECK(ld.drop(1)); // deferred: the reader holds the slot
        CHECK(!ld.in_ram(1));
        CHECK(!ld.load(1)); // refused while the old slot still has live refs
        CHECK_EQ(ram.committed_bytes(), committed);
        CHECK_EQ(ram.free_list_bytes(), free_list);
        // the last release frees the old slot; the reload reuses it
        ram.release_ref(1);
        CHECK_EQ(ram.free_list_bytes(), free_list + 100);
        CHECK(ld.load(1));
        CHECK(ld.in_ram(1));
        CHECK_EQ(ram.committed_bytes(), committed); // the free-list slot is reused
        const uint8_t * p = (const uint8_t *) ld.ram_ptr(1);
        bool ok = true;
        for (size_t i = 0; i < 100; ++i) {
            ok = ok && (p[i] == 0xCC);
        }
        CHECK(ok);
    }

    // --- test 11: the multiple refs (the slot frees on the last one) ---
    {
        CHECK(ld.load(2));
        const int64_t free_list = ram.free_list_bytes(); // after the load (slot reuse)
        CHECK(ram.acquire_ptr(2) != nullptr);
        CHECK(ram.acquire_ptr(2) != nullptr); // two live refs
        CHECK(ld.drop(2));
        CHECK_EQ(ram.free_list_bytes(), free_list);
        ram.release_ref(2);
        CHECK_EQ(ram.free_list_bytes(), free_list); // the first release: still pending
        ram.release_ref(2);
        CHECK_EQ(ram.free_list_bytes(), free_list + 50); // the last release
    }

    std::printf("test_loader: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
