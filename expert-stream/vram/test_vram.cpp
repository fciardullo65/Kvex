// Synthetic tests for the dynamic per-layer VRAM region (plan 1.10; no GPU).
// A fake buffer backend models the CUDA driver caching allocator: each buffer
// is allocated exactly-sized (the ggml backend buffer), the freed bytes return
// to the driver pool (reusable by any later allocation of any size, the
// cross-size reuse), and the physical return to the OS is a distinct, rarer
// action. The staged relocate (the D2H to a pinned host staging buffer, the
// old-buffer free, the new-buffer alloc, the H2D back) is wired to host
// memcpy. Drives the region through growth, hole reuse (the free never trims),
// the explicit trim, the real VRAM return, the single-allocation reserve, the
// relocate peak (max(old, new), never old + new) and the relocate gate (the
// in-flight DMA / kernel safety).

#include "llama-moe-vram.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

// the fake backend: the driver caching allocator model. `active` is the
// committed region buffers (exactly-sized); `free_pool` is the driver-held
// freed bytes (reusable by any allocation, the cross-size reuse); `committed`
// is the peak OS-committed bytes; `contract` is the physical return.
struct fake_vram {
    struct buf { void * ptr; size_t bytes; };
    std::vector<buf> active;
    size_t free_pool = 0;
    size_t committed = 0;
    size_t peak_active = 0; // the max simultaneously-active bytes (the VRAM peak)
    int reuses = 0;
    int gate_blocked = 0;
    bool gate_ok = true;
    bool fail_alloc = false; // refuse every alloc
    size_t fail_min = 0; // refuse allocs of >= this many bytes (0 = disabled)
    bool fail_copy = false; // refuse every staging copy (the compact failure)
    std::vector<char> staging; // the pinned host staging buffer for the relocate

    fake_vram() { staging.assign(1u << 20, 0); } // 1 MB, well above any test buffer

    size_t active_bytes() const {
        size_t s = 0;
        for (const auto & b : active) s += b.bytes;
        return s;
    }
    // the physical return to the OS: the driver pool is released
    size_t contract() {
        const size_t s = free_pool;
        committed -= free_pool;
        free_pool = 0;
        return s;
    }

    static void * do_alloc(size_t bytes, void * user) {
        fake_vram * f = (fake_vram *) user;
        if (f->fail_alloc || (f->fail_min != 0 && bytes >= f->fail_min)) {
            return nullptr;
        }
        void * p = std::malloc(bytes);
        if (p == nullptr) {
            return nullptr;
        }
        std::memset(p, 0, bytes); // the zero row and the free rows
        if (f->free_pool >= bytes) {
            f->free_pool -= bytes;
            f->reuses += 1; // the driver reused the freed bytes (any size)
        } else {
            f->committed += bytes - f->free_pool;
            f->free_pool = 0;
        }
        f->active.push_back({ p, bytes });
        f->peak_active = std::max(f->peak_active, f->active_bytes());
        return p;
    }
    static void do_free(void * ptr, size_t bytes, void * user) {
        fake_vram * f = (fake_vram *) user;
        for (size_t i = 0; i < f->active.size(); ++i) {
            if (f->active[i].ptr == ptr) {
                std::free(ptr); // back to the driver pool, not the OS
                f->free_pool += bytes;
                f->active.erase(f->active.begin() + (long) i);
                return;
            }
        }
        // unreachable: the buffer always comes from the fake
    }
    static bool do_d2h_staging(void * dst, const void * src, size_t bytes, void * user) {
        fake_vram * f = (fake_vram *) user;
        if (f->fail_copy) {
            return false;
        }
        std::memcpy(dst, src, bytes);
        return true;
    }
    static bool do_h2d_staging(void * dst, const void * src, size_t bytes, void * user) {
        fake_vram * f = (fake_vram *) user;
        if (f->fail_copy) {
            return false;
        }
        std::memcpy(dst, src, bytes);
        return true;
    }
    static bool do_can_relocate(void * user) {
        fake_vram * f = (fake_vram *) user;
        if (!f->gate_ok) {
            f->gate_blocked += 1;
            return false;
        }
        return true;
    }

    moe_vram::backend be() {
        return { do_alloc, do_free, do_d2h_staging, do_h2d_staging,
                 staging.data(), do_can_relocate, (void *) this };
    }
};

int main() {
    // --- test 1: the growth from the single zero row (requirement 1) ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(7, 1000, 8, 1, f.be())); // row_bytes 1000 -> stride 1024
        CHECK_EQ(r.stride(), (size_t) 1024);
        CHECK_EQ(r.n_rows(), 1); // the zero row minimum, no fixed size
        CHECK(r.base() != nullptr);

        // 20 experts: the grows at rows 1 (->9), 9 (->17), 17 (->25)
        for (uint32_t e = 0; e < 20; ++e) {
            void * p = r.row_alloc(e);
            CHECK(p != nullptr);
        }
        CHECK_EQ(r.n_rows(), 25);
        for (uint32_t e = 0; e < 20; ++e) {
            CHECK(r.row_of(e) > 0);
        }
        // the rows are distinct
        for (uint32_t a = 0; a < 20; ++a) {
            for (uint32_t b = a + 1; b < 20; ++b) {
                CHECK(r.row_ptr(a) != r.row_ptr(b));
            }
        }
        // the committed VRAM tracks the current buffer (the high-water mark)
        CHECK_EQ(f.active_bytes(), (size_t) 25 * 1024);
        r.release();
        CHECK_EQ(f.active_bytes(), (size_t) 0);
    }

    // --- test 2: the hole reuse (the free never trims, no grow on reuse) ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(3, 1000, 8, 1, f.be()));
        for (uint32_t e = 0; e < 20; ++e) {
            CHECK(r.row_alloc(e) != nullptr);
        }
        CHECK_EQ(r.n_rows(), 25);
        // free a middle expert: the hole, the buffer is never resized
        r.row_free(5);
        CHECK(r.row_of(5) == 0);
        CHECK_EQ(r.n_rows(), 25); // the free never resizes the buffer
        // a new expert reuses the hole, no grow
        CHECK(r.row_alloc(100) != nullptr);
        CHECK_EQ(r.n_rows(), 25); // reused the hole, no grow
        CHECK(r.row_of(100) > 0);
        CHECK(r.row_ptr(100) != r.row_ptr(0)); // distinct rows
        r.release();
    }

    // --- test 3: the shrink and the real VRAM return (requirement 2) ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(1, 1000, 8, 1, f.be()));
        for (uint32_t e = 0; e < 40; ++e) {
            CHECK(r.row_alloc(e) != nullptr);
        }
        CHECK_EQ(r.n_rows(), 41); // 1 + 5*8
        CHECK_EQ(f.active_bytes(), (size_t) 41 * 1024);
        // demote down to 2 experts (keys 0, 1): the free marks holes, no trim
        for (uint32_t k = 2; k < 40; ++k) {
            r.row_free(k);
        }
        CHECK_EQ(r.n_rows(), 41); // the holes keep the tail committed
        CHECK(r.row_of(0) > 0);
        CHECK(r.row_of(1) > 0);
        CHECK_EQ(r.row_of(2), 0);
        // the explicit trim returns the tail VRAM to the backend
        r.trim();
        CHECK_EQ(r.n_rows(), 3); // the zero row + the 2 kept
        CHECK_EQ(f.active_bytes(), (size_t) 3 * 1024);
        // the excess VRAM is in the driver pool (the logical free list)
        CHECK(f.free_pool > 0);
        // the physical return to the OS
        const size_t returned = f.contract();
        CHECK_EQ(f.free_pool, (size_t) 0);
        CHECK(returned > 0);
        r.release();
    }

    // --- test 4: the cross-size reuse (requirement 4) ---
    // a freed buffer of one size serves an allocation of a different size,
    // with no new OS commit (the driver pool reuse, no per-class quota)
    {
        fake_vram f;
        void * p1 = f.do_alloc(40000, &f); // a region peak of one size class
        CHECK(p1 != nullptr);
        CHECK_EQ(f.committed, (size_t) 40000);
        f.do_free(p1, 40000, &f); // the demotion frees it to the driver pool
        CHECK_EQ(f.free_pool, (size_t) 40000);
        void * p2 = f.do_alloc(30000, &f); // a different size class
        CHECK(p2 != nullptr);
        CHECK_EQ(f.reuses, 1); // the freed bytes were reused
        CHECK_EQ(f.committed, (size_t) 40000); // no new OS commit
        CHECK_EQ(f.free_pool, (size_t) 10000); // the remainder stays reusable
        f.do_free(p2, 30000, &f);
    }

    // --- test 5: the relocate gate (requirement 6) ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(2, 1000, 8, 1, f.be()));
        for (uint32_t e = 0; e < 8; ++e) {
            CHECK(r.row_alloc(e) != nullptr); // fills rows 1..8, n_rows 9
        }
        CHECK_EQ(r.n_rows(), 9);
        // the gate blocks the grow: the promotion is deferred
        f.gate_ok = false;
        CHECK(r.row_alloc(99) == nullptr);
        CHECK_EQ(r.n_rows(), 9); // unchanged, no partial relocation
        CHECK(r.row_of(99) == 0);
        CHECK_EQ(f.gate_blocked, 1);
        // the gate clears: the retry succeeds
        f.gate_ok = true;
        CHECK(r.row_alloc(99) != nullptr);
        CHECK(r.row_of(99) > 0);
        CHECK_EQ(r.n_rows(), 17);
        // the gate blocks the trim: the tail stays committed (deferred)
        f.gate_ok = false;
        r.row_free(99); // the highest allocated row (a hole, no auto trim)
        CHECK(r.row_of(99) == 0);
        CHECK_EQ(r.n_rows(), 17);
        r.trim(); // the explicit trim, deferred by the gate
        CHECK_EQ(r.n_rows(), 17); // the trim is deferred, the tail stays
        CHECK_EQ(f.gate_blocked, 2); // the grow-block + the trim-block
        // the gate clears: the explicit trim returns the tail
        f.gate_ok = true;
        r.trim();
        CHECK_EQ(r.n_rows(), 9); // highest kept is row 8 (key 7) -> 8+1
        r.release();
    }

    // --- test 6: the backend refusal (the growth is bounded) ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(4, 1000, 8, 1, f.be()));
        for (uint32_t e = 0; e < 8; ++e) {
            CHECK(r.row_alloc(e) != nullptr);
        }
        // the backend refuses the grow buffer (the OOM): the old buffer is
        // restored from the staging, the promotion is deferred
        f.fail_min = 10000; // the grow (17408) fails, the restore (9216) passes
        ((char *) r.row_ptr(1))[0] = 0x5A; // live data on a row
        CHECK(r.row_alloc(100) == nullptr);
        CHECK_EQ(r.n_rows(), 9);
        CHECK(r.row_of(100) == 0);
        // the existing rows are intact (restored from the staging)
        CHECK(r.row_ptr(0) != nullptr);
        CHECK(((char *) r.row_ptr(1))[0] == 0x5A);
        r.release();
    }

    // --- test 7: the single-allocation reserve (the block fill) ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(6, 1000, 8, 1, f.be()));
        CHECK_EQ(r.n_rows(), 1);
        // reserve the full set in one alloc (the block fill creates the region
        // with its expert set + the zero row in a single buffer)
        CHECK(r.reserve(12));
        CHECK_EQ(r.n_rows(), 12);
        // the reserved rows are usable, no grow
        for (uint32_t e = 0; e < 11; ++e) {
            CHECK(r.row_alloc(e) != nullptr);
        }
        CHECK_EQ(r.n_rows(), 12);
        // a smaller reserve is a no-op
        CHECK(r.reserve(5));
        CHECK_EQ(r.n_rows(), 12);
        // a larger reserve grows in one alloc
        CHECK(r.reserve(20));
        CHECK_EQ(r.n_rows(), 20);
        r.release();
    }

    // --- test 8: the relocate peak is max(old, new), never old + new ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(5, 1000, 8, 1, f.be()));
        CHECK_EQ(f.peak_active, (size_t) 1 * 1024); // the zero row
        for (uint32_t e = 0; e < 8; ++e) {
            CHECK(r.row_alloc(e) != nullptr); // the grow 1 -> 9
        }
        CHECK_EQ(r.n_rows(), 9);
        // the staged relocate: the old buffer is freed before the new one is
        // allocated, so the peak is the new size, not old + new
        CHECK_EQ(f.peak_active, (size_t) 9 * 1024);
        r.release();
    }

    // --- test 9: the per-rank zero rows (the ids-mm dedup uniqueness) ---
    {
        fake_vram f;
        moe_vram::region r;
        // a clamped min_rows
        moe_vram::region rc;
        CHECK(rc.init(0, 1000, 8, 0, f.be()));
        CHECK_EQ(rc.min_rows(), 1);
        CHECK_EQ(rc.n_rows(), 1);
        rc.release();

        // k = 3 ranks: rows 0..2 are the zero rows, the expert rows start at 3
        CHECK(r.init(1, 1000, 8, 3, f.be()));
        CHECK_EQ(r.min_rows(), 3);
        CHECK_EQ(r.n_rows(), 3); // the zero-rows minimum
        // the zero rows are never allocated
        CHECK_EQ(r.row_of(0), 0);
        CHECK_EQ(r.n_used(), 0);
        // the first expert lands at row 3 (the grow 3 -> 11)
        CHECK(r.row_alloc(0) != nullptr);
        CHECK_EQ(r.row_of(0), 3);
        CHECK_EQ(r.n_rows(), 11);
        CHECK_EQ(r.n_used(), 1);
        // the second expert at row 4
        CHECK(r.row_alloc(1) != nullptr);
        CHECK_EQ(r.row_of(1), 4);
        // the zero rows are not rebindable
        r.row_rebind(2, 999);
        CHECK_EQ(r.row_of(999), 0);
        CHECK_EQ(r.n_used(), 2);
        // the zero rows stay really zero across the relocate
        {
            const char * b = (const char *) r.base();
            std::vector<char> zeros(r.row_bytes(), 0);
            CHECK(std::memcmp(b + 0 * r.stride(), zeros.data(), r.row_bytes()) == 0);
            CHECK(std::memcmp(b + 1 * r.stride(), zeros.data(), r.row_bytes()) == 0);
            CHECK(std::memcmp(b + 2 * r.stride(), zeros.data(), r.row_bytes()) == 0);
        }
        // the trim floors at the zero rows: free expert 0 (row 3), the kept
        // expert 1 at row 4 -> trim to 5
        r.row_free(0);
        r.trim();
        CHECK_EQ(r.n_rows(), 5);
        // the hole (row 3) is reusable
        CHECK(r.row_alloc(2) != nullptr);
        CHECK_EQ(r.row_of(2), 3);
        CHECK_EQ(r.n_rows(), 5);
        // a sub-minimum reserve is a no-op
        CHECK(r.reserve(2));
        CHECK_EQ(r.n_rows(), 5);
        // a reserve grows from the current count
        CHECK(r.reserve(9));
        CHECK_EQ(r.n_rows(), 9);
        r.release();
    }

    // --- test 10: the compaction (the hole recovery): the occupied rows move
    // down in order, the holes collect at the tail, the buffer shrinks and the
    // tail VRAM returns to the backend; the row data follows the keys ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(0, 1000, 8, 1, f.be())); // stride 1024, min_rows 1
        // 10 experts: rows 1..10 (the grows at row 1 -> 9 rows, at row 9)
        for (uint32_t e = 0; e < 10; ++e) {
            CHECK(r.row_alloc(e) != nullptr);
            std::memset(r.row_ptr(e), (char) (0x10 + e), r.row_bytes());
        }
        CHECK_EQ(r.n_rows(), 17);
        CHECK_EQ(r.n_used(), 10);
        CHECK_EQ(r.n_holes(), 6); // the grow slack (rows 11..16)
        // free keys 3, 5, 7: the interior holes
        r.row_free(3);
        r.row_free(5);
        r.row_free(7);
        CHECK_EQ(r.n_holes(), 9);
        const size_t before = f.active_bytes();
        CHECK(r.compact());
        // the region is dense and shrunk to the occupied rows
        CHECK_EQ(r.n_holes(), 0);
        CHECK_EQ(r.n_used(), 7);
        CHECK_EQ(r.n_rows(), 8); // min_rows 1 + 7 occupied
        // the survivors keep their relative order (the rows 1,2,3,5,7,9,10
        // compact to 1..7); the freed keys are gone
        CHECK_EQ(r.row_of(0), 1);
        CHECK_EQ(r.row_of(1), 2);
        CHECK_EQ(r.row_of(2), 3);
        CHECK_EQ(r.row_of(3), 0);
        CHECK_EQ(r.row_of(4), 4);
        CHECK_EQ(r.row_of(5), 0);
        CHECK_EQ(r.row_of(6), 5);
        CHECK_EQ(r.row_of(7), 0);
        CHECK_EQ(r.row_of(8), 6);
        CHECK_EQ(r.row_of(9), 7);
        // the data followed the keys
        for (uint32_t e : { 0u, 1u, 2u, 4u, 6u, 8u, 9u }) {
            const std::vector<char> pattern(r.row_bytes(), (char) (0x10 + e));
            CHECK(std::memcmp(r.row_ptr(e), pattern.data(), r.row_bytes()) == 0);
        }
        // the zero rows stay zero
        {
            const std::vector<char> zeros(r.row_bytes(), 0);
            CHECK(std::memcmp(r.base(), zeros.data(), r.row_bytes()) == 0);
        }
        // the tail VRAM returned: the active bytes dropped by the 9 freed rows
        CHECK_EQ(f.active_bytes(), before - (size_t) 9 * r.stride());
        // the compacted region still works: a new expert grows past the tail
        CHECK(r.row_alloc(3) != nullptr);
        CHECK_EQ(r.row_of(3), 8);
        CHECK_EQ(r.n_rows(), 16); // the grow 8 -> 16 (grow_rows 8)
        r.release();
    }

    // --- test 11: the compaction is gated and a dense region is a no-op ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(0, 1000, 1, 1, f.be())); // grow_rows 1: the rows are dense
        CHECK(r.row_alloc(0) != nullptr); // row 1
        CHECK(r.row_alloc(1) != nullptr); // row 2
        r.row_free(1); // one hole (row 2)
        CHECK_EQ(r.n_rows(), 3);
        CHECK_EQ(r.n_holes(), 1);
        // the gate blocks: the region stays untouched
        f.gate_ok = false;
        CHECK(!r.compact());
        CHECK(f.gate_blocked >= 1);
        CHECK_EQ(r.n_rows(), 3);
        CHECK_EQ(r.n_holes(), 1);
        CHECK_EQ(r.row_of(0), 1);
        // the all-holes region: it shrinks to the zero-row minimum
        f.gate_ok = true;
        r.row_free(0);
        CHECK(r.compact());
        CHECK_EQ(r.n_rows(), 1);
        CHECK_EQ(r.n_holes(), 0);
        // the dense region: nothing to recover, the size is unchanged
        CHECK(r.row_alloc(5) != nullptr); // row 1
        CHECK(r.row_alloc(6) != nullptr); // row 2
        CHECK(r.row_alloc(7) != nullptr); // row 3
        CHECK_EQ(r.n_holes(), 0);
        const int32_t rows_before = r.n_rows();
        CHECK(r.compact());
        CHECK_EQ(r.n_rows(), rows_before);
        CHECK_EQ(r.n_used(), 3);
        r.release();
    }

    // --- test 12: a failed move leaves the region valid (the partial
    // compaction keeps the bookkeeping consistent) ---
    {
        fake_vram f;
        moe_vram::region r;
        CHECK(r.init(0, 1000, 8, 1, f.be()));
        // the layout: k1 at row 1, a hole at row 2, k3 at row 3 (the first
        // move of the compact, k3 down to row 2, fails on the copy)
        CHECK(r.row_alloc(1) != nullptr);
        std::memset(r.row_ptr(1), 0xAA, r.row_bytes());
        CHECK(r.row_alloc(2) != nullptr);
        std::memset(r.row_ptr(2), 0xBB, r.row_bytes());
        CHECK(r.row_alloc(3) != nullptr);
        std::memset(r.row_ptr(3), 0xCC, r.row_bytes());
        r.row_free(2); // the hole at row 2
        CHECK_EQ(r.n_rows(), 9);
        CHECK_EQ(r.n_used(), 2);
        CHECK_EQ(r.n_holes(), 6); // the hole at row 2 + the grow slack (rows 4..8)
        f.fail_copy = true;
        CHECK(!r.compact()); // the move of k3 fails: the region stays valid
        CHECK_EQ(r.n_rows(), 9);
        CHECK_EQ(r.n_used(), 2);
        CHECK_EQ(r.n_holes(), 6);
        CHECK_EQ(r.row_of(1), 1);
        CHECK_EQ(r.row_of(3), 3); // the key kept its row
        {
            const std::vector<char> pa(r.row_bytes(), (char) 0xAA);
            const std::vector<char> pc(r.row_bytes(), (char) 0xCC);
            CHECK(std::memcmp(r.row_ptr(1), pa.data(), r.row_bytes()) == 0);
            CHECK(std::memcmp(r.row_ptr(3), pc.data(), r.row_bytes()) == 0);
        }
        // the retry once the copies work: the compaction completes
        f.fail_copy = false;
        CHECK(r.compact());
        CHECK_EQ(r.n_rows(), 3); // min_rows 1 + the 2 occupied rows
        CHECK_EQ(r.n_holes(), 0);
        CHECK_EQ(r.row_of(1), 1);
        CHECK_EQ(r.row_of(3), 2); // the row moved down
        {
            const std::vector<char> pa(r.row_bytes(), (char) 0xAA);
            const std::vector<char> pc(r.row_bytes(), (char) 0xCC);
            CHECK(std::memcmp(r.row_ptr(1), pa.data(), r.row_bytes()) == 0);
            CHECK(std::memcmp(r.row_ptr(3), pc.data(), r.row_bytes()) == 0);
        }
        r.release();
    }

    std::printf("test_vram: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
