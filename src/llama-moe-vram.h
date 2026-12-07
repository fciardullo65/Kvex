#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// The dynamic per-layer VRAM region (design sections 2, 11). A contiguous
// dense row array the standard kernel addresses with the view stride. Rows
// 0..min_rows-1 are the per-rank zero rows (rank r of the router top-k maps
// to row r when its expert is not resident); rows min_rows..n_rows-1 are the
// expert rows (all the same exact size within the layer, so the rows are
// uniform and no size class is needed). The per-rank zero rows keep the ids
// unique per (row, token): the ids-mm dedup kernels require each (row, token)
// pair to be referenced by at most one slot, which a shared single zero row
// would break.
// It grows on demand; a demotion marks the row free (a hole) and the explicit
// trim (the slow rebalance) returns the tail VRAM to the backend. There is no
// fixed size and no per-class quota. The standing VRAM is the min_rows zero
// rows per handled layer.
//
// The row bookkeeping and the grow/shrink decisions are pure logic, testable
// with a fake buffer backend. The buffer relocation (the grow and the shrink)
// goes through the backend hooks, which the engine wires to the ggml buffer
// plus the CUDA copy stream (the staged D2H/H2D and the compute-event wait)
// and the in-flight gate. The relocate order (plan 2.10) keeps the peak VRAM
// at max(old, new), never old + new: the old prefix goes to a pinned host
// staging buffer, the old buffer is freed, the new buffer is allocated, and
// the prefix is copied back.

namespace moe_vram {

// the buffer backend hooks. The engine wires the real path (the ggml backend
// buffer allocation, the stream-ordered relocate copy with the compute-event
// wait, the in-flight DMA / kernel gate); the tests wire a host fake.
// `user` is the per-region context owned by the caller.
struct backend {
    void * (*alloc)(size_t bytes, void * user); // a fresh device buffer, zeroed
    void   (*free)(void * ptr, size_t bytes, void * user); // return to CUDA
    // the staged relocate: the old prefix (device) -> the pinned staging (host)
    bool   (*d2h_staging)(void * dst, const void * src, size_t bytes, void * user);
    // the staged relocate: the pinned staging (host) -> the new buffer (device)
    bool   (*h2d_staging)(void * dst, const void * src, size_t bytes, void * user);
    // the pinned host staging buffer (the manager owns and sizes it, per region)
    void * staging;
    // the move gate: false when a base change (the relocation plus the old
    // buffer free) is not safe (an in-flight DMA or kernel on the region)
    bool   (*can_relocate)(void * user);
    void * user;
};

class region {
public:
    region() = default;
    ~region() { release(); }

    region(const region &) = delete;
    region & operator=(const region &) = delete;

    // create the region with the per-rank zero rows (the minimum); min_rows
    // is clamped to >= 1
    bool init(int32_t il, size_t row_bytes, int32_t grow_rows, int32_t min_rows, backend be);
    void release();

    // the zero-row count (the router top-k of the layer; 1 when unused)
    int32_t min_rows() const { return min_rows_; }

    // the geometry, for the kernel view
    int32_t il() const { return il_; }
    size_t  stride() const { return stride_; }
    size_t  row_bytes() const { return row_bytes_; }
    int32_t n_rows() const { return n_rows_; }
    void *  base() const { return base_; }
    // true when ptr is within [base, base + n_rows * stride)
    bool contains(const void * ptr) const;

    // allocate a row for the expert (grow on demand); the device pointer of
    // the row; nullptr when the growth is blocked (the gate) or the backend
    // refuses
    void * row_alloc(uint32_t key);
    // free the expert's row (the demotion): mark the row free (a hole). The
    // trim (the real VRAM return) is explicit, so a demotion never resizes the
    // buffer
    void row_free(uint32_t key);
    // the explicit shrink (the slow rebalance): trim the trailing free rows
    // down to the highest occupied row + 1 (the real VRAM return). A blocked
    // trim is deferred (the tail stays committed)
    void trim();
    // the hole recovery (the demand-driven compaction): move the occupied
    // rows down in order (the holes collect at the tail), then shrink the
    // buffer to the compacted size, so the tail VRAM returns to the backend
    // and the other layers' grows can use it. The rows move one at a time
    // through the staging (the base is unchanged until the final relocate,
    // whose peak stays max(old, new)); the move gate is checked. A blocked
    // or failed compact leaves the region valid: the moved prefix stays dense
    // and the rows above it keep their keys
    bool compact();
    // the count of the free expert rows (the holes)
    int32_t n_holes() const;
    // grow to at least n_rows in a single allocation (the block fill creates
    // a region with its full expert set in one alloc); false when the growth
    // is blocked (the gate) or the backend refuses
    bool reserve(int32_t n_rows);
    // the device pointer of the expert's row, or nullptr when not resident
    void * row_ptr(uint32_t key) const;
    // the row of the expert (>= min_rows), 0 when not resident (the zero rows
    // are never allocated)
    int32_t row_of(uint32_t key) const;
    // the list membership test: true when the expert has a row (is resident).
    // The elementary list operations are add (row_alloc), remove (row_free),
    // replace (row_rebind); has/row_of/key_at are the lookups. The row holds
    // only the bookkeeping: the expert BYTES move in the caller (the promote /
    // demote H2D / D2H), not here, so the list stays pure logic
    bool has(uint32_t key) const { return row_of(key) > 0; }
    // the key held by a row (UINT32_MAX when free); the resident scan of the
    // promote cascade walks the rows with it (O(n_rows), not O(n_expert))
    uint32_t key_at(int32_t r) const {
        return (r >= 0 && r < (int32_t) row_key_.size()) ? row_key_[(size_t) r] : UINT32_MAX;
    }
    // the count of the occupied expert rows (excluding the zero rows)
    int32_t n_used() const;
    // change the expert of a row (the swap): the row holds the new key, no
    // allocation change
    void row_rebind(int32_t r, uint32_t key);

    // the rows added on a demand grow
    int32_t grow_rows() const { return grow_rows_; }

private:
    // the base change: allocate a buffer of new_n_rows rows, copy the prefix,
    // free the old buffer. The gate is checked here. false when deferred
    // (the gate) or the backend refuses
    bool relocate(int32_t new_n_rows);
    int32_t find_free_row() const;

    int32_t il_ = -1;
    size_t stride_ = 0;     // the 256-aligned row size
    size_t row_bytes_ = 0;  // the exact expert size (<= stride)
    int32_t n_rows_ = 0;    // the row count including the zero rows
    int32_t min_rows_ = 1;  // the per-rank zero rows (rows 0..min_rows_-1)
    int32_t grow_rows_ = 1;
    std::vector<uint32_t> row_key_; // row -> key, UINT32_MAX = free
    void * base_ = nullptr;
    backend be_ = {};
};

} // namespace moe_vram
