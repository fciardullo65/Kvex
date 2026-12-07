#include "llama-moe-vram.h"

#include <algorithm>
#include <chrono>

// the dynamic per-layer VRAM region. The row bookkeeping and the grow/shrink
// decisions are pure logic; the buffer relocation goes through the backend
// hooks. A region is one contiguous buffer (its own allocation), so the
// explicit trim really returns the excess VRAM to the backend (the old buffer
// is freed), and the cross-size reuse happens in the backend allocator: no
// size class, no per-class quota, no fixed size. The relocate keeps the peak
// at max(old, new): the old prefix is staged to pinned host RAM, the old
// buffer is freed, the new buffer is allocated, and the prefix is copied back
// (plan 2.10).

namespace moe_vram {

namespace {
    const size_t ALIGN = 256;
    size_t align256(size_t v) { return (v + (ALIGN - 1)) & ~(ALIGN - 1); }
}

bool region::init(int32_t il, size_t row_bytes, int32_t grow_rows, int32_t min_rows, backend be) {
    if (row_bytes == 0 || grow_rows < 1) {
        return false;
    }
    il_        = il;
    row_bytes_ = row_bytes;
    grow_rows_ = grow_rows;
    min_rows_  = min_rows < 1 ? 1 : min_rows;
    be_        = be;
    stride_    = align256(row_bytes);
    // the minimum: the per-rank zero rows
    if (!relocate(min_rows_)) {
        release();
        return false;
    }
    return true;
}

void region::release() {
    if (base_ != nullptr) {
        be_.free(base_, (size_t) n_rows_ * stride_, be_.user);
        base_ = nullptr;
    }
    row_key_.clear();
    n_rows_ = 0;
    stride_ = 0;
    row_bytes_ = 0;
    min_rows_ = 1;
    il_ = -1;
}

bool region::relocate(int32_t new_n_rows) {
    if (new_n_rows < min_rows_) {
        new_n_rows = min_rows_;
    }
    if (new_n_rows == n_rows_) {
        return true; // no-op
    }
    // the move gate: a base change is safe only when no in-flight DMA or
    // kernel touches the region rows (section 2)
    if (be_.can_relocate != nullptr && !be_.can_relocate(be_.user)) {
        return false; // deferred
    }
    const size_t old_size = (size_t) n_rows_ * stride_;
    const size_t new_size = (size_t) new_n_rows * stride_;
    // the prefix kept in both buffers: the grow copies the old rows, the
    // shrink copies the new-row prefix (the zero rows stay zero because the
    // old zero rows are copied). The new tail rows of a grow are
    // uninitialized, they are marked free and never read until promoted
    const size_t copy = std::min(old_size, new_size);
    // the RAM-staging order (plan 2.10): the old prefix -> the pinned host
    // staging, the old buffer is freed, the new buffer is allocated, the
    // prefix -> the new buffer. The peak VRAM is max(old, new), never old+new.
    // A refused alloc or a failed copy restores the old buffer from the
    // staging (the region stays intact); a failed restore leaves the region
    // dead (the device has no VRAM for the old size either)
    auto restore_old = [&]() {
        if (base_ != nullptr || old_size == 0) {
            return;
        }
        void * ob = be_.alloc(old_size, be_.user);
        if (ob != nullptr && be_.h2d_staging(ob, be_.staging, copy, be_.user)) {
            base_ = ob;
        }
    };
    if (base_ != nullptr && copy > 0) {
        if (be_.d2h_staging == nullptr || be_.staging == nullptr ||
            !be_.d2h_staging(be_.staging, base_, copy, be_.user)) {
            return false; // the old buffer stays intact
        }
        be_.free(base_, old_size, be_.user);
        base_ = nullptr;
    }
    void * nb = be_.alloc(new_size, be_.user);
    if (nb == nullptr) {
        restore_old(); // the backend refused (the OOM): the old rows are in the staging
        return false;
    }
    if (copy > 0 && be_.h2d_staging != nullptr && !be_.h2d_staging(nb, be_.staging, copy, be_.user)) {
        be_.free(nb, new_size, be_.user);
        restore_old();
        return false;
    }
    base_ = nb;
    if (new_n_rows > (int32_t) row_key_.size()) {
        row_key_.resize((size_t) new_n_rows, UINT32_MAX);
    } else {
        row_key_.resize((size_t) new_n_rows);
    }
    n_rows_ = new_n_rows;
    return true;
}

int32_t region::find_free_row() const {
    for (int32_t r = min_rows_; r < n_rows_; ++r) {
        if (row_key_[(size_t) r] == UINT32_MAX) {
            return r;
        }
    }
    return -1;
}

int32_t region::row_of(uint32_t key) const {
    for (int32_t r = min_rows_; r < n_rows_; ++r) {
        if (row_key_[(size_t) r] == key) {
            return r;
        }
    }
    return 0;
}

int32_t region::n_used() const {
    int32_t n = 0;
    for (int32_t r = min_rows_; r < n_rows_; ++r) {
        if (row_key_[(size_t) r] != UINT32_MAX) {
            n += 1;
        }
    }
    return n;
}

void region::row_rebind(int32_t r, uint32_t key) {
    if (r < min_rows_ || r >= n_rows_) {
        return;
    }
    row_key_[(size_t) r] = key;
}

void * region::row_ptr(uint32_t key) const {
    const int32_t r = row_of(key);
    if (r <= 0) {
        return nullptr;
    }
    return (char *) base_ + (size_t) r * stride_;
}

bool region::contains(const void * ptr) const {
    if (base_ == nullptr || ptr == nullptr) {
        return false;
    }
    const char * p = (const char *) ptr;
    const char * b = (const char *) base_;
    const size_t sz = (size_t) n_rows_ * stride_;
    return p >= b && p < b + sz;
}

void * region::row_alloc(uint32_t key) {
    // already resident
    if (row_of(key) > 0) {
        return row_ptr(key);
    }
    int32_t r = find_free_row();
    if (r < 0) {
        // grow on demand; a blocked grow is a deferral (the promotion fails,
        // the expert keeps executing on the CPU, the retry is at the next
        // release)
        if (!relocate(n_rows_ + grow_rows_)) {
            return nullptr;
        }
        r = find_free_row();
        if (r < 0) {
            return nullptr; // unreachable
        }
    }
    row_key_[(size_t) r] = key;
    return (char *) base_ + (size_t) r * stride_;
}

void region::row_free(uint32_t key) {
    const int32_t r = row_of(key);
    if (r <= 0) {
        return; // not resident
    }
    row_key_[(size_t) r] = UINT32_MAX; // the hole; the trim is explicit (trim)
}

void region::trim() {
    // the highest occupied row; the region trims down to it plus one (the real
    // VRAM return of the trailing free rows). A blocked trim is deferred: the
    // tail stays committed until the gate clears
    int32_t target = min_rows_; // the zero-rows minimum
    for (int32_t i = n_rows_ - 1; i >= min_rows_; --i) {
        if (row_key_[(size_t) i] != UINT32_MAX) {
            target = i + 1;
            break;
        }
    }
    if (target < n_rows_) {
        relocate(target);
    }
}

int32_t region::n_holes() const {
    int32_t n = 0;
    for (int32_t r = min_rows_; r < n_rows_; ++r) {
        if (row_key_[(size_t) r] == UINT32_MAX) {
            n += 1;
        }
    }
    return n;
}

bool region::compact() {
    if (base_ == nullptr) {
        return false;
    }
    if (n_holes() == 0) {
        return true; // dense: nothing to recover
    }
    // the move gate (the same as the relocate): no in-flight DMA or kernel
    if (be_.can_relocate != nullptr && !be_.can_relocate(be_.user)) {
        return false; // deferred
    }
    if (be_.d2h_staging == nullptr || be_.h2d_staging == nullptr || be_.staging == nullptr) {
        return false;
    }
    // the two-pointer rearrange: the occupied rows move down in order, the
    // holes collect at the tail [w, n_rows). One row at a time through the
    // staging (the same stream order keeps the staging reuse safe); the
    // bookkeeping is updated per row, so a failed move leaves the region
    // valid: the prefix below w is dense, the rows above it keep their keys
    int32_t w = min_rows_;
    for (int32_t r = min_rows_; r < n_rows_; ++r) {
        const uint32_t key = row_key_[(size_t) r];
        if (key == UINT32_MAX) {
            continue; // a hole
        }
        if (w != r) {
            void * dst = (char *) base_ + (size_t) w * stride_;
            const void * src = (char *) base_ + (size_t) r * stride_;
            if (!be_.d2h_staging(be_.staging, src, row_bytes_, be_.user) ||
                !be_.h2d_staging(dst, be_.staging, row_bytes_, be_.user)) {
                return false; // the move failed: the region stays valid
            }
        }
        row_key_[(size_t) w] = key;
        if (w != r) {
            row_key_[(size_t) r] = UINT32_MAX; // the source row becomes a hole
        }
        w += 1;
    }
    // the tail shrink: the compacted buffer holds exactly the occupied rows;
    // the relocate copies the dense prefix and returns the tail VRAM (the old
    // buffer is freed before the new one is allocated: no extra free VRAM is
    // needed, the compact works even on a tight device)
    return relocate(w);
}

bool region::reserve(int32_t n_rows) {
    if (n_rows < min_rows_) {
        n_rows = min_rows_;
    }
    if (n_rows <= n_rows_) {
        return true; // already has enough rows
    }
    return relocate(n_rows); // a single-allocation grow to exactly n_rows
}

} // namespace moe_vram
