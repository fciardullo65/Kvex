#include "llama-uerm.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>

llama_uerm::llama_uerm(int32_t n_layer, int32_t n_expert, int32_t n_expert_used, int32_t n_device,
                       int32_t window_len, int32_t cooldown_tokens)
    : n_layer_(n_layer), n_expert_(n_expert), k_(n_expert_used), n_device_(n_device), W_(window_len), T_c_(cooldown_tokens),
      layer_device_(n_layer, -1),
      vram_budget_(n_device, 0),
      ring_(n_layer),
      ring_pos_(n_layer, 0),
      cycle_count_(n_layer, 0),
      ex_((size_t) n_layer * n_expert),
      ranking_((size_t) n_layer * n_expert),
      rank_((size_t) n_layer * n_expert),
      window_(n_device),
      vram_resident_(n_device),
      vram_used_(n_device, 0),
      pending_promotions_(n_device),
      pending_demotions_(n_device) {
    for (auto & r : ring_) {
        r.assign((size_t) W_ * k_, 0);
    }
    // all scores are zero: the ranking is the (layer, expert) index order
    for (size_t i = 0; i < ranking_.size(); ++i) {
        ranking_[i] = (uint32_t) i;
        rank_[i]    = (uint32_t) i;
    }
}

void llama_uerm::set_layer_device(int32_t layer, int32_t dev) {
    assert(layer >= 0 && layer < n_layer_);
    assert(dev == -1 || (dev >= 0 && dev < n_device_));
    layer_device_[layer] = dev;
}

void llama_uerm::set_vram_budget(int32_t dev, int64_t bytes) {
    assert(dev >= 0 && dev < n_device_);
    vram_budget_[dev] = bytes;
}

void llama_uerm::set_ram_budget(int64_t bytes) {
    ram_budget_ = bytes;
}

void llama_uerm::set_expert_size(uint32_t key, int64_t bytes) {
    assert(key < ex_.size());
    ex_[key].bytes = bytes;
}

std::vector<llama_uerm::unit_partition> llama_uerm::observe_routing(int32_t layer, uint64_t token, int32_t seq,
                                                                    const int32_t * selected) {
    std::lock_guard<std::mutex> lock(mu_);
    (void) seq; // the cycles of all sequences pool into the per-layer window (N6)
    assert(layer >= 0 && layer < n_layer_);
    assert(token >= token_);
    token_ = token;

    // --- score and exact re-rank (7.1, 7.2) ---
    std::vector<int16_t> & ring = ring_[layer];
    const uint32_t pos = ring_pos_[layer];
    if (cycle_count_[layer] >= (uint32_t) W_) {
        // expire the oldest cycle
        for (int32_t i = 0; i < k_; ++i) {
            const uint32_t key = key_of(layer, ring[(size_t) pos * k_ + i]);
            assert(ex_[key].hits > 0);
            ex_[key].hits -= 1;
            reinsert(key);
        }
    }
    // the increment and the reinsert are interleaved per expert: the exact
    // re-rank needs the range sorted at every reinsert, and an expert whose
    // hits moved but was not reinserted yet would break the ordering
    for (int32_t i = 0; i < k_; ++i) {
        const uint32_t key = key_of(layer, selected[i]);
        ex_[key].hits += 1;
        ring[(size_t) pos * k_ + i] = (int16_t) selected[i];
        reinsert(key);
    }
    ring_pos_[layer] = (pos + 1) % (uint32_t) W_;
    if (cycle_count_[layer] < (uint32_t) W_) {
        ++cycle_count_[layer];
    }
    for (size_t i = 0; i < ranking_.size(); ++i) {
        rank_[ranking_[i]] = (uint32_t) i;
    }

    // --- window recompute (7.3, 8.2) ---
    recompute_windows();

    // --- reconciliation and drain (7.4, 18.5, 18.6) ---
    reconcile();
    drain();

    // --- execution partition for the planner (18.2, 18.3) ---
    std::vector<unit_partition> partition((size_t) k_);
    const int32_t dev = layer_device_[layer];
    for (int32_t i = 0; i < k_; ++i) {
        const uint32_t key = key_of(layer, selected[i]);
        const phys p = ex_[key].p;
        if (p == phys::VRAM && ex_[key].vram_dev == dev) {
            partition[i] = unit_partition::GPU;
        } else if (p == phys::RAM) {
            partition[i] = unit_partition::CPU;
        } else {
            // MISSING (SSD, in-flight read, or in-flight transfer): the unit
            // waits for the load completion; the execution reference protects
            // the expert from the tail release while it waits (18.2, trace I)
            partition[i] = unit_partition::MISSING;
            ex_[key].refs.execution += 1;
            request_load_locked(key, load_class::P0); // the lock is held
        }
    }
    return partition;
}

llama_uerm::phys llama_uerm::residency(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    return ex_[key].p;
}

void llama_uerm::notify_loaded(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    assert(ex_[key].p == phys::RAM_READING || ex_[key].p == phys::RAM_PARTIAL);
    assert(ex_[key].refs.reservation > 0);
    ex_[key].p = phys::RAM;
    ex_[key].refs.reservation -= 1;
    const bool was_member = population_.count(key) > 0;
    population_.insert(key);
    if (!was_member) {
        population_bytes_ += ex_[key].bytes;
    }
    while (population_bytes_ > ram_budget_) {
        const uint32_t victim = tail_candidate(0, false);
        if (victim == UINT32_MAX) {
            break; // all protected; the pressure release is the RAM substrate (section 11, step 3)
        }
        release_tail(victim);
    }
    const int32_t dev = owner(key);
    if (dev >= 0 && window_[dev].find(key) != window_[dev].end() && cooldown_allows(key)) {
        pending_promotions_[dev].insert(key);
    }
    if (ex_[key].refs.execution > 0) {
        loaded_notifications_.push_back(key);
    }
    notify_release_locked();
}

void llama_uerm::notify_ram_corrupt(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    assert(ex_[key].p == phys::RAM);
    const bool was_member = population_.count(key) > 0;
    population_.erase(key);
    if (was_member) {
        population_bytes_ -= ex_[key].bytes;
    }
    ex_[key].p = phys::SSD;
    ex_[key].vram_dev = -1;
    // the mandatory reload; the cooldown never gates it (7.7)
    request_load_locked(key, load_class::P0);
    notify_release_locked();
}

void llama_uerm::notify_transferred(uint32_t key, int32_t dev, bool ok) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    assert(ex_[key].p == phys::TRANSFERRING && ex_[key].vram_dev == dev);
    assert(ex_[key].refs.transfer > 0);
    ex_[key].refs.transfer -= 1;
    if (ok) {
        ex_[key].p = phys::VRAM;
        vram_resident_[dev].insert(key);
        // the single-copy rule (5): the RAM allocation returns to the free list
        const bool was_member = population_.count(key) > 0;
        population_.erase(key);
        if (was_member) {
            population_bytes_ -= ex_[key].bytes;
        }
    } else {
        // the TRANSFER_FAILED rollback (18.5): the slot is freed, the RAM copy
        // stays valid; the reconciliation re-schedules at the next
        // observe_routing
        vram_used_[dev] -= ex_[key].bytes;
        ex_[key].p = phys::RAM;
        ex_[key].vram_dev = -1;
        events_.push_back({token_, ev::ROLLBACK, key, dev, load_class::P0});
    }
    if (ok) {
        notify_release_locked(); // the RAM allocation returns to the free list
    }
}

void llama_uerm::release_computation(uint32_t key, int32_t dev) {
    std::lock_guard<std::mutex> lock(mu_);
    (void) dev; // the retry drain is global at the next observe_routing
    assert(key < ex_.size());
    assert(ex_[key].refs.compute > 0);
    ex_[key].refs.compute -= 1;
    notify_release_locked();
}

void llama_uerm::acquire_computation(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    ex_[key].refs.compute += 1;
}

void llama_uerm::release_execution(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    assert(ex_[key].refs.execution > 0);
    ex_[key].refs.execution -= 1;
    notify_release_locked();
}

void llama_uerm::request_load(uint32_t key, load_class cls) {
    std::lock_guard<std::mutex> lock(mu_);
    request_load_locked(key, cls);
}

void llama_uerm::request_load_locked(uint32_t key, load_class cls) {
    assert(key < ex_.size());
    if (cls != load_class::P0 && !cooldown_allows(key)) {
        return; // the cooldown (7.7): a mandatory request is never gated
    }
    const phys p = ex_[key].p;
    if (p == phys::RAM || p == phys::VRAM) {
        return; // already resident in RAM or VRAM: nothing to load
    }
    if (p == phys::RAM_READING || p == phys::RAM_PARTIAL) {
        return; // the read is in flight: coalesced (6)
    }
    for (auto & req : pending_loads_) {
        if (req.key == key) {
            if (cls < req.cls) {
                req.cls = cls; // the coalescing: the highest priority wins
            }
            return;
        }
    }
    pending_loads_.push_back({key, cls});
    events_.push_back({token_, ev::LOAD, key, -1, cls});
}

std::vector<llama_uerm::load_request> llama_uerm::take_load_requests() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<load_request> out;
    out.swap(pending_loads_);
    return out;
}

llama_uerm::grant llama_uerm::admit_ram(uint32_t key, load_class cls) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    if (population_bytes_ + ex_[key].bytes <= ram_budget_) {
        return grant::GRANTED;
    }
    while (population_bytes_ + ex_[key].bytes > ram_budget_) {
        const bool min_score = cls != load_class::P0;
        const uint32_t victim = tail_candidate(ex_[key].hits, min_score);
        if (victim == UINT32_MAX) {
            // the mandatory request waits on the release event (event-driven,
            // no busy-waiting); the predicted request is deferred (7.6)
            return min_score ? grant::DEFERRED : grant::WAIT;
        }
        release_tail(victim);
    }
    return grant::GRANTED;
}

uint32_t llama_uerm::pressure_release() {
    std::lock_guard<std::mutex> lock(mu_);
    const uint32_t victim = tail_candidate(0, false);
    if (victim == UINT32_MAX) {
        return UINT32_MAX;
    }
    release_tail(victim);
    return victim;
}

void llama_uerm::begin_load(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    assert(ex_[key].p == phys::SSD || ex_[key].p == phys::RAM_PARTIAL);
    ex_[key].p = phys::RAM_READING;
    ex_[key].refs.reservation += 1;
}

void llama_uerm::abort_load(uint32_t key, bool partial) {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    assert(ex_[key].p == phys::RAM_READING || ex_[key].p == phys::RAM_PARTIAL);
    if (ex_[key].p == phys::RAM_READING) {
        assert(ex_[key].refs.reservation > 0);
        ex_[key].refs.reservation -= 1;
    }
    ex_[key].p = partial ? phys::RAM_PARTIAL : phys::SSD;
}

std::vector<uint32_t> llama_uerm::take_loaded_notifications() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<uint32_t> out;
    out.swap(loaded_notifications_);
    return out;
}

int32_t llama_uerm::n_layer() const { return n_layer_; }
int32_t llama_uerm::n_expert() const { return n_expert_; }
int32_t llama_uerm::n_expert_used() const { return k_; }
int32_t llama_uerm::n_device() const { return n_device_; }
int32_t llama_uerm::window_len() const { return W_; }
int32_t llama_uerm::cooldown_tokens() const { return T_c_; }
int64_t llama_uerm::vram_budget(int32_t dev) const { return vram_budget_[dev]; }
int64_t llama_uerm::ram_budget() const { return ram_budget_; }
int32_t llama_uerm::layer_device(int32_t layer) const { return layer_device_[layer]; }
uint64_t llama_uerm::token() const {
    std::lock_guard<std::mutex> lock(mu_);
    return token_;
}

int32_t llama_uerm::hits(int32_t layer, int32_t expert) const {
    std::lock_guard<std::mutex> lock(mu_);
    return (int32_t) ex_[key_of(layer, expert)].hits;
}

std::vector<uint32_t> llama_uerm::ranking() const {
    std::lock_guard<std::mutex> lock(mu_);
    return ranking_;
}

uint32_t llama_uerm::rank(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    return rank_[key];
}

std::vector<uint32_t> llama_uerm::window(int32_t dev) const {
    std::lock_guard<std::mutex> lock(mu_);
    return std::vector<uint32_t>(window_[dev].begin(), window_[dev].end());
}

std::vector<uint32_t> llama_uerm::vram_resident(int32_t dev) const {
    std::lock_guard<std::mutex> lock(mu_);
    return std::vector<uint32_t>(vram_resident_[dev].begin(), vram_resident_[dev].end());
}

std::vector<uint32_t> llama_uerm::population() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<uint32_t> out(population_.begin(), population_.end());
    std::sort(out.begin(), out.end(), [this](uint32_t a, uint32_t b) {
        return rank_[a] < rank_[b];
    });
    return out;
}

llama_uerm::expert_refs llama_uerm::refs(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    return ex_[key].refs;
}

uint64_t llama_uerm::cooldown(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    assert(key < ex_.size());
    return ex_[key].cooldown_token;
}

std::vector<uint32_t> llama_uerm::pending_promotions(int32_t dev) const {
    std::lock_guard<std::mutex> lock(mu_);
    return std::vector<uint32_t>(pending_promotions_[dev].begin(), pending_promotions_[dev].end());
}

std::vector<uint32_t> llama_uerm::pending_demotions(int32_t dev) const {
    std::lock_guard<std::mutex> lock(mu_);
    return std::vector<uint32_t>(pending_demotions_[dev].begin(), pending_demotions_[dev].end());
}

std::vector<llama_uerm::load_request> llama_uerm::pending_loads() const {
    std::lock_guard<std::mutex> lock(mu_);
    return pending_loads_;
}

int64_t llama_uerm::vram_used(int32_t dev) const {
    std::lock_guard<std::mutex> lock(mu_);
    return vram_used_[dev];
}

int64_t llama_uerm::population_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return population_bytes_;
}

// a copy: the events are appended by the flow callbacks concurrently
std::vector<llama_uerm::event> llama_uerm::events() const {
    std::lock_guard<std::mutex> lock(mu_);
    return events_;
}

uint64_t llama_uerm::release_seq() const {
    std::lock_guard<std::mutex> lock(mu_);
    return release_seq_;
}

void llama_uerm::wait_release(uint64_t seq) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_release_.wait(lock, [this, seq] {
        return release_seq_ > seq;
    });
}

bool llama_uerm::wait_release_for(uint64_t seq, int timeout_ms) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_release_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this, seq] {
        return release_seq_ > seq;
    });
}

void llama_uerm::notify_release() {
    std::lock_guard<std::mutex> lock(mu_);
    notify_release_locked();
}

void llama_uerm::notify_release_locked() {
    ++release_seq_;
    cv_release_.notify_all();
}

uint64_t llama_uerm::state_hash() const {
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFF;
            h *= 1099511628211ULL;
        }
    };
    mix(token_);
    for (int32_t l = 0; l < n_layer_; ++l) {
        mix(ring_pos_[l]);
        mix(cycle_count_[l]);
        for (int16_t v : ring_[l]) {
            mix((uint64_t) (uint16_t) v);
        }
    }
    for (const auto & e : ex_) {
        mix(e.hits);
        mix((uint64_t) e.p);
        mix((uint64_t) (uint32_t) e.vram_dev);
        mix(e.refs.reservation);
        mix(e.refs.transfer);
        mix(e.refs.compute);
        mix(e.refs.execution);
        mix(e.cooldown_token);
    }
    for (uint32_t key : ranking_) {
        mix(key);
    }
    for (int32_t d = 0; d < n_device_; ++d) {
        for (uint32_t key : window_[d]) {
            mix(key);
        }
        for (uint32_t key : vram_resident_[d]) {
            mix(key);
        }
        mix((uint64_t) vram_used_[d]);
        mix((uint64_t) vram_budget_[d]);
        for (uint32_t key : pending_promotions_[d]) {
            mix(key);
        }
        for (uint32_t key : pending_demotions_[d]) {
            mix(key);
        }
    }
    for (uint32_t key : population_) {
        mix(key);
    }
    mix((uint64_t) population_bytes_);
    mix((uint64_t) ram_budget_);
    for (const auto & r : pending_loads_) {
        mix(r.key);
        mix((uint64_t) r.cls);
    }
    for (uint32_t key : loaded_notifications_) {
        mix(key);
    }
    return h;
}

bool llama_uerm::key_less(uint32_t a, uint32_t b) const {
    return ex_[a].hits != ex_[b].hits ? ex_[a].hits > ex_[b].hits : a < b;
}

// the exact re-insertion (7.2): remove by search, re-insert at the exact
// (hits desc, index asc) position; rank_ is refreshed by the per-update walk
void llama_uerm::reinsert(uint32_t key) {
    auto it = std::find(ranking_.begin(), ranking_.end(), key);
    assert(it != ranking_.end());
    ranking_.erase(it);
    auto in = std::upper_bound(ranking_.begin(), ranking_.end(), key, [this](uint32_t a, uint32_t b) {
        return key_less(a, b);
    });
    ranking_.insert(in, key);
}

void llama_uerm::recompute_windows() {
    for (int32_t d = 0; d < n_device_; ++d) {
        window_[d].clear();
        int64_t used = 0;
        for (uint32_t key : ranking_) {
            if (owner(key) != d) {
                continue;
            }
            if (used + ex_[key].bytes <= vram_budget_[d]) {
                window_[d].insert(key);
                used += ex_[key].bytes;
            } else {
                break; // stop at the first that does not fit, no lookahead (8.2)
            }
        }
    }
}

void llama_uerm::reconcile() {
    for (int32_t d = 0; d < n_device_; ++d) {
        // demotion: a VRAM state that is no longer in the window (7.4)
        for (uint32_t key : vram_resident_[d]) {
            if (window_[d].find(key) == window_[d].end()) {
                pending_demotions_[d].insert(key);
            }
        }
        // promotion: a window member that is not VRAM-resident (7.4)
        for (uint32_t key : window_[d]) {
            if (vram_resident_[d].find(key) != vram_resident_[d].end()) {
                continue;
            }
            const phys p = ex_[key].p;
            if (p == phys::RAM) {
                if (cooldown_allows(key)) {
                    pending_promotions_[d].insert(key);
                }
            } else if (p == phys::SSD) {
                // the score-driven load; the cooldown gates the re-entry of a
                // recently demoted expert (18.2); a router-selected expert is
                // loaded by the partition path, never gated (7.7)
                if (cooldown_allows(key)) {
                    request_load_locked(key, load_class::P0); // the lock is held
                }
            }
            // RAM_READING / RAM_PARTIAL / TRANSFERRING: the completion
            // callback re-checks the membership
        }
    }
}

void llama_uerm::drain() {
    for (int32_t d = 0; d < n_device_; ++d) {
        // the demotions first: they free the space the promotions need (7.4)
        for (uint32_t key : std::vector<uint32_t>(pending_demotions_[d].begin(), pending_demotions_[d].end())) {
            if (window_[d].find(key) != window_[d].end()) {
                pending_demotions_[d].erase(key); // the rank moved back: no action (D13)
            } else if (vram_resident_[d].find(key) == vram_resident_[d].end()) {
                pending_demotions_[d].erase(key);
            } else if (ex_[key].refs.compute > 0 || ex_[key].refs.transfer > 0) {
                // protected: retried on the release event; never forced (invariant 6)
            } else {
                demote(key, d);
            }
        }
        for (uint32_t key : std::vector<uint32_t>(pending_promotions_[d].begin(), pending_promotions_[d].end())) {
            if (window_[d].find(key) == window_[d].end()) {
                pending_promotions_[d].erase(key); // the rank moved: the logical state wins (D13)
            } else if (ex_[key].p != phys::RAM) {
                pending_promotions_[d].erase(key); // the RAM source is gone; the reconciliation re-schedules
            } else if (vram_used_[d] + ex_[key].bytes > vram_budget_[d]) {
                // the space is not free yet: deferred, retried at the next
                // drain (7.4); the expert executes on the CPU
            } else {
                begin_transfer(key, d);
            }
        }
    }
}

void llama_uerm::demote(uint32_t key, int32_t dev) {
    assert(ex_[key].p == phys::VRAM && ex_[key].vram_dev == dev);
    ex_[key].p = phys::SSD;
    ex_[key].vram_dev = -1;
    vram_resident_[dev].erase(key);
    vram_used_[dev] -= ex_[key].bytes;
    ex_[key].cooldown_token = token_;
    pending_demotions_[dev].erase(key);
    events_.push_back({token_, ev::DEMOTE, key, dev, load_class::P0});
}

void llama_uerm::begin_transfer(uint32_t key, int32_t dev) {
    assert(ex_[key].p == phys::RAM);
    ex_[key].p = phys::TRANSFERRING;
    ex_[key].vram_dev = dev;
    ex_[key].refs.transfer += 1;
    vram_used_[dev] += ex_[key].bytes;
    pending_promotions_[dev].erase(key);
    events_.push_back({token_, ev::PROMOTE, key, dev, load_class::P0});
}

void llama_uerm::release_tail(uint32_t key) {
    assert(population_.find(key) != population_.end());
    population_.erase(key);
    population_bytes_ -= ex_[key].bytes;
    ex_[key].p = phys::SSD;
    ex_[key].vram_dev = -1;
    ex_[key].cooldown_token = token_;
    events_.push_back({token_, ev::TAIL_RELEASE, key, -1, load_class::P0});
}

bool llama_uerm::cooldown_allows(uint32_t key) const {
    if (T_c_ == 0) {
        return true;
    }
    if (ex_[key].cooldown_token == 0) {
        return true;
    }
    return token_ - ex_[key].cooldown_token >= (uint64_t) T_c_;
}

int32_t llama_uerm::owner(uint32_t key) const {
    assert(key < ex_.size());
    return layer_device_[key / (uint32_t) n_expert_];
}

uint32_t llama_uerm::key_of(int32_t layer, int32_t expert) const {
    assert(layer >= 0 && layer < n_layer_);
    assert(expert >= 0 && expert < n_expert_);
    return (uint32_t) (layer * n_expert_ + expert);
}

// the lowest-rank releaseable population member; UINT32_MAX if none
uint32_t llama_uerm::tail_candidate(uint32_t min_hits, bool min_score) const {
    uint32_t victim = UINT32_MAX;
    for (uint32_t x : population_) {
        if (!ex_[x].refs.all_zero()) {
            continue;
        }
        if (min_score && ex_[x].hits > min_hits) {
            continue; // the minimum-score rule (7.6)
        }
        if (victim == UINT32_MAX || rank_[x] > rank_[victim]) {
            victim = x;
        }
    }
    return victim;
}
