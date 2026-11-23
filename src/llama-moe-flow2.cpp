#include "llama-moe-flow2.h"

#include <algorithm>
#include <cassert>
#include <chrono>

bool llama_moe_flow2::default_read(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user) {
    auto & files = *reinterpret_cast<llama_files *>(user);
    try {
        files[file_idx]->seek(offset, SEEK_SET);
        files[file_idx]->read_raw(dest, length);
    } catch (const std::exception &) {
        return false; // the EOF, the short read or the OS error
    }
    return true;
}

llama_moe_flow2::llama_moe_flow2(llama_uerm & uerm, llama_moe_ram & ram, const expert_source & src,
                                 const range_reader & reader, const config & cfg)
    : uerm_(uerm), ram_(ram), src_(src), reader_(reader), cfg_(cfg) {
    // the physical release (the free-list addition) is a resource-release
    // event for the WAIT grant (7.6)
    ram_.set_on_release([this] {
        uerm_.notify_release();
    });
}

llama_moe_flow2::~llama_moe_flow2() {
    stop();
}

void llama_moe_flow2::start() {
    std::lock_guard<std::mutex> lock(mu_);
    assert(!running_ && !thr_.joinable());
    running_ = true;
    thr_ = std::thread([this] {
        worker_loop();
    });
}

void llama_moe_flow2::stop() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!running_) {
            return;
        }
        running_ = false;
    }
    cv_.notify_all();
    // the in-flight read finishes deterministically; the worker exits after it
    if (thr_.joinable()) {
        thr_.join();
    }
    // the remaining queue is dropped: the SSD state, the partial released
    std::vector<uint32_t> keys;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto & q : q_) {
            keys.push_back(q.key);
        }
        q_.clear();
        deferred_count_ = 0;
        flight_.key = UINT32_MAX;
    }
    for (auto key : keys) {
        cleanup_drop(key);
        std::lock_guard<std::mutex> lock(mu_);
        ++st_.drops;
    }
}

bool llama_moe_flow2::running() const {
    std::lock_guard<std::mutex> lock(mu_);
    return running_;
}

void llama_moe_flow2::push(const std::vector<llama_uerm::load_request> & reqs) {
    std::vector<uint32_t> drop;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto & lr : reqs) {
            req r { lr.key, lr.cls };

            // the in-flight class is upgraded: the predicted -> mandatory
            // promotion (3); the read continues, the preemption is disabled
            if (flight_.key == r.key) {
                if (r.cls < flight_.cls) {
                    flight_.cls = r.cls;
                }
                continue;
            }

            // the coalescing: a queued entry for the same key upgrades
            bool found = false;
            for (auto & q : q_) {
                if (q.key == r.key) {
                    if (r.cls < q.cls) {
                        q.cls = r.cls;
                        if (q.deferred) {
                            q.deferred = false;
                            --deferred_count_; // the higher class runs on the next pop
                        }
                    }
                    found = true;
                    break;
                }
            }
            if (found) {
                continue;
            }

            requeue(r, false);

            // the bounded queue (6): the lowest-priority predicted is dropped,
            // never a mandatory one; all-P0 overflow appends anyway (pathological)
            while (q_.size() > cfg_.queue_cap) {
                int at = -1;
                for (int i = (int) q_.size() - 1; i >= 0; --i) {
                    if (q_[(size_t) i].cls != llama_uerm::load_class::P0) {
                        at = i;
                        break;
                    }
                }
                if (at < 0) {
                    break;
                }
                if (q_[(size_t) at].deferred) {
                    --deferred_count_;
                }
                drop.push_back(q_[(size_t) at].key);
                q_.erase(q_.begin() + at);
                ++st_.drops;
            }
        }
    }
    for (auto key : drop) {
        cleanup_drop(key); // outside the lock: it takes mu_ and the UERM
    }
    cv_.notify_one();
}

void llama_moe_flow2::promote(uint32_t key) {
    std::lock_guard<std::mutex> lock(mu_);
    if (flight_.key == key && flight_.cls != llama_uerm::load_class::P0) {
        flight_.cls = llama_uerm::load_class::P0;
        return;
    }
    for (size_t i = 0; i < q_.size(); ++i) {
        if (q_[i].key == key) {
            req r = q_[i];
            if (r.deferred) {
                r.deferred = false;
                --deferred_count_; // the mandatory promotion runs on the next pop
            }
            q_.erase(q_.begin() + (long) i);
            r.cls = llama_uerm::load_class::P0;
            requeue(r, true); // the head of the P0 block
            return;
        }
    }
}

void llama_moe_flow2::on_tail_release(uint32_t key) {
    // the RAM allocation returns to the free list; the substrate wake hook
    // fires the UERM release event
    ram_.unbind(key);
}

void llama_moe_flow2::set_on_error(std::function<void(uint32_t, const char *)> fn) {
    std::lock_guard<std::mutex> lock(mu_);
    on_error_ = std::move(fn);
}

void llama_moe_flow2::set_checksum_sink(std::function<void(uint32_t, uint64_t)> fn) {
    std::lock_guard<std::mutex> lock(mu_);
    checksum_sink_ = std::move(fn);
}

void llama_moe_flow2::set_reader(range_reader reader) {
    std::lock_guard<std::mutex> lock(mu_);
    reader_ = reader;
}

size_t llama_moe_flow2::queue_size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return q_.size();
}

bool llama_moe_flow2::has_p0() const {
    std::lock_guard<std::mutex> lock(mu_);
    return queue_has_p0_locked();
}

bool llama_moe_flow2::in_flight(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    return flight_.key == key;
}

llama_uerm::load_class llama_moe_flow2::in_flight_class() const {
    std::lock_guard<std::mutex> lock(mu_);
    return flight_.cls;
}

void * llama_moe_flow2::partial_alloc(uint32_t key) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = partials_.find(key);
    return it == partials_.end() ? nullptr : it->second.ptr;
}

bool llama_moe_flow2::partial_completed(uint32_t key, size_t region) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = partials_.find(key);
    if (it == partials_.end() || region >= it->second.completed.size()) {
        return false;
    }
    return it->second.completed[region];
}

llama_moe_flow2::stats llama_moe_flow2::get_stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return st_;
}

int llama_moe_flow2::run_pending() {
    int n = 0;
    for (;;) {
        req r;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!pop(r)) {
                break;
            }
        }
        if (process(r) == process_out::DEFERRED) {
            break; // the request stays in the queue for the next drain
        }
        n += 1;
    }
    return n;
}

void llama_moe_flow2::worker_loop() {
    while (true) {
        req r;
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (wait_work(lock, uerm_.release_seq())) {
                return;
            }
            if (!pop(r)) {
                continue;
            }
        }
        if (process(r) == process_out::DEFERRED) {
            // the request is requeued: the wait above re-evaluates it at
            // the next push or release event (7.6), no busy-waiting
            continue;
        }
    }
}

bool llama_moe_flow2::pop(req & out) {
    // the caller holds mu_
    if (q_.empty()) {
        return false;
    }
    out = q_.front();
    q_.erase(q_.begin());
    if (out.deferred) {
        --deferred_count_;
    }
    return true;
}

void llama_moe_flow2::requeue(req r, bool head) {
    // the caller holds mu_
    size_t first_of_class = q_.size();
    size_t first_of_next = q_.size();
    for (size_t i = 0; i < q_.size(); ++i) {
        if (q_[i].cls == r.cls) {
            first_of_class = i;
            break;
        }
        if (q_[i].cls > r.cls) {
            first_of_next = i;
            break;
        }
    }
    const size_t at = head ? std::min(first_of_class, first_of_next) : first_of_next;
    q_.insert(q_.begin() + (long) at, r);
}

bool llama_moe_flow2::queue_has_p0_locked() const {
    // the caller holds mu_
    for (const auto & q : q_) {
        if (q.cls == llama_uerm::load_class::P0) {
            return true;
        }
    }
    return false;
}

bool llama_moe_flow2::wait_work(std::unique_lock<std::mutex> & lock, uint64_t seq) {
    // the caller owns mu_ via lock; waits for a request beyond the deferred
    // ones, a release event re-evaluating a deferred request (7.6), or the
    // stop; true when the worker must stop
    for (;;) {
        if (!running_) {
            return true;
        }
        if (q_.size() > deferred_count_) {
            return false;
        }
        if (deferred_count_ == 0) {
            cv_.wait(lock, [this] {
                return !running_ || !q_.empty();
            });
            continue; // the push or the stop
        }
        // only deferred requests remain: the release event re-evaluates them
        // (7.6); the 50 ms timeout bounds the wait so the push and the stop
        // are checked on every round
        lock.unlock();
        const bool released = uerm_.wait_release_for(seq, 50);
        lock.lock();
        if (released) {
            return false;
        }
    }
}

void llama_moe_flow2::cleanup_drop(uint32_t key) {
    // the SSD state; the partial allocation returns to the free list
    const auto p = uerm_.residency(key);
    assert(p != llama_uerm::phys::RAM_READING); // the in-flight key is never queued
    if (p == llama_uerm::phys::RAM_PARTIAL) {
        uerm_.abort_load(key, false);
    }
    partial pa;
    bool has = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = partials_.find(key);
        if (it != partials_.end()) {
            pa = it->second;
            partials_.erase(it);
            has = true;
        }
        retries_.erase(key);
    }
    if (has) {
        ram_.free_list_put(pa.ptr, pa.bytes);
    }
}

llama_moe_flow2::process_out llama_moe_flow2::process(req r) {
    const uint32_t key = r.key;

    // the residency check (6): the stale request is dropped
    const auto p = uerm_.residency(key);
    if (p != llama_uerm::phys::SSD && p != llama_uerm::phys::RAM_PARTIAL) {
        std::lock_guard<std::mutex> lock(mu_);
        ++st_.drops;
        return process_out::DONE;
    }

    const llama_moe_expert_desc * desc = src_.desc(key, src_.user);
    assert(desc != nullptr && !desc->regions.empty());

    // the admission (7.6): the predicted is deferred at the admission
    // budget, the mandatory releases the tail until it fits; the non-
    // granted request is requeued for the next release event (event-
    // driven, no busy-waiting)
    const auto g = uerm_.admit_ram(key, r.cls);
    if (g != llama_uerm::grant::GRANTED) {
        std::lock_guard<std::mutex> lock(mu_);
        r.deferred = true;
        requeue(r, false);
        ++deferred_count_;
        if (g == llama_uerm::grant::DEFERRED) {
            ++st_.deferrals;
        } else {
            ++st_.waits;
        }
        return process_out::DEFERRED;
    }

    // the exact-size allocation: the free-list reuse or the new commit; the
    // resume reuses the partial allocation
    void * ptr = nullptr;
    size_t bytes = desc->alloc_bytes;
    std::vector<bool> completed;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = partials_.find(key);
        if (it != partials_.end() && p == llama_uerm::phys::RAM_PARTIAL) {
            ptr = it->second.ptr;
            bytes = it->second.bytes;
            completed = it->second.completed;
        }
    }
    if (ptr == nullptr) {
        ptr = ram_.allocate(bytes);
        if (ptr == nullptr) {
            if (r.cls != llama_uerm::load_class::P0) {
                std::lock_guard<std::mutex> lock(mu_);
                r.deferred = true;
                requeue(r, false);
                ++deferred_count_;
                ++st_.deferrals;
                return process_out::DEFERRED;
            }
            // the mandatory: the physical pressure release (section 11);
            // the budget admission passed but the substrate cannot commit
            // (the user cap or the OS). Contract the free list to the floor
            // and release the tail down to the floor; re-evaluate at the
            // release event when all are protected
            for (;;) {
                ptr = ram_.allocate(bytes);
                if (ptr != nullptr) {
                    break;
                }
                ram_.contract(ram_.floor_bytes());
                const uint32_t victim = uerm_.pressure_release();
                if (victim != UINT32_MAX) {
                    ram_.unbind(victim); // the allocation returns to the free list
                    continue; // the exact reuse, or the contraction frees the cap
                }
                std::lock_guard<std::mutex> lock(mu_);
                r.deferred = true;
                requeue(r, false);
                ++deferred_count_;
                ++st_.waits;
                return process_out::DEFERRED;
            }
        }
    }
    if (completed.empty()) {
        completed.assign(desc->regions.size(), false);
    }

    uerm_.begin_load(key);
    {
        std::lock_guard<std::mutex> lock(mu_);
        flight_.key = key;
        flight_.cls = r.cls;
    }

    // the read (section 12): the preemption check runs at the range boundary
    bool ok = true;
    for (size_t i = 0; i < desc->regions.size(); ++i) {
        if (completed[i]) {
            continue;
        }
        const auto & reg = desc->regions[i];
        const bool good = reader_.read(reg.file_idx, reg.offset, reg.length, (char *) ptr + reg.dest, reader_.user);
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++st_.reads;
            st_.bytes += reg.length;
        }
        if (!good) {
            ok = false;
            break;
        }
        completed[i] = true;

        // the predicted read is interrupted by a waiting mandatory (6): the
        // partial is kept, the request goes to the tail of its class
        bool preempt = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            preempt = flight_.cls != llama_uerm::load_class::P0 && queue_has_p0_locked();
        }
        if (preempt) {
            uerm_.abort_load(key, true);
            {
                std::lock_guard<std::mutex> lock(mu_);
                r.deferred = false; // the resume is active work, not a release wait
                partials_[key] = { ptr, bytes, completed };
                flight_.key = UINT32_MAX;
                ++st_.preemptions;
                requeue(r, false);
            }
            return process_out::DONE;
        }
    }

    if (!ok) {
        // the read failed (invariant 6: the explicit error, never a silent drop)
        if (r.cls == llama_uerm::load_class::P0) {
            uint32_t n = 0;
            {
                std::lock_guard<std::mutex> lock(mu_);
                const auto it = retries_.find(key);
                n = it == retries_.end() ? 0 : it->second;
            }
            if (n < (uint32_t) cfg_.retry_max) {
                // the bounded retry: the head of the P0, the partial is kept
                uerm_.abort_load(key, true);
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    retries_[key] = n + 1;
                    partials_[key] = { ptr, bytes, completed };
                    flight_.key = UINT32_MAX;
                    ++st_.retries;
                }
                req rr { key, llama_uerm::load_class::P0 };
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    requeue(rr, true);
                }
                return process_out::DONE;
            }
            // the retries are exhausted: the explicit error, the release
            uerm_.abort_load(key, false);
            {
                std::lock_guard<std::mutex> lock(mu_);
                partials_.erase(key);
                retries_.erase(key);
                flight_.key = UINT32_MAX;
                ++st_.failures;
            }
            ram_.free_list_put(ptr, bytes);
            if (on_error_) {
                on_error_(key, "flow2: mandatory read failed after retries");
            }
            return process_out::DONE;
        }
        // the predicted: drop and release to the free list
        uerm_.abort_load(key, false);
        {
            std::lock_guard<std::mutex> lock(mu_);
            partials_.erase(key);
            flight_.key = UINT32_MAX;
            ++st_.drops;
        }
        ram_.free_list_put(ptr, bytes);
        return process_out::DONE;
    }

    // the settle: the checksum, the bind, the publish to the UERM
    const uint64_t sum = llama_moe_checksum(ptr, bytes);
    {
        std::lock_guard<std::mutex> lock(mu_);
        partials_.erase(key);
        retries_.erase(key);
        flight_.key = UINT32_MAX;
    }
    ram_.bind(key, ptr, bytes);
    uerm_.notify_loaded(key);
    if (checksum_sink_) {
        checksum_sink_(key, sum);
    }
    return process_out::DONE;
}
