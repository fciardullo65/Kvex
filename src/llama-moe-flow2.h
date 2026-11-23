#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>

#include "llama-mmap.h"
#include "llama-moe-index.h"
#include "llama-moe-ram.h"
#include "llama-uerm.h"

// FLOW 2: the SSD -> RAM physical executor (design sections 3, 6, 12). Owns
// the SSD queue and the single worker, the RAM admission reservations and
// the partial reads. It makes no residency decisions: every read executes a
// UERM admission (P0 mandatory, P1-P4 predicted).
class llama_moe_flow2 {
public:
    struct config {
        size_t queue_cap = 256; // the bounded queue (6); default 256
        int    retry_max = 3;   // the bounded mandatory retries (total 4 attempts)
    };

    // the expert descriptor source; the location index adapts (its get() is
    // the function, the index itself is the user pointer)
    struct expert_source {
        const llama_moe_expert_desc * (*desc)(uint32_t key, void * user);
        void * user;
    };

    // the range read seam: read one GGUF region into dest; false on I/O error
    // (the default reader uses llama_file seek + read_raw, which stage the
    // direct-I/O path automatically)
    struct range_reader {
        bool (*read)(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user);
        void * user;
    };

    // the worker statistics (step 3 tests)
    struct stats {
        uint64_t reads = 0;       // the region reads issued
        uint64_t bytes = 0;       // the bytes read
        uint64_t preemptions = 0; // the predicted reads interrupted by a P0
        uint64_t deferrals = 0;   // the predicted requests requeued (no grant, no room)
        uint64_t waits = 0;       // the mandatory WAIT grants waited on the release event
        uint64_t retries = 0;     // the mandatory read retries
        uint64_t drops = 0;       // the requests dropped (queue overflow, stale, stop)
        uint64_t failures = 0;    // the mandatory reads failed after the retries
    };

    llama_moe_flow2(llama_uerm & uerm, llama_moe_ram & ram, const expert_source & src, const range_reader & reader, const config & cfg);
    ~llama_moe_flow2();

    llama_moe_flow2(const llama_moe_flow2 &) = delete;
    llama_moe_flow2 & operator=(const llama_moe_flow2 &) = delete;

    // the worker thread lifecycle; run_pending() drains the queue on the
    // calling thread (the synchronous mode, step 3 tests)
    void start();
    void stop(); // the in-flight read finishes; the remaining queue is dropped
    bool running() const;

    // the main-thread API (the dispatch pattern of section 4)
    // enqueue the UERM load requests; the in-flight class is upgraded on a
    // promoted request (the predicted -> mandatory promotion, 3)
    void push(const std::vector<llama_uerm::load_request> & reqs);
    // the router selected an expert whose read is in flight: the UERM
    // coalescing makes its P0 request a no-op, so the upgrade happens here
    void promote(uint32_t key);
    // the UERM TAIL_RELEASE event: the RAM allocation returns to the free list
    void on_tail_release(uint32_t key);

    void set_on_error(std::function<void(uint32_t, const char *)> fn);
    void set_checksum_sink(std::function<void(uint32_t, uint64_t)> fn);
    void set_reader(range_reader reader);

    // the test accessors
    size_t queue_size() const;
    bool   has_p0() const;
    bool   in_flight(uint32_t key) const;
    llama_uerm::load_class in_flight_class() const;
    void *  partial_alloc(uint32_t key) const;
    bool    partial_completed(uint32_t key, size_t region) const;
    stats   get_stats() const;
    // process until the queue is empty or a request defers (it stays in the
    // queue, re-evaluated at the next drain); the processed count
    int run_pending();

    // the default reader over the model files (llama-mmap.h); the read_raw
    // stages the direct-I/O path automatically and throws on the short read
    static bool default_read(uint16_t file_idx, size_t offset, size_t length, void * dest, void * user);

private:
    // the request outcome: DONE when the request was handled (loaded,
    // dropped, failed, preempted, retried); DEFERRED when it was requeued
    // for re-evaluation at the next push or release event (7.6)
    enum class process_out { DONE, DEFERRED };

    struct req {
        uint32_t key;
        llama_uerm::load_class cls;
        bool deferred = false; // re-evaluate at the next release event (7.6)
    };
    struct partial {
        void * ptr;
        size_t bytes;
        std::vector<bool> completed;
    };

    void worker_loop();
    process_out process(req r); // one request: admission, allocation, read, settle
    bool pop(req & out); // the highest priority (P0 first, FIFO within class)
    void requeue(req r, bool head); // the head or the tail of its class
    void cleanup_drop(uint32_t key); // the SSD state, the partial allocation released
    bool queue_has_p0_locked() const; // the caller holds mu_
    // the worker wait for the next action: a request beyond the deferred
    // ones, a release event re-evaluating a deferred request (7.6), or the
    // stop; bounded, so the stop() is never blocked; the caller owns mu_
    // via lock; true to stop
    bool wait_work(std::unique_lock<std::mutex> & lock, uint64_t seq);

    // the critical section: the queue, the in-flight class, the partials
    // and the statistics. Never held across UERM calls, reads or the
    // allocation (the lock order is flow2 -> uerm, never the reverse)
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread thr_;
    bool running_ = false;

    llama_uerm & uerm_;
    llama_moe_ram & ram_;
    expert_source src_;
    range_reader reader_;
    config cfg_;
    std::function<void(uint32_t, const char *)> on_error_;
    std::function<void(uint32_t, uint64_t)> checksum_sink_;

    // ordered [P0 ...][P1 ...][P2 ...][P3 ...][P4 ...], FIFO within class
    std::vector<req> q_;
    size_t deferred_count_ = 0; // the deferred requests currently in the queue
    struct {
        uint32_t key = UINT32_MAX;
        llama_uerm::load_class cls = llama_uerm::load_class::P4;
    } flight_;
    std::map<uint32_t, partial> partials_;
    std::map<uint32_t, uint32_t> retries_;
    stats st_;
};
