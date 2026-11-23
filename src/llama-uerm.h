#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <set>
#include <vector>

// UERM core: the unified expert residency management state machine (design
// sections 4, 5, 7, 8). Pure logic: no I/O, no GPU, no expert-weight
// allocation; the physical residency is modeled as data and the transfers
// are applied as state transitions, not executed (implementation step 2).
// The mutex is the short critical section of section 4 (step 3 wiring):
// observe_routing on the main thread and the flow callbacks (the FLOW 2
// worker, the FLOW 1 host callbacks) run concurrently.
class llama_uerm {
public:
    // the physical residency of the expert copy (section 5)
    enum class phys : int32_t {
        SSD,          // absent from RAM and VRAM; only the GGUF regions exist
        RAM_READING,  // a FLOW 2 read is in flight (reserved allocation)
        RAM_PARTIAL,  // a read was interrupted; completed ranges are recorded
        RAM,          // valid in the RAM allocation, a member of the population
        TRANSFERRING, // H2D in flight to a device slot; the RAM source is valid
        VRAM,         // valid in the slot of the device
    };

    // the FLOW 2 request classes: P0 mandatory, P1-P4 predicted
    enum class load_class : int32_t { P0, P1, P2, P3, P4 };

    // the per-unit execution partition for the planner (section 14)
    enum class unit_partition : int32_t { GPU, CPU, MISSING };

    // the admission result (section 7.6)
    enum class grant : int32_t {
        GRANTED,  // the request fits, with or without a tail release
        DEFERRED, // a predicted request that cannot be satisfied now
        WAIT,     // a mandatory request, all candidates protected: wait on the release event
    };

    // the buffer ownership references (section 5)
    struct expert_refs {
        uint32_t reservation = 0; // the FLOW 2 read in flight
        uint32_t transfer = 0;    // the H2D in flight
        uint32_t compute = 0;     // the units executing from the copy
        uint32_t execution = 0;   // the MISSING unit waiting on the load

        bool all_zero() const {
            return reservation == 0 && transfer == 0 && compute == 0 && execution == 0;
        }
    };

    llama_uerm(int32_t n_layer, int32_t n_expert, int32_t n_expert_used, int32_t n_device,
               int32_t window_len, int32_t cooldown_tokens);

    // the configuration, set before the routing starts; the budgets are
    // dynamic and are picked up by the next observe_routing
    void set_layer_device(int32_t layer, int32_t dev); // the standard layer distribution (8.1); -1: all CPU
    void set_vram_budget(int32_t dev, int64_t bytes);
    void set_ram_budget(int64_t bytes);
    void set_expert_size(uint32_t key, int64_t bytes); // the alloc_bytes from the model metadata (section 12)

    // the UERM controller API (section 4). The policy state is single-writer:
    // observe_routing runs on the main inference thread; the flow callbacks
    // (notify_*, release_*) perform only short state transitions.

    // one per MoE layer per routed token; selected has n_expert_used entries.
    // Updates the score, the exact global ranking (D3), the window boundaries,
    // the reconciliation and the execution partition. The cycles of all
    // sequences pool into the per-layer window (N6): seq is not used by the
    // core.
    std::vector<unit_partition> observe_routing(int32_t layer, uint64_t token, int32_t seq, const int32_t * selected);

    phys residency(uint32_t key) const;

    // the FLOW 2 read completed and was checksum-validated: the expert is RAM,
    // it enters the population at its rank, the tail release applies if the
    // population exceeds the RAM budget, and a promotion is scheduled if the
    // expert is inside its device's window
    void notify_loaded(uint32_t key);
    // the FLOW 1 H2D completed: publish (ok) or roll back the VRAM residency
    void notify_transferred(uint32_t key, int32_t dev, bool ok);
    // the FLOW 1 re-validation found the RAM copy corrupt (18.5): the expert
    // is SSD-backed again and a mandatory reload is enqueued (invariant 6)
    void notify_ram_corrupt(uint32_t key);
    // a unit finished executing from the copy: the allocation becomes eligible
    // for release; never triggers an immediate removal; dev is not used by the
    // core (the retry drain is global at the next observe_routing)
    void release_computation(uint32_t key, int32_t dev);
    // the planner starts a unit: the compute reference protects the copy
    void acquire_computation(uint32_t key);
    // the MISSING unit started executing from RAM: the execution reference drops
    void release_execution(uint32_t key);
    // enqueue a FLOW 2 request; the predicted classes are gated by the cooldown
    void request_load(uint32_t key, load_class cls);

    // the FLOW 2 worker interface (the worker of section 3, step 3)
    struct load_request {
        uint32_t key;
        load_class cls;
    };
    std::vector<load_request> take_load_requests();
    // the admission test (7.6): the mandatory releases the tail until it fits;
    // the predicted releases only the experts with a score not greater than
    // the admitted expert's
    grant admit_ram(uint32_t key, load_class cls);
    // the physical pressure release (section 11): the substrate cannot commit
    // (the user cap or the OS) and no exact-size free-list block fits;
    // releases the lowest-rank releaseable victim regardless of the population
    // budget; UINT32_MAX when all are protected
    uint32_t pressure_release();
    // the read starts (the worker holds the reserved allocation)
    void begin_load(uint32_t key);
    // the read failed or was preempted; partial keeps the completed ranges
    void abort_load(uint32_t key, bool partial);

    // the experts whose MISSING units can start (the load completed while the
    // execution reference was held)
    std::vector<uint32_t> take_loaded_notifications();

    // the resource-release event (7.6): the FLOW 2 worker's WAIT grant waits
    // on it; fired on a reference release, a tail release and a transfer
    // publish
    uint64_t release_seq() const;
    void wait_release(uint64_t seq); // blocks until the seq advances
    // the bounded wait: the FLOW 2 cooperative shutdown (step 3); true when
    // the seq advanced before the timeout
    bool wait_release_for(uint64_t seq, int timeout_ms);
    void notify_release();

    // the state, exposed for the unit tests (7.9) and the step 3 wiring
    int32_t n_layer() const;
    int32_t n_expert() const;
    int32_t n_expert_used() const;
    int32_t n_device() const;
    int32_t window_len() const;
    int32_t cooldown_tokens() const;
    int64_t vram_budget(int32_t dev) const;
    int64_t ram_budget() const;
    int32_t layer_device(int32_t layer) const;
    uint64_t token() const;
    int32_t hits(int32_t layer, int32_t expert) const;
    std::vector<uint32_t> ranking() const; // in rank order
    uint32_t rank(uint32_t key) const;
    std::vector<uint32_t> window(int32_t dev) const;
    std::vector<uint32_t> vram_resident(int32_t dev) const;
    std::vector<uint32_t> population() const; // in rank order
    expert_refs refs(uint32_t key) const;
    uint64_t cooldown(uint32_t key) const;
    std::vector<uint32_t> pending_promotions(int32_t dev) const;
    std::vector<uint32_t> pending_demotions(int32_t dev) const;
    std::vector<load_request> pending_loads() const;
    int64_t vram_used(int32_t dev) const;
    int64_t population_bytes() const;

    // the schedule log: the transfers and the releases applied by the core
    enum class ev : int32_t { PROMOTE, DEMOTE, LOAD, TAIL_RELEASE, ROLLBACK };
    struct event {
        uint64_t token;
        ev type;
        uint32_t key;
        int32_t dev;
        load_class cls;
    };
    // a copy: the events are appended by the flow callbacks concurrently
    std::vector<event> events() const;

    // the full state fingerprint (7.9: identical state traces on identical
    // input sequences)
    uint64_t state_hash() const;

private:
    struct expert {
        phys p = phys::SSD;
        int32_t vram_dev = -1;
        int64_t bytes = 0;
        uint32_t hits = 0;
        expert_refs refs;
        uint64_t cooldown_token = 0; // the last demotion or tail release; 0 = none
    };

    // the ranking key order: (hits desc, (layer, expert) index asc) - the
    // deterministic tie-break (7.2)
    bool key_less(uint32_t a, uint32_t b) const;
    void reinsert(uint32_t key);
    void recompute_windows();
    void reconcile();
    void drain();
    void demote(uint32_t key, int32_t dev);
    void begin_transfer(uint32_t key, int32_t dev);
    void release_tail(uint32_t key);
    bool cooldown_allows(uint32_t key) const;
    int32_t owner(uint32_t key) const;
    uint32_t key_of(int32_t layer, int32_t expert) const;
    // the lowest-rank releaseable population member; UINT32_MAX if none
    uint32_t tail_candidate(uint32_t min_hits, bool min_score) const;
    void request_load_locked(uint32_t key, load_class cls);
    void notify_release_locked();

    // the critical section (step 3); held across the public methods, never
    // across storage operations
    mutable std::mutex mu_;
    std::condition_variable cv_release_;
    uint64_t release_seq_ = 0;

    int32_t n_layer_;
    int32_t n_expert_;
    int32_t k_;
    int32_t n_device_;
    int32_t W_;
    int32_t T_c_;

    std::vector<int32_t> layer_device_;
    std::vector<int64_t> vram_budget_;
    int64_t ram_budget_ = 0;

    // the per-layer score state (7.1)
    std::vector<std::vector<int16_t>> ring_;
    std::vector<uint32_t> ring_pos_;
    std::vector<uint32_t> cycle_count_;

    // the experts, flat index: layer * n_expert_ + expert
    std::vector<expert> ex_;

    // the exact global ranking (7.2)
    std::vector<uint32_t> ranking_;
    std::vector<uint32_t> rank_;

    // the windows and the physical state (7.3, 8.2, 8.3)
    std::vector<std::set<uint32_t>> window_;
    std::vector<std::set<uint32_t>> vram_resident_;
    std::vector<int64_t> vram_used_;
    std::set<uint32_t> population_;
    int64_t population_bytes_ = 0;

    // the pending transfer queues (18.1)
    std::vector<std::set<uint32_t>> pending_promotions_;
    std::vector<std::set<uint32_t>> pending_demotions_;
    std::vector<load_request> pending_loads_;

    std::vector<uint32_t> loaded_notifications_;
    std::vector<event> events_;

    uint64_t token_ = 0;
};
