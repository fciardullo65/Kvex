#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// The per-(layer, expert) usage score (the new tiered-streaming design, plan
// section 1.2). The main thread increments the atomic hit counter at dispatch
// for every routed expert; the tier manager, per tick, folds the hits into the
// score with an exponential decay. With tau = the time window the score is the
// usage frequency over that window. The main thread never touches the floats
// (only the atomic hits), so there is no race on the score.
//
// Hybrid score (option A): combines frequency (EMA) with recency (time since
// last access). The recency component favors experts that were recently used,
// even if their long-term frequency is lower. This helps adapt to pattern
// changes faster. The hybrid value is frozen once per tick in advance()
// (the snapshot): score_of is a pure read, stable inside a tick. The tier
// sorts with score_of inside std::sort comparators and a comparator that
// reads the clock or a live last_access is not stable (UB for std::sort).
class llama_moe_score {
public:
    struct config {
        int32_t n_layer = 0;
        int32_t n_expert = 0;
        double  tau = 300.0; // the decay window, seconds
        double  recency_tau = 10.0; // the recency decay window, seconds
        double  recency_weight = 0.3; // weight of recency in the hybrid score [0, 1]
    };

    bool init(const config & cfg);
    bool ok() const { return ok_; }

    // the main thread: one routed expert (key = layer * n_expert + expert)
    void record_hit(uint32_t key);

    // the manager thread: fold the hits into the scores for a dt interval and
    // freeze the hybrid snapshot (frequency * recency) for this tick;
    // returns the decay factor (1 when dt <= 0 or tau <= 0, no decay)
    double advance(double dt);

    // the snapshot score of an expert (frequency * recency, frozen at the
    // last advance): a pure read, stable inside a tick for the tier sorts
    float score_of(uint32_t key) const;
    // set a score directly (initialization, the block fill seeding, the tests);
    // the manager is the sole writer of the floats
    void set_score(uint32_t key, float s);
    // the flat score view (index = key), for the manager's target sort
    const std::vector<float> & scores() const;

    size_t  n() const;        // n_layer * n_expert
    int32_t n_expert() const { return cfg_.n_expert; }

private:
    config cfg_;
    std::vector<float> score_;
    std::vector<float> snap_; // the hybrid snapshot, frozen per tick (advance)
    std::unique_ptr<std::atomic<uint32_t>[]> hits_; // one atomic per expert
    std::unique_ptr<std::atomic<uint64_t>[]> last_access_; // timestamp of last hit (ns)
    bool ok_ = false;
};
