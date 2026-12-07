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
class llama_moe_score {
public:
    struct config {
        int32_t n_layer = 0;
        int32_t n_expert = 0;
        double  tau = 300.0; // the decay window, seconds
    };

    bool init(const config & cfg);
    bool ok() const { return ok_; }

    // the main thread: one routed expert (key = layer * n_expert + expert)
    void record_hit(uint32_t key);

    // the manager thread: fold the hits into the scores for a dt interval;
    // returns the decay factor (1 when dt <= 0 or tau <= 0, no decay)
    double advance(double dt);

    // the score of an expert (the manager is the sole writer of the floats)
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
    std::unique_ptr<std::atomic<uint32_t>[]> hits_; // one atomic per expert
    bool ok_ = false;
};
