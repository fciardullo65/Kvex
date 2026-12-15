#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// The tier counts (the batch-decay alternative to the EMA score). The main
// thread increments the atomic hit counter at dispatch; the tier manager folds
// the hits into the counts every tick. The batch decay (all counts multiplied
// by the decay factor every adapt_every windows) is optional: the tier config
// gates the decay() call. With the decay off the counts are the exact
// cumulative hits (CUSTOM): the ranking is monotone, an unused expert falls
// out of the top-K only as the active ones accumulate past its frozen count.
class llama_moe_strata {
public:
    struct config {
        int32_t n_layer = 0;
        int32_t n_expert = 0;
        int     adapt_every = 1;        // windows between adaptations
        double  decay_factor = 0.3;     // count decay per adaptation (0.3 = aggressive)
        double  min_gain = 1.2;         // minimum gain ratio for a swap (the tier move policy)
    };

    bool init(const config & cfg);
    bool ok() const { return ok_; }

    // the main thread: one routed expert (key = layer * n_expert + expert)
    void record_hit(uint32_t key);

    // the manager thread: fold the hits into the counts (no decay here)
    void advance();

    // the manager thread: apply the batch decay (call every adapt_every windows)
    void decay();

    // the count of an expert (the manager is the sole writer of the doubles)
    double count_of(uint32_t key) const;

    // the minimum count gain a swap needs (the tier's move policy reads it)
    double min_gain() const { return cfg_.min_gain; }
    
    // the flat count view (index = key), for the manager's target sort
    const std::vector<double> & counts() const;

    size_t  n() const;        // n_layer * n_expert
    int32_t n_expert() const { return cfg_.n_expert; }

private:
    config cfg_;
    std::vector<double> counts_;
    std::unique_ptr<std::atomic<uint32_t>[]> hits_; // one atomic per expert
    bool ok_ = false;
};