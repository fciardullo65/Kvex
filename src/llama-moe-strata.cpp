#include "llama-moe-strata.h"

#include <cassert>
#include <cstring>

bool llama_moe_strata::init(const config & cfg) {
    cfg_ = cfg;
    if (cfg_.n_layer <= 0 || cfg_.n_expert <= 0) {
        return false;
    }
    const size_t n = (size_t) cfg_.n_layer * (size_t) cfg_.n_expert;
    counts_.assign(n, 0.0);
    hits_ = std::make_unique<std::atomic<uint32_t>[]>(n);
    for (size_t i = 0; i < n; ++i) {
        hits_[i].store(0, std::memory_order_relaxed);
    }
    ok_ = true;
    return true;
}

void llama_moe_strata::record_hit(uint32_t key) {
    assert(ok_);
    assert(key < n());
    hits_[key].fetch_add(1, std::memory_order_relaxed);
}

void llama_moe_strata::advance() {
    assert(ok_);
    const size_t n = counts_.size();
    for (size_t i = 0; i < n; ++i) {
        const uint32_t h = hits_[i].exchange(0, std::memory_order_relaxed);
        counts_[i] += (double) h;
    }
}

void llama_moe_strata::decay() {
    assert(ok_);
    const double factor = cfg_.decay_factor;
    for (double & c : counts_) {
        c *= factor;
    }
}

double llama_moe_strata::count_of(uint32_t key) const {
    assert(ok_);
    assert(key < n());
    return counts_[key];
}

const std::vector<double> & llama_moe_strata::counts() const {
    return counts_;
}

size_t llama_moe_strata::n() const {
    return counts_.size();
}