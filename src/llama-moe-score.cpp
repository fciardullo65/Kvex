#include "llama-moe-score.h"

#include <cmath>

bool llama_moe_score::init(const config & cfg) {
    if (cfg.n_layer < 1 || cfg.n_expert < 1 || cfg.tau <= 0.0) {
        return false;
    }
    cfg_ = cfg;
    const size_t n = (size_t) cfg.n_layer * (size_t) cfg.n_expert;
    score_.assign(n, 0.0f);
    hits_.reset(new std::atomic<uint32_t>[n]);
    for (size_t i = 0; i < n; ++i) {
        hits_[i].store(0, std::memory_order_relaxed);
    }
    ok_ = true;
    return true;
}

void llama_moe_score::record_hit(uint32_t key) {
    if (!ok_ || key >= (uint32_t) score_.size()) {
        return;
    }
    hits_[key].fetch_add(1, std::memory_order_relaxed);
}

double llama_moe_score::advance(double dt) {
    if (!ok_) {
        return 1.0;
    }
    const double decay = (dt > 0.0) ? std::exp(-dt / cfg_.tau) : 1.0;
    for (size_t i = 0; i < score_.size(); ++i) {
        const uint32_t h = hits_[i].exchange(0, std::memory_order_relaxed);
        score_[i] = score_[i] * (float) decay + (float) h;
    }
    return decay;
}

float llama_moe_score::score_of(uint32_t key) const {
    if (key >= (uint32_t) score_.size()) {
        return 0.0f;
    }
    return score_[key];
}

void llama_moe_score::set_score(uint32_t key, float s) {
    if (key >= (uint32_t) score_.size()) {
        return;
    }
    score_[key] = s;
}

const std::vector<float> & llama_moe_score::scores() const {
    return score_;
}

size_t llama_moe_score::n() const {
    return score_.size();
}
