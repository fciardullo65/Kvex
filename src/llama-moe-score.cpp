#include "llama-moe-score.h"

#include <cmath>
#include <chrono>

bool llama_moe_score::init(const config & cfg) {
    if (cfg.n_layer < 1 || cfg.n_expert < 1 || cfg.tau <= 0.0) {
        return false;
    }
    cfg_ = cfg;
    const size_t n = (size_t) cfg.n_layer * (size_t) cfg.n_expert;
    score_.assign(n, 0.0f);
    snap_.assign(n, 0.0f);
    hits_.reset(new std::atomic<uint32_t>[n]);
    last_access_.reset(new std::atomic<uint64_t>[n]);
    const uint64_t now_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    for (size_t i = 0; i < n; ++i) {
        hits_[i].store(0, std::memory_order_relaxed);
        last_access_[i].store(now_ns, std::memory_order_relaxed);
    }
    ok_ = true;
    return true;
}

void llama_moe_score::record_hit(uint32_t key) {
    if (!ok_ || key >= (uint32_t) score_.size()) {
        return;
    }
    hits_[key].fetch_add(1, std::memory_order_relaxed);
    const uint64_t now_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    last_access_[key].store(now_ns, std::memory_order_relaxed);
}

double llama_moe_score::advance(double dt) {
    if (!ok_) {
        return 1.0;
    }
    const double decay = (dt > 0.0) ? std::exp(-dt / cfg_.tau) : 1.0;
    const bool recency_on = cfg_.recency_weight > 0.0 && cfg_.recency_tau > 0.0;
    const uint64_t now_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    for (size_t i = 0; i < score_.size(); ++i) {
        const uint32_t h = hits_[i].exchange(0, std::memory_order_relaxed);
        score_[i] = score_[i] * (float) decay + (float) h;
        float s = score_[i];
        if (recency_on) {
            const uint64_t last_ns = last_access_[i].load(std::memory_order_relaxed);
            const double dt_seconds = (double)(now_ns - last_ns) / 1e9;
            s *= (float)(1.0 + cfg_.recency_weight * std::exp(-dt_seconds / cfg_.recency_tau));
        }
        snap_[i] = s;
    }
    return decay;
}

float llama_moe_score::score_of(uint32_t key) const {
    if (key >= (uint32_t) snap_.size()) {
        return 0.0f;
    }
    return snap_[key];
}

void llama_moe_score::set_score(uint32_t key, float s) {
    if (key >= (uint32_t) score_.size()) {
        return;
    }
    score_[key] = s;
    snap_[key] = s;
}

const std::vector<float> & llama_moe_score::scores() const {
    return score_;
}

size_t llama_moe_score::n() const {
    return score_.size();
}
