// Synthetic tests for the per-(layer, expert) usage score (plan section 1.2;
// no GPU). Verifies the init, the hit accumulation, the decay math, the factor
// precompute, the per-expert independence and a thread smoke test (the main
// thread records hits while the manager thread advances the scores).

#include "llama-moe-score.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>

static int g_checks = 0;
static int g_fail   = 0;

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

static void check_impl(bool ok, const char * what, int line) {
    g_checks += 1;
    if (!ok) {
        g_fail += 1;
        std::printf("FAIL %d %s\n", line, what);
    }
}

#define CHECK_EQ(a, b) do { \
    const auto va_ = (a); \
    const auto vb_ = (b); \
    if (!(va_ == vb_)) { \
        g_fail += 1; \
        std::printf("FAIL %d %s != %s\n", __LINE__, #a, #b); \
    } \
    g_checks += 1; \
} while (0)

// float comparison with a small absolute tolerance
static void check_near(float a, float b, const char * what, int line) {
    g_checks += 1;
    if (std::fabs(a - b) > 1e-3f) {
        g_fail += 1;
        std::printf("FAIL %d %s: %f != %f\n", line, what, (double) a, (double) b);
    }
}

int main() {
    // --- test 1: the init (valid and invalid configs) ---
    {
        llama_moe_score s;
        CHECK(!s.init({ 0, 8, 100.0 }));   // no layers
        CHECK(!s.init({ 4, 0, 100.0 }));   // no experts
        CHECK(!s.init({ 4, 8, 0.0 }));     // no window
        CHECK(s.init({ 4, 8, 100.0 }));
        CHECK(s.ok());
        CHECK_EQ(s.n(), (size_t) 32);
        CHECK_EQ(s.n_expert(), 8);
    }

    // --- test 2: the hit accumulation (the score moves only on advance) ---
    {
        llama_moe_score s;
        CHECK(s.init({ 2, 4, 100.0 }));
        for (int i = 0; i < 10; ++i) {
            s.record_hit(0);
        }
        // the hits are not yet folded: the score is still 0
        CHECK_EQ(s.score_of(0), 0.0f);
        // out-of-range keys are ignored (no crash)
        s.record_hit(1000);
        const double d = s.advance(10.0);
        CHECK(d > 0.90 && d < 0.91); // exp(-10/100) = exp(-0.1)
        check_near(s.score_of(0), 10.0f, "score after first advance", __LINE__);
        // a second advance with no new hits decays the score
        s.advance(10.0);
        check_near(s.score_of(0), 10.0f * (float) std::exp(-0.1), "decay with no hits", __LINE__);
    }

    // --- test 3: the decay math (score = score * decay + hits) ---
    {
        llama_moe_score s;
        CHECK(s.init({ 1, 2, 100.0 }));
        s.record_hit(0);
        s.record_hit(0);
        s.record_hit(1); // the other expert, one hit
        s.advance(100.0); // decay = exp(-1)
        check_near(s.score_of(0), 2.0f, "expert 0", __LINE__);
        check_near(s.score_of(1), 1.0f, "expert 1", __LINE__);
        // add one more hit to expert 0, advance again
        s.record_hit(0);
        s.advance(100.0);
        check_near(s.score_of(0), 2.0f * (float) std::exp(-1.0) + 1.0f, "expert 0 step 2", __LINE__);
        check_near(s.score_of(1), 1.0f * (float) std::exp(-1.0), "expert 1 step 2", __LINE__);
    }

    // --- test 4: the factor precompute and the no-decay cases ---
    {
        llama_moe_score s;
        CHECK(s.init({ 1, 2, 100.0 }));
        CHECK_EQ(s.advance(0.0), 1.0);  // dt <= 0: no decay
        const double d = s.advance(50.0);
        CHECK(std::fabs(d - std::exp(-0.5)) < 1e-9);
    }

    // --- test 5: the thread smoke test (main records, manager advances) ---
    {
        llama_moe_score s;
        CHECK(s.init({ 8, 16, 100.0 }));
        std::atomic<bool> stop{ false };
        std::thread rec([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                for (uint32_t k = 0; k < (uint32_t) s.n(); ++k) {
                    s.record_hit(k);
                }
            }
        });
        // the main thread advances while the recorder runs; the sleep gives the
        // recorder thread scheduling time (no crash under concurrent access)
        for (int i = 0; i < 50; ++i) {
            s.advance(0.5);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        stop.store(true, std::memory_order_relaxed);
        rec.join();
        // the recorder ran over the ~50 ms window: at least one expert got hits
        double total = 0.0;
        for (size_t k = 0; k < s.n(); ++k) {
            total += s.scores()[k];
        }
        CHECK(total > 0.0);
    }

    std::printf("test_score: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
