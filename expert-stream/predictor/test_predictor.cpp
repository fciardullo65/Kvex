// test_predictor: equivalence of llama_moe_predictor against the PyTorch
// reference rows (the same checks as step1/head184_replay, but through the
// production class). CPU-only. Run from any dir; paths default to step1.

#include "llama-moe-predictor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using llm = llama_moe_predictor;

static int g_checks = 0;
static int g_fail = 0;

#define CHECK(cond, ...) do { \
    g_checks += 1; \
    if (!(cond)) { \
        g_fail += 1; \
        std::printf("FAIL: "); \
        std::printf(__VA_ARGS__); \
        std::printf("\n"); \
    } \
} while (0)

static bool read_file(const char * path, void * dst, size_t size) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "failed to open %s\n", path);
        return false;
    }
    const size_t n = fread(dst, 1, size, f);
    fclose(f);
    if (n != size) {
        std::fprintf(stderr, "short read on %s: %zu of %zu\n", path, n, size);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string model = "D:/AI/llama.cpp/expert-stream/step1/head184.gguf";
    std::string ref = "D:/AI/llama.cpp/expert-stream/step1/reference";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model = argv[++i];
        } else if (a == "--ref" && i + 1 < argc) {
            ref = argv[++i];
        }
    }

    constexpr int N_REF = 256;
    std::vector<float> in_taps((size_t) N_REF * llm::n_taps * llm::dim_tap);
    std::vector<float> in_stats((size_t) N_REF * llm::nstats);
    std::vector<int32_t> in_ids((size_t) N_REF * 2);
    std::vector<float> ref_logits((size_t) N_REF * llm::gamma * llm::nkeys);
    std::vector<int16_t> ref_top24((size_t) N_REF * llm::n_layer * llm::topk);
    std::vector<float> ref_scores((size_t) N_REF * llm::n_layer * llm::topk);

    std::string p;
    p = ref + "/in_taps.bin";
    if (!read_file(p.c_str(), in_taps.data(), in_taps.size() * sizeof(float))) return 1;
    p = ref + "/in_stats.bin";
    if (!read_file(p.c_str(), in_stats.data(), in_stats.size() * sizeof(float))) return 1;
    p = ref + "/in_ids.bin";
    if (!read_file(p.c_str(), in_ids.data(), in_ids.size() * sizeof(int32_t))) return 1;
    p = ref + "/ref_logits.bin";
    if (!read_file(p.c_str(), ref_logits.data(), ref_logits.size() * sizeof(float))) return 1;
    p = ref + "/ref_top24.bin";
    if (!read_file(p.c_str(), ref_top24.data(), ref_top24.size() * sizeof(int16_t))) return 1;
    p = ref + "/ref_top24_scores.bin";
    if (!read_file(p.c_str(), ref_scores.data(), ref_scores.size() * sizeof(float))) return 1;

    llm pred;
    CHECK(pred.init(model), "init failed on %s", model.c_str());
    if (!pred.ok()) {
        std::printf("test_predictor: %d checks, %d failures\n", g_checks, g_fail);
        return 1;
    }

    // the graph is static: one init, N_REF forwards
    double max_abs = 0.0;
    int min_set_ok = 1 << 30;
    int min_exact = 1 << 30;
    double max_score_diff = 0.0;
    std::vector<float> out((size_t) llm::gamma * llm::nkeys);

    for (int r = 0; r < N_REF; ++r) {
        CHECK(pred.predict(in_taps.data() + (size_t) r * llm::n_taps * llm::dim_tap,
                           in_stats.data() + (size_t) r * llm::nstats,
                           in_ids[(size_t) r * 2 + 0], in_ids[(size_t) r * 2 + 1],
                           out.data()),
              "row %d: predict failed", r);
        if (!pred.ok()) break;

        for (int pg = 0; pg < llm::gamma; ++pg) {
            for (int key = 0; key < llm::nkeys; ++key) {
                const double d = std::fabs((double) out[key + (size_t) pg * llm::nkeys] -
                                           ref_logits[(size_t) r * llm::gamma * llm::nkeys + (size_t) pg * llm::nkeys + key]);
                max_abs = std::max(max_abs, d);
            }
        }
        CHECK(max_abs < 1e-3, "row %d: logit max abs %.6g > 1e-3", r, max_abs);

        const float * m0 = out.data(); // position 0
        int set_ok = 0;
        int exact = 0;
        for (int l = 0; l < llm::n_layer; ++l) {
            int32_t idx[llm::topk];
            llm::topk_of(m0 + (size_t) l * llm::n_expert, llm::topk, idx);
            for (int j = 0; j < llm::topk; ++j) {
                const int e = ref_top24[(size_t) (r * llm::n_layer + l) * llm::topk + j];
                if (idx[j] == e) exact += 1;
                const double d = std::fabs((double) m0[(size_t) l * llm::n_expert + e] -
                                           ref_scores[(size_t) (r * llm::n_layer + l) * llm::topk + j]);
                max_score_diff = std::max(max_score_diff, d);
            }
            std::vector<int> a(idx, idx + llm::topk);
            std::vector<int> b(ref_top24.data() + (size_t) (r * llm::n_layer + l) * llm::topk,
                               ref_top24.data() + (size_t) (r * llm::n_layer + l) * llm::topk + llm::topk);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a == b) set_ok += 1;
        }
        min_set_ok = std::min(min_set_ok, set_ok);
        min_exact = std::min(min_exact, exact);
        CHECK(set_ok == llm::n_layer, "row %d: top-24 full-set layers %d/%d", r, set_ok, llm::n_layer);
    }

    std::printf("logit max abs diff: %.6g\n", max_abs);
    std::printf("min full-set layers per row: %d/%d\n", min_set_ok, llm::n_layer);
    std::printf("min exact top-24 per row: %d/%d\n", min_exact, llm::n_layer * llm::topk);
    std::printf("max score diff at ref indices: %.6g\n", max_score_diff);

    pred.deinit();
    std::printf("test_predictor: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 2;
}