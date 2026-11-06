//
// test-fingerprint - exercises the model fingerprint (llama_model_fingerprint)
//
// for each model:
//   - two independent loads produce the same digest
//   - flipping a single byte of the sampled weight changes the digest
//   - restoring the byte restores the digest
//

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#define test_fseek _fseeki64
#else
#define test_fseek fseek
#endif

// load the model on the CPU only, so the test never touches the GPU
static llama_model * load_cpu_model(const char * path) {
    llama_model_params params = llama_model_default_params();

    ggml_backend_dev_t devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    params.devices = devs;

    return llama_model_load_from_file(path, params);
}

static bool fp_equal(const uint8_t * a, const uint8_t * b) {
    return std::memcmp(a, b, 32) == 0;
}

static bool fp_is_zero(const uint8_t * fp) {
    for (int i = 0; i < 32; ++i) {
        if (fp[i] != 0) {
            return false;
        }
    }
    return true;
}

static void fp_print(const char * prefix, const uint8_t * fp) {
    char buf[65];
    for (int i = 0; i < 32; ++i) {
        snprintf(buf + 2 * i, 3, "%02x", fp[i]);
    }
    printf("%s%s\n", prefix, buf);
}

// flip one byte of the file, restore it on demand, verify the restore
struct byte_flip {
    const char * path = nullptr;
    uint64_t offs = 0;
    uint8_t orig = 0;
    bool active = false;

    bool flip() {
        FILE * f = fopen(path, "r+b");
        if (f == nullptr) {
            return false;
        }
        if (test_fseek(f, (int64_t) offs, SEEK_SET) != 0 || fread(&orig, 1, 1, f) != 1) {
            fclose(f);
            return false;
        }
        const uint8_t flipped = orig ^ 0xFF;
        bool ok = test_fseek(f, (int64_t) offs, SEEK_SET) == 0 && fwrite(&flipped, 1, 1, f) == 1;
        fclose(f);
        active = ok;
        return ok;
    }

    bool restore() {
        if (!active) {
            return true;
        }
        bool ok = false;
        FILE * f = fopen(path, "r+b");
        if (f != nullptr) {
            ok = test_fseek(f, (int64_t) offs, SEEK_SET) == 0 && fwrite(&orig, 1, 1, f) == 1;
            fclose(f);
        }

        f = fopen(path, "rb");
        if (f != nullptr) {
            uint8_t check = 0;
            ok = ok && test_fseek(f, (int64_t) offs, SEEK_SET) == 0 && fread(&check, 1, 1, f) == 1 && check == orig;
            fclose(f);
        }
        return ok;
    }
};

// file offset of one byte inside the weight sample
// same selection rule as the fingerprint implementation: token_embd.weight, or the first tensor by name when absent
static bool find_sample_flip_offset(const char * path, uint64_t & flip_offs) {
    gguf_context * ctx = gguf_init_from_file(path, { false });
    if (ctx == nullptr) {
        return false;
    }

    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    int64_t idx = -1;
    if (n_tensors > 0) {
        for (int64_t i = 0; i < n_tensors; ++i) {
            if (strcmp(gguf_get_tensor_name(ctx, i), "token_embd.weight") == 0) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            for (int64_t i = 0; i < n_tensors; ++i) {
                const char * name = gguf_get_tensor_name(ctx, i);
                if (idx < 0 || strcmp(name, gguf_get_tensor_name(ctx, idx)) < 0) {
                    idx = i;
                }
            }
        }
    }

    bool ok = idx >= 0;
    if (ok) {
        flip_offs = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, idx) + 1;
    }
    gguf_free(ctx);
    return ok;
}

static bool test_model(const char * path) {
    printf("== %s\n", path);
    bool ok = true;

    uint8_t fp1[32] = {}, fp2[32] = {}, fp3[32] = {}, fp4[32] = {};

    {
        llama_model * model = load_cpu_model(path);
        if (model == nullptr) {
            printf("  FAIL: load 1\n");
            return false;
        }
        llama_model_fingerprint(model, fp1);
        llama_model_free(model);
    }
    if (fp_is_zero(fp1)) {
        printf("  SKIP: fingerprint is all zero\n");
        return true;
    }
    fp_print("  fp ", fp1);

    {
        llama_model * model = load_cpu_model(path);
        if (model == nullptr) {
            printf("  FAIL: load 2\n");
            return false;
        }
        llama_model_fingerprint(model, fp2);
        llama_model_free(model);
    }
    if (!fp_equal(fp1, fp2)) {
        printf("  FAIL: two loads of the same model give different fingerprints\n");
        ok = false;
    }

    uint64_t flip_offs = 0;
    if (!find_sample_flip_offset(path, flip_offs)) {
        printf("  SKIP: cannot locate the sampled tensor in the file\n");
        return ok;
    }

    byte_flip flip;
    flip.path = path;
    flip.offs = flip_offs;
    if (!flip.flip()) {
        printf("  SKIP: model file is not writable\n");
        return ok;
    }

    {
        llama_model * model = load_cpu_model(path);
        if (model == nullptr) {
            printf("  FAIL: load 3 (flipped byte)\n");
            flip.restore();
            return false;
        }
        llama_model_fingerprint(model, fp3);
        llama_model_free(model);
    }
    if (fp_equal(fp1, fp3)) {
        printf("  FAIL: flipping a byte of the sampled weight did not change the fingerprint\n");
        ok = false;
    }

    if (!flip.restore()) {
        printf("  FAIL: could not restore the flipped byte\n");
        return false;
    }

    {
        llama_model * model = load_cpu_model(path);
        if (model == nullptr) {
            printf("  FAIL: load 4\n");
            return false;
        }
        llama_model_fingerprint(model, fp4);
        llama_model_free(model);
    }
    if (!fp_equal(fp1, fp4)) {
        printf("  FAIL: fingerprint is not stable after restoring the byte\n");
        ok = false;
    }

    if (ok) {
        printf("  OK\n");
    }
    return ok;
}

int main(int argc, char * argv[]) {
    std::vector<std::string> models;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) {
            if (i + 1 < argc) {
                models.push_back(argv[++i]);
            }
        } else if (strcmp(argv[i], "--models") == 0) {
            if (i + 1 < argc) {
                const std::filesystem::path dir(argv[++i]);
                for (const auto & entry : std::filesystem::directory_iterator(dir)) {
                    if (entry.path().extension() == ".gguf") {
                        models.push_back(entry.path().string());
                    }
                }
            }
        } else {
            fprintf(stderr, "unknown argument '%s'\n", argv[i]);
            return EXIT_FAILURE;
        }
    }
    if (models.empty()) {
        fprintf(stderr, "no models given; use -m <path> or --models <dir>\n");
        return EXIT_FAILURE;
    }
    std::sort(models.begin(), models.end());

    llama_backend_init();

    bool all_ok = true;
    for (const auto & model : models) {
        if (!test_model(model.c_str())) {
            all_ok = false;
        }
    }

    llama_backend_free();

    if (!all_ok) {
        fprintf(stderr, "test-fingerprint: FAILED\n");
        return EXIT_FAILURE;
    }
    printf("test-fingerprint: all %zu model(s) passed\n", models.size());
    return EXIT_SUCCESS;
}
