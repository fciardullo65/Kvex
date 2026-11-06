//
// test-kv-prefix-store - exercises the LKV1 KV prefix format
//
// for each model:
//   - the save/restore round trip is bit-exact: the state bytes and the logits are unchanged
//   - the tokens stored in the file match the prompt
//   - corrupted files are rejected: magic, version, size, crc32
//   - a file saved by one model is rejected by a different model
//

#include "kv-prefix-store.h"

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static const int N_PROMPT = 32;
static const int N_CTX    = 256;

// load the model on the CPU only, so the test never touches the GPU
static llama_model * load_cpu_model(const char * path) {
    llama_model_params params = llama_model_default_params();

    ggml_backend_dev_t devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    params.devices = devs;

    return llama_model_load_from_file(path, params);
}

// deterministic prompt, always inside the vocab of the model
static std::vector<llama_token> make_prompt(const llama_model * model) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<llama_token> tokens(N_PROMPT);
    for (int i = 0; i < N_PROMPT; ++i) {
        tokens[i] = (llama_token) ((7919 * (i + 1)) % n_vocab);
    }
    return tokens;
}

static std::string test_file_path(const char * model_path) {
    return "kv-prefix-store-test." + std::filesystem::path(model_path).stem().string() + ".lkv1";
}

static bool file_read_bytes(const char * path, std::vector<uint8_t> & out) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    out.clear();
    uint8_t chunk[65536];
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
        out.insert(out.end(), chunk, chunk + n);
    }
    const bool ok = feof(f);
    fclose(f);
    return ok;
}

static bool file_write_bytes(const char * path, const std::vector<uint8_t> & data) {
    FILE * f = fopen(path, "wb");
    if (f == nullptr) {
        return false;
    }
    const size_t n = data.empty() ? 0 : fwrite(data.data(), 1, data.size(), f);
    const bool ok = n == data.size() && fflush(f) == 0;
    fclose(f);
    return ok;
}

static bool logits_close(const float * a, const float * b, int32_t n) {
    const float tol = 1e-5f;
    float max_diff = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    }
    if (max_diff > tol) {
        printf("  max logit diff after restore: %g\n", (double) max_diff);
    }
    return max_diff <= tol;
}

static bool test_model(const char * path, const char * other_path) {
    printf("== %s\n", path);

    llama_model * model = load_cpu_model(path);
    if (model == nullptr) {
        printf("  FAIL: load 1\n");
        return false;
    }

    std::vector<llama_token> tokens = make_prompt(model);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = N_CTX;

    const std::string file_path = test_file_path(path);

    bool ok = true;

    // ctx 1: prefill the prompt, save the state, then decode one continuation token as the logits reference
    // the continuation is decoded in ctx 2 as well, at the same position, after the restore
    std::vector<float>     logits_ref;
    std::vector<uint8_t>   state_ref;

    {
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (ctx == nullptr) {
            printf("  FAIL: init ctx 1\n");
            llama_model_free(model);
            return false;
        }

        llama_batch batch = llama_batch_get_one(tokens.data(), (int32_t) tokens.size());
        if (llama_decode(ctx, batch) != 0) {
            printf("  FAIL: decode prefill\n");
            ok = false;
        }

        if (ok) {
            const size_t state_size = llama_state_seq_get_size(ctx, 0);
            state_ref.resize(state_size);
            if (llama_state_seq_get_data(ctx, state_ref.data(), state_ref.size(), 0) != state_size) {
                printf("  FAIL: get state\n");
                ok = false;
            }
        }

        if (ok) {
            FILE * f = fopen(file_path.c_str(), "wb");
            if (f == nullptr) {
                printf("  FAIL: open file for write\n");
                ok = false;
            } else {
                if (!kv_prefix_store_save(model, ctx, 0, tokens.data(), tokens.size(), f)) {
                    printf("  FAIL: save\n");
                    ok = false;
                }
                fclose(f);
            }
        }

        if (ok) {
            llama_token next = tokens[0];
            llama_batch batch2 = llama_batch_get_one(&next, 1);
            if (llama_decode(ctx, batch2) != 0) {
                printf("  FAIL: decode continuation\n");
                ok = false;
            } else {
                const float * logits = llama_get_logits_ith(ctx, -1);
                if (logits == nullptr) {
                    printf("  FAIL: no logits after decode\n");
                    ok = false;
                } else {
                    logits_ref.assign(logits, logits + n_vocab);
                }
            }
        }

        llama_free(ctx);
    }

    if (!ok) {
        llama_model_free(model);
        std::filesystem::remove(file_path);
        return false;
    }

    // ctx 2: fresh context, restore the file, compare the state bytes and the logits
    {
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (ctx == nullptr) {
            printf("  FAIL: init ctx 2\n");
            ok = false;
        } else {
            kv_prefix_data data;
            FILE * f = fopen(file_path.c_str(), "rb");
            if (f == nullptr) {
                printf("  FAIL: open file for read\n");
                ok = false;
            } else {
                const bool restored = kv_prefix_store_restore(model, ctx, 0, f, data);
                fclose(f);
                if (!restored) {
                    printf("  FAIL: restore\n");
                    ok = false;
                } else if (data.n_tokens != tokens.size() || data.tokens != tokens) {
                    printf("  FAIL: tokens in the file do not match the prompt\n");
                    ok = false;
                }
            }

            if (ok) {
                const size_t state_size = llama_state_seq_get_size(ctx, 0);
                if (state_size != state_ref.size()) {
                    printf("  FAIL: state size mismatch: %zu != %zu\n", state_size, state_ref.size());
                    ok = false;
                } else {
                    std::vector<uint8_t> state2(state_size);
                    if (llama_state_seq_get_data(ctx, state2.data(), state2.size(), 0) != state_size) {
                        printf("  FAIL: get state after restore\n");
                        ok = false;
                    } else if (std::memcmp(state2.data(), state_ref.data(), state_size) != 0) {
                        printf("  FAIL: state bytes differ after restore\n");
                        ok = false;
                    }
                }
            }

            if (ok) {
                llama_token next = tokens[0];
                llama_batch batch = llama_batch_get_one(&next, 1);
                if (llama_decode(ctx, batch) != 0) {
                    printf("  FAIL: decode after restore\n");
                    ok = false;
                } else {
                    const float * logits = llama_get_logits_ith(ctx, -1);
                    if (logits == nullptr || !logits_close(logits, logits_ref.data(), n_vocab)) {
                        printf("  FAIL: logits differ after restore\n");
                        ok = false;
                    }
                }
            }

            llama_free(ctx);
        }
    }

    // corrupted files must be rejected
    if (ok) {
        std::vector<uint8_t> buf;
        if (!file_read_bytes(file_path.c_str(), buf)) {
            printf("  FAIL: read saved file\n");
            ok = false;
        } else {
            const size_t state_off = 44 + 4 * tokens.size();
            const size_t state_size = buf.size() - state_off - 4;

            // the state payload starts after the blob prefix (magic + seq_id); skip the case when there is none
            const size_t state_flip = state_size > 8 ? state_off + 8 : state_off;

            struct case_t {
                const char * name;
                size_t       offs;
            };
            const case_t cases[] = {
                { "magic",   0 },
                { "version", 4 },
                { "tokens",  44 },
                { "state",   state_flip },
            };

            const std::string corrupt_path = file_path + ".corrupt";

            for (const case_t & c : cases) {
                if (c.offs >= buf.size()) {
                    printf("  FAIL: corrupt %s: offset out of range\n", c.name);
                    ok = false;
                    continue;
                }
                std::vector<uint8_t> bad = buf;
                bad[c.offs] ^= 0xFF;
                if (!file_write_bytes(corrupt_path.c_str(), bad)) {
                    printf("  FAIL: write corrupted %s file\n", c.name);
                    ok = false;
                    continue;
                }
                FILE * f = fopen(corrupt_path.c_str(), "rb");
                if (f == nullptr) {
                    printf("  FAIL: open corrupted %s file\n", c.name);
                    ok = false;
                    continue;
                }
                kv_prefix_data data;
                if (kv_prefix_store_load(model, f, data)) {
                    printf("  FAIL: corrupted %s was accepted\n", c.name);
                    ok = false;
                }
                fclose(f);
            }

            // truncated file
            {
                std::vector<uint8_t> bad(buf.begin(), buf.end() - 10);
                if (!file_write_bytes(corrupt_path.c_str(), bad)) {
                    printf("  FAIL: write truncated file\n");
                    ok = false;
                } else {
                    FILE * f = fopen(corrupt_path.c_str(), "rb");
                    if (f == nullptr) {
                        printf("  FAIL: open truncated file\n");
                        ok = false;
                    } else {
                        kv_prefix_data data;
                        if (kv_prefix_store_load(model, f, data)) {
                            printf("  FAIL: truncated file was accepted\n");
                            ok = false;
                        }
                        fclose(f);
                    }
                }
            }

            std::filesystem::remove(corrupt_path);
        }
    }

    // a file saved by this model must be rejected by a different model (fingerprint check)
    if (other_path != nullptr && std::string(other_path) != path) {
        llama_model * other = load_cpu_model(other_path);
        if (other == nullptr) {
            printf("  SKIP: cannot load the other model for the fingerprint mismatch check\n");
        } else {
            FILE * f = fopen(file_path.c_str(), "rb");
            if (f == nullptr) {
                printf("  FAIL: open file for read (cross-model)\n");
                ok = false;
            } else {
                kv_prefix_data data;
                if (kv_prefix_store_load(other, f, data)) {
                    printf("  FAIL: a different model accepted the file\n");
                    ok = false;
                }
                fclose(f);
            }
            llama_model_free(other);
        }
    }

    if (ok) {
        printf("  OK\n");
    }

    std::filesystem::remove(file_path);
    llama_model_free(model);
    return ok;
}

//
// kv_prefix_store (directory-backed) checks:
//   - save creates the model directory, one file per distinct prompt, existing files are kept
//   - restore_prefix picks the longest matching prefix and restores it bit-exact
//   - a request that diverges from the stored prefixes, or a min_len at the stored length, yields no restore
//   - a store of one model is not matched by a different model
//
static bool test_store(const char * path, const char * other_path) {
    printf("== store: %s\n", path);

    llama_model * model = load_cpu_model(path);
    if (model == nullptr) {
        printf("  FAIL: store load\n");
        return false;
    }

    std::vector<llama_token> tokens = make_prompt(model);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = N_CTX;

    const std::string root_dir = "kv-prefix-store-test-dir." + std::filesystem::path(path).stem().string();

    bool ok = true;

    // reference: prefill the prompt, capture the state and the continuation logits
    std::vector<uint8_t> state_ref;
    std::vector<float>   logits_ref;

    {
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (ctx == nullptr) {
            printf("  FAIL: store init ctx\n");
            ok = false;
        } else {
            llama_batch batch = llama_batch_get_one(tokens.data(), (int32_t) tokens.size());
            if (llama_decode(ctx, batch) != 0) {
                printf("  FAIL: store decode prefill\n");
                ok = false;
            } else {
                const size_t state_size = llama_state_seq_get_size(ctx, 0);
                state_ref.resize(state_size);
                if (llama_state_seq_get_data(ctx, state_ref.data(), state_ref.size(), 0) != state_size) {
                    printf("  FAIL: store get state\n");
                    ok = false;
                }
            }

            if (ok) {
                llama_token next = tokens[0];
                llama_batch batch2 = llama_batch_get_one(&next, 1);
                if (llama_decode(ctx, batch2) != 0) {
                    printf("  FAIL: store decode continuation\n");
                    ok = false;
                } else {
                    const float * logits = llama_get_logits_ith(ctx, -1);
                    if (logits == nullptr) {
                        printf("  FAIL: store no logits\n");
                        ok = false;
                    } else {
                        logits_ref.assign(logits, logits + n_vocab);
                    }
                }
            }

            llama_free(ctx);
        }
    }

    // save the full prompt and a shorter prefix through the store
    {
        kv_prefix_store store(model, root_dir);
        if (!store.init()) {
            printf("  FAIL: store init\n");
            ok = false;
        }

        llama_context * ctx = llama_init_from_model(model, cparams);
        if (ok && ctx != nullptr) {
            llama_batch batch = llama_batch_get_one(tokens.data(), (int32_t) tokens.size());
            if (llama_decode(ctx, batch) != 0) {
                printf("  FAIL: store decode prefill\n");
                ok = false;
            } else if (!store.save(ctx, 0, tokens.data(), tokens.size())) {
                printf("  FAIL: store save\n");
                ok = false;
            }
            // saving the same prompt again must keep the existing file
            if (ok && !store.save(ctx, 0, tokens.data(), tokens.size())) {
                printf("  FAIL: store save again\n");
                ok = false;
            }
            llama_free(ctx);
        }

        llama_context * ctx2 = llama_init_from_model(model, cparams);
        if (ok && ctx2 != nullptr) {
            const int n_half = N_PROMPT / 2;
            llama_batch batch = llama_batch_get_one(tokens.data(), n_half);
            if (llama_decode(ctx2, batch) != 0) {
                printf("  FAIL: store decode prefill half\n");
                ok = false;
            } else if (!store.save(ctx2, 0, tokens.data(), (size_t) n_half)) {
                printf("  FAIL: store save half\n");
                ok = false;
            }
            llama_free(ctx2);
        }

        // two distinct prompts, two files
        if (ok) {
            size_t n_files = 0;
            for (const auto & entry : std::filesystem::directory_iterator(store.path())) {
                if (entry.is_regular_file()) {
                    n_files++;
                }
            }
            if (n_files != 2) {
                printf("  FAIL: store file count %zu != 2\n", n_files);
                ok = false;
            }
        }
    }

    // restore into a fresh context: the request is the prompt plus one extra token
    {
        kv_prefix_store store(model, root_dir);

        std::vector<llama_token> request = tokens;
        request.push_back(tokens[0]);

        llama_context * ctx = llama_init_from_model(model, cparams);
        if (ok && ctx == nullptr) {
            printf("  FAIL: store restore ctx\n");
            ok = false;
        } else if (ok) {
            std::vector<llama_token> prefix;
            if (!store.restore_prefix(ctx, 0, request.data(), request.size(), 0, (size_t) N_CTX, prefix)) {
                printf("  FAIL: store restore\n");
                ok = false;
            } else if (prefix != tokens) {
                printf("  FAIL: store restored the wrong prefix (%zu != %zu)\n", prefix.size(), tokens.size());
                ok = false;
            } else {
                const size_t state_size = llama_state_seq_get_size(ctx, 0);
                if (state_size != state_ref.size()) {
                    printf("  FAIL: store state size mismatch: %zu != %zu\n", state_size, state_ref.size());
                    ok = false;
                } else {
                    std::vector<uint8_t> state2(state_size);
                    if (llama_state_seq_get_data(ctx, state2.data(), state2.size(), 0) != state_size) {
                        printf("  FAIL: store get state after restore\n");
                        ok = false;
                    } else if (std::memcmp(state2.data(), state_ref.data(), state_size) != 0) {
                        printf("  FAIL: store state bytes differ after restore\n");
                        ok = false;
                    }
                }
            }

            if (ok) {
                llama_token next = tokens[0];
                llama_batch batch = llama_batch_get_one(&next, 1);
                if (llama_decode(ctx, batch) != 0) {
                    printf("  FAIL: store decode after restore\n");
                    ok = false;
                } else {
                    const float * logits = llama_get_logits_ith(ctx, -1);
                    if (logits == nullptr || !logits_close(logits, logits_ref.data(), n_vocab)) {
                        printf("  FAIL: store logits differ after restore\n");
                        ok = false;
                    }
                }
            }

            // a request that diverges from the stored prefixes must not restore
            if (ok) {
                llama_free(ctx);
                ctx = llama_init_from_model(model, cparams);
            }
            if (ok && ctx != nullptr) {
                std::vector<llama_token> bad = request;
                bad[0] = tokens[1];
                std::vector<llama_token> prefix;
                if (store.restore_prefix(ctx, 0, bad.data(), bad.size(), 0, (size_t) N_CTX, prefix)) {
                    printf("  FAIL: store restored a non-matching prefix\n");
                    ok = false;
                }

                // a min_len at the stored length must not restore
                prefix.clear();
                if (store.restore_prefix(ctx, 0, request.data(), request.size(), tokens.size(), (size_t) N_CTX, prefix)) {
                    printf("  FAIL: store restored despite min_len\n");
                    ok = false;
                }
                llama_free(ctx);
            }
        }
    }

    // a store of this model must not match a different model
    if (other_path != nullptr && std::string(other_path) != path) {
        llama_model * other = load_cpu_model(other_path);
        if (other == nullptr) {
            printf("  SKIP: cannot load the other model for the store check\n");
        } else {
            kv_prefix_store store(other, root_dir);

            llama_context * ctx = llama_init_from_model(other, cparams);
            if (ctx == nullptr) {
                printf("  FAIL: store other ctx\n");
                ok = false;
            } else {
                std::vector<llama_token> prefix;
                if (store.restore_prefix(ctx, 0, tokens.data(), tokens.size(), 0, (size_t) N_CTX, prefix)) {
                    printf("  FAIL: a different model matched the store\n");
                    ok = false;
                }
                llama_free(ctx);
            }
            llama_model_free(other);
        }
    }

    if (ok) {
        printf("  OK\n");
    }

    std::error_code ec;
    std::filesystem::remove_all(root_dir, ec);
    llama_model_free(model);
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
    for (size_t i = 0; i < models.size(); ++i) {
        const char * other = models.size() > 1 ? models[(i + 1) % models.size()].c_str() : nullptr;
        if (!test_model(models[i].c_str(), other)) {
            all_ok = false;
        }
        if (!test_store(models[i].c_str(), other)) {
            all_ok = false;
        }
    }

    llama_backend_free();

    if (!all_ok) {
        fprintf(stderr, "test-kv-prefix-store: FAILED\n");
        return EXIT_FAILURE;
    }
    printf("test-kv-prefix-store: all %zu model(s) passed\n", models.size());
    return EXIT_SUCCESS;
}
