#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// on-disk format of a cached KV prefix (LKV1), all integers little-endian:
//
//   [magic "LKV1"][version u32][fingerprint 32][n_tokens u32][tokens i32 x n][state blob][crc32]
//
// the fingerprint is the model identity digest (llama_model_fingerprint) and binds the cache to the model
// the state blob is the opaque output of llama_state_seq_get_data of the cached sequence, its size is implicit
// the crc32 (IEEE) covers all the bytes before it

struct kv_prefix_data {
    uint8_t fingerprint[32] = {};

    uint32_t n_tokens = 0;
    std::vector<llama_token> tokens;

    std::vector<uint8_t> state;
};

// write the state of seq_id of ctx into an LKV1 file bound to the identity of model
bool kv_prefix_store_save(const llama_model * model, llama_context * ctx, llama_seq_id seq_id,
        const llama_token * tokens, size_t n_tokens, FILE * f);

// parse and validate an LKV1 file without touching a context
// rejects bad magic, version, size, crc32, and a fingerprint that does not match model
bool kv_prefix_store_load(const llama_model * model, FILE * f, kv_prefix_data & data);

// parse, validate and restore the cached state into seq_id of ctx
bool kv_prefix_store_restore(const llama_model * model, llama_context * ctx, llama_seq_id seq_id,
        FILE * f, kv_prefix_data & data);

// directory-backed store of cached prefixes
// the files live in <root>/<fingerprint hex>/ and are named after the cached prompt
struct kv_prefix_store {
    kv_prefix_store(const llama_model * model, const std::string & root_dir);

    // create the store directory; on failure the store must not be used
    bool init();

    const std::string & path() const {
        return dir;
    }

    // persist the current state of seq_id of ctx, bound to the prompt tokens
    // an existing file for the same prompt is kept as is
    bool save(llama_context * ctx, llama_seq_id seq_id, const llama_token * tokens, size_t n_tokens);

    // find the longest cached prefix of tokens, strictly longer than min_len and not
    // longer than max_len, restore its state into seq_id of ctx and return it in out_tokens
    bool restore_prefix(llama_context * ctx, llama_seq_id seq_id,
            const llama_token * tokens, size_t n_tokens, size_t min_len, size_t max_len,
            std::vector<llama_token> & out_tokens);

private:
    const llama_model * model;
    uint8_t fingerprint[32] = {};
    std::string dir;
};
