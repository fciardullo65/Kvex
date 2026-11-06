#include "kv-prefix-store.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#define lkv1_seek _fseeki64
#define lkv1_tell _ftelli64
#else
#define lkv1_seek fseeko
#define lkv1_tell ftello
#endif

namespace {

const char     lkv1_magic[4] = { 'L', 'K', 'V', '1' };
const uint32_t lkv1_version  = 1;

// [magic 4][version 4][fingerprint 32][n_tokens 4]
const size_t lkv1_hdr_size  = 44;
const size_t lkv1_state_min = 8; // the state blob always starts with a magic and a seq_id
const size_t lkv1_crc_size  = 4;

// IEEE 802.3 crc32 (the same polynomial as zlib)
struct lkv1_crc32 {
    uint32_t table[256] = {};
    uint32_t crc        = 0;
    bool     ready      = false;

    void begin() {
        if (!ready) {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                }
                table[i] = c;
            }
            ready = true;
        }
        crc = 0xFFFFFFFFu;
    }

    void update(const uint8_t * data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        }
    }

    uint32_t end() const {
        return crc ^ 0xFFFFFFFFu;
    }
};

uint32_t lkv1_crc32_buf(const uint8_t * data, size_t len) {
    lkv1_crc32 c;
    c.begin();
    c.update(data, len);
    return c.end();
}

std::string lkv1_fingerprint_hex(const uint8_t * fp) {
    static const char * hex = "0123456789abcdef";

    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; ++i) {
        s.push_back(hex[fp[i] >> 4]);
        s.push_back(hex[fp[i] & 0xF]);
    }

    return s;
}

// file name derived from the cached prompt: <n_tokens>-<crc32 of the token bytes>.lkv1
std::string lkv1_file_name(const llama_token * tokens, size_t n_tokens) {
    char buf[48];
    snprintf(buf, sizeof(buf), "%zu-%08x.lkv1", n_tokens,
             lkv1_crc32_buf((const uint8_t *) tokens, sizeof(llama_token) * n_tokens));
    return buf;
}

// read and check the file header against the model fingerprint; on success n_tokens is set
bool lkv1_check_header(const uint8_t * fingerprint, FILE * f, uint64_t & n_tokens) {
    uint8_t hdr[lkv1_hdr_size];
    if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        return false;
    }
    if (std::memcmp(hdr, lkv1_magic, sizeof(lkv1_magic)) != 0) {
        return false;
    }

    uint32_t version;
    std::memcpy(&version, hdr + 4, sizeof(version));
    if (version != lkv1_version) {
        return false;
    }

    if (std::memcmp(hdr + 8, fingerprint, 32) != 0) {
        return false;
    }

    uint32_t n_tok;
    std::memcpy(&n_tok, hdr + 40, sizeof(n_tok));
    n_tokens = n_tok;

    return true;
}

} // namespace

bool kv_prefix_store_save(const llama_model * model, llama_context * ctx, llama_seq_id seq_id,
        const llama_token * tokens, size_t n_tokens, FILE * f) {
    if (n_tokens > (size_t) UINT32_MAX) {
        return false;
    }

    const size_t state_size = llama_state_seq_get_size(ctx, seq_id);
    if (state_size == 0) {
        return false;
    }

    std::vector<uint8_t> state(state_size);
    if (llama_state_seq_get_data(ctx, state.data(), state.size(), seq_id) != state_size) {
        return false;
    }

    uint8_t fingerprint[32];
    llama_model_fingerprint(model, fingerprint);

    lkv1_crc32 crc;
    crc.begin();

    bool ok = true;
    const auto write = [&](const void * data, size_t size) {
        if (!ok || size == 0) {
            return;
        }
        crc.update((const uint8_t *) data, size);
        ok = fwrite(data, 1, size, f) == size;
    };

    write(lkv1_magic, sizeof(lkv1_magic));
    const uint32_t version = lkv1_version;
    write(&version, sizeof(version));
    write(fingerprint, sizeof(fingerprint));
    const uint32_t n_tok = (uint32_t) n_tokens;
    write(&n_tok, sizeof(n_tok));
    write(tokens, sizeof(llama_token) * n_tokens);
    write(state.data(), state.size());

    if (ok) {
        const uint32_t crc_val = crc.end();
        ok = fwrite(&crc_val, sizeof(crc_val), 1, f) == 1 && fflush(f) == 0;
    }

    return ok;
}

bool kv_prefix_store_load(const llama_model * model, FILE * f, kv_prefix_data & data) {
    if (lkv1_seek(f, 0, SEEK_END) != 0) {
        return false;
    }
    const auto size_end = lkv1_tell(f);
    if (size_end < 0) {
        return false;
    }
    const size_t size = (size_t) size_end;

    if (size < lkv1_hdr_size + lkv1_state_min + lkv1_crc_size) {
        return false;
    }

    rewind(f);

    std::vector<uint8_t> buf(size);
    if (fread(buf.data(), 1, size, f) != size) {
        return false;
    }

    const uint8_t * p = buf.data();

    auto rd_u32 = [&](size_t off) -> uint32_t {
        uint32_t v;
        std::memcpy(&v, p + off, sizeof(v));
        return v;
    };

    if (std::memcmp(p, lkv1_magic, sizeof(lkv1_magic)) != 0 || rd_u32(4) != lkv1_version) {
        return false;
    }

    const uint64_t n_tok     = rd_u32(40);
    const uint64_t state_off = lkv1_hdr_size + sizeof(llama_token) * n_tok;
    if (state_off + lkv1_state_min + lkv1_crc_size > size) {
        return false;
    }

    // the state size is implicit: everything between the tokens and the trailing crc
    const size_t state_size = size - (size_t) state_off - lkv1_crc_size;

    // check the model binding before the crc, so a valid file of a different model is rejected cheaply
    uint8_t fingerprint[32];
    llama_model_fingerprint(model, fingerprint);
    if (std::memcmp(p + 8, fingerprint, sizeof(fingerprint)) != 0) {
        return false;
    }

    if (lkv1_crc32_buf(buf.data(), size - lkv1_crc_size) != rd_u32(size - lkv1_crc_size)) {
        return false;
    }

    std::memcpy(data.fingerprint, p + 8, sizeof(data.fingerprint));
    data.n_tokens = (uint32_t) n_tok;
    data.tokens.resize(n_tok);
    if (n_tok > 0) {
        std::memcpy(data.tokens.data(), p + lkv1_hdr_size, sizeof(llama_token) * n_tok);
    }
    data.state.assign(p + (size_t) state_off, p + (size_t) state_off + state_size);

    return true;
}

bool kv_prefix_store_restore(const llama_model * model, llama_context * ctx, llama_seq_id seq_id,
        FILE * f, kv_prefix_data & data) {
    if (!kv_prefix_store_load(model, f, data)) {
        return false;
    }

    return llama_state_seq_set_data(ctx, data.state.data(), data.state.size(), seq_id) > 0;
}

kv_prefix_store::kv_prefix_store(const llama_model * model, const std::string & root_dir) : model(model) {
    llama_model_fingerprint(model, fingerprint);
    dir = root_dir + "/" + lkv1_fingerprint_hex(fingerprint);
}

bool kv_prefix_store::init() {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return !ec;
}

bool kv_prefix_store::save(llama_context * ctx, llama_seq_id seq_id, const llama_token * tokens, size_t n_tokens) {
    if (n_tokens == 0 || n_tokens > (size_t) UINT32_MAX) {
        return false;
    }

    const std::string path = dir + "/" + lkv1_file_name(tokens, n_tokens);

    // the state of a given prompt is stable, an existing file is kept as is
    if (std::filesystem::exists(path)) {
        return true;
    }

    FILE * f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }

    const bool ok = kv_prefix_store_save(model, ctx, seq_id, tokens, n_tokens, f);
    fclose(f);

    if (!ok) {
        std::filesystem::remove(path); // do not leave a partial file
    }

    return ok;
}

bool kv_prefix_store::restore_prefix(llama_context * ctx, llama_seq_id seq_id,
        const llama_token * tokens, size_t n_tokens, size_t min_len, size_t max_len,
        std::vector<llama_token> & out_tokens) {
    if (n_tokens <= min_len || max_len < min_len) {
        return false;
    }

    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) {
        return false;
    }

    // scan the store for the longest cached prefix of the request
    std::string best_path;
    uint64_t best_len = 0;

    std::vector<llama_token> candidate;
    try {
        for (const auto & entry : std::filesystem::directory_iterator(dir)) {
            if (!entry.is_regular_file()) {
                continue;
            }

            const std::string name = entry.path().filename().string();
            if (name.size() < 5 || name.compare(name.size() - 5, 5, ".lkv1") != 0) {
                continue;
            }

            const std::string file_path = entry.path().string();
            FILE * f = fopen(file_path.c_str(), "rb");
            if (f == nullptr) {
                continue;
            }

            uint64_t n_stored = 0;
            if (lkv1_check_header(fingerprint, f, n_stored)
                    && n_stored > min_len && n_stored <= n_tokens && n_stored <= max_len) {
                candidate.resize(n_stored);
                if (fread(candidate.data(), sizeof(llama_token), n_stored, f) == n_stored
                        && std::equal(candidate.begin(), candidate.end(), tokens)) {
                    if (n_stored > best_len) {
                        best_path = entry.path().string();
                        best_len = n_stored;
                    }
                }
            }
            fclose(f);
        }
    } catch (const std::exception &) {
        return false;
    }

    if (best_path.empty()) {
        return false;
    }

    // restore the best match
    FILE * f = fopen(best_path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }

    kv_prefix_data data;
    const bool ok = kv_prefix_store_restore(model, ctx, seq_id, f, data);
    fclose(f);

    if (!ok) {
        return false;
    }

    out_tokens = std::move(data.tokens);

    return true;
}
