// Step 0 harness: deterministic full-logits dump on a fixed prompt.
//
// Two input modes:
//   greedy  - prefill the prompt, then generate n_gen tokens with argmax
//             (temp 0, no penalties); records the decoded token sequence.
//   teacher - prefill the prompt, then feed the token sequence read from
//             --tokens-file as the decode input (teacher forcing).
//
// After every decode step the full logits vector (n_vocab f32) of the
// current position is dumped. Position i is the logits available after
// the prefill plus i decodes, i.e. the logits that predict token i.
// Positions dumped: 0..n_gen (n_gen + 1 positions).
//
// Outputs (in --logits-out):
//   pos_<i:05d>.bin   n_vocab f32 logits of position i
//   tokens.bin        int32 token sequence (n_gen tokens)
//   manifest.json     config, timings, per-position and overall SHA256
//
// This tool is a step 0 deliverable (section 19). It links against the
// pre-built shared llama.cpp; no production code is modified.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#   define WIN32_LEAN_AND_MEAN
#   include <direct.h>
#   define mkdir _mkdir
#else
#   include <sys/stat.h>
#   include <sys/types.h>
#endif

//
// SHA-256 (FIPS 180-4), self-contained
//

struct sha256 {
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    uint8_t  buf[64];
    size_t   buf_len   = 0;
    uint64_t total_len = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32 - n));
    }

    static constexpr uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
    };

    void process_block(const uint8_t * p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) |
                   (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total_len += len;
        while (len > 0) {
            const size_t n = std::min(len, size_t(64) - buf_len);
            std::memcpy(buf + buf_len, data, n);
            buf_len += n;
            data += n;
            len -= n;
            if (buf_len == 64) {
                process_block(buf);
                buf_len = 0;
            }
        }
    }

    std::string hex() {
        const uint64_t bit_len = total_len * 8;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len != 56) {
            update(&zero, 1);
        }
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) {
            lenb[i] = uint8_t(bit_len >> (56 - 8 * i));
        }
        update(lenb, 8);

        char out[65] = { 0 };
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + i * 8, 9, "%02x%02x%02x%02x",
                          (h[i] >> 24) & 0xff, (h[i] >> 16) & 0xff, (h[i] >> 8) & 0xff, h[i] & 0xff);
        }
        return std::string(out);
    }
};

static std::string sha256_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return "";
    }
    sha256 s;
    char buf[65536];
    while (f) {
        f.read(buf, sizeof(buf));
        const size_t n = (size_t) f.gcount();
        if (n == 0) {
            break;
        }
        s.update((const uint8_t *) buf, n);
    }
    return s.hex();
}

static void sha256_self_test() {
    // reference vectors (FIPS 180-4 style, cross-checked against hashlib)
    struct { const char * name; const char * msg; size_t len; const char * ref; } tests[] = {
        { "empty",    "", 0,
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
        { "abc",      "abc", 3,
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" },
        { "56bytes",  "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56,
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" },
    };
    for (const auto & t : tests) {
        sha256 s;
        s.update((const uint8_t *) t.msg, t.len);
        if (s.hex() != t.ref) {
            std::fprintf(stderr, "logits_dump: SHA256 self-test failed (%s)\n", t.name);
            std::exit(2);
        }
    }
    // 1M x 'a', multi-block
    {
        sha256 s;
        uint8_t buf[8192];
        std::memset(buf, 'a', sizeof(buf));
        for (int i = 0; i < 1000000 / (int) sizeof(buf); ++i) {
            s.update(buf, sizeof(buf));
        }
        s.update(buf, (size_t) 1000000 % sizeof(buf));
        if (s.hex() != "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") {
            std::fprintf(stderr, "logits_dump: SHA256 self-test failed (1M_a)\n");
            std::exit(2);
        }
    }
    // 152 bytes, spans 3 blocks
    {
        const char msg[153] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                              "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                              "0123456789abcdef01234567";
        sha256 s;
        s.update((const uint8_t *) msg, 152);
        if (s.hex() != "173a1c88fff5054c645bf0ab9373a1c3910c7d51cb333956018410c00cfe3dc6") {
            std::fprintf(stderr, "logits_dump: SHA256 self-test failed (152bytes)\n");
            std::exit(2);
        }
    }
}

//
// file helpers
//

static bool read_file_text(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static bool read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    f.seekg(0, std::ios::end);
    out.resize((size_t) f.tellg());
    f.seekg(0, std::ios::beg);
    f.read((char *) out.data(), (std::streamsize) out.size());
    return (size_t) f.gcount() == out.size();
}

static bool write_file_bytes(const std::string & path, const void * data, size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        return false;
    }
    f.write((const char *) data, (std::streamsize) n);
    return (bool) f;
}

static void make_dirs(const std::string & path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur += path[i];
        if (path[i] == '\\' || path[i] == '/') {
            ::mkdir(cur.c_str());
        }
    }
    ::mkdir(path.c_str());
}

//
// the tool
//

struct dump_params {
    std::string logits_out;
    std::string prompt_file;
    std::string tokens_file;
    std::string run_tag;
    int n_gen = 256;
    bool warmup = true;
};

static void usage() {
    std::fprintf(stderr,
        "usage: logits_dump [llama flags] --logits-out DIR [--prompt-file F] [--tokens-file F]\n"
        "                         [--n-gen N] [--no-warmup] [--run-tag S]\n"
        "  greedy mode (default): argmax generation, records the token sequence\n"
        "  teacher mode: --tokens-file feeds the decode input (teacher forcing)\n");
}

int main(int argc, char ** argv) {
    sha256_self_test();

    dump_params dp;

    // extract the tool-specific flags, keep the rest for common_params_parse
    std::vector<char *> rest;
    rest.reserve(argc + 1);
    rest.push_back(argv[0]); // the parse loop starts at i = 1
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "logits_dump: missing value for %s\n", what);
                std::exit(2);
            }
            return true;
        };
        if (a == "--logits-out") {
            if (next("--logits-out")) dp.logits_out = argv[++i];
        } else if (a == "--prompt-file") {
            if (next("--prompt-file")) dp.prompt_file = argv[++i];
        } else if (a == "--tokens-file") {
            if (next("--tokens-file")) dp.tokens_file = argv[++i];
        } else if (a == "--n-gen") {
            if (next("--n-gen")) dp.n_gen = std::atoi(argv[++i]);
        } else if (a == "--run-tag") {
            if (next("--run-tag")) dp.run_tag = argv[++i];
        } else if (a == "--no-warmup") {
            dp.warmup = false;
        } else {
            rest.push_back(argv[i]);
        }
    }

    if (dp.logits_out.empty() || dp.n_gen <= 0) {
        usage();
        return 1;
    }

    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    if (!dp.prompt_file.empty()) {
        if (!read_file_text(dp.prompt_file, params.prompt)) {
            std::fprintf(stderr, "logits_dump: cannot read prompt file %s\n", dp.prompt_file.c_str());
            return 1;
        }
    }
    if (params.prompt.empty()) {
        std::fprintf(stderr, "logits_dump: no prompt (use --prompt-file)\n");
        return 1;
    }

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    if (!init) {
        std::fprintf(stderr, "logits_dump: model/context init failed\n");
        return 1;
    }
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        std::fprintf(stderr, "logits_dump: model/context init failed\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_ctx = llama_n_ctx(ctx);

    // tokenize the prompt
    int n_prompt_max = llama_tokenize(vocab, params.prompt.c_str(), (int32_t) params.prompt.size(), nullptr, 0, true, false);
    if (n_prompt_max < 0) {
        std::fprintf(stderr, "logits_dump: prompt tokenization failed\n");
        return 1;
    }
    if (n_prompt_max > n_ctx - dp.n_gen - 1) {
        std::fprintf(stderr, "logits_dump: prompt (%d tokens) + n_gen (%d) exceeds n_ctx (%d)\n", n_prompt_max, dp.n_gen, n_ctx);
        return 1;
    }
    std::vector<llama_token> prompt_tokens((size_t) n_prompt_max);
    llama_tokenize(vocab, params.prompt.c_str(), (int32_t) params.prompt.size(), prompt_tokens.data(), n_prompt_max, true, false);

    // teacher tokens
    bool teacher_mode = !dp.tokens_file.empty();
    std::vector<llama_token> teacher;
    if (teacher_mode) {
        std::vector<uint8_t> raw;
        if (!read_file_bytes(dp.tokens_file, raw) || raw.size() % 4 != 0) {
            std::fprintf(stderr, "logits_dump: cannot read tokens file %s\n", dp.tokens_file.c_str());
            return 1;
        }
        teacher.resize(raw.size() / 4);
        std::memcpy(teacher.data(), raw.data(), raw.size());
        if ((int) teacher.size() != dp.n_gen) {
            std::fprintf(stderr, "logits_dump: tokens file has %d tokens, expected %d\n", (int) teacher.size(), dp.n_gen);
            return 1;
        }
    }

    std::string mode = teacher_mode ? "teacher" : "greedy";
    std::fprintf(stderr, "logits_dump: model=%s\n", params.model.get_name().c_str());
    std::fprintf(stderr, "logits_dump: n_vocab=%d n_ctx=%d n_prompt=%d n_gen=%d mode=%s warmup=%d\n",
                 n_vocab, n_ctx, (int) prompt_tokens.size(), dp.n_gen, mode.c_str(), (int) dp.warmup);

    make_dirs(dp.logits_out);

    const auto now = []() { return std::chrono::steady_clock::now(); };

    // warmup: absorb the one-time costs (graphs, heuristics, page-in), then clear the KV
    if (dp.warmup) {
        const auto t0 = now();
        llama_batch b = llama_batch_get_one(prompt_tokens.data(), (int32_t) prompt_tokens.size());
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "logits_dump: warmup prefill failed\n");
            return 1;
        }
        llama_batch b1 = llama_batch_get_one(&prompt_tokens[0], 1);
        if (llama_decode(ctx, b1) != 0) {
            std::fprintf(stderr, "logits_dump: warmup decode failed\n");
            return 1;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        std::fprintf(stderr, "logits_dump: warmup done in %.1f ms\n",
                     std::chrono::duration<double, std::milli>(now() - t0).count());
    }

    // measured prefill
    double ttft_ms = 0.0;
    {
        const auto t0 = now();
        llama_batch b = llama_batch_get_one(prompt_tokens.data(), (int32_t) prompt_tokens.size());
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "logits_dump: prefill failed\n");
            return 1;
        }
        ttft_ms = std::chrono::duration<double, std::milli>(now() - t0).count();
    }

    const size_t n_pos = (size_t) dp.n_gen + 1;
    std::vector<uint8_t> logits_buf((size_t) n_vocab * sizeof(float));
    std::vector<uint8_t> all;
    all.reserve(n_pos * (size_t) n_vocab * sizeof(float));

    std::vector<std::string> pos_sha;
    std::vector<llama_token> tok_seq; // the n_gen tokens (decoded or fed)
    double decode_ms = 0.0;

    for (int i = 0; i < (int) n_pos; ++i) {
        float * logits = llama_get_logits(ctx);
        if (!logits) {
            std::fprintf(stderr, "logits_dump: no logits at position %d\n", i);
            return 1;
        }
        std::memcpy(logits_buf.data(), logits, (size_t) n_vocab * sizeof(float));

        sha256 s;
        s.update(logits_buf.data(), logits_buf.size());
        pos_sha.push_back(s.hex());

        std::ostringstream pf;
        pf << dp.logits_out << "/pos_" << (i / 100000) << std::string(5, '0') << (i % 100000) << ".bin";
        if (!write_file_bytes(pf.str(), logits_buf.data(), logits_buf.size())) {
            std::fprintf(stderr, "logits_dump: cannot write %s\n", pf.str().c_str());
            return 1;
        }
        all.insert(all.end(), logits_buf.begin(), logits_buf.end());

        if (i == dp.n_gen) {
            break; // the last dumped position, no more decodes
        }

        llama_token next;
        if (teacher_mode) {
            next = teacher[i];
        } else {
            int best = 0;
            float bestv = logits[0];
            for (int j = 1; j < n_vocab; ++j) {
                if (logits[j] > bestv) {
                    bestv = logits[j];
                    best = j;
                }
            }
            next = (llama_token) best;
        }
        tok_seq.push_back(next);

        const auto t0 = now();
        llama_batch b1 = llama_batch_get_one(&next, 1);
        if (llama_decode(ctx, b1) != 0) {
            std::fprintf(stderr, "logits_dump: decode failed at token %d\n", i);
            return 1;
        }
        decode_ms += std::chrono::duration<double, std::milli>(now() - t0).count();
    }

    const double decode_tps = decode_ms > 0.0 ? (double) dp.n_gen * 1000.0 / decode_ms : 0.0;

    // tokens.bin
    if (!write_file_bytes(dp.logits_out + "/tokens.bin", tok_seq.data(), tok_seq.size() * 4)) {
        std::fprintf(stderr, "logits_dump: cannot write tokens.bin\n");
        return 1;
    }

    sha256 s_all;
    s_all.update(all.data(), all.size());
    const std::string sha_all = s_all.hex();

    sha256 s_tok;
    s_tok.update((const uint8_t *) tok_seq.data(), tok_seq.size() * 4);
    const std::string sha_tok = s_tok.hex();

    // manifest.json
    {
        std::ostringstream mf;
        mf << "{\n";
        mf << "  \"tool\": \"logits_dump\",\n";
        char ts[64] = { 0 };
        std::time_t tt = std::time(nullptr);
        std::tm tm_buf;
#ifdef _WIN32
        localtime_s(&tm_buf, &tt);
#else
        localtime_r(&tt, &tm_buf);
#endif
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", &tm_buf);
        mf << "  \"date\": \"" << ts << "\",\n";
        mf << "  \"run_tag\": \"" << dp.run_tag << "\",\n";
        mf << "  \"argv\": [";
        for (int i = 0; i < argc; ++i) {
            mf << (i ? ", " : "") << "\"";
            std::string a = argv[i];
            for (auto & c : a) {
                if (c == '"' || c == '\\') mf << '\\';
                mf << (isprint((unsigned char) c) ? c : ' ');
            }
            mf << "\"";
        }
        mf << "],\n";
        mf << "  \"model\": \"" << params.model.get_name() << "\",\n";
        mf << "  \"n_vocab\": " << n_vocab << ",\n";
        mf << "  \"n_ctx\": " << n_ctx << ",\n";
        mf << "  \"n_prompt_tokens\": " << prompt_tokens.size() << ",\n";
        mf << "  \"prompt_file\": \"" << dp.prompt_file << "\",\n";
        mf << "  \"n_gen\": " << dp.n_gen << ",\n";
        mf << "  \"mode\": \"" << mode << "\",\n";
        mf << "  \"tokens_file\": \"" << dp.tokens_file << "\",\n";
        mf << "  \"warmup\": " << (dp.warmup ? "true" : "false") << ",\n";
        mf << "  \"ttft_ms\": " << ttft_ms << ",\n";
        mf << "  \"decode_ms\": " << decode_ms << ",\n";
        mf << "  \"decode_tps\": " << decode_tps << ",\n";
        mf << "  \"n_positions\": " << n_pos << ",\n";
        mf << "  \"sha256_all\": \"" << sha_all << "\",\n";
        mf << "  \"token_seq_sha256\": \"" << sha_tok << "\",\n";
        mf << "  \"token_seq\": [";
        for (size_t i = 0; i < tok_seq.size(); ++i) {
            mf << (i ? ", " : "") << tok_seq[i];
        }
        mf << "],\n";
        mf << "  \"positions\": [";
        for (size_t i = 0; i < pos_sha.size(); ++i) {
            mf << (i ? ", " : "") << "{\"pos\": " << i << ", \"sha256\": \"" << pos_sha[i] << "\"}";
        }
        mf << "]}\n";
        if (!write_file_bytes(dp.logits_out + "/manifest.json", mf.str().data(), mf.str().size())) {
            std::fprintf(stderr, "logits_dump: cannot write manifest.json\n");
            return 1;
        }
    }

    std::fprintf(stderr,
                 "logits_dump: done. ttft=%.1f ms, decode=%.1f ms (%.2f t/s), n_pos=%zu, sha256_all=%s, tokens_sha256=%s\n",
                 ttft_ms, decode_ms, decode_tps, n_pos, sha_all.c_str(), sha_tok.c_str());
    return 0;
}
