// Step 2 harness: capture_dump
//
// Loads the model, runs a fixed prompt with greedy decode, and - with the
// --moe-predict flag - captures the MoE router inputs (five tap layers)
// and the router statistics (all main layers) through the
// llama_set_moe_predict_layer API (section 19, step 2). The capture
// buffers are valid until the next llama_decode, so every row is copied
// out right after its decode.
//
// Every capture row r is the forward that consumes token r (the prompt
// tokens first, then the sampled ones) and is tagged with the absolute
// position (the row index), the input token ID and the sampled token ID.
// sampled_id[r] is token r+1, -1 on the last row. The predictor input of
// row r (r >= 1) is (taps[r-1], stats[r-1], input_id[r-1], input_id[r]),
// the step 1 layout.
//
// With the flag off no capture files are written; the graph node count of
// every decode is still recorded, for the flag-off/flag-on comparison
// (acceptance: no graph change with the flag off).
//
// Outputs (in --capture-out, the .bin files only with --moe-predict):
//   taps.bin        [n_rows, 5, n_embd] f32, the tap layers {0,12,24,36,47}
//   moe_in_all.bin  [n_rows, n_layer, n_embd] f32, the router input of EVERY
//                   layer (the head184 ground-truth recomputation needs it)
//   stats.bin       [n_rows, 5*n_layer] f32, stat-major order q*n_layer+l
//                   (the batch-002b stats.npy layout: 5 stats x 48 layers)
//   token_ids.bin   [n_rows, 2] int32, [input_id, sampled_id] per row
//   manifest.json   config, timings, node counts, file sizes and SHA256
//
// This tool is a step 2 deliverable (section 19). It links against the
// pre-built shared llama.cpp; no production code is modified.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

//
// SHA256 (same self-tested implementation as the step 0 harness)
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

static void sha256_self_test() {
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
            std::fprintf(stderr, "capture_dump: SHA256 self-test failed (%s)\n", t.name);
            std::exit(2);
        }
    }
    // 1M x 'a', multi-block (padding boundary after an exact number of blocks)
    {
        sha256 s;
        uint8_t buf[8192];
        std::memset(buf, 'a', sizeof(buf));
        for (int i = 0; i < 1000000 / (int) sizeof(buf); ++i) {
            s.update(buf, sizeof(buf));
        }
        s.update(buf, (size_t) 1000000 % sizeof(buf));
        if (s.hex() != "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") {
            std::fprintf(stderr, "capture_dump: SHA256 self-test failed (1M_a)\n");
            std::exit(2);
        }
    }
}

static std::string sha256_buf(const void * data, size_t n) {
    sha256 s;
    s.update((const uint8_t *) data, n);
    return s.hex();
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

static bool write_file_bytes(const std::string & path, const void * data, size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        return false;
    }
    f.write((const char *) data, (std::streamsize) n);
    return (bool) f;
}

// JSON string escaping (Windows paths carry backslashes)
static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
        }
        o += (isprint((unsigned char) c) ? c : ' ');
    }
    return o;
}

static void make_dirs(const std::string & path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
}

//
// the tool
//

static const uint32_t TAP_LAYERS[] = { 0, 12, 24, 36, 47 };
static const int N_TAPS = 5;
static const int N_STAT = 5; // entropy bits, top10 mass, norm in, norm routed, norm shared

struct capture_params {
    std::string capture_out;
    std::string prompt_file;
    std::string run_tag;
    int n_gen = 1024;
    bool warmup = true;
};

static void usage() {
    std::fprintf(stderr,
        "usage: capture_dump [llama flags] --capture-out DIR --prompt-file F [--n-gen N] [--no-warmup] [--run-tag S]\n"
        "  with --moe-predict: captures the MoE router inputs and statistics of every\n"
        "  forwarded token (the step 2 capture); without it: node-count run only\n");
}

int main(int argc, char ** argv) {
    sha256_self_test();

    capture_params cp;

    // extract the tool-specific flags, keep the rest for common_params_parse
    std::vector<char *> rest;
    rest.reserve(argc + 1);
    rest.push_back(argv[0]); // the parse loop starts at i = 1
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "capture_dump: missing value for %s\n", what);
                std::exit(2);
            }
            return true;
        };
        if (a == "--capture-out") {
            if (next("--capture-out")) cp.capture_out = argv[++i];
        } else if (a == "--prompt-file") {
            if (next("--prompt-file")) cp.prompt_file = argv[++i];
        } else if (a == "--n-gen") {
            if (next("--n-gen")) cp.n_gen = std::atoi(argv[++i]);
        } else if (a == "--run-tag") {
            if (next("--run-tag")) cp.run_tag = argv[++i];
        } else if (a == "--no-warmup") {
            cp.warmup = false;
        } else {
            rest.push_back(argv[i]);
        }
    }

    if (cp.capture_out.empty() || cp.n_gen <= 0) {
        usage();
        return 1;
    }

    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    if (!cp.prompt_file.empty()) {
        if (!read_file_text(cp.prompt_file, params.prompt)) {
            std::fprintf(stderr, "capture_dump: cannot read prompt file %s\n", cp.prompt_file.c_str());
            return 1;
        }
    }
    if (params.prompt.empty()) {
        std::fprintf(stderr, "capture_dump: no prompt (use --prompt-file)\n");
        return 1;
    }

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    if (!init) {
        std::fprintf(stderr, "capture_dump: model/context init failed\n");
        return 1;
    }
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        std::fprintf(stderr, "capture_dump: model/context init failed\n");
        return 1;
    }

    const bool do_capture = params.moe_predict;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_ctx = llama_n_ctx(ctx);
    const int n_layer = llama_model_n_layer(model);
    const int n_embd = llama_n_embd(model);
    const size_t row_taps = (size_t) N_TAPS * n_embd;
    const size_t row_stats = (size_t) N_STAT * n_layer;

    std::fprintf(stderr, "capture_dump: model=%s\n", params.model.get_name().c_str());
    std::fprintf(stderr, "capture_dump: n_vocab=%d n_ctx=%d n_layer=%d n_embd=%d moe_predict=%d n_gen=%d\n",
                 n_vocab, n_ctx, n_layer, n_embd, (int) do_capture, cp.n_gen);

    if (do_capture) {
        // the taps are a subset of this; the all-layer moe_in is the ground truth
        for (int l = 0; l < n_layer; ++l) {
            llama_set_moe_predict_layer(ctx, (uint32_t) l, true);
        }
    }

    // tokenize the prompt
    // llama_tokenize returns a NEGATIVE count of the needed tokens when the
    // buffer is too small (the API changed since this harness was written)
    int n_prompt_max = llama_tokenize(vocab, params.prompt.c_str(), (int32_t) params.prompt.size(), nullptr, 0, true, false);
    if (n_prompt_max < 0) {
        n_prompt_max = -n_prompt_max;
    }
    if (n_prompt_max <= 0) {
        std::fprintf(stderr, "capture_dump: prompt tokenization failed\n");
        return 1;
    }
    if (n_prompt_max > n_ctx - cp.n_gen - 1) {
        std::fprintf(stderr, "capture_dump: prompt (%d tokens) + n_gen (%d) exceeds n_ctx (%d)\n",
                     n_prompt_max, cp.n_gen, n_ctx);
        return 1;
    }
    std::vector<llama_token> prompt_tokens((size_t) n_prompt_max);
    llama_tokenize(vocab, params.prompt.c_str(), (int32_t) params.prompt.size(), prompt_tokens.data(), n_prompt_max, true, false);
    const int n_prompt = (int) prompt_tokens.size();

    make_dirs(cp.capture_out);

    // row storage: row r is the forward that consumes token r
    const size_t n_rows_max = (size_t) n_prompt + (size_t) cp.n_gen;
    std::vector<float>   moe_in;  // [n_rows, n_layer, n_embd]
    std::vector<float>   stats;   // [n_rows, N_STAT * n_layer], stat-major q*n_layer+l
    std::vector<int32_t> ids;     // [n_rows, 2]: input_id, sampled_id
    if (do_capture) {
        moe_in.assign(n_rows_max * (size_t) n_layer * (size_t) n_embd, 0.0f);
        stats.assign(n_rows_max * row_stats, 0.0f);
        ids.assign(n_rows_max * 2, 0);
    }
    size_t rows_done = 0;

    std::vector<int> node_counts; // [0] = prefill, [1..] = one per decode

    const auto now = []() { return std::chrono::steady_clock::now(); };

    // the capture buffers are valid until the next llama_decode: copy them out now
    auto capture = [&](const llama_token * input_ids, int n_rows) {
        if (!do_capture) {
            return;
        }
        for (int l = 0; l < n_layer; ++l) {
            float * buf = llama_get_moe_predict_inp(ctx, (uint32_t) l);
            if (!buf) {
                std::fprintf(stderr, "capture_dump: moe_in layer %d buffer not allocated\n", l);
                std::exit(2);
            }
            for (size_t r = 0; r < (size_t) n_rows; ++r) {
                memcpy(moe_in.data() + ((rows_done + r) * (size_t) n_layer + l) * (size_t) n_embd,
                       buf + (size_t) r * (size_t) n_embd, (size_t) n_embd * sizeof(float));
            }
        }
        for (int l = 0; l < n_layer; ++l) {
            float * buf = llama_get_moe_predict_stats(ctx, (uint32_t) l);
            if (!buf) {
                std::fprintf(stderr, "capture_dump: stats layer %d buffer not allocated\n", l);
                std::exit(2);
            }
            for (int r = 0; r < n_rows; ++r) {
                for (int q = 0; q < N_STAT; ++q) {
                    stats[(rows_done + (size_t) r) * row_stats + (size_t) q * n_layer + l] = buf[r * N_STAT + q];
                }
            }
        }
        for (int r = 0; r < n_rows; ++r) {
            ids[(rows_done + (size_t) r) * 2 + 0] = (int32_t) input_ids[r];
            ids[(rows_done + (size_t) r) * 2 + 1] = -1; // patched below: input_id of the next row
        }
        rows_done += (size_t) n_rows;
    };

    // warmup: absorb the one-time costs (graphs, heuristics, page-in), then clear the KV
    if (cp.warmup) {
        const auto t0 = now();
        llama_batch b = llama_batch_get_one(prompt_tokens.data(), (int32_t) prompt_tokens.size());
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "capture_dump: warmup prefill failed\n");
            return 1;
        }
        llama_batch b1 = llama_batch_get_one(&prompt_tokens[0], 1);
        if (llama_decode(ctx, b1) != 0) {
            std::fprintf(stderr, "capture_dump: warmup decode failed\n");
            return 1;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        std::fprintf(stderr, "capture_dump: warmup done in %.1f ms\n",
                     std::chrono::duration<double, std::milli>(now() - t0).count());
    }

    // measured prefill
    double ttft_ms = 0.0;
    {
        const auto t0 = now();
        llama_batch b = llama_batch_get_one(prompt_tokens.data(), (int32_t) prompt_tokens.size());
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "capture_dump: prefill failed\n");
            return 1;
        }
        ttft_ms = std::chrono::duration<double, std::milli>(now() - t0).count();
        node_counts.push_back(llama_n_last_graph_nodes(ctx));
        capture(prompt_tokens.data(), n_prompt);
    }

    std::vector<llama_token> generated((size_t) cp.n_gen);
    double decode_ms = 0.0;

    for (int j = 0; j < cp.n_gen; ++j) {
        float * logits = llama_get_logits(ctx);
        if (!logits) {
            std::fprintf(stderr, "capture_dump: no logits at decode %d\n", j);
            return 1;
        }
        int best = 0;
        float bestv = logits[0];
        for (int k = 1; k < n_vocab; ++k) {
            if (logits[k] > bestv) {
                bestv = logits[k];
                best = k;
            }
        }
        generated[j] = (llama_token) best;

        const auto t0 = now();
        llama_batch b1 = llama_batch_get_one(&generated[j], 1);
        if (llama_decode(ctx, b1) != 0) {
            std::fprintf(stderr, "capture_dump: decode failed at token %d\n", j);
            return 1;
        }
        decode_ms += std::chrono::duration<double, std::milli>(now() - t0).count();
        node_counts.push_back(llama_n_last_graph_nodes(ctx));
        capture(&generated[j], 1);

        if ((j + 1) % 128 == 0 || j + 1 == cp.n_gen) {
            std::fprintf(stderr, "capture_dump: %d/%d decodes  %.1f tps  nodes=%d\n",
                         j + 1, cp.n_gen,
                         (double) (j + 1) * 1000.0 / decode_ms,
                         node_counts.back());
        }
    }

    // sampled_id[r] is the input of the next row (the chain is self-consistent by construction)
    const size_t n_rows = rows_done;
    for (size_t r = 0; r + 1 < n_rows; ++r) {
        ids[r * 2 + 1] = ids[(r + 1) * 2 + 0];
    }

    //
    // outputs
    //

    struct file_entry { std::string name; size_t size; std::string sha; };
    std::vector<file_entry> files;

    auto write_out = [&](const char * name, const void * data, size_t n) {
        const std::string path = cp.capture_out + "/" + name;
        if (!write_file_bytes(path, data, n)) {
            std::fprintf(stderr, "capture_dump: cannot write %s\n", path.c_str());
            std::exit(2);
        }
        files.push_back({ name, n, sha256_buf(data, n) });
    };

    if (do_capture) {
        // taps.bin is derived from moe_in: the head input stays the 5-tap layout
        std::vector<float> taps_out(n_rows * row_taps);
        for (size_t r = 0; r < n_rows; ++r) {
            for (int q = 0; q < N_TAPS; ++q) {
                memcpy(taps_out.data() + r * row_taps + (size_t) q * n_embd,
                       moe_in.data() + (r * (size_t) n_layer + TAP_LAYERS[q]) * (size_t) n_embd,
                       (size_t) n_embd * sizeof(float));
            }
        }
        write_out("taps.bin", taps_out.data(), taps_out.size() * sizeof(float));
        write_out("moe_in_all.bin", moe_in.data(), moe_in.size() * sizeof(float));
        write_out("stats.bin", stats.data(), stats.size() * sizeof(float));
        write_out("token_ids.bin", ids.data(), ids.size() * sizeof(int32_t));
    }

    const double decode_tps = decode_ms > 0.0 ? (double) cp.n_gen * 1000.0 / decode_ms : 0.0;

    // node counts: [0] = prefill, the rest are the decodes
    int dec_min = INT32_MAX, dec_max = INT32_MIN;
    for (size_t i = 1; i < node_counts.size(); ++i) {
        dec_min = std::min(dec_min, node_counts[i]);
        dec_max = std::max(dec_max, node_counts[i]);
    }

    {
        std::ostringstream mf;
        mf << "{\n";
        mf << "  \"tool\": \"capture_dump\",\n";
        char ts[64] = { 0 };
        std::time_t tt = std::time(nullptr);
        std::tm tm_buf;
#ifdef _WIN32
        localtime_s(&tm_buf, &tt);
#else
        localtime_r(&tm_buf, &tt);
#endif
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", &tm_buf);
        mf << "  \"date\": \"" << ts << "\",\n";
        mf << "  \"run_tag\": \"" << cp.run_tag << "\",\n";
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
        mf << "  \"model\": \"" << json_escape(params.model.get_name()) << "\",\n";
        mf << "  \"n_vocab\": " << n_vocab << ",\n";
        mf << "  \"n_ctx\": " << n_ctx << ",\n";
        mf << "  \"n_layer\": " << n_layer << ",\n";
        mf << "  \"n_embd\": " << n_embd << ",\n";
        mf << "  \"moe_predict\": " << (do_capture ? "true" : "false") << ",\n";
        mf << "  \"tap_layers\": [";
        for (int q = 0; q < N_TAPS; ++q) {
            mf << (q ? ", " : "") << TAP_LAYERS[q];
        }
        mf << "],\n";
        mf << "  \"prompt_file\": \"" << json_escape(cp.prompt_file) << "\",\n";
        mf << "  \"n_prompt_tokens\": " << n_prompt << ",\n";
        mf << "  \"n_gen\": " << cp.n_gen << ",\n";
        mf << "  \"n_rows\": " << n_rows << ",\n";
        mf << "  \"warmup\": " << (cp.warmup ? "true" : "false") << ",\n";
        mf << "  \"ttft_ms\": " << ttft_ms << ",\n";
        mf << "  \"decode_ms\": " << decode_ms << ",\n";
        mf << "  \"decode_tps\": " << decode_tps << ",\n";
        mf << "  \"node_counts\": {";
        mf << " \"prefill\": " << node_counts[0] << ",\n";
        mf << "  \"decode_first\": " << (node_counts.size() > 1 ? node_counts[1] : 0) << ",\n";
        mf << "  \"decode_last\": " << (node_counts.size() > 1 ? node_counts.back() : 0) << ",\n";
        mf << "  \"decode_min\": " << (node_counts.size() > 1 ? dec_min : 0) << ",\n";
        mf << "  \"decode_max\": " << (node_counts.size() > 1 ? dec_max : 0) << "\n";
        mf << "  },\n";
        mf << "  \"files\": [\n";
        for (size_t i = 0; i < files.size(); ++i) {
            mf << "    { \"name\": \"" << files[i].name << "\", \"size\": " << files[i].size
               << ", \"sha256\": \"" << files[i].sha << "\" }" << (i + 1 < files.size() ? "," : "") << "\n";
        }
        mf << "  ]\n";
        mf << "}\n";
        if (!write_file_bytes(cp.capture_out + "/manifest.json", mf.str().c_str(), mf.str().size())) {
            std::fprintf(stderr, "capture_dump: cannot write manifest.json\n");
            return 1;
        }
    }

    std::fprintf(stderr, "capture_dump: done, %zu rows in %s\n", n_rows, cp.capture_out.c_str());
    return 0;
}
