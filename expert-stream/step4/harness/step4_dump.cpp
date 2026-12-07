// Step 4 harness: step4_dump
//
// Section 20.6 numerical-correctness harness (design section 20.6): loads the
// model, runs a fixed teacher-forced prompt (greedy decode), and dumps the
// FULL logits of every forwarded token plus the token chain. The same binary
// runs the baseline (flag off, the original execution path) and the streaming
// (--moe-stream) configurations, so the two runs are directly comparable:
//
//   - all-resident: the rows once every selected expert is VRAM-resident must
//     be BIT-IDENTICAL to the baseline (the grouped mul_mat_id over the dense
//     bank computes the same per-expert products, the combine keeps the
//     original rank order);
//   - mixed CPU/GPU: within the tolerance policy (max-abs, cosine, token
//     agreement) - the CPU kernels accumulate differently.
//
// Row convention (same as the step 2 capture): row r is the forward that
// consumes token r (the prompt tokens first, then the sampled ones). The
// logits of row r predict token r+1; sampled_id[r] = input_id[r+1], -1 on
// the last row (patched after the run, the chain is self-consistent by
// construction).
//
// The warmup (default on) absorbs the one-time costs and is identical in
// both configurations; with --moe-stream it runs the engine warmup pass
// (zero-fill, no UERM activity), then the KV is cleared and the measured
// run starts from an empty KV and a cold UERM.
//
// Outputs (in --dump-out):
//   logits.bin      [n_rows, n_vocab] f32, row-major
//   token_ids.bin   [n_rows, 2] int32, [input_id, sampled_id] per row
//   manifest.json   config, flags, timings, file sizes and SHA256
//
// This tool is a step 4 deliverable. It links against the pre-built shared
// llama.cpp; no production code is modified.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "llama-ext.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <dbghelp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

//
// SHA256 (same self-tested implementation as the step 0/2 harnesses)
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
            std::fprintf(stderr, "step4_dump: SHA256 self-test failed (%s)\n", t.name);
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
            std::fprintf(stderr, "step4_dump: SHA256 self-test failed (1M_a)\n");
            std::exit(2);
        }
    }
}

static std::string sha256_buf(const void * data, size_t n) {
    sha256 s;
    s.update((const uint8_t *) data, n);
    return s.hex();
}

static std::string sha256_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return "";
    }
    sha256 s;
    // heap buffer: a 1 MB stack array overflows the default main-thread stack
    std::vector<char> buf(1 << 20);
    while (f) {
        f.read(buf.data(), (std::streamsize) buf.size());
        s.update((const uint8_t *) buf.data(), (size_t) f.gcount());
    }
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

#ifdef _WIN32
// the crash handler: on an unhandled exception report the code, the faulting
// address and the thread, and a stack trace resolved to module + offset (the
// minidump of the previous revision hung in this CUDA process and came out
// 0 bytes; the trace is what localizes the fault). Then terminate at once:
// a zombie holding the GPU primary context freezes the desktop
static void mks_resolve(const void * p, char * name, size_t name_size, unsigned long long * offs) {
    // the flag of GetModuleHandleEx: resolve the module that contains the
    // address (the macro is not visible with this windows.h configuration)
    const DWORD flag_from_address = 0x00000004;
    HMODULE h = nullptr;
    if (GetModuleHandleExA(flag_from_address, (LPCSTR) p, &h) && h != nullptr) {
        name[0] = '\0';
        GetModuleFileNameA(h, name, (DWORD) name_size);
        char * slash = std::strrchr(name, '\\');
        if (slash != nullptr) {
            std::memmove(name, slash + 1, name_size - (size_t) (slash + 1 - name));
        }
        *offs = (unsigned long long) ((uintptr_t) p - (uintptr_t) h);
        return;
    }
    std::snprintf(name, name_size, "?");
    *offs = 0;
}

static LONG WINAPI mks_crash_handler(EXCEPTION_POINTERS * ep) {
    const DWORD code = ep->ExceptionRecord->ExceptionCode;
    const void * addr = ep->ExceptionRecord->ExceptionAddress;
    std::fprintf(stderr, "CRASH: code=0x%lx faulting_addr=%p tid=%lu\n",
                 code, addr, (unsigned long) GetCurrentThreadId());
    if (code == 0xC0000005) {
        std::fprintf(stderr, "CRASH: access=%llu av_addr=%p\n",
                     (unsigned long long) ep->ExceptionRecord->ExceptionInformation[0],
                     (const void *) ep->ExceptionRecord->ExceptionInformation[1]);
    }
    // the fault site: the module and the offset from its base (the offset is
    // the RVA to find the function in the PDB)
    {
        char name[MAX_PATH];
        unsigned long long offs = 0;
        mks_resolve(addr, name, sizeof(name), &offs);
        std::fprintf(stderr, "CRASH: fault in %s + 0x%llx\n", name, offs);
    }
    // the call chain: frame 0 is this handler, frame 1 the ntdll dispatch,
    // frame 2+ the return addresses of the faulting frame and its callers
    void * frames[64];
    const unsigned n = CaptureStackBackTrace(0, 64, frames, nullptr);
    for (unsigned i = 2; i < n; ++i) {
        char name[MAX_PATH];
        unsigned long long offs = 0;
        mks_resolve(frames[i], name, sizeof(name), &offs);
        std::fprintf(stderr, "CRASH: frame %u: %s + 0x%llx\n", i, name, offs);
    }
    std::fflush(stderr);
    TerminateProcess(GetCurrentProcess(), (UINT) code);
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif // _WIN32

// the JSON string escaping for the manifest (the Windows paths carry
// backslashes, an invalid escape raw in a JSON string)
static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += (isprint((unsigned char) c) ? c : ' ');
    }
    return out;
}

static void make_dirs(const std::string & path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
}

//
// the tool
//

struct dump_params {
    std::string dump_out;
    std::string prompt_file;
    std::string run_tag;
    int n_gen = 256;
    bool warmup = true;
};

static void usage() {
    std::fprintf(stderr,
        "usage: step4_dump [llama flags] --dump-out DIR --prompt-file F [--n-gen N] [--no-warmup] [--run-tag S]\n"
        "  dumps the full logits of every forwarded token (the section 20.6 harness)\n"
        "  the --moe-stream / --moe-vram-mib / --moe-ram-cap / --moe-score-window / --moe-hyst\n"
        "  / --moe-cooldown-s / --moe-no-vram flags are passed through to the engine (off by default: the baseline run)\n");
}

int main(int argc, char ** argv) {
#ifdef _WIN32
    SetUnhandledExceptionFilter(mks_crash_handler);
#endif
    sha256_self_test();

    dump_params dp;

    // extract the tool-specific flags, keep the rest for common_params_parse
    std::vector<char *> rest;
    rest.reserve(argc + 1);
    rest.push_back(argv[0]); // the parse loop starts at i = 1
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump-out") {
            if (i + 1 < argc) dp.dump_out = argv[++i];
        } else if (a == "--prompt-file") {
            if (i + 1 < argc) dp.prompt_file = argv[++i];
        } else if (a == "--n-gen") {
            if (i + 1 < argc) dp.n_gen = std::atoi(argv[++i]);
        } else if (a == "--run-tag") {
            if (i + 1 < argc) dp.run_tag = argv[++i];
        } else if (a == "--no-warmup") {
            dp.warmup = false;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            rest.push_back(argv[i]);
        }
    }

    if (dp.dump_out.empty() || dp.n_gen <= 0) {
        usage();
        return 1;
    }

    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    // TEMP (expert-stream step 4, removed before the final acceptance): capture
    // the per-layer router input and statistics to localize the off/on diff
    params.moe_predict = true;

    if (!dp.prompt_file.empty()) {
        if (!read_file_text(dp.prompt_file, params.prompt)) {
            std::fprintf(stderr, "step4_dump: cannot read prompt file %s\n", dp.prompt_file.c_str());
            return 1;
        }
    }
    if (params.prompt.empty()) {
        std::fprintf(stderr, "step4_dump: no prompt (use --prompt-file)\n");
        return 1;
    }

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    if (!init) {
        std::fprintf(stderr, "step4_dump: model/context init failed\n");
        return 1;
    }
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        std::fprintf(stderr, "step4_dump: model/context init failed\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_ctx = llama_n_ctx(ctx);
    const int n_layer = llama_model_n_layer(model);
    const int n_embd = llama_n_embd(model);

    // TEMP (expert-stream step 4, removed before the final acceptance): enable
    // the router input capture on every layer
    for (int il = 0; il < n_layer; ++il) {
        llama_set_moe_predict_layer(ctx, (uint32_t) il, true);
    }

    std::fprintf(stderr, "step4_dump: model=%s\n", params.model.get_name().c_str());
    std::fprintf(stderr, "step4_dump: n_vocab=%d n_ctx=%d n_layer=%d n_embd=%d moe_stream=%d moe_vram_mib=%zu n_gen=%d\n",
                 n_vocab, n_ctx, n_layer, n_embd,
                 (int) params.moe_stream, params.moe_vram_mib, dp.n_gen);

    // tokenize the prompt (pre-allocated buffer, like common_tokenize in
    // common/common.cpp: the nullptr/0 query call returns a negative count)
    std::vector<llama_token> prompt_tokens((size_t) params.prompt.size() + 2); // +2 for special tokens
    int n_prompt = llama_tokenize(vocab, params.prompt.c_str(), (int32_t) params.prompt.size(),
                                  prompt_tokens.data(), (int) prompt_tokens.size(), true, false);
    if (n_prompt == std::numeric_limits<int32_t>::min()) {
        std::fprintf(stderr, "step4_dump: prompt tokenization failed (text too large)\n");
        return 1;
    }
    if (n_prompt < 0) {
        // the buffer was too small, resize to the exact size and retry
        prompt_tokens.resize(-n_prompt);
        n_prompt = llama_tokenize(vocab, params.prompt.c_str(), (int32_t) params.prompt.size(),
                                  prompt_tokens.data(), (int) prompt_tokens.size(), true, false);
    }
    if (n_prompt < 0) {
        std::fprintf(stderr, "step4_dump: prompt tokenization failed\n");
        return 1;
    }
    prompt_tokens.resize(n_prompt);
    if (n_prompt > n_ctx - dp.n_gen - 1) {
        std::fprintf(stderr, "step4_dump: prompt (%d tokens) + n_gen (%d) exceeds n_ctx (%d)\n",
                     n_prompt, dp.n_gen, n_ctx);
        return 1;
    }

    make_dirs(dp.dump_out);

    // row storage: row r is the forward that consumes token r
    const size_t n_rows = (size_t) n_prompt + (size_t) dp.n_gen;
    std::vector<float>   logits; // [n_rows, n_vocab]
    std::vector<int32_t> ids;    // [n_rows, 2]: input_id, sampled_id
    logits.resize(n_rows * (size_t) n_vocab);
    ids.resize(n_rows * 2);

    std::vector<int> node_counts; // [0] = prefill, [1..] = one per decode

    const auto now = []() { return std::chrono::steady_clock::now(); };

    // copy the logits rows out of the context (valid until the next decode);
    // i0: index within the last batch, r0: absolute row in the dump
    auto dump_logits = [&](const int32_t * input_ids, int i0, int r0, int n) {
        for (int r = 0; r < n; ++r) {
            const float * row = llama_get_logits_ith(ctx, i0 + r);
            if (!row) {
                std::fprintf(stderr, "step4_dump: no logits at row %d\n", r0 + r);
                std::exit(2);
            }
            std::memcpy(logits.data() + (size_t) (r0 + r) * (size_t) n_vocab, row, (size_t) n_vocab * sizeof(float));
            ids[(size_t) (r0 + r) * 2 + 0] = (int32_t) input_ids[r];
            ids[(size_t) (r0 + r) * 2 + 1] = -1; // patched below: the input of the next row
        }
    };

    // warmup: absorb the one-time costs (graphs, heuristics, page-in), then
    // clear the KV (same chunking as the measured prefill)
    if (dp.warmup) {
        const auto t0 = now();
        const int n_chunk_max = (int) llama_n_batch(ctx);
        for (int off = 0; off < n_prompt; off += n_chunk_max) {
            const int n_chunk = std::min(n_chunk_max, n_prompt - off);
            llama_batch b = llama_batch_get_one(&prompt_tokens[off], n_chunk);
            if (llama_decode(ctx, b) != 0) {
                std::fprintf(stderr, "step4_dump: warmup prefill failed\n");
                return 1;
            }
        }
        llama_batch b1 = llama_batch_get_one(&prompt_tokens[0], 1);
        if (llama_decode(ctx, b1) != 0) {
            std::fprintf(stderr, "step4_dump: warmup decode failed\n");
            return 1;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        std::fprintf(stderr, "step4_dump: warmup done in %.1f ms\n",
                     std::chrono::duration<double, std::milli>(now() - t0).count());
    }

    // measured prefill (chunked at n_batch, like the common code: the batch
    // positions continue from the memory, the rows are dumped per chunk)
    double ttft_ms = 0.0;
    {
        const auto t0 = now();
        const int n_chunk_max = (int) llama_n_batch(ctx);
        for (int off = 0; off < n_prompt; off += n_chunk_max) {
            const int n_chunk = std::min(n_chunk_max, n_prompt - off);
            llama_batch b = llama_batch_get_one(&prompt_tokens[off], n_chunk);
            // every row is dumped: a null logits array defaults to "only the
            // last token is an output" (llama-batch.cpp) - flag them all
            std::vector<int8_t> out_all((size_t) n_chunk, 1);
            b.logits = out_all.data();
            if (llama_decode(ctx, b) != 0) {
                std::fprintf(stderr, "step4_dump: prefill failed\n");
                return 1;
            }
            dump_logits(&prompt_tokens[off], 0, off, n_chunk);
        }
        ttft_ms = std::chrono::duration<double, std::milli>(now() - t0).count();
        node_counts.push_back(llama_n_last_graph_nodes(ctx));
        std::fprintf(stderr, "step4_dump: prefill %d tokens in %.1f ms\n", n_prompt, ttft_ms);

        // TEMP (expert-stream step 4, removed before the final acceptance): the
        // per-layer router input and statistics of the measured prefill, and the
        // op list of the prefill graph
        char path[512];
        for (int il = 0; il < n_layer; ++il) {
            std::snprintf(path, sizeof(path), "%s/moe_in_%03d.bin", dp.dump_out.c_str(), il);
            if (!write_file_bytes(path, llama_get_moe_predict_inp(ctx, (uint32_t) il),
                                  (size_t) n_embd * (size_t) n_prompt * sizeof(float))) {
                std::fprintf(stderr, "step4_dump: cannot write %s\n", path);
                return 1;
            }
            std::snprintf(path, sizeof(path), "%s/moe_stats_%03d.bin", dp.dump_out.c_str(), il);
            if (!write_file_bytes(path, llama_get_moe_predict_stats(ctx, (uint32_t) il),
                                  5 * (size_t) n_prompt * sizeof(float))) {
                std::fprintf(stderr, "step4_dump: cannot write %s\n", path);
                return 1;
            }
        }
        std::snprintf(path, sizeof(path), "%s/graph_prefill.txt", dp.dump_out.c_str());
        if (!llama_dump_last_graph(ctx, path)) {
            std::fprintf(stderr, "step4_dump: cannot write %s\n", path);
        }
    }

    std::vector<llama_token> generated((size_t) dp.n_gen);
    double decode_ms = 0.0;

    for (int j = 0; j < dp.n_gen; ++j) {
        // greedy: argmax of the last dumped row (n_prompt + j - 1: the last
        // prefill row at j = 0, the previous decode row after that)
        const float * cur = logits.data() + ((size_t) n_prompt + (size_t) (j - 1)) * (size_t) n_vocab;
        int best = 0;
        float bestv = cur[0];
        for (int k = 1; k < n_vocab; ++k) {
            if (cur[k] > bestv) {
                bestv = cur[k];
                best = k;
            }
        }
        generated[j] = (llama_token) best;

        const auto t0 = now();
        llama_batch b1 = llama_batch_get_one(&generated[j], 1);
        if (llama_decode(ctx, b1) != 0) {
            std::fprintf(stderr, "step4_dump: decode failed at token %d\n", j);
            return 1;
        }
        decode_ms += std::chrono::duration<double, std::milli>(now() - t0).count();
        node_counts.push_back(llama_n_last_graph_nodes(ctx));
        // the batch has a single token: the llama index is 0, the row is absolute
        dump_logits(&generated[j], 0, n_prompt + j, 1);

        if ((j + 1) % 64 == 0 || j + 1 == dp.n_gen) {
            std::fprintf(stderr, "step4_dump: %d/%d decodes  %.1f tps  nodes=%d\n",
                         j + 1, dp.n_gen,
                         (double) (j + 1) * 1000.0 / decode_ms,
                         node_counts.back());
        }
    }

    // TEMP (expert-stream step 4, removed before the final acceptance): the op
    // list of the last decode graph
    {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/graph_decode.txt", dp.dump_out.c_str());
        if (!llama_dump_last_graph(ctx, path)) {
            std::fprintf(stderr, "step4_dump: cannot write %s\n", path);
        }
    }

    // TEMP (expert-stream debug, removed before the final acceptance): the
    // decode hit histogram and the tier move counters
    {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/moe_dbg.txt", dp.dump_out.c_str());
        if (!llama_dump_moe_debug(ctx, path)) {
            std::fprintf(stderr, "step4_dump: cannot write %s\n", path);
        }
    }

    // sampled_id[r] is the input of the next row (the chain is self-consistent by construction)
    for (size_t r = 0; r + 1 < n_rows; ++r) {
        ids[r * 2 + 1] = ids[(r + 1) * 2 + 0];
    }

    //
    // outputs
    //

    if (!write_file_bytes(dp.dump_out + "/logits.bin", logits.data(), logits.size() * sizeof(float))) {
        std::fprintf(stderr, "step4_dump: cannot write logits.bin\n");
        return 1;
    }
    if (!write_file_bytes(dp.dump_out + "/token_ids.bin", ids.data(), ids.size() * sizeof(int32_t))) {
        std::fprintf(stderr, "step4_dump: cannot write token_ids.bin\n");
        return 1;
    }

    const double decode_tps = decode_ms > 0.0 ? (double) dp.n_gen * 1000.0 / decode_ms : 0.0;

    {
        std::ostringstream mf;
        mf << "{\n";
        mf << "  \"tool\": \"step4_dump\",\n";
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
        mf << "  \"run_tag\": \"" << json_escape(dp.run_tag) << "\",\n";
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
        mf << "  \"moe_stream\": " << (params.moe_stream ? "true" : "false") << ",\n";
        mf << "  \"moe_vram_mib\": " << params.moe_vram_mib << ",\n";
        mf << "  \"moe_ram_cap\": " << params.moe_ram_cap << ",\n";
        mf << "  \"moe_score_window\": " << params.moe_score_window << ",\n";
        mf << "  \"moe_hyst_ticks\": " << params.moe_hyst_ticks << ",\n";
        mf << "  \"moe_cooldown_s\": " << params.moe_cooldown_s << ",\n";
        mf << "  \"prompt_file\": \"" << json_escape(dp.prompt_file) << "\",\n";
        mf << "  \"n_prompt_tokens\": " << n_prompt << ",\n";
        mf << "  \"n_gen\": " << dp.n_gen << ",\n";
        mf << "  \"n_rows\": " << n_rows << ",\n";
        mf << "  \"warmup\": " << (dp.warmup ? "true" : "false") << ",\n";
        mf << "  \"ttft_ms\": " << ttft_ms << ",\n";
        mf << "  \"decode_ms\": " << decode_ms << ",\n";
        mf << "  \"decode_tps\": " << decode_tps << ",\n";
        mf << "  \"node_counts\": { \"prefill\": " << node_counts[0] << ", \"decode_last\": "
           << node_counts.back() << " },\n";
        mf << "  \"files\": [\n";
        mf << "    { \"name\": \"logits.bin\",    \"size\": " << (logits.size() * sizeof(float))
           << ", \"sha256\": \"" << sha256_file(dp.dump_out + "/logits.bin") << "\" },\n";
        mf << "    { \"name\": \"token_ids.bin\", \"size\": " << (ids.size() * sizeof(int32_t))
           << ", \"sha256\": \"" << sha256_file(dp.dump_out + "/token_ids.bin") << "\" }\n";
        mf << "  ]\n";
        mf << "}\n";
        if (!write_file_bytes(dp.dump_out + "/manifest.json", mf.str().c_str(), mf.str().size())) {
            std::fprintf(stderr, "step4_dump: cannot write manifest.json\n");
            return 1;
        }
    }

    std::fprintf(stderr, "step4_dump: done, %zu rows in %s\n", n_rows, dp.dump_out.c_str());
    return 0;
}
