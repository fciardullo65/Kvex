// Kvex state save/restore regression test (docs/KVEX_CROSS_SLOT_ISOLATION.md):
// the export/import of the logical K/V rows over the ring store.
//
// modes: default = dense raw pool (the production gather-fa config: ring store
//        + gather pool), --comp = compressed mode (ring store + LZ4 chunks).
//
// cases:
//   export identity: the exported rows equal the host reference bytes (the
//                    pool/arena/chunk/ring-tail sources read back the store)
//   roundtrip:       export -> grow -> import (rewind) -> re-export identity,
//                    the pool bytes match the reference at the next fill
//   scattered:       export with gaps -> import garbage -> import back ->
//                    full export identity (the gap rows keep the old content)
//   multistream:     export stream 1 -> corrupt stream 1 -> import back ->
//                    stream 1 identity + stream 0 untouched (cross-slot
//                    isolation)
//   small pool:      dense pool below the context: the tokens above the pool
//                    capacity live in the RAM arena (arena export/import path)

#include "kvex-api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// deterministic PRNG in [-1, 1)
static uint32_t rng_state = 0x9e3779b9u;
static float rand_f32() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / (float) 0x1000000 - 1.0f;
}

// first differing byte offset, SIZE_MAX when the buffers are equal
static size_t first_diff(const char * a, const char * b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            return i;
        }
    }
    return SIZE_MAX;
}

static void hexdump(const char * name, const char * buf) {
    printf("  %s ", name);
    for (int j = 0; j < 16; ++j) {
        printf("%02x", (unsigned char) buf[j]);
    }
    printf("\n");
}

// one registered ring cache of the test: the device ring store, the host
// reference of the full context and (dense mode) the device gather pool
struct store {
    int   n_stream   = 0;
    int   n_kv_max   = 0;
    int   n_prev[4]  = { 0, 0, 0, 0 };
    char * K         = nullptr;   // device ring store [n_stream][ring_size][bpt]
    char * V         = nullptr;
    char * Kh        = nullptr;   // host reference [n_stream][n_kv_max][bpt]
    char * Vh        = nullptr;
    char * pk        = nullptr;   // device gather pool [n_stream][pool_ctx][bpt]
    char * pv        = nullptr;
    uint32_t pool_ctx = 0;
    int32_t cache_id = -1;
    int32_t handle   = -1;
};

int main(int argc, char ** argv) {
    int   device     = 0;
    int   block_size = 1024;
    bool  comp       = false;

    const int   n_head     = 16;
    const int   n_head_kv  = 8;
    const int   head_dim   = 128;
    const int   ring_size  = 545;
    const int   mat_streams = 2;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "-d") && i + 1 < argc) { device     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) { block_size = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--comp"))             { comp       = true; }
    }

    if (head_dim != 128 && head_dim != 256) {
        fprintf(stderr, "TEST FAIL: head_dim must be 128 or 256\n");
        return 1;
    }

    // f16 store: 2 bytes per element (the test runs with k_q8 = v_q8 = false)
    const size_t elems = (size_t) n_head_kv * (size_t) head_dim;
    const size_t bpt   = elems * 2;

    int n_pass = 0, n_fail = 0;

    printf("kvex-state-test: mode %s, block %d, ring %d, bpt %zu\n",
            comp ? "comp" : "dense", block_size, ring_size, bpt);

    if (!kvex_kv_host_attn_init(block_size, comp, 0.0, mat_streams)) {
        fprintf(stderr, "TEST FAIL: manager init failed\n");
        return 1;
    }

    // the chunk size mirrors the manager's selection: the largest divisor of
    // the block that keeps one chunk at or below 64 KiB
    auto pool_cblk = [&]() -> int {
        const int limit = (int) (65536 / bpt);
        for (int d = block_size; d >= 1; --d) {
            if (block_size % d == 0 && d <= limit) {
                return d;
            }
        }
        return 1;
    };
    const int cblk = pool_cblk();
    const auto pool_ctx_of = [&](int n) -> uint32_t {
        return (uint32_t) (((n + cblk - 1) / cblk) * cblk);
    };

    if (cudaSetDevice(device) != cudaSuccess) {
        fprintf(stderr, "TEST FAIL: cudaSetDevice(%d) failed\n", device);
        return 1;
    }

    // register the cache + the layer (+ the gather pool in dense mode)
    auto setup = [&](store & st, int n_stream, int n_kv_max, uint32_t pool_ctx_req) -> bool {
        st.n_stream = n_stream;
        st.n_kv_max = n_kv_max;

        const size_t ref_bytes = (size_t) n_stream * n_kv_max * bpt;
        st.Kh = (char *) malloc(ref_bytes);
        st.Vh = (char *) malloc(ref_bytes);
        for (size_t i = 0; i < ref_bytes; ++i) {
            st.Kh[i] = (char) (rand_f32() * 256.0f);
            st.Vh[i] = (char) (rand_f32() * 256.0f);
        }

        const size_t ring_bytes = (size_t) n_stream * ring_size * bpt;
        if (cudaMalloc((void **) &st.K, ring_bytes) != cudaSuccess ||
            cudaMalloc((void **) &st.V, ring_bytes) != cudaSuccess) {
            fprintf(stderr, "TEST FAIL: ring store alloc failed\n");
            return false;
        }

        const bool dense = !comp;
        if (dense) {
            st.pool_ctx = pool_ctx_req;
            const size_t pool_bytes = (size_t) n_stream * st.pool_ctx * bpt;
            if (cudaMalloc((void **) &st.pk, pool_bytes) != cudaSuccess ||
                cudaMalloc((void **) &st.pv, pool_bytes) != cudaSuccess) {
                fprintf(stderr, "TEST FAIL: gather pool alloc failed\n");
                return false;
            }
            cudaMemset(st.pk, 0, pool_bytes);
            cudaMemset(st.pv, 0, pool_bytes);
        }

        const int64_t stride = (int64_t) ring_size * (int64_t) bpt;
        st.cache_id = kvex_kv_host_attn_register_cache(n_stream, 1, stride, stride,
                        n_head, n_head_kv, head_dim, false, false,
                        (uint32_t) ring_size, (uint32_t) n_kv_max);
        st.handle   = kvex_kv_host_attn_register_layer(st.K, st.V, st.cache_id);
        if (st.cache_id < 0 || st.handle < 0) {
            fprintf(stderr, "TEST FAIL: register failed (cache %d, handle %d)\n", st.cache_id, st.handle);
            return false;
        }
        if (dense) {
            kvex_kv_host_attn_set_gather_pool(st.handle, nullptr, st.pk, nullptr, st.pv,
                                              st.pool_ctx, st.pool_ctx);
        }
        return true;
    };

    auto teardown = [&](store & st) {
        cudaFree(st.K);
        cudaFree(st.V);
        cudaFree(st.pk);
        cudaFree(st.pv);
        free(st.Kh);
        free(st.Vh);
        st = store{};
    };

    // grow every stream to the given n_kv: the new rows go to the ring at
    // their absolute positions, then the fill advances the store state
    auto grow = [&](store & st, cudaStream_t stream, const int * n_kv_new) -> bool {
        for (int s = 0; s < st.n_stream; ++s) {
            for (int t = st.n_prev[s]; t < n_kv_new[s]; ++t) {
                const int p = t % ring_size;
                if (cudaMemcpy(st.K + ((size_t) s * ring_size + p) * bpt,
                               st.Kh + ((size_t) s * st.n_kv_max + t) * bpt, bpt,
                               cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(st.V + ((size_t) s * ring_size + p) * bpt,
                               st.Vh + ((size_t) s * st.n_kv_max + t) * bpt, bpt,
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    fprintf(stderr, "TEST FAIL: ring row copy failed\n");
                    return false;
                }
            }
            st.n_prev[s] = n_kv_new[s];
        }
        kvex_kv_host_attn_update_state(st.cache_id, 0, n_kv_new, st.n_stream);
        const bool ok = comp ?
            kvex_kv_host_attn_fill(st.handle, (void *) stream) :
            kvex_kv_host_attn_fill_ptrs(st.handle, (void *) stream, st.pk, st.pv);
        cudaStreamSynchronize(stream);
        return ok;
    };

    // export the rows of the ranges of one stream (store type bytes)
    auto export_rows = [&](store & st, int s_abs, bool is_k, const std::vector<std::pair<int, int>> & ranges,
                        int n_kv, std::vector<char> & out) -> bool {
        std::vector<int32_t> rf, rt;
        int64_t n_rows = 0;
        for (const auto & r : ranges) {
            rf.push_back(r.first);
            rt.push_back(r.second);
            n_rows += r.second - r.first;
        }
        out.resize((size_t) n_rows * bpt);
        return kvex_kv_host_attn_state_export(st.handle, s_abs, is_k,
                rf.data(), rt.data(), (int32_t) rf.size(), n_kv, out.data());
    };

    auto import_rows = [&](store & st, int s_abs, bool is_k, const std::vector<std::pair<int, int>> & ranges,
                        int n_kv, const std::vector<char> & in) -> bool {
        std::vector<int32_t> rf, rt;
        for (const auto & r : ranges) {
            rf.push_back(r.first);
            rt.push_back(r.second);
        }
        return kvex_kv_host_attn_state_import(st.handle, s_abs, is_k,
                rf.data(), rt.data(), (int32_t) rf.size(), n_kv, in.data());
    };

    // the reference rows of the ranges (for the byte comparison)
    auto ref_rows = [&](const store & st, int s_abs, bool is_k, const std::vector<std::pair<int, int>> & ranges,
                        std::vector<char> & out) {
        int64_t n_rows = 0;
        for (const auto & r : ranges) {
            n_rows += r.second - r.first;
        }
        out.resize((size_t) n_rows * bpt);
        const char * ref = is_k ? st.Kh : st.Vh;
        char * dst = out.data();
        for (const auto & r : ranges) {
            for (int t = r.first; t < r.second; ++t) {
                memcpy(dst, ref + ((size_t) s_abs * st.n_kv_max + t) * bpt, bpt);
                dst += bpt;
            }
        }
    };

    auto export_k = [&](store & st, int s_abs, const std::vector<std::pair<int, int>> & ranges,
                        int n_kv, std::vector<char> & out) -> bool {
        return export_rows(st, s_abs, true, ranges, n_kv, out);
    };

    auto export_v = [&](store & st, int s_abs, const std::vector<std::pair<int, int>> & ranges,
                        int n_kv, std::vector<char> & out) -> bool {
        return export_rows(st, s_abs, false, ranges, n_kv, out);
    };

    auto import_k = [&](store & st, int s_abs, const std::vector<std::pair<int, int>> & ranges,
                        int n_kv, const std::vector<char> & in) -> bool {
        return import_rows(st, s_abs, true, ranges, n_kv, in);
    };

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    // ------------------------------------------------------------------
    // case A: export identity (the sources read back the reference bytes)
    // ------------------------------------------------------------------
    {
        const char * name = "A export identity";
        store st;
        bool pass = setup(st, 1, 3272, pool_ctx_of(3272));
        size_t n_bad = 0;
        if (pass) {
            const std::vector<int> phases = { 512, 1024, 1536, 2048, 2560, 3072, 3272 };
            pass = true;
            for (int p : phases) {
                const int nk[1] = { p };
                pass = pass && grow(st, stream, nk);
            }
            std::vector<char> got, want, gotv, wantv;
            const std::vector<std::pair<int, int>> full = { { 0, 3272 } };
            pass = pass && export_k(st, 0, full, 3272, got);
            ref_rows(st, 0, true, full, want);
            n_bad = (got.size() == want.size()) ? (first_diff(got.data(), want.data(), got.size()) != SIZE_MAX ? 1 : 0) : 1;
            // the V tensor goes through the same sources (symmetric check)
            pass = pass && export_v(st, 0, full, 3272, gotv);
            ref_rows(st, 0, false, full, wantv);
            if (gotv.size() != wantv.size() || first_diff(gotv.data(), wantv.data(), gotv.size()) != SIZE_MAX) {
                fprintf(stderr, "  V export differs from the reference\n");
                n_bad++;
            }
        }
        printf("%-24s %s  bad=%zu\n", name, pass && n_bad == 0 ? "PASS" : "FAIL", n_bad);
        (pass && n_bad == 0) ? n_pass++ : n_fail++;
        teardown(st);
    }

    // ------------------------------------------------------------------
    // case B: roundtrip (export -> grow -> rewind import -> identity + pool)
    // ------------------------------------------------------------------
    {
        const char * name = "B roundtrip rewind";
        store st;
        bool pass = setup(st, 1, 3272, pool_ctx_of(3272));
        size_t n_bad = 0;
        if (pass) {
            const std::vector<int> up   = { 512, 1024, 1536, 2053 };
            const std::vector<int> down = { 2560, 3072, 3272 };
            pass = true;
            for (int p : up)   { const int nk[1] = { p }; pass = pass && grow(st, stream, nk); }
            for (int p : down) { const int nk[1] = { p }; pass = pass && grow(st, stream, nk); }

            // export the 2053-token state, then import it back over the 3272 one
            const std::vector<std::pair<int, int>> rng = { { 0, 2053 } };
            std::vector<char> a;
            pass = pass && export_k(st, 0, rng, 2053, a);

            // corrupt the store below the export: the ring window and the pool
            // rows, so a re-export that does not see the imported bytes fails
            std::vector<char> garbage((size_t) ring_size * bpt, (char) 0xAA);
            pass = pass && (cudaMemcpy(st.K, garbage.data(), garbage.size(), cudaMemcpyHostToDevice) == cudaSuccess);
            pass = pass && (cudaMemset(st.pk, 0xBB, (size_t) 2048 * bpt) == cudaSuccess);

            pass = pass && import_k(st, 0, rng, 2053, a);

            std::vector<char> b;
            pass = pass && export_k(st, 0, rng, 2053, b);
            if (b.size() == a.size() && first_diff(a.data(), b.data(), a.size()) != SIZE_MAX) {
                const size_t off = first_diff(a.data(), b.data(), a.size());
                fprintf(stderr, "  roundtrip first diff at byte %zu\n", off);
                hexdump("got ", b.data() + off);
                hexdump("want", a.data() + off);
                n_bad++;
            }

            // the next fill must materialize the pool from the restored state
            if (pass) {
                const int nk[1] = { 2053 };
                kvex_kv_host_attn_update_state(st.cache_id, 0, nk, 1);
                pass = pass && kvex_kv_host_attn_fill_ptrs(st.handle, (void *) stream, st.pk, st.pv);
                cudaStreamSynchronize(stream);

                std::vector<char> pool((size_t) 2053 * bpt);
                pass = pass && (cudaMemcpy(pool.data(), st.pk, pool.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
                std::vector<char> want;
                ref_rows(st, 0, true, rng, want);
                if (first_diff(pool.data(), want.data(), pool.size()) != SIZE_MAX) {
                    const size_t off = first_diff(pool.data(), want.data(), pool.size());
                    fprintf(stderr, "  pool first diff at byte %zu\n", off);
                    n_bad++;
                }
            }
        }
        printf("%-24s %s  bad=%zu\n", name, pass && n_bad == 0 ? "PASS" : "FAIL", n_bad);
        (pass && n_bad == 0) ? n_pass++ : n_fail++;
        teardown(st);
    }

    // ------------------------------------------------------------------
    // case C: scattered ranges (the gaps keep the old content)
    // ------------------------------------------------------------------
    {
        const char * name = "C scattered ranges";
        store st;
        bool pass = setup(st, 1, 3272, pool_ctx_of(3272));
        size_t n_bad = 0;
        if (pass) {
            const std::vector<int> phases = { 512, 1024, 1536, 2048, 2560, 3072, 3272 };
            pass = true;
            for (int p : phases) { const int nk[1] = { p }; pass = pass && grow(st, stream, nk); }

            const std::vector<std::pair<int, int>> full = { { 0, 3272 } };
            const std::vector<std::pair<int, int>> scat = { { 100, 300 }, { 500, 700 }, { 3200, 3272 } };

            std::vector<char> f0, a, f1, f2;
            pass = pass && export_k(st, 0, full, 3272, f0);
            pass = pass && export_k(st, 0, scat, 3272, a);

            // import garbage into the scattered ranges
            int64_t n_rows = 0;
            for (const auto & r : scat) { n_rows += r.second - r.first; }
            std::vector<char> garbage((size_t) n_rows * bpt, (char) 0xAA);
            pass = pass && import_k(st, 0, scat, 3272, garbage);

            // the covered rows hold the garbage, the gaps keep the old content
            pass = pass && export_k(st, 0, full, 3272, f1);
            {
                char * p = f1.data();
                size_t src = 0;
                for (const auto & r : scat) {
                    for (int t = r.first; t < r.second; ++t) {
                        if (memcmp(p, garbage.data() + src, bpt) != 0) {
                            fprintf(stderr, "  covered row %d differs from the garbage\n", t);
                            n_bad++;
                            break;
                        }
                        p += bpt;
                        src += bpt;
                    }
                }
                // the gaps: f1 must equal f0 outside the scattered ranges
                char * q = f1.data();
                const char * q0 = f0.data();
                for (int t = 0; t < 3272; ++t) {
                    bool covered = false;
                    for (const auto & r : scat) {
                        if (t >= r.first && t < r.second) { covered = true; break; }
                    }
                    if (!covered && memcmp(q, q0, bpt) != 0) {
                        fprintf(stderr, "  gap row %d changed\n", t);
                        n_bad++;
                        break;
                    }
                    q += bpt;
                }
            }

            // import the saved rows back: the full export must be identical
            pass = pass && import_k(st, 0, scat, 3272, a);
            pass = pass && export_k(st, 0, full, 3272, f2);
            if (f2.size() == f0.size() && first_diff(f0.data(), f2.data(), f0.size()) != SIZE_MAX) {
                const size_t off = first_diff(f0.data(), f2.data(), f0.size());
                fprintf(stderr, "  re-import first diff at byte %zu\n", off);
                n_bad++;
            }
        }
        printf("%-24s %s  bad=%zu\n", name, pass && n_bad == 0 ? "PASS" : "FAIL", n_bad);
        (pass && n_bad == 0) ? n_pass++ : n_fail++;
        teardown(st);
    }

    // ------------------------------------------------------------------
    // case D: multistream isolation (stream 0 untouched by stream 1 restore)
    // ------------------------------------------------------------------
    {
        const char * name = "D multistream isolation";
        store st;
        bool pass = setup(st, 2, 3072, pool_ctx_of(3072));
        size_t n_bad = 0;
        if (pass) {
            // stream 0 stops at 2048, stream 1 grows to 3072
            const std::vector<int> phases = { 512, 1024, 1536, 2048, 2560, 3072 };
            pass = true;
            for (int p : phases) {
                const int nk[2] = { std::min(p, 2048), p };
                pass = pass && grow(st, stream, nk);
            }

            const std::vector<std::pair<int, int>> full0 = { { 0, 2048 } };
            const std::vector<std::pair<int, int>> full1 = { { 0, 3072 } };

            std::vector<char> a0, a1, b0, b1;
            pass = pass && export_k(st, 0, full0, 2048, a0);
            pass = pass && export_k(st, 1, full1, 3072, a1);

            // the export identity of both streams against the reference
            {
                std::vector<char> w0, w1;
                ref_rows(st, 0, true, full0, w0);
                ref_rows(st, 1, true, full1, w1);
                if (first_diff(a0.data(), w0.data(), a0.size()) != SIZE_MAX) { fprintf(stderr, "  stream 0 export differs\n"); n_bad++; }
                if (first_diff(a1.data(), w1.data(), a1.size()) != SIZE_MAX) { fprintf(stderr, "  stream 1 export differs\n"); n_bad++; }
            }

            // corrupt stream 1, then restore it from the saved state
            int64_t n_rows = 3072;
            std::vector<char> garbage((size_t) n_rows * bpt, (char) 0xAA);
            pass = pass && import_k(st, 1, full1, 3072, garbage);
            pass = pass && import_k(st, 1, full1, 3072, a1);

            pass = pass && export_k(st, 1, full1, 3072, b1);
            pass = pass && export_k(st, 0, full0, 2048, b0);

            if (first_diff(a1.data(), b1.data(), a1.size()) != SIZE_MAX) { fprintf(stderr, "  stream 1 not restored\n"); n_bad++; }
            if (first_diff(a0.data(), b0.data(), a0.size()) != SIZE_MAX) { fprintf(stderr, "  stream 0 changed (cross-slot leak)\n"); n_bad++; }
        }
        printf("%-24s %s  bad=%zu\n", name, pass && n_bad == 0 ? "PASS" : "FAIL", n_bad);
        (pass && n_bad == 0) ? n_pass++ : n_fail++;
        teardown(st);
    }

    // ------------------------------------------------------------------
    // case E: small pool (the tokens above the pool capacity live in the arena)
    // ------------------------------------------------------------------
    if (!comp) {
        const char * name = "E small pool arena";
        store st;
        bool pass = setup(st, 1, 3272, 1024);
        size_t n_bad = 0;
        if (pass) {
            const std::vector<int> phases = { 512, 1024, 1536, 2048, 2560, 3072, 3272 };
            pass = true;
            for (int p : phases) { const int nk[1] = { p }; pass = pass && grow(st, stream, nk); }

            // export identity over the pool + arena + ring tail sources
            const std::vector<std::pair<int, int>> full = { { 0, 3272 } };
            std::vector<char> got, want;
            pass = pass && export_k(st, 0, full, 3272, got);
            ref_rows(st, 0, true, full, want);
            if (first_diff(got.data(), want.data(), got.size()) != SIZE_MAX) {
                const size_t off = first_diff(got.data(), want.data(), got.size());
                fprintf(stderr, "  arena export first diff at byte %zu\n", off);
                n_bad++;
            }

            // rewind to 2053: the arena holds [1024, 2048), the ring the tail
            const std::vector<std::pair<int, int>> rng = { { 0, 2053 } };
            std::vector<char> a, b;
            pass = pass && export_k(st, 0, rng, 2053, a);
            pass = pass && import_k(st, 0, rng, 2053, a);
            pass = pass && export_k(st, 0, rng, 2053, b);
            if (first_diff(a.data(), b.data(), a.size()) != SIZE_MAX) { fprintf(stderr, "  arena roundtrip differs\n"); n_bad++; }

            // the next fill appends the tail to the arena: the pool and the
            // arena must hold the reference bytes
            if (pass) {
                const int nk[1] = { 2053 };
                kvex_kv_host_attn_update_state(st.cache_id, 0, nk, 1);
                pass = pass && kvex_kv_host_attn_fill_ptrs(st.handle, (void *) stream, st.pk, st.pv);
                cudaStreamSynchronize(stream);

                uint32_t n_vram_k = 0, n_vram_v = 0, ram_ctx_k = 0, ram_ctx_v = 0;
                const void * ram_k = nullptr, * ram_v = nullptr;
                pass = pass && kvex_kv_host_attn_gather_tiers(st.handle, &n_vram_k, &n_vram_v,
                        &ram_k, &ram_v, &ram_ctx_k, &ram_ctx_v);
                if (pass) {
                    // the pool holds [0, 1024), the arena [1024, 2053)
                    std::vector<char> pool((size_t) 1024 * bpt);
                    pass = pass && (cudaMemcpy(pool.data(), st.pk, pool.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
                    std::vector<char> want0;
                    ref_rows(st, 0, true, { { 0, 1024 } }, want0);
                    if (first_diff(pool.data(), want0.data(), pool.size()) != SIZE_MAX) { fprintf(stderr, "  pool differs after the arena rewind\n"); n_bad++; }

                    const size_t n_a = (size_t) (2053 - 1024);
                    std::vector<char> want1;
                    ref_rows(st, 0, true, { { 1024, 2053 } }, want1);
                    if (first_diff((const char *) ram_k, want1.data(), n_a * bpt) != SIZE_MAX) { fprintf(stderr, "  arena differs after the rewind fill\n"); n_bad++; }
                }
            }
        }
        printf("%-24s %s  bad=%zu\n", name, pass && n_bad == 0 ? "PASS" : "FAIL", n_bad);
        (pass && n_bad == 0) ? n_pass++ : n_fail++;
        teardown(st);
    }

    cudaStreamDestroy(stream);

    printf("%d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}