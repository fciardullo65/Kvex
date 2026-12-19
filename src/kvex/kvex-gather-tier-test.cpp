// Kvex gather-FA tier gate (Inc 3 Passo B): the dense pool + pinned RAM arena
// split of the manager write path.
//
// The pool is small (a few chunks): the tokens at or above the pool capacity
// are appended to the pinned RAM arena (one-shot D2H, each token once), the
// arena grows on demand, and kvex_kv_host_attn_gather_tiers reports the split.
// The full context (pool prefix + arena suffix) must equal the host reference
// byte for byte, verified after every phase.
//
// cases (all on the -d device, f16 and q8_0):
//   spill:      small pool, phases past the capacity
//   growth:     phases that force repeated arena grows
//   grow-over:  spill, then the pool is re-set 2x larger (gather_migrate +
//               set_gather_pool): the overlapping arena range migrates back
//               into the pool, the rest shifts to the new bound
//   rollback:   spill, then n_kv shrinks (comp_rewind) and grows again: the
//               prefix below the truncation stays byte-identical
//   no-spill:   pool = full ctx: backward compat, the arena stays null
//
// The test drives the manager directly (no llama graph): ring store on the
// device, host reference, fill_ptrs into the pool.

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
static uint32_t rng_state = 0x12345678u;
static float rand_f32() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / (float) 0x1000000 - 1.0f;
}

static int n_pass = 0, n_fail = 0;

// the chunk size selection mirrors the manager: the largest divisor of the
// block that keeps one chunk at or below 64 KiB
static int pool_cblk(int block_size, size_t bpt) {
    const int limit = (int) (65536 / bpt);
    for (int d = block_size; d >= 1; --d) {
        if (block_size % d == 0 && d <= limit) {
            return d;
        }
    }
    return 1;
}

int main(int argc, char ** argv) {
    int device     = 0;
    int block_size = 1024;
    int n_head     = 16;
    int n_head_kv  = 8;
    int head_dim   = 128;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "-d")   && i + 1 < argc) { device     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-b")   && i + 1 < argc) { block_size = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-nh")  && i + 1 < argc) { n_head     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-nhk") && i + 1 < argc) { n_head_kv  = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-hd")  && i + 1 < argc) { head_dim   = atoi(argv[++i]); }
    }

    if (head_dim != 128 && head_dim != 256) {
        fprintf(stderr, "TEST FAIL: head_dim must be 128 or 256\n");
        return 1;
    }

    int n_dev = 0;
    cudaGetDeviceCount(&n_dev);
    if (n_dev == 0) {
        fprintf(stderr, "TEST FAIL: no CUDA device\n");
        return 1;
    }
    if (device < 0 || device >= n_dev) {
        fprintf(stderr, "TEST FAIL: device %d out of range (0..%d)\n", device, n_dev - 1);
        return 1;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        fprintf(stderr, "TEST FAIL: cudaSetDevice(%d)\n", device);
        return 1;
    }

    const int mat_streams = 1;
    if (!kvex_kv_host_attn_init(block_size, false, 0.0, mat_streams)) {
        fprintf(stderr, "TEST FAIL: manager init failed\n");
        return 1;
    }

    const size_t elems = (size_t) n_head_kv * head_dim;

    // run one tier case: pool_chunks = pool capacity in chunks (0 = full ctx,
    // no spill); regrow_at = 0-based phase index after which the pool is
    // re-set 2x larger through gather_migrate + set_gather_pool
    auto run_tier_case = [&](const char * name, bool q8, int pool_chunks,
                             const std::vector<int> & phases, int regrow_at) {
        const size_t bpt      = q8 ? elems / 32 * 34 : elems * 2;
        const int    cblk     = pool_cblk(block_size, bpt);
        const int    n_kv_max = phases.back();
        const uint32_t full_ctx = (uint32_t) (((n_kv_max + cblk - 1) / cblk) * cblk);
        uint32_t pool_ctx = pool_chunks > 0 ? (uint32_t) pool_chunks * cblk : full_ctx;
        pool_ctx = std::min(pool_ctx, full_ctx);

        // the ring must hold the largest phase delta plus one chunk: the fill
        // reads from the old n_compressed on (the chunks of the phase)
        int max_delta = 0, n_prev0 = 0;
        for (int p : phases) {
            max_delta = std::max(max_delta, p - n_prev0);
            n_prev0   = p;
        }
        const int ring_size = max_delta + 2 * cblk;

        char * Kh = (char *) malloc((size_t) n_kv_max * bpt);
        char * Vh = (char *) malloc((size_t) n_kv_max * bpt);
        for (size_t i = 0; i < (size_t) n_kv_max * bpt; ++i) {
            Kh[i] = (char) (rand_f32() * 256.0f);
            Vh[i] = (char) (rand_f32() * 256.0f);
        }

        char * Kring = nullptr, * Vring = nullptr;
        char * pk = nullptr, * pv = nullptr;
        bool pass = cudaMalloc(&Kring, (size_t) ring_size * bpt) == cudaSuccess
                 && cudaMalloc(&Vring, (size_t) ring_size * bpt) == cudaSuccess
                 && cudaMalloc(&pk, (size_t) pool_ctx * bpt) == cudaSuccess
                 && cudaMalloc(&pv, (size_t) pool_ctx * bpt) == cudaSuccess;
        if (!pass) {
            fprintf(stderr, "TEST FAIL: alloc failed for %s\n", name);
            n_fail++;
            free(Kh); free(Vh);
            cudaFree(Kring); cudaFree(Vring); cudaFree(pk); cudaFree(pv);
            return;
        }
        cudaMemset(pk, 0, (size_t) pool_ctx * bpt);
        cudaMemset(pv, 0, (size_t) pool_ctx * bpt);

        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);

        const int64_t stride = (int64_t) ring_size * bpt;
        const int32_t cache_id = kvex_kv_host_attn_register_cache(1, 1, stride, stride,
                                                                   n_head, n_head_kv, head_dim, q8, q8,
                                                                   (uint32_t) ring_size, (uint32_t) n_kv_max);
        const int32_t handle = kvex_kv_host_attn_register_layer(Kring, Vring, cache_id);
        pass = pass && cache_id >= 0 && handle >= 0;
        if (!pass) {
            fprintf(stderr, "TEST FAIL: register failed for %s\n", name);
            n_fail++;
            cudaStreamDestroy(stream);
            cudaFree(pk);
            cudaFree(pv);
            cudaFree(Kring);
            cudaFree(Vring);
            free(Kh);
            free(Vh);
            return;
        }
        kvex_kv_host_attn_set_gather_pool(handle, nullptr, pk, nullptr, pv, pool_ctx, pool_ctx);

        // the current pool pointers (they change on the regrow)
        const char * cur_pk = pk;
        const char * cur_pv = pv;
        uint32_t cur_ctx = pool_ctx;

        char * hbuf  = (char *) malloc((size_t) full_ctx * bpt);
        char * hbufv = (char *) malloc((size_t) full_ctx * bpt);
        size_t n_bad = 0;

        // verify the full context: pool prefix + arena suffix == reference
        auto verify = [&](int n_cur) {
            uint32_t n_vram_k = 0, n_vram_v = 0, ram_ctx_k = 0, ram_ctx_v = 0;
            const void * rk = nullptr, * rv = nullptr;
            if (!kvex_kv_host_attn_gather_tiers(handle, &n_vram_k, &n_vram_v, &rk, &rv, &ram_ctx_k, &ram_ctx_v)) {
                printf("  verify(%d): gather_tiers failed\n", n_cur);
                n_bad++;
                return;
            }
            if (n_vram_k != cur_ctx || n_vram_v != cur_ctx) {
                printf("  verify(%d): boundary %u/%u != pool %u\n", n_cur, n_vram_k, n_vram_v, cur_ctx);
                n_bad++;
            }
            // the arena must be allocated and big enough for the spilled tokens
            if (n_cur > (int) n_vram_k && (!rk || ram_ctx_k < (uint32_t) (n_cur - (int) n_vram_k))) {
                printf("  verify(%d): arena K missing or small (ctx %u)\n", n_cur, ram_ctx_k);
                n_bad++;
            }
            if (n_cur > (int) n_vram_v && (!rv || ram_ctx_v < (uint32_t) (n_cur - (int) n_vram_v))) {
                printf("  verify(%d): arena V missing or small (ctx %u)\n", n_cur, ram_ctx_v);
                n_bad++;
            }
            // pool prefix: D2H the used region, compare token by token
            const int n_pool = std::min(n_cur, (int) cur_ctx);
            if (n_pool > 0) {
                cudaMemcpy(hbuf,  cur_pk, (size_t) n_pool * bpt, cudaMemcpyDeviceToHost);
                cudaMemcpy(hbufv, cur_pv, (size_t) n_pool * bpt, cudaMemcpyDeviceToHost);
                for (int t = 0; t < n_pool; ++t) {
                    if (memcmp(hbuf  + (size_t) t * bpt, Kh + (size_t) t * bpt, bpt) != 0 ||
                        memcmp(hbufv + (size_t) t * bpt, Vh + (size_t) t * bpt, bpt) != 0) {
                        n_bad++;
                    }
                }
            }
            // arena suffix: pinned host memory, read directly (stream 0)
            for (int t = std::max(0, (int) n_vram_k); t < n_cur; ++t) {
                const char * ak = (const char *) rk + ((size_t) (t - (int) n_vram_k)) * bpt;
                const char * av = (const char *) rv + ((size_t) (t - (int) n_vram_v)) * bpt;
                if (memcmp(ak, Kh + (size_t) t * bpt, bpt) != 0 ||
                    memcmp(av, Vh + (size_t) t * bpt, bpt) != 0) {
                    n_bad++;
                }
            }
        };

        int n_prev = 0;
        for (size_t pi = 0; pi < phases.size() && pass; ++pi) {
            const int n_kv_new = phases[pi];
            // write the new tokens to the ring at their absolute positions
            for (int t = n_prev; t < n_kv_new; ++t) {
                const int p = t % ring_size;
                cudaMemcpy(Kring + (size_t) p * bpt, Kh + (size_t) t * bpt, bpt, cudaMemcpyHostToDevice);
                cudaMemcpy(Vring + (size_t) p * bpt, Vh + (size_t) t * bpt, bpt, cudaMemcpyHostToDevice);
            }
            n_prev = n_kv_new;
            kvex_kv_host_attn_update_state(cache_id, 0, &n_kv_new, 1);
            const bool ok = kvex_kv_host_attn_fill_ptrs(handle, (void *) stream, (void *) cur_pk, (void *) cur_pv);
            cudaStreamSynchronize(stream);
            pass = ok;
            if (!pass) {
                printf("  fill failed at phase %d\n", n_kv_new);
                break;
            }
            verify(n_kv_new);

            // regrow: 2x the pool through the production sequence (migrate the
            // old pool D2D, then re-set: the manager migrates the overlapping
            // arena range back into the pool and shifts the rest)
            if (regrow_at >= 0 && (int) pi == regrow_at) {
                const uint32_t new_ctx = std::min(cur_ctx * 2, full_ctx);
                char * pk2 = nullptr, * pv2 = nullptr;
                if (new_ctx > cur_ctx &&
                    cudaMalloc(&pk2, (size_t) new_ctx * bpt) == cudaSuccess &&
                    cudaMalloc(&pv2, (size_t) new_ctx * bpt) == cudaSuccess &&
                    kvex_kv_host_attn_gather_migrate(pk, pv, cur_ctx, cur_ctx, pk2, pv2, new_ctx, new_ctx,
                                                     1, bpt, bpt)) {
                    cur_pk = pk2;
                    cur_pv = pv2;
                    cur_ctx = new_ctx;
                    kvex_kv_host_attn_set_gather_pool(handle, nullptr, pk2, nullptr, pv2, new_ctx, new_ctx);
                    verify(n_kv_new);
                } else {
                    printf("  regrow failed at phase %d\n", n_kv_new);
                    pass = false;
                }
            }
        }

        // no-spill: the arena must never have been allocated
        if (pass && pool_chunks == 0) {
            const void * rk = nullptr, * rv = nullptr;
            uint32_t ram_ctx_k = 1, ram_ctx_v = 1;
            kvex_kv_host_attn_gather_tiers(handle, nullptr, nullptr, &rk, &rv, &ram_ctx_k, &ram_ctx_v);
            if (rk || rv || ram_ctx_k || ram_ctx_v) {
                printf("  no-spill: the arena was allocated (rk=%p rv=%p ctx=%u/%u)\n", rk, rv, ram_ctx_k, ram_ctx_v);
                n_bad++;
            }
        }

        printf("%-24s %s  bad_tokens=%zu  (pool %u tok, %zu phases)\n",
               name, (pass && n_bad == 0) ? "PASS" : "FAIL", n_bad, cur_ctx, phases.size());
        if (pass && n_bad == 0) {
            n_pass++;
        } else {
            n_fail++;
        }

        free(hbuf);
        free(hbufv);
        free(Kh);
        free(Vh);
        cudaStreamDestroy(stream);
        cudaFree(pk);
        cudaFree(pv);
        cudaFree(Kring);
        cudaFree(Vring);
    };

    const int cblk = pool_cblk(block_size, (elems / 32) * 34);   // q8 and f16 share it for the common shapes

    for (int q8 = 0; q8 < 2; ++q8) {
        const std::string suffix = q8 ? " q8" : " f16";

        {
            std::string name = std::string("spill") + suffix;
            run_tier_case(name.c_str(), q8 != 0, 2, { 5 * cblk, 10 * cblk, 15 * cblk }, -1);
        }
        {
            // the arena grows repeatedly: each phase needs more than 2x the
            // previous capacity
            std::string name = std::string("growth") + suffix;
            run_tier_case(name.c_str(), q8 != 0, 1, { cblk + 1, 3 * cblk, 5 * cblk, 8 * cblk }, -1);
        }
        {
            // spill, then the pool doubles under the arena: the overlapping
            // range migrates back into the pool, the rest shifts
            std::string name = std::string("grow-over") + suffix;
            run_tier_case(name.c_str(), q8 != 0, 2, { 5 * cblk, 7 * cblk, 9 * cblk }, 0);
        }
        {
            // rollback (spec): n_kv shrinks (comp_rewind drops the chunks past
            // the truncation, the prefix stays), then grows again: the region
            // below the truncation must stay byte-identical, the region past it
            // is rewritten coherently (the immutability audit exception (b))
            std::string name = std::string("rollback") + suffix;
            run_tier_case(name.c_str(), q8 != 0, 2, { 5 * cblk, 8 * cblk, 6 * cblk, 9 * cblk }, -1);
        }
        {
            // backward compat: the pool holds the full ctx, no arena
            std::string name = std::string("no-spill") + suffix;
            run_tier_case(name.c_str(), q8 != 0, 0, { 5 * cblk, 10 * cblk }, -1);
        }
    }

    printf("\n%d/%d cases passed\n", n_pass, n_pass + n_fail);
    return n_fail == 0 ? 0 : 1;
}
