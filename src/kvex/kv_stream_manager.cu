#include "kv_stream_manager.h"

#include "kvex_fa_kernel.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace kvex {

namespace {

// log a CUDA error and return the given value; the manager must not abort the host app
#define KVEX_CUDA_CHECK(expr, ret) \
    do { \
        cudaError_t err_ = (expr); \
        if (err_ != cudaSuccess) { \
            fprintf(stderr, "[KVEX] CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            return ret; \
        } \
    } while (0)

} // namespace

kv_stream_manager::~kv_stream_manager() {
    shutdown();
}

bool kv_stream_manager::init(const kv_host_params & p) {
    if (initialized) {
        return true;
    }

    if (p.block_size < 256 || p.block_size > 4096) {
        fprintf(stderr, "[KVEX] unsupported block_size %d (required range 256..4096)\n", p.block_size);
        return false;
    }

    params      = p;
    initialized = true;

    // dev-only: dump the host store on the first decode step
    dump_dir[0]   = 0;
    dump_pending  = false;
    if (const char * env = std::getenv("KVEX_DUMP_KV")) {
        snprintf(dump_dir, sizeof(dump_dir), "%s", env);
        dump_pending = true;
        fprintf(stderr, "[KVEX] KVEX_DUMP_KV set: the host store will be dumped to %s\n", dump_dir);
    }

    fprintf(stderr, "[KVEX] Manager initialized (block %d)\n", p.block_size);
    return true;
}

void kv_stream_manager::shutdown() {
    if (!initialized) {
        return;
    }

    // the staging is device memory: free each set on the device it was allocated on
    for (cache_entry & c : caches) {
        for (auto & entry : c.staging) {
            cudaSetDevice(entry.first);
            for (int i = 0; i < 2; ++i) {
                if (entry.second.k_q8[i]) {
                    cudaFree(entry.second.k_q8[i]);
                }
                if (entry.second.v_q8[i]) {
                    cudaFree(entry.second.v_q8[i]);
                }
                if (entry.second.k_f16[i]) {
                    cudaFree(entry.second.k_f16[i]);
                }
                if (entry.second.v_f16[i]) {
                    cudaFree(entry.second.v_f16[i]);
                }
            }
        }
    }
    caches.clear();
    layers.clear();
    initialized = false;

    fprintf(stderr, "[KVEX] Manager shut down\n");
}

bool kv_stream_manager::is_initialized() const {
    return initialized;
}

int32_t kv_stream_manager::register_cache(int n_stream, int64_t k_stream_stride, int64_t v_stream_stride,
                                          int n_head, int n_head_kv, int head_dim,
                                          bool k_q8, bool v_q8) {
    if (!initialized || n_stream <= 0 || k_stream_stride <= 0 || v_stream_stride <= 0) {
        return -1;
    }
    if (head_dim != 128 && head_dim != 256) {
        fprintf(stderr, "[KVEX] unsupported head_dim %d (the streaming kernel requires 128 or 256)\n", head_dim);
        return -1;
    }
    if (n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0) {
        fprintf(stderr, "[KVEX] invalid head counts (%d/%d)\n", n_head, n_head_kv);
        return -1;
    }
    // q8_0 quantizes in 32-element blocks, so the head_dim must be a multiple of 32
    if ((k_q8 || v_q8) && head_dim % 32 != 0) {
        fprintf(stderr, "[KVEX] q8_0 KV requires a head_dim that is a multiple of 32 (got %d)\n", head_dim);
        return -1;
    }

    cache_entry c;
    c.n_stream        = n_stream;
    c.k_stream_stride = k_stream_stride;
    c.v_stream_stride = v_stream_stride;
    c.n_head          = n_head;
    c.n_head_kv       = n_head_kv;
    c.head_dim        = head_dim;
    c.k_q8            = k_q8;
    c.v_q8            = v_q8;
    c.s0              = 0;
    c.ns              = 0;
    c.n_kv.resize(n_stream, 0);

    caches.push_back(std::move(c));
    return (int32_t) caches.size() - 1;
}

int32_t kv_stream_manager::register_layer(const void * k, const void * v, int32_t cache_id) {
    if (!initialized || !k || !v || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return -1;
    }

    layers.push_back(layer_entry{k, v, cache_id});
    return (int32_t) layers.size() - 1;
}

int32_t kv_stream_manager::handle_for(const void * k) const {
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].k == k) {
            return (int32_t) i;
        }
    }
    return -1;
}

void kv_stream_manager::update_state(int32_t cache_id, int s0, const int * n_kv_per_stream, int n_stream) {
    if (!initialized || !n_kv_per_stream || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return;
    }

    cache_entry & c = caches[cache_id];
    if (s0 < 0 || n_stream <= 0 || s0 + n_stream > c.n_stream) {
        return;
    }

    c.s0 = s0;
    c.ns = n_stream;
    for (int s = 0; s < n_stream; ++s) {
        c.n_kv[s0 + s] = n_kv_per_stream[s];
    }
}

bool kv_stream_manager::attn(int32_t handle, void * comp_stream,
                             const float * q_dev, float * out_dev,
                             int n_q, int n_stream,
                             int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                             float scale) {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        fprintf(stderr, "[KVEX] attn with an invalid handle %d\n", handle);
        return false;
    }
    if (n_q <= 0 || n_stream <= 0) {
        return false;
    }

    const layer_entry & l = layers[handle];
    cache_entry & c = caches[l.cache_id];
    if (n_stream != c.ns) {
        fprintf(stderr, "[KVEX] n_stream %d != ubatch n_stream %d\n", n_stream, c.ns);
        return false;
    }

    // the backend sets the current device for this op; stream to it
    int dev;
    KVEX_CUDA_CHECK(cudaGetDevice(&dev), false);

    // the staging is device memory: allocate it on first use per device
    // the F16 slots are always allocated; the q8_0 slots only when that store
    // is q8_0 (the dequant output lands in the F16 slot)
    auto it = c.staging.find(dev);
    if (it == c.staging.end()) {
        const size_t slot_f16 = (size_t) params.block_size * (size_t) c.n_head_kv * (size_t) c.head_dim * sizeof(half);
        const size_t slot_q8  = (size_t) params.block_size * (size_t) c.n_head_kv * ((size_t) c.head_dim / 32) * 34;
        device_staging stg;
        bool ok = true;
        for (int i = 0; i < 2 && ok; ++i) {
            stg.k_q8[i]  = nullptr;
            stg.v_q8[i]  = nullptr;
            stg.k_f16[i] = nullptr;
            stg.v_f16[i] = nullptr;
            if (c.k_q8) { ok = (cudaMalloc(&stg.k_q8[i], slot_q8) == cudaSuccess); }
            if (ok && c.v_q8) { ok = (cudaMalloc(&stg.v_q8[i], slot_q8) == cudaSuccess); }
            if (ok) { ok = (cudaMalloc(&stg.k_f16[i], slot_f16) == cudaSuccess); }
            if (ok) { ok = (cudaMalloc(&stg.v_f16[i], slot_f16) == cudaSuccess); }
        }
        if (!ok) {
            for (int j = 0; j < 2; ++j) {
                if (stg.k_q8[j]) { cudaFree(stg.k_q8[j]); }
                if (stg.v_q8[j]) { cudaFree(stg.v_q8[j]); }
                if (stg.k_f16[j]) { cudaFree(stg.k_f16[j]); }
                if (stg.v_f16[j]) { cudaFree(stg.v_f16[j]); }
            }
            fprintf(stderr, "[KVEX] staging alloc failed (%zu bytes per F16 slot)\n", slot_f16);
            return false;
        }
        fprintf(stderr, "[KVEX] cache %d: staging allocated on device %d (%zu bytes per F16 slot%s)\n",
                l.cache_id, dev, slot_f16, (c.k_q8 || c.v_q8) ? ", with q8_0 slots" : "");
        it = c.staging.emplace(dev, stg).first;
    }
    const device_staging & stg = it->second;

    cudaStream_t s = (cudaStream_t) comp_stream;

    const int hd        = c.head_dim;
    const int n_head    = c.n_head;
    const int n_head_kv = c.n_head_kv;
    const int block     = params.block_size;

    // q strides in elements (the tensor strides are in bytes)
    const int64_t q_nb1_el = q_nb1 / sizeof(float);
    const int64_t q_nb2_el = q_nb2 / sizeof(float);
    const int64_t q_nb3_el = q_nb3 / sizeof(float);

    // out is the FA layout [head_dim, n_head, n_q, n_stream], contiguous
    const size_t out_slab = (size_t) hd * (size_t) n_head * (size_t) n_q;

    // online-softmax workspace for one pass, reused across the streams
    const size_t n_acc = (size_t) n_q * (size_t) n_head * (size_t) hd;
    const size_t n_m   = (size_t) n_q * (size_t) n_head;

    float * acc = nullptr;
    float * mst = nullptr;
    float * lst = nullptr;
    KVEX_CUDA_CHECK(cudaMallocAsync(&acc, n_acc * sizeof(float), s), false);
    KVEX_CUDA_CHECK(cudaMallocAsync(&mst, n_m * sizeof(float), s), false);
    KVEX_CUDA_CHECK(cudaMallocAsync(&lst, n_m * sizeof(float), s), false);

    // load one KV block of a single tensor (K or V) into the staging slots for
    // block b_idx. if the store is q8_0, copy the q8_0 bytes then dequantize
    // them into the F16 slot; otherwise copy the F16 bytes straight into the
    // F16 slot (byte-identical to the original single-type copy)
    const auto load_block = [&](bool is_q8, const char * hp, void * q8_slot, void * f16_slot,
                                int b_idx, int n_act) -> bool {
        const size_t elems_per_token = (size_t) n_head_kv * (size_t) hd;
        const size_t bytes_per_token = is_q8 ? (elems_per_token / 32) * 34 : elems_per_token * sizeof(half);
        const size_t off = (size_t) b_idx * block * bytes_per_token;
        const size_t nb  = (size_t) n_act * bytes_per_token;
        if (is_q8) {
            if (cudaMemcpyAsync(q8_slot, hp + off, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                fprintf(stderr, "[KVEX] H2D copy failed (q8_0 block %d)\n", b_idx);
                return false;
            }
            kvex_fa_launch_dequant_q8(q8_slot, (half *) f16_slot, n_act * (int) elems_per_token, s);
        } else {
            if (cudaMemcpyAsync(f16_slot, hp + off, nb, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                fprintf(stderr, "[KVEX] H2D copy failed (F16 block %d)\n", b_idx);
                return false;
            }
        }
        return true;
    };

    for (int st = 0; st < c.ns; ++st) {
        const int s_abs  = c.s0 + st;
        const int n_kv_s = c.n_kv[s_abs];

        const char  * k_s = (const char *) l.k + (size_t) s_abs * c.k_stream_stride;
        const char  * v_s = (const char *) l.v + (size_t) s_abs * c.v_stream_stride;
        const float * q_s = q_dev + (size_t) st * q_nb3_el;
        float       * o_s = out_dev + (size_t) st * out_slab;

        if (n_kv_s <= 0) {
            // no valid KV: this stream's output rows are zero
            KVEX_CUDA_CHECK(cudaMemsetAsync(o_s, 0, out_slab * sizeof(float), s), false);
            continue;
        }

        kvex_fa_launch_reset(acc, mst, lst, n_q, n_head, hd, s);

        const int n_blocks = (n_kv_s + block - 1) / block;

        // load block 0 into slot 0 before the loop starts
        if (!load_block(c.k_q8, k_s, stg.k_q8[0], stg.k_f16[0], 0, std::min(block, n_kv_s))) {
            return false;
        }
        if (!load_block(c.v_q8, v_s, stg.v_q8[0], stg.v_f16[0], 0, std::min(block, n_kv_s))) {
            return false;
        }

        for (int b = 0; b < n_blocks; ++b) {
            // prefetch block b+1 into the other slot; everything is enqueued on
            // s, so the copy into slot (b+1)&1 cannot race the kernel of b&1
            if (b + 1 < n_blocks) {
                const int n_act = std::min(block, n_kv_s - (b + 1) * block);
                if (!load_block(c.k_q8, k_s, stg.k_q8[(b + 1) & 1], stg.k_f16[(b + 1) & 1], b + 1, n_act)) {
                    return false;
                }
                if (!load_block(c.v_q8, v_s, stg.v_q8[(b + 1) & 1], stg.v_f16[(b + 1) & 1], b + 1, n_act)) {
                    return false;
                }
            }

            const int b_act = std::min(block, n_kv_s - b * block);
            kvex_fa_launch_block(q_s, (const half *) stg.k_f16[b & 1], (const half *) stg.v_f16[b & 1],
                    acc, mst, lst, scale,
                    n_q, n_head, n_head_kv, hd, b_act, b * block, n_kv_s - n_q,
                    q_nb1_el, q_nb2_el, (size_t) block, s);
        }

        kvex_fa_launch_finalize(acc, lst, o_s, n_q, n_head, hd, s);
    }

    KVEX_CUDA_CHECK(cudaFreeAsync(acc, s), false);
    KVEX_CUDA_CHECK(cudaFreeAsync(mst, s), false);
    KVEX_CUDA_CHECK(cudaFreeAsync(lst, s), false);

    // dev-only: on the first decode step the prefill is done, so the host
    // store is complete; dump it for offline analysis
    if (dump_pending && n_q == 1 && c.n_kv[c.s0] > 1) {
        KVEX_CUDA_CHECK(cudaStreamSynchronize(s), false);
        for (size_t i = 0; i < layers.size(); ++i) {
            const layer_entry & le = layers[i];
            const cache_entry & ce = caches[le.cache_id];
            const int n_kv_s = ce.n_kv[ce.s0];
            if (n_kv_s <= 0) {
                continue;
            }
            const size_t elems = (size_t) ce.n_head_kv * (size_t) ce.head_dim;
            const char * k_s   = (const char *) le.k + (size_t) ce.s0 * ce.k_stream_stride;
            const char * v_s   = (const char *) le.v + (size_t) ce.s0 * ce.v_stream_stride;
            const size_t k_nb  = (size_t) n_kv_s * (ce.k_q8 ? elems / 32 * 34 : elems * 2);
            const size_t v_nb  = (size_t) n_kv_s * (ce.v_q8 ? elems / 32 * 34 : elems * 2);
            char path[320];
            snprintf(path, sizeof(path), "%s/layer_%03d_k.%s", dump_dir, (int) i, ce.k_q8 ? "q8" : "f16");
            FILE * f = fopen(path, "wb");
            if (!f || fwrite(k_s, 1, k_nb, f) != k_nb) {
                fprintf(stderr, "[KVEX] dump: cannot write %s\n", path);
            } else {
                fprintf(stderr, "[KVEX] dump: %s (%zu bytes)\n", path, k_nb);
            }
            if (f) {
                fclose(f);
            }
            snprintf(path, sizeof(path), "%s/layer_%03d_v.%s", dump_dir, (int) i, ce.v_q8 ? "q8" : "f16");
            f = fopen(path, "wb");
            if (!f || fwrite(v_s, 1, v_nb, f) != v_nb) {
                fprintf(stderr, "[KVEX] dump: cannot write %s\n", path);
            } else {
                fprintf(stderr, "[KVEX] dump: %s (%zu bytes)\n", path, v_nb);
            }
            if (f) {
                fclose(f);
            }
        }
        dump_pending = false;
    }

    return true;
}

} // namespace kvex
