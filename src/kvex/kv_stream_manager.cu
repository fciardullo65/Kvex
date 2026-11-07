#include "kv_stream_manager.h"

#include "kvex_fa_kernel.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>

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

    if (p.head_dim != 128) {
        fprintf(stderr, "[KVEX] unsupported head_dim %d (the streaming kernel requires 128)\n", p.head_dim);
        return false;
    }
    if (p.block_size < 256 || p.block_size > 4096) {
        fprintf(stderr, "[KVEX] unsupported block_size %d (required range 256..4096)\n", p.block_size);
        return false;
    }
    if (p.n_head <= 0 || p.n_head_kv <= 0 || p.n_head % p.n_head_kv != 0) {
        fprintf(stderr, "[KVEX] invalid head counts (%d/%d)\n", p.n_head, p.n_head_kv);
        return false;
    }
    if (cudaSetDevice(p.device) != cudaSuccess) {
        fprintf(stderr, "[KVEX] cudaSetDevice(%d) failed\n", p.device);
        return false;
    }

    params      = p;
    initialized = true;

    fprintf(stderr, "[KVEX] Manager initialized (device %d, block %d, %d/%d heads, head_dim %d)\n",
            p.device, p.block_size, p.n_head, p.n_head_kv, p.head_dim);
    return true;
}

void kv_stream_manager::shutdown() {
    if (!initialized) {
        return;
    }

    cudaSetDevice(params.device);

    for (cache_entry & c : caches) {
        for (int i = 0; i < 2; ++i) {
            if (c.staging_k[i]) {
                cudaFree(c.staging_k[i]);
            }
            if (c.staging_v[i]) {
                cudaFree(c.staging_v[i]);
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

int32_t kv_stream_manager::register_cache(int n_stream, int64_t k_stream_stride, int64_t v_stream_stride) {
    if (!initialized || n_stream <= 0 || k_stream_stride <= 0 || v_stream_stride <= 0) {
        return -1;
    }

    // the current device is not stable here: other CUDA backends may have set it
    // since init, and the staging must land on the manager device
    if (cudaSetDevice(params.device) != cudaSuccess) {
        fprintf(stderr, "[KVEX] cudaSetDevice(%d) failed\n", params.device);
        return -1;
    }

    cache_entry c;
    c.n_stream        = n_stream;
    c.k_stream_stride = k_stream_stride;
    c.v_stream_stride = v_stream_stride;
    c.n_kv.resize(n_stream, 0);

    // per-cache staging: 2 slots so the copy of the next block overlaps the
    // kernel of the current block on the compute stream
    const size_t slot_bytes = (size_t) params.block_size * (size_t) params.n_head_kv * (size_t) params.head_dim * sizeof(half);
    for (int i = 0; i < 2; ++i) {
        c.staging_k[i] = nullptr;
        c.staging_v[i] = nullptr;
        if (cudaMalloc(&c.staging_k[i], slot_bytes) != cudaSuccess ||
            cudaMalloc(&c.staging_v[i], slot_bytes) != cudaSuccess) {
            for (int j = 0; j < i + 1; ++j) {
                if (c.staging_k[j]) {
                    cudaFree(c.staging_k[j]);
                }
                if (c.staging_v[j]) {
                    cudaFree(c.staging_v[j]);
                }
            }
            fprintf(stderr, "[KVEX] staging alloc failed (%zu bytes per slot)\n", slot_bytes);
            return -1;
        }
    }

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

void kv_stream_manager::update_state(int32_t cache_id, const int * n_kv_per_stream, int n_stream) {
    if (!initialized || !n_kv_per_stream || cache_id < 0 || (size_t) cache_id >= caches.size()) {
        return;
    }

    cache_entry & c = caches[cache_id];
    const int n = n_stream < c.n_stream ? n_stream : c.n_stream;
    for (int s = 0; s < n; ++s) {
        c.n_kv[s] = n_kv_per_stream[s];
    }
}

bool kv_stream_manager::attn(int32_t handle, void * comp_stream,
                             const float * q_dev, float * out_dev,
                             int n_q, int n_stream,
                             int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                             float scale) const {
    if (!initialized || handle < 0 || (size_t) handle >= layers.size()) {
        fprintf(stderr, "[KVEX] attn with an invalid handle %d\n", handle);
        return false;
    }
    if (n_q <= 0 || n_stream <= 0) {
        return false;
    }

    const layer_entry & l = layers[handle];
    const cache_entry & c = caches[l.cache_id];
    if (n_stream != c.n_stream) {
        fprintf(stderr, "[KVEX] n_stream %d != cache n_stream %d\n", n_stream, c.n_stream);
        return false;
    }

    // the staging and the workspace live on the manager device, launch there
    if (cudaSetDevice(params.device) != cudaSuccess) {
        return false;
    }

    cudaStream_t s = (cudaStream_t) comp_stream;

    const int hd        = params.head_dim;
    const int n_head    = params.n_head;
    const int n_head_kv = params.n_head_kv;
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

    for (int st = 0; st < c.n_stream; ++st) {
        const int n_kv_s = c.n_kv[st];

        const char  * k_s = (const char *) l.k + (size_t) st * c.k_stream_stride;
        const char  * v_s = (const char *) l.v + (size_t) st * c.v_stream_stride;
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
        {
            const size_t nb = (size_t) std::min(block, n_kv_s) * (size_t) n_head_kv * (size_t) hd * sizeof(half);
            KVEX_CUDA_CHECK(cudaMemcpyAsync(c.staging_k[0], k_s, nb, cudaMemcpyHostToDevice, s), false);
            KVEX_CUDA_CHECK(cudaMemcpyAsync(c.staging_v[0], v_s, nb, cudaMemcpyHostToDevice, s), false);
        }

        for (int b = 0; b < n_blocks; ++b) {
            // prefetch block b+1 into the other slot; everything is enqueued on
            // s, so the copy into slot (b+1)&1 cannot race the kernel of b&1
            if (b + 1 < n_blocks) {
                const size_t nb  = (size_t) std::min(block, n_kv_s - (b + 1) * block) * (size_t) n_head_kv * (size_t) hd * sizeof(half);
                const size_t off = (size_t) (b + 1) * block * (size_t) n_head_kv * (size_t) hd * sizeof(half);
                KVEX_CUDA_CHECK(cudaMemcpyAsync(c.staging_k[(b + 1) & 1], k_s + off, nb, cudaMemcpyHostToDevice, s), false);
                KVEX_CUDA_CHECK(cudaMemcpyAsync(c.staging_v[(b + 1) & 1], v_s + off, nb, cudaMemcpyHostToDevice, s), false);
            }

            const int b_act = std::min(block, n_kv_s - b * block);
            kvex_fa_launch_block(q_s, (const half *) c.staging_k[b & 1], (const half *) c.staging_v[b & 1],
                    acc, mst, lst, scale,
                    n_q, n_head, n_head_kv, hd, b_act, b * block, n_kv_s - n_q,
                    q_nb1_el, q_nb2_el, (size_t) block, s);
        }

        kvex_fa_launch_finalize(acc, lst, o_s, n_q, n_head, hd, s);
    }

    KVEX_CUDA_CHECK(cudaFreeAsync(acc, s), false);
    KVEX_CUDA_CHECK(cudaFreeAsync(mst, s), false);
    KVEX_CUDA_CHECK(cudaFreeAsync(lst, s), false);

    return true;
}

} // namespace kvex
