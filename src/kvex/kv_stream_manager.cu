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

    if (p.block_size < 256 || p.block_size > 4096) {
        fprintf(stderr, "[KVEX] unsupported block_size %d (required range 256..4096)\n", p.block_size);
        return false;
    }

    params      = p;
    initialized = true;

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
                if (entry.second.k[i]) {
                    cudaFree(entry.second.k[i]);
                }
                if (entry.second.v[i]) {
                    cudaFree(entry.second.v[i]);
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
                                          int n_head, int n_head_kv, int head_dim) {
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

    cache_entry c;
    c.n_stream        = n_stream;
    c.k_stream_stride = k_stream_stride;
    c.v_stream_stride = v_stream_stride;
    c.n_head          = n_head;
    c.n_head_kv       = n_head_kv;
    c.head_dim        = head_dim;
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
    auto it = c.staging.find(dev);
    if (it == c.staging.end()) {
        const size_t slot_bytes = (size_t) params.block_size * (size_t) c.n_head_kv * (size_t) c.head_dim * sizeof(half);
        device_staging stg;
        for (int i = 0; i < 2; ++i) {
            stg.k[i] = nullptr;
            stg.v[i] = nullptr;
            if (cudaMalloc(&stg.k[i], slot_bytes) != cudaSuccess ||
                cudaMalloc(&stg.v[i], slot_bytes) != cudaSuccess) {
                for (int j = 0; j <= i; ++j) {
                    if (stg.k[j]) {
                        cudaFree(stg.k[j]);
                    }
                    if (stg.v[j]) {
                        cudaFree(stg.v[j]);
                    }
                }
                fprintf(stderr, "[KVEX] staging alloc failed (%zu bytes per slot)\n", slot_bytes);
                return false;
            }
        }
        fprintf(stderr, "[KVEX] cache %d: staging allocated on device %d (%zu bytes per slot)\n",
                l.cache_id, dev, slot_bytes);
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
        {
            const size_t nb = (size_t) std::min(block, n_kv_s) * (size_t) n_head_kv * (size_t) hd * sizeof(half);
            KVEX_CUDA_CHECK(cudaMemcpyAsync(stg.k[0], k_s, nb, cudaMemcpyHostToDevice, s), false);
            KVEX_CUDA_CHECK(cudaMemcpyAsync(stg.v[0], v_s, nb, cudaMemcpyHostToDevice, s), false);
        }

        for (int b = 0; b < n_blocks; ++b) {
            // prefetch block b+1 into the other slot; everything is enqueued on
            // s, so the copy into slot (b+1)&1 cannot race the kernel of b&1
            if (b + 1 < n_blocks) {
                const size_t nb  = (size_t) std::min(block, n_kv_s - (b + 1) * block) * (size_t) n_head_kv * (size_t) hd * sizeof(half);
                const size_t off = (size_t) (b + 1) * block * (size_t) n_head_kv * (size_t) hd * sizeof(half);
                KVEX_CUDA_CHECK(cudaMemcpyAsync(stg.k[(b + 1) & 1], k_s + off, nb, cudaMemcpyHostToDevice, s), false);
                KVEX_CUDA_CHECK(cudaMemcpyAsync(stg.v[(b + 1) & 1], v_s + off, nb, cudaMemcpyHostToDevice, s), false);
            }

            const int b_act = std::min(block, n_kv_s - b * block);
            kvex_fa_launch_block(q_s, (const half *) stg.k[b & 1], (const half *) stg.v[b & 1],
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
