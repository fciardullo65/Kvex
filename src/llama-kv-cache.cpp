#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#ifdef KVEX_HOST_ATTN
#include "kvex-api.h"
#endif

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

#ifdef KVEX_HOST_ATTN
// cross-slot isolation investigation (docs/KVEX_CROSS_SLOT_ISOLATION.md):
// KVEX_ISOLATION_DEBUG=1 logs the cache operations that invalidate the KVEX
// compressed state. default off: no cost on the normal path
static const bool kvex_isolation_debug = [] { const char * e = std::getenv("KVEX_ISOLATION_DEBUG"); return e && e[0] == '1'; }();
#endif

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
               bool         kv_host_attn,
               int32_t      kv_host_block_size,
               bool         kvex_comp_kv,
               double       kvex_comp_vram_mib,
               int32_t      kvex_mat_streams,
               int32_t      kvex_mat_init,
               bool         kvex_gather_fa,
               uint32_t     kvex_n_ubatch) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

#ifdef KVEX_HOST_ATTN
    // Kvex Module B: gate on the supported configuration before allocating, so the
    // cache is either fully host-resident (feature on) or fully offloaded (feature off).
    // multiple streams are supported: the stream range of each ubatch is passed
    // to the manager before every compute
    int32_t kvex_head_dim  = 0;
    int32_t kvex_n_head    = 0;
    int32_t kvex_n_head_kv = 0;
    bool    kvex_all_gpu   = true;
    if (kvex_comp_kv && !kv_host_attn) {
        LLAMA_LOG_WARN("%s: kvex_comp_kv requires kv_host_attn - ignoring\n", __func__);
        kvex_comp_kv = false;
    }
    if (kvex_mat_streams > 0 && !kv_host_attn) {
        LLAMA_LOG_WARN("%s: kvex_mat_streams requires kv_host_attn - ignoring\n", __func__);
        kvex_mat_streams = 0;
    }
    if (kv_host_attn) {
        // the streaming kernel requires a uniform head configuration of 128 or 256
        for (uint32_t il = 0; il < n_layer; il++) {
            if (!hparams.has_kv(il) || (filter && !filter(il))) {
                continue;
            }
            const int32_t hd  = (int32_t) hparams.n_embd_head_k(il);
            const int32_t nh  = (int32_t) hparams.n_head(il);
            const int32_t nhk = (int32_t) hparams.n_head_kv(il);
            if (kvex_head_dim == 0) {
                kvex_head_dim  = hd;
                kvex_n_head    = nh;
                kvex_n_head_kv = nhk;
            } else if (kvex_head_dim != hd || kvex_n_head != nh || kvex_n_head_kv != nhk) {
                kvex_head_dim = -1;
                break;
            }
            // the hook op runs on the layer's device; the CPU backend has no handler
            if (ggml_backend_dev_buffer_type(model.dev_layer(il)) == ggml_backend_cpu_buffer_type()) {
                kvex_all_gpu = false;
                break;
            }
        }

        if (is_mla) {
            LLAMA_LOG_WARN("%s: kv_host_attn does not support MLA - disabling\n", __func__);
            kv_host_attn = false;
        } else if (kvex_head_dim != 128 && kvex_head_dim != 256) {
            LLAMA_LOG_WARN("%s: kv_host_attn requires a uniform head configuration with head_dim 128 or 256 (n_head %d, n_head_kv %d) - disabling\n",
                    __func__, kvex_n_head, kvex_n_head_kv);
            kv_host_attn = false;
        } else if (!kvex_all_gpu) {
            LLAMA_LOG_WARN("%s: kv_host_attn requires all attention layers to be on a GPU device - disabling\n", __func__);
            kv_host_attn = false;
        } else if (hparams.attn_soft_cap) {
            LLAMA_LOG_WARN("%s: kv_host_attn does not support attention softcap - disabling\n", __func__);
            kv_host_attn = false;
        } else if (hparams.f_max_alibi_bias > 0.0f) {
            LLAMA_LOG_WARN("%s: kv_host_attn does not support alibi - disabling\n", __func__);
            kv_host_attn = false;
        } else if (!kvex_kv_host_attn_init(kv_host_block_size > 0 ? kv_host_block_size : 1024, kvex_comp_kv, kvex_comp_vram_mib, kvex_mat_streams)) {
            LLAMA_LOG_ERROR("%s: failed to initialize the Kvex stream manager - disabling kv_host_attn\n", __func__);
            kv_host_attn = false;
        } else {
            // the streaming kernel supports F16 and Q8_0; keep the requested type
            // when supported, else fall back to F16
            const bool k_ok = type_k == GGML_TYPE_F16 || type_k == GGML_TYPE_Q8_0;
            const bool v_ok = type_v == GGML_TYPE_F16 || type_v == GGML_TYPE_Q8_0;
            if (!k_ok || !v_ok) {
                LLAMA_LOG_WARN("%s: kv_host_attn supports F16 or Q8_0 KV, not %s/%s - falling back to F16\n",
                        __func__, ggml_type_name(type_k), ggml_type_name(type_v));
                type_k = GGML_TYPE_F16;
                type_v = GGML_TYPE_F16;
            }

            // Kvex ring: with the KV pool (compressed or raw) the full context
            // lives in the pools, so the k/v tensors shrink to a device ring
            // sized for one ubatch plus the uncompressed queue (one chunk)
            if (kvex_comp_kv || kvex_mat_streams > 0) {
                if (!kvex_kv_host_attn_ring_supported()) {
                    LLAMA_LOG_WARN("%s: the stream manager does not support the KV ring - keeping the full host store\n", __func__);
                } else if (kvex_n_ubatch == 0) {
                    LLAMA_LOG_WARN("%s: the ubatch size is unknown - keeping the full host store\n", __func__);
                } else {
                    // mirror the manager's chunk selection: the largest divisor
                    // of the block size that keeps one chunk at or below 64 KiB
                    const int block = kv_host_block_size > 0 ? kv_host_block_size : 1024;
                    auto pick_cblk = [&](ggml_type t) {
                        const size_t elems = (size_t) kvex_n_head_kv * (size_t) kvex_head_dim;
                        const size_t bpt = t == GGML_TYPE_Q8_0 ? elems / 32 * 34 : elems * 2;
                        const int limit = (int) (65536 / bpt);
                        for (int d = block; d >= 1; --d) {
                            if (block % d == 0 && d <= limit) {
                                return d;
                            }
                        }
                        return 1;
                    };
                    kvex_ring_size = kvex_n_ubatch + (uint32_t) std::max(pick_cblk(type_k), pick_cblk(type_v));
                    LLAMA_LOG_INFO("%s: kvex ring = %u tokens per stream (%u ubatch + chunk queue)\n",
                            __func__, kvex_ring_size, kvex_n_ubatch);
                }
            }
        }
    }
#endif

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);

            if (kvex_ring_size > 0) {
                // Kvex Module B: the compressed KV ring lives on the layer
                // device, next to the hook op; the full context is in the pools
                buft     = ggml_backend_dev_buffer_type(dev);
                dev_name = ggml_backend_dev_name(dev);
            } else if (kv_host_attn) {
                // Kvex Module B: keep the KV cache in pinned host RAM (streamed to the GPU).
                // falls back to a plain CPU buffer if the device has no pinned host buft
                ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
                buft     = host_buft ? host_buft : ggml_backend_cpu_buffer_type();
                dev_name = host_buft ? "CPU (pinned)" : "CPU";
            } else {
                buft     = ggml_backend_dev_buffer_type(dev);
                dev_name = ggml_backend_dev_name(dev);
            }
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        // Kvex ring: the physical token count is the ring size, not the context size
        const uint32_t kv_tokens = kvex_ring_size > 0 ? kvex_ring_size : kv_size;

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_tokens, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_tokens, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_tokens, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_tokens, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, k_stream, v_stream, });
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

#ifdef KVEX_HOST_ATTN
    // Kvex Module B: register the cache in the host-KV stream manager.
    // done after the allocation, so the tensor base pointers are valid
    if (kv_host_attn && !no_alloc && !layers.empty()) {
        const auto & first = layers.front();
        kvex_cache_id = kvex_kv_host_attn_register_cache((int) n_stream, (int) layers.size(), (int64_t) first.k->nb[2], (int64_t) first.v->nb[2],
                kvex_n_head, kvex_n_head_kv, kvex_head_dim, type_k == GGML_TYPE_Q8_0, type_v == GGML_TYPE_Q8_0,
                kvex_ring_size, (uint32_t) kv_size);
        if (kvex_cache_id < 0) {
            LLAMA_LOG_ERROR("%s: failed to register the Kvex KV cache - disabling kv_host_attn\n", __func__);
            kv_host_attn = false;
        } else {
            for (auto & layer : layers) {
                if (layer.k && layer.v) {
                    kvex_kv_host_attn_register_layer(layer.k->data, layer.v->data, kvex_cache_id);
                }
            }
            // the graph resolves this cache from a layer handle; keep the object
            // for the materialized buffer grow (mctx is not usable there: for a
            // hybrid memory it is the hybrid context, not this cache)
            kvex_kv_host_attn_set_cache_obj(kvex_cache_id, this);
            LLAMA_LOG_INFO("%s: Kvex host-KV cache registered (id %d, %zu layers, block %d, K %s / V %s, store %s %u tokens)\n",
                    __func__, kvex_cache_id, layers.size(), kv_host_block_size > 0 ? kv_host_block_size : 1024,
                    ggml_type_name(type_k), ggml_type_name(type_v),
                    kvex_ring_size > 0 ? "ring" : "host", kvex_ring_size > 0 ? kvex_ring_size : kv_size);

            // Kvex Module B: materialized KV buffers of the native FA path.
            // one pair per (cache, device), shared across the layers: the fill op
            // of each layer writes the whole context of the ubatch streams into
            // it (decompressed when compressed, raw copy otherwise), the standard
            // flash attention reads it, and the fill of the next layer overwrites
            // it after the attention of this one
            if (kvex_mat_streams > 0) {
                std::map<ggml_backend_dev_t, std::vector<uint32_t>> dev_layers;
                for (auto & layer : layers) {
                    if (layer.k && layer.v) {
                        dev_layers[model.dev_layer((int) layer.il)].push_back(layer.il);
                    }
                }
                const size_t elems = (size_t) kvex_n_head_kv * (size_t) kvex_head_dim;
                const size_t bpt_k = type_k == GGML_TYPE_Q8_0 ? elems / 32 * 34 : elems * 2;
                const size_t bpt_v = type_v == GGML_TYPE_Q8_0 ? elems / 32 * 34 : elems * 2;

                // Kvex Module B: gather-FA dense raw pool. one per layer (the
                // layers of the cache span the devices), layout [head_dim,
                // n_head_kv, pool_ctx, n_stream] store type: the complete chunks
                // land at their fixed offsets at the append time, the fill
                // writes only the partial tail, and the native flash attention
                // reads the pool directly. VRAM-only: allocated up front at the
                // full ctx, no RAM tier, no grow. on any alloc failure the pools
                // are released and the materialized buffer path below is used
                if (kvex_gather_fa && kvex_comp_kv) {
                    LLAMA_LOG_WARN("%s: kvex_gather_fa requires the raw pool (no compression) - ignoring\n", __func__);
                    kvex_gather_fa = false;
                }
                if (kvex_gather_fa) {
                    // the pool token capacity is a multiple of the chunk size
                    // (mirror the manager's chunk selection: the largest divisor
                    // of the block size that keeps one chunk at or below 64 KiB)
                    const int block = kv_host_block_size > 0 ? kv_host_block_size : 1024;
                    auto pool_cblk = [&](size_t bpt) {
                        const int limit = (int) (65536 / bpt);
                        for (int d = block; d >= 1; --d) {
                            if (block % d == 0 && d <= limit) {
                                return d;
                            }
                        }
                        return 1;
                    };
                    const uint32_t cblk_k = (uint32_t) pool_cblk(bpt_k);
                    const uint32_t cblk_v = (uint32_t) pool_cblk(bpt_v);
                    // the pool starts small and grows on demand (see
                    // llama_kv_cache::kvex_gather_grow): the allocated bytes
                    // track the served context (gate A), not the full ctx. the
                    // initial capacity is a multiple of the chunk size, capped at
                    // the full-ctx capacity. KVEX_GATHER_INIT overrides it (a
                    // value >= the full ctx disables the growth: static pool)
                    uint32_t gather_init = 2048;
                    if (const char * e = getenv("KVEX_GATHER_INIT")) {
                        const int v = atoi(e);
                        if (v > 0) {
                            gather_init = (uint32_t) v;
                        }
                    }
                    // hard cap on the pool capacity (env KVEX_GATHER_MAX, 0 = no
                    // cap): the pool stops growing at the cap, the excess tokens
                    // spill into the RAM arena. rounded down to the chunk size
                    // (the pool capacity must stay cblk-aligned)
                    if (const char * e = getenv("KVEX_GATHER_MAX")) {
                        const int v = atoi(e);
                        if (v > 0) {
                            kvex_gather_max = (uint32_t) v;
                        }
                    }
                    if (kvex_gather_max > 0) {
                        const uint32_t cap_k = (kvex_gather_max / cblk_k) * cblk_k;
                        const uint32_t cap_v = (kvex_gather_max / cblk_v) * cblk_v;
                        if (cap_k < cblk_k || cap_v < cblk_v) {
                            LLAMA_LOG_WARN("%s: KVEX_GATHER_MAX %u is below the chunk size - ignoring\n", __func__, kvex_gather_max);
                            kvex_gather_max = 0;
                        }
                    }
                    const uint32_t gather_init_k = (uint32_t) (((gather_init + cblk_k - 1) / cblk_k) * cblk_k);
                    const uint32_t gather_init_v = (uint32_t) (((gather_init + cblk_v - 1) / cblk_v) * cblk_v);
                    const uint32_t full_pool_ctx_k = (uint32_t) ((kv_size + cblk_k - 1) / cblk_k) * cblk_k;
                    const uint32_t full_pool_ctx_v = (uint32_t) ((kv_size + cblk_v - 1) / cblk_v) * cblk_v;
                    uint32_t pool_ctx_k = std::min(full_pool_ctx_k, gather_init_k);
                    uint32_t pool_ctx_v = std::min(full_pool_ctx_v, gather_init_v);
                    if (kvex_gather_max > 0) {
                        pool_ctx_k = std::min(pool_ctx_k, (kvex_gather_max / cblk_k) * cblk_k);
                        pool_ctx_v = std::min(pool_ctx_v, (kvex_gather_max / cblk_v) * cblk_v);
                    }

                    bool all_ok = true;
                    for (auto & [dev, ils] : dev_layers) {
                        const ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
                        for (uint32_t il : ils) {
                            ggml_init_params p = {
                                // 4 tensors: the pool k/v plus the lazily created
                                // RAM arena k/v (kvex_gather_arena)
                                /*.mem_size   =*/ 4 * ggml_tensor_overhead(),
                                /*.mem_buffer =*/ NULL,
                                /*.no_alloc   =*/ true,
                            };
                            auto ctx = ggml_init(p);
                            ggml_backend_buffer_ptr buf_k(ggml_backend_buft_alloc_buffer(buft, (size_t) n_stream * (size_t) pool_ctx_k * bpt_k));
                            ggml_backend_buffer_ptr buf_v(ggml_backend_buft_alloc_buffer(buft, (size_t) n_stream * (size_t) pool_ctx_v * bpt_v));
                            if (!ctx || !buf_k || !buf_v) {
                                all_ok = false;
                                continue;
                            }
                            // the contiguous layout of the 4D tensor is the token-major store layout:
                            // per stream, per token, all the (head, dim) values
                            const int64_t ne_gk[4] = { (int64_t) kvex_head_dim, (int64_t) kvex_n_head_kv, (int64_t) pool_ctx_k, (int64_t) n_stream };
                            const int64_t ne_gv[4] = { (int64_t) kvex_head_dim, (int64_t) kvex_n_head_kv, (int64_t) pool_ctx_v, (int64_t) n_stream };
                            ggml_tensor * k_g = ggml_new_tensor(ctx, type_k, 4, ne_gk);
                            ggml_tensor * v_g = ggml_new_tensor(ctx, type_v, 4, ne_gv);
                            k_g->buffer = buf_k.get();
                            k_g->data   = ggml_backend_buffer_get_base(buf_k.get());
                            v_g->buffer = buf_v.get();
                            v_g->data   = ggml_backend_buffer_get_base(buf_v.get());
                            kvex_gather_layer g;
                            g.ctx = ggml_context_ptr(ctx);
                            g.buf_k = std::move(buf_k);
                            g.buf_v = std::move(buf_v);
                            g.k = k_g;
                            g.v = v_g;
                            g.il = il;
                            g.pool_ctx_k = pool_ctx_k;
                            g.pool_ctx_v = pool_ctx_v;
                            g.cblk_k = cblk_k;
                            g.cblk_v = cblk_v;
                            g.full_pool_ctx_k = full_pool_ctx_k;
                            g.full_pool_ctx_v = full_pool_ctx_v;
                            kvex_gather.push_back(std::move(g));
                        }
                    }
                    if (!all_ok) {
                        LLAMA_LOG_ERROR("%s: failed to allocate the Kvex dense raw pool (gather-FA) - falling back to the materialized buffer path\n", __func__);
                        kvex_gather.clear();
                    } else {
                        size_t total_k = 0, total_v = 0;
                        for (auto & g : kvex_gather) {
                            const kv_layer * layer = nullptr;
                            for (const auto & l : layers) {
                                if (l.k && l.v && l.il == g.il) {
                                    layer = &l;
                                    break;
                                }
                            }
                            if (!layer) {
                                continue;
                            }
                            kvex_kv_host_attn_set_gather_pool(
                                    kvex_kv_host_attn_handle(layer->k->data),
                                    g.k, g.k->data, g.v, g.v->data, g.pool_ctx_k, g.pool_ctx_v);
                            total_k += (size_t) n_stream * (size_t) g.pool_ctx_k * bpt_k;
                            total_v += (size_t) n_stream * (size_t) g.pool_ctx_v * bpt_v;
                        }
                        fprintf(stderr, "[KVEX] %s: dense raw pool for gather-FA: %.2f GiB initial (%zu layers, %u streams x %u pool tokens, grows on demand to %u%s, %zu B K / %zu B V, %s K / %s V)\n",
                                __func__, (float) (total_k + total_v) / (1024.0f * 1024.0f * 1024.0f),
                                kvex_gather.size(), (unsigned) n_stream, (unsigned) pool_ctx_k,
                                (unsigned) (kvex_gather_max > 0 ? kvex_gather_max : full_pool_ctx_k),
                                kvex_gather_max > 0 ? " (KVEX_GATHER_MAX cap, excess spills to the RAM arena)" : "",
                                bpt_k, bpt_v,
                                ggml_type_name(type_k), ggml_type_name(type_v));
                    }
                }

                if (kvex_gather.empty()) {
                // the buffer can start smaller than the full ctx and grow on demand
                // (see llama_kv_cache::kvex_mat_grow)
                const uint32_t mat_ctx = kvex_mat_init > 0 ? std::min((uint32_t) kvex_mat_init, kv_size) : kv_size;
                for (auto & [dev, ils] : dev_layers) {
                    const ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
                    ggml_init_params p = {
                        /*.mem_size   =*/ 2 * ggml_tensor_overhead(),
                        /*.mem_buffer =*/ NULL,
                        /*.no_alloc   =*/ true,
                    };
                    auto ctx = ggml_init(p);
                    ggml_backend_buffer_ptr buf_k(ggml_backend_buft_alloc_buffer(buft, (size_t) kvex_mat_streams * (size_t) mat_ctx * bpt_k));
                    ggml_backend_buffer_ptr buf_v(ggml_backend_buft_alloc_buffer(buft, (size_t) kvex_mat_streams * (size_t) mat_ctx * bpt_v));
                    if (!ctx || !buf_k || !buf_v) {
                        LLAMA_LOG_ERROR("%s: failed to allocate the Kvex materialized KV buffer (%d streams x %u ctx) - the native FA path stays disabled\n",
                                __func__, kvex_mat_streams, mat_ctx);
                        continue;
                    }
                    // the contiguous layout of the 4D tensor is the token-major store layout:
                    // per stream, per token, all the (head, dim) values
                    const int64_t ne_mat[4] = { (int64_t) kvex_head_dim, (int64_t) kvex_n_head_kv, (int64_t) mat_ctx, (int64_t) kvex_mat_streams };
                    ggml_tensor * k_mat = ggml_new_tensor(ctx, type_k, 4, ne_mat);
                    ggml_tensor * v_mat = ggml_new_tensor(ctx, type_v, 4, ne_mat);
                    const size_t size_k = ggml_backend_buffer_get_size(buf_k.get());
                    const size_t size_v = ggml_backend_buffer_get_size(buf_v.get());
                    k_mat->buffer = buf_k.get();
                    k_mat->data   = ggml_backend_buffer_get_base(buf_k.get());
                    v_mat->buffer = buf_v.get();
                    v_mat->data   = ggml_backend_buffer_get_base(buf_v.get());
                    kvex_mat[dev].ctx   = ggml_context_ptr(ctx);
                    kvex_mat[dev].buf_k = std::move(buf_k);
                    kvex_mat[dev].buf_v = std::move(buf_v);
                    kvex_mat[dev].k_mat = k_mat;
                    kvex_mat[dev].v_mat = v_mat;
                    for (auto & layer : layers) {
                        if (layer.k && layer.v && model.dev_layer((int) layer.il) == dev) {
                            kvex_kv_host_attn_set_mat_tensors(kvex_kv_host_attn_handle(layer.k->data), k_mat, v_mat);
                        }
                    }
                    fprintf(stderr, "[KVEX] %s: materialized KV buffer %8.2f MiB + %8.2f MiB (%d streams x %u ctx %s, %s K / %s V, %zu layers)\n",
                            ggml_backend_dev_name(dev),
                            (float) size_k / (1024.0f * 1024.0f),
                            (float) size_v / (1024.0f * 1024.0f),
                            kvex_mat_streams, mat_ctx, mat_ctx < kv_size ? "(grows on demand)" : "", ggml_type_name(type_k), ggml_type_name(type_v), ils.size());
                }
                }
            }
        }
    }
#endif

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for DeepSeek lightning indexers
        if ((model.arch == LLM_ARCH_DEEPSEEK32 || model.arch == LLM_ARCH_DEEPSEEK4 ||
                model.arch == LLM_ARCH_GLM_DSA || model.arch == LLM_ARCH_DOTS3NOTE ||
                model.arch == LLM_ARCH_MISTRAL_LARGE4) &&
                hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

uint32_t llama_kv_cache::kvex_mat_grow(ggml_backend_dev_t dev, uint32_t n_needed, ggml_backend_sched_t sched) {
    if (kvex_mat_grow_failed) {
        return 0;
    }
    auto it = kvex_mat.find(dev);
    if (it == kvex_mat.end() || !it->second.k_mat || !it->second.v_mat) {
        return 0;
    }
    kvex_mat_dev & m = it->second;
    const uint32_t cur = (uint32_t) m.k_mat->ne[2];
    if (n_needed <= cur) {
        return cur;
    }

    // the buffer is scratch: the fill op rewrites it for every ubatch, so the
    // grow needs no data migration. grow by 2x, capped at the full ctx
    const uint32_t kv_max = get_size();
    uint32_t new_size = std::max(2 * cur, n_needed);
    if (new_size > kv_max) {
        new_size = kv_max;
    }

    // the in-flight compute of the previous ubatch may still read the old
    // buffer (graph_compute is async): synchronize before releasing it
    if (sched) {
        ggml_backend_sched_synchronize(sched);
    }

    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(m.buf_k.get());
    const size_t n_stream = (size_t) m.k_mat->ne[3];
    const size_t bpt_k = (size_t) m.k_mat->nb[2];
    const size_t bpt_v = (size_t) m.v_mat->nb[2];

    ggml_backend_buffer_ptr buf_k_new(ggml_backend_buft_alloc_buffer(buft, n_stream * (size_t) new_size * bpt_k));
    ggml_backend_buffer_ptr buf_v_new(ggml_backend_buft_alloc_buffer(buft, n_stream * (size_t) new_size * bpt_v));
    if (!buf_k_new || !buf_v_new) {
        kvex_mat_grow_failed = true;
        LLAMA_LOG_ERROR("%s: failed to grow the Kvex materialized KV buffer to %u tokens - staying on the streaming path\n", __func__, new_size);
        return 0;
    }

    // re-point the tensors in place: the views of the current graph build are
    // created after this, so they pick up the new capacity
    m.k_mat->ne[2]  = new_size;
    m.k_mat->nb[3]  = (size_t) new_size * m.k_mat->nb[2];
    m.k_mat->buffer = buf_k_new.get();
    m.k_mat->data   = ggml_backend_buffer_get_base(buf_k_new.get());
    m.v_mat->ne[2]  = new_size;
    m.v_mat->nb[3]  = (size_t) new_size * m.v_mat->nb[2];
    m.v_mat->buffer = buf_v_new.get();
    m.v_mat->data   = ggml_backend_buffer_get_base(buf_v_new.get());

    fprintf(stderr, "[KVEX] %s: materialized KV buffer grew %u -> %u tokens (%8.2f MiB + %8.2f MiB, %zu streams)\n",
            ggml_backend_dev_name(dev), cur, new_size,
            (float) (n_stream * (size_t) new_size * bpt_k) / (1024.0f * 1024.0f),
            (float) (n_stream * (size_t) new_size * bpt_v) / (1024.0f * 1024.0f),
            n_stream);
    m.buf_k = std::move(buf_k_new);
    m.buf_v = std::move(buf_v_new);
    return new_size;
}

// grow-event counters (immutability investigation, docs/KVEX_VRAM_IMMUTABILITY.md
// section 7): cumulative over the process. attempts counts the grow events that
// reach the allocation stage; malloc_us covers every alloc retry; migrate_us
// covers D2D migrate + set_gather_pool (H2D + memmove) of a successful grow.
// the d2d/h2d byte totals live in the manager (kvex_kv_host_attn_grow_bytes)
static uint64_t g_grow_attempts   = 0;
static uint64_t g_grow_successes  = 0;
static uint64_t g_grow_failures   = 0;
static uint64_t g_grow_malloc_us  = 0;
static uint64_t g_grow_migrate_us = 0;

uint32_t llama_kv_cache::kvex_gather_grow(int32_t handle, uint32_t n_needed, ggml_backend_sched_t sched) {
    // the manager holds the pool ggml tensor: match it against the kvex_gather
    // entries to find the owner of the buffers
    const void * k_g = nullptr;
    const void * v_g = nullptr;
    uint32_t cur_k = 0;
    uint32_t cur_v = 0;
    if (!kvex_kv_host_attn_gather_pool(handle, &k_g, &v_g, nullptr, nullptr, &cur_k, &cur_v)) {
        return 0;
    }

    kvex_gather_layer * g = nullptr;
    for (auto & e : kvex_gather) {
        if ((const void *) e.k == k_g) {
            g = &e;
            break;
        }
    }
    if (!g) {
        return 0;
    }
    if (n_needed <= cur_k && n_needed <= cur_v) {
        return std::min(cur_k, cur_v);
    }

    // grow by 2x (rounded up to the chunk size), capped at the full-ctx capacity.
    // unlike the mat buffer the pool is data (it holds the context): the used
    // region is migrated D2D to the new buffer before the old one is released
    const uint32_t round_k = ((n_needed + g->cblk_k - 1) / g->cblk_k) * g->cblk_k;
    const uint32_t round_v = ((n_needed + g->cblk_v - 1) / g->cblk_v) * g->cblk_v;
    uint32_t new_k = g->pool_ctx_k;
    uint32_t new_v = g->pool_ctx_v;
    if (round_k > g->pool_ctx_k) {
        new_k = std::min(g->full_pool_ctx_k, std::max(2 * g->pool_ctx_k, round_k));
    }
    if (round_v > g->pool_ctx_v) {
        new_v = std::min(g->full_pool_ctx_v, std::max(2 * g->pool_ctx_v, round_v));
    }
    // KVEX_GATHER_MAX cap: the pool stops at the cap (cblk-aligned), the excess
    // tokens spill into the RAM arena (kvex_gather_arena)
    if (kvex_gather_max > 0) {
        new_k = std::max(g->pool_ctx_k, std::min(new_k, (kvex_gather_max / g->cblk_k) * g->cblk_k));
        new_v = std::max(g->pool_ctx_v, std::min(new_v, (kvex_gather_max / g->cblk_v) * g->cblk_v));
    }
    if (new_k == g->pool_ctx_k && new_v == g->pool_ctx_v) {
        return std::min(cur_k, cur_v);
    }

    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(g->buf_k.get());
    const uint32_t n_stream = (uint32_t) g->k->ne[3];
    const size_t bpt_k = (size_t) g->k->nb[2];
    const size_t bpt_v = (size_t) g->v->nb[2];

    // grow-to-fit: clamp the 2x target to the device's free VRAM so a nearly-full
    // device grows to what fits instead of failing the alloc and freezing the pool.
    // uses more VRAM, not a cap; the clamp is chunk-aligned and never shrinks.
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
        // the fresh K + V buffers must both fit in the free VRAM (the old ones are
        // still allocated until the migration below releases them)
        const size_t cpt = (size_t) n_stream * (bpt_k + bpt_v);
        if (free_bytes > 0 && cpt > 0) {
            const int64_t fit   = (int64_t) (free_bytes / cpt);
            const int64_t cap_k = (fit / (int64_t) g->cblk_k) * (int64_t) g->cblk_k;
            const int64_t cap_v = (fit / (int64_t) g->cblk_v) * (int64_t) g->cblk_v;
            new_k = (uint32_t) std::min((int64_t) new_k, std::max(cap_k, (int64_t) g->pool_ctx_k));
            new_v = (uint32_t) std::min((int64_t) new_v, std::max(cap_v, (int64_t) g->pool_ctx_v));
        }
    }
    if (new_k == g->pool_ctx_k && new_v == g->pool_ctx_v) {
        return std::min(cur_k, cur_v); // no room for even one chunk: spill to the RAM arena
    }

    // retry with shrink: the clamp's free-VRAM reading is optimistic on a WDDM display GPU, so the
    // target alloc can fail while a smaller one fits. halve the headroom above the current capacity
    // and retry (bounded), so the pool keeps what the device can hold instead of freezing and
    // spilling everything to the RAM arena. only the final outcome is logged.
    constexpr int grow_attempts = 4;
    const uint32_t floor_k = g->pool_ctx_k;
    const uint32_t floor_v = g->pool_ctx_v;
    uint32_t try_k = new_k;
    uint32_t try_v = new_v;
    ggml_backend_buffer_ptr buf_k_new;
    ggml_backend_buffer_ptr buf_v_new;
    ++g_grow_attempts;
    for (int attempt = 0; attempt < grow_attempts; ++attempt) {
        const auto t_alloc = std::chrono::steady_clock::now();
        buf_k_new.reset(ggml_backend_buft_alloc_buffer(buft, (size_t) n_stream * try_k * bpt_k));
        buf_v_new.reset(ggml_backend_buft_alloc_buffer(buft, (size_t) n_stream * try_v * bpt_v));
        g_grow_malloc_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_alloc).count();
        if (buf_k_new && buf_v_new) {
            break;
        }
        const uint32_t head_k = try_k > floor_k ? try_k - floor_k : 0;
        const uint32_t head_v = try_v > floor_v ? try_v - floor_v : 0;
        const uint32_t shrink_k = (head_k / 2 / g->cblk_k) * g->cblk_k;
        const uint32_t shrink_v = (head_v / 2 / g->cblk_v) * g->cblk_v;
        if (shrink_k == 0 && shrink_v == 0) {
            break; // no smaller chunk-aligned target above the current capacity
        }
        try_k = floor_k + shrink_k;
        try_v = floor_v + shrink_v;
    }
    if (!buf_k_new || !buf_v_new) {
        ++g_grow_failures;
        LLAMA_LOG_ERROR("%s: failed to grow the gather pool to %u tokens - out of memory\n", __func__, new_k);
        fprintf(stderr, "[KVEX] grow stats: attempts=%llu successes=%llu failures=%llu malloc=%llu us migrate=%llu us (cumulative)\n",
                (unsigned long long) g_grow_attempts, (unsigned long long) g_grow_successes,
                (unsigned long long) g_grow_failures, (unsigned long long) g_grow_malloc_us,
                (unsigned long long) g_grow_migrate_us);
        return 0;
    }
    new_k = try_k;
    new_v = try_v;

    // the in-flight compute of the previous ubatch may still read the old pool
    // (graph_compute is async): synchronize before migrating
    if (sched) {
        ggml_backend_sched_synchronize(sched);
    }

    void * new_k_base = ggml_backend_buffer_get_base(buf_k_new.get());
    void * new_v_base = ggml_backend_buffer_get_base(buf_v_new.get());
    const auto t_migrate = std::chrono::steady_clock::now();
    if (!kvex_kv_host_attn_gather_migrate(g->k->data, g->v->data, g->pool_ctx_k, g->pool_ctx_v,
                                          new_k_base, new_v_base, new_k, new_v, n_stream, bpt_k, bpt_v)) {
        ++g_grow_failures;
        g_grow_migrate_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_migrate).count();
        LLAMA_LOG_ERROR("%s: gather pool migration failed - staying on the old pool\n", __func__);
        fprintf(stderr, "[KVEX] grow stats: attempts=%llu successes=%llu failures=%llu malloc=%llu us migrate=%llu us (cumulative)\n",
                (unsigned long long) g_grow_attempts, (unsigned long long) g_grow_successes,
                (unsigned long long) g_grow_failures, (unsigned long long) g_grow_malloc_us,
                (unsigned long long) g_grow_migrate_us);
        return 0;
    }

    // re-point the tensors in place: the views of the current graph build are
    // created after this, so they pick up the new capacity
    g->k->ne[2]  = new_k;
    g->k->nb[3]  = (size_t) new_k * g->k->nb[2];
    g->k->buffer = buf_k_new.get();
    g->k->data   = new_k_base;
    g->v->ne[2]  = new_v;
    g->v->nb[3]  = (size_t) new_v * g->v->nb[2];
    g->v->buffer = buf_v_new.get();
    g->v->data   = new_v_base;
    g->pool_ctx_k = new_k;
    g->pool_ctx_v = new_v;

    // the manager writes the dense chunks and strides the fill from its own copy
    // of the base / capacity: update it so the next append lands in the new pool
    kvex_kv_host_attn_set_gather_pool(handle, g->k, g->k->data, g->v, g->v->data, new_k, new_v);
    g_grow_migrate_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_migrate).count();
    ++g_grow_successes;

    fprintf(stderr, "[KVEX] %s: gather pool grew %u -> %u tokens (%8.2f MiB K + %8.2f MiB V, %u streams)\n",
            __func__, std::max(cur_k, cur_v), new_k,
            (float) (n_stream * (size_t) new_k * bpt_k) / (1024.0f * 1024.0f),
            (float) (n_stream * (size_t) new_v * bpt_v) / (1024.0f * 1024.0f),
            n_stream);
    {
        uint64_t grow_d2d = 0, grow_h2d = 0;
        kvex_kv_host_attn_grow_bytes(&grow_d2d, &grow_h2d);
        fprintf(stderr, "[KVEX] grow stats: attempts=%llu successes=%llu failures=%llu malloc=%llu us migrate=%llu us d2d=%llu B h2d=%llu B (cumulative)\n",
                (unsigned long long) g_grow_attempts, (unsigned long long) g_grow_successes,
                (unsigned long long) g_grow_failures, (unsigned long long) g_grow_malloc_us,
                (unsigned long long) g_grow_migrate_us,
                (unsigned long long) grow_d2d, (unsigned long long) grow_h2d);
    }

    g->buf_k = std::move(buf_k_new);
    g->buf_v = std::move(buf_v_new);
    return std::max(new_k, new_v);
}

uint32_t llama_kv_cache::kvex_gather_arena(int32_t handle, uint32_t n_kv, ggml_backend_sched_t sched,
                                           ggml_tensor ** k_out, ggml_tensor ** v_out, uint32_t * ram_ctx_out) {
    // the manager holds the pool ggml tensor: match it against the kvex_gather
    // entries to find the owner of the buffers (same match as kvex_gather_grow)
    const void * k_g = nullptr;
    const void * v_g = nullptr;
    uint32_t cur_k = 0;
    uint32_t cur_v = 0;
    if (!kvex_kv_host_attn_gather_pool(handle, &k_g, &v_g, nullptr, nullptr, &cur_k, &cur_v)) {
        return 0;
    }

    kvex_gather_layer * g = nullptr;
    for (auto & e : kvex_gather) {
        if ((const void *) e.k == k_g) {
            g = &e;
            break;
        }
    }
    if (!g) {
        return 0;
    }

    // the reserve may move the arena (realloc when it must grow): the in-flight
    // compute of the previous ubatch may still read it (graph_compute is async),
    // so synchronize before the reserve frees the old base. the move happens
    // only when the capacity does not cover the needed range
    uint32_t n_vram_k = 0;
    uint32_t n_vram_v = 0;
    uint32_t ram_ctx_k = 0;
    uint32_t ram_ctx_v = 0;
    const bool may_move = g->k_arena && sched &&
        kvex_kv_host_attn_gather_tiers(handle, &n_vram_k, &n_vram_v, nullptr, nullptr, &ram_ctx_k, &ram_ctx_v) &&
        ((n_kv > n_vram_k && n_kv - n_vram_k > ram_ctx_k) ||
         (n_kv > n_vram_v && n_kv - n_vram_v > ram_ctx_v));
    if (may_move) {
        ggml_backend_sched_synchronize(sched);
    }

    // ensure the arena capacity at build time: the arena cannot grow (and move)
    // during the fill of the same step
    if (!kvex_kv_host_attn_arena_reserve(handle, n_kv)) {
        return 0;
    }

    // re-query: the reserve may have moved the arena to a new base / capacity
    const void * ram_k = nullptr;
    const void * ram_v = nullptr;
    if (!kvex_kv_host_attn_gather_tiers(handle, &n_vram_k, &n_vram_v, &ram_k, &ram_v, &ram_ctx_k, &ram_ctx_v)) {
        return 0;
    }
    if (!ram_k || !ram_v || ram_ctx_k == 0 || ram_ctx_v == 0) {
        // no spill happened yet (the context fits the pool): nothing to wrap
        return 0;
    }

    const uint32_t n_stream = (uint32_t) g->k->ne[3];
    const size_t bpt_k = (size_t) g->k->nb[2];
    const size_t bpt_v = (size_t) g->v->nb[2];

    if (!g->k_arena) {
        // first spill: create the tensors in the layer ctx (headroom reserved
        // at init) and wrap the pinned arena (the buffer does not own the
        // pointer: the manager owns the arena and frees it)
        const int64_t ne_k[4] = { g->k->ne[0], g->k->ne[1], (int64_t) ram_ctx_k, (int64_t) n_stream };
        const int64_t ne_v[4] = { g->v->ne[0], g->v->ne[1], (int64_t) ram_ctx_v, (int64_t) n_stream };
        g->k_arena = ggml_new_tensor(g->ctx.get(), g->k->type, 4, ne_k);
        g->v_arena = ggml_new_tensor(g->ctx.get(), g->v->type, 4, ne_v);
        if (!g->k_arena || !g->v_arena) {
            LLAMA_LOG_ERROR("%s: failed to create the RAM arena tensors\n", __func__);
            return 0;
        }
    } else if (g->k_arena->data != ram_k || g->v_arena->data != ram_v) {
        // the arena moved: re-wrap (the old wrapper does not own the pointer)
        g->buf_arena_k.reset();
        g->buf_arena_v.reset();
    }

    if (!g->buf_arena_k) {
        g->buf_arena_k = ggml_backend_buffer_ptr(ggml_backend_cpu_buffer_from_ptr((void *) ram_k, (size_t) n_stream * ram_ctx_k * bpt_k));
    }
    if (!g->buf_arena_v) {
        g->buf_arena_v = ggml_backend_buffer_ptr(ggml_backend_cpu_buffer_from_ptr((void *) ram_v, (size_t) n_stream * ram_ctx_v * bpt_v));
    }
    if (!g->buf_arena_k || !g->buf_arena_v) {
        LLAMA_LOG_ERROR("%s: failed to wrap the RAM arena (%u tokens)\n", __func__, std::min(ram_ctx_k, ram_ctx_v));
        return 0;
    }

    // re-point in place: the views of the current graph build are created after
    // this, so they pick up the new base / capacity
    g->k_arena->ne[2]  = ram_ctx_k;
    g->k_arena->nb[3]  = (size_t) ram_ctx_k * g->k_arena->nb[2];
    g->k_arena->buffer = g->buf_arena_k.get();
    g->k_arena->data   = const_cast<void *>(ram_k);
    g->v_arena->ne[2]  = ram_ctx_v;
    g->v_arena->nb[3]  = (size_t) ram_ctx_v * g->v_arena->nb[2];
    g->v_arena->buffer = g->buf_arena_v.get();
    g->v_arena->data   = const_cast<void *>(ram_v);
    g->arena_ctx_k = ram_ctx_k;
    g->arena_ctx_v = ram_ctx_v;

    *k_out = g->k_arena;
    *v_out = g->v_arena;
    if (ram_ctx_out) {
        *ram_ctx_out = std::min(ram_ctx_k, ram_ctx_v);
    }
    return std::min(ram_ctx_k, ram_ctx_v);
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            const auto buft = ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

#ifdef KVEX_HOST_ATTN
    // Kvex Module B: the store will be rewritten, invalidate the compressed chunks
    if (kvex_cache_id >= 0) {
        if (kvex_isolation_debug) {
            fprintf(stderr, "[KVEX][ISO] clear: cache=%d n_stream=%u -> global reset\n", kvex_cache_id, n_stream);
        }
        kvex_kv_host_attn_reset(kvex_cache_id);
    }
#endif

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

#ifdef KVEX_HOST_ATTN
    // Kvex Module B: a removal that starts at position 0 rewrites the store data
    // under the compressed chunks (a pure tail truncation leaves the prefix
    // intact, the manager keeps those chunks); invalidate in that case
    if (kvex_cache_id >= 0 && p0 == 0) {
        if (kvex_isolation_debug) {
            fprintf(stderr, "[KVEX][ISO] seq_rm: cache=%d seq=%d p0=%d p1=%lld stream=%d -> global reset\n",
                    kvex_cache_id, (int) seq_id, (int) p0, (long long) p1, seq_id >= 0 ? (int) seq_to_stream[seq_id] : -1);
        }
        kvex_kv_host_attn_reset(kvex_cache_id);
    }
#endif

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                assert(cells.seq_count(idx) == 1);

                const llama_seq_id seq_id = cells.seq_get(idx);
                const llama_pos    pos    = cells.pos_get(idx);

                seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
#ifdef KVEX_HOST_ATTN
    // Kvex Module B: a shift rewrites the store prefix under the compressed
    // chunks, which the manager cannot detect
    if (kvex_cache_id >= 0) {
        return false;
    }
#endif
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv_stream(uint32_t stream_idx) const {
    GGML_ASSERT(stream_idx < v_cells.size());

    return v_cells[stream_idx].used_max_p1();
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    // physical token count of the tensor: the Kvex ring is smaller than the context
    const uint64_t kv_size      = k->ne[1];
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    // Kvex ring: the tensor holds only the recent tokens, clamp the view to the physical size
    const uint32_t kv_view = std::min(n_kv, (uint32_t) kv_size);

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), kv_view, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    // physical token count of the tensor: the Kvex ring is smaller than the context
    const uint64_t kv_size      = v->ne[1];
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    // Kvex ring: the tensor holds only the recent tokens, clamp the view to the physical size
    const uint32_t kv_view = std::min(n_kv, (uint32_t) kv_size);

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), kv_view, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            kv_view, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        // physical token count of the tensor: the Kvex ring is smaller than the context
        const int64_t kv_size = k->ne[1];

        assert(n_embd_gqa == k->ne[0]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            // physical token count of the tensor: the Kvex ring is smaller than the context
            const int64_t kv_size = v->ne[1];

            assert(n_embd_gqa == v->ne[0]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    // Kvex ring: the idxs are positions modulo the ring size
    const uint32_t kv_size = kvex_ring_size > 0 ? kvex_ring_size : get_size();

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*kv_size;

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            int64_t idx = sinfo.idxs[s][i];
            if (kvex_ring_size > 0) {
                idx %= kvex_ring_size;
            }
            data[s*sinfo.size() + i] = offs + idx;
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    // Kvex ring: the idxs are positions modulo the ring size
    const uint32_t kv_size = kvex_ring_size > 0 ? kvex_ring_size : get_size();

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                int64_t idx = sinfo.idxs[s][i];
                if (kvex_ring_size > 0) {
                    idx %= kvex_ring_size;
                }
                data[s*sinfo.size() + i] = offs + idx;
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                int64_t idx = sinfo.idxs[s][i];
                if (kvex_ring_size > 0) {
                    idx %= kvex_ring_size;
                }
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + idx;
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_kq_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[i];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                uint32_t j = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        j = idxs[jj];
                    }
                }

                if (cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(j);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + j] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + j] = mask_keep;
                }

                continue;
skip:
                data[idst + j] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_kq_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_kq_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_kq_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_kq_mask_impl<T, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

    GGML_ASSERT(n_tokens%n_stream == 0);

    // n_tps == n_tokens_per_stream
    const int64_t n_tps = n_tokens/n_stream;

    // see llama_non_causal_type
    // only the SWA cache (or the SWA layers of a single cache) become non-causal
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
        causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
    }
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
        causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
    }

    //const int64_t t_start = ggml_time_us();

    const args_set_input_kq_mask args = {
        /*.hparams          =*/ hparams,
        /*.ubatch           =*/ ubatch,
        /*.v_cells          =*/ v_cells,
        /*.seq_to_stream    =*/ seq_to_stream,
        /*.n_swa            =*/ n_swa,
        /*.swa_type         =*/ swa_type,
        /*.n_kv             =*/ n_kv,
        /*.n_stream         =*/ n_stream,
        /*.n_tps            =*/ n_tps,
    };

    if (dst->type == GGML_TYPE_F16) {
        set_input_kq_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
    } else {
        set_input_kq_mask_impl<float>(args, (float *) dst->data, causal_attn);
    }

    //const int64_t t_end = ggml_time_us();

    //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * cur,
                ggml_tensor * shift,
                ggml_tensor * rot,
                ggml_tensor * factors,
                      float   freq_base,
                      float   freq_scale,
                   uint32_t   il) const {
    const auto & n_ctx_orig = cparams.n_ctx_orig_yarn;

    const auto & yarn_ext_factor  = cparams.yarn_ext_factor;
    const auto & yarn_beta_fast   = cparams.yarn_beta_fast;
    const auto & yarn_beta_slow   = cparams.yarn_beta_slow;
    const auto & yarn_attn_factor = cparams.yarn_attn_factor;

    const auto & n_rot     = hparams.n_rot(il);
    const auto & rope_type = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : hparams.rope_type;
    ggml_tensor * tmp;

    if (ggml_is_quantized(cur->type)) {
        // dequantize to f32 -> RoPE -> quantize back
        tmp = ggml_cast(ctx, cur, GGML_TYPE_F32);

        // rotate back
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);

        tmp = ggml_rope_ext(ctx, tmp,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);

        // rotate fwd
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);

        tmp = ggml_cpy(ctx, tmp, cur);
    } else {
        // we rotate only the first n_rot dimensions
        tmp = ggml_rope_ext_inplace(ctx, cur,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);
    }

    return tmp;
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        const int64_t n_head_kv    = hparams.n_head_kv(il);
        const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        const auto n_rot         = hparams.n_rot(il);
        const auto n_embd_head_k = hparams.n_embd_head_k(il);
        const auto n_embd_nope   = hparams.n_lora_kv > 0 ? n_embd_head_k - n_rot : 0;

        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

        ggml_tensor * k =
            ggml_view_3d(ctx, layer.k,
                n_rot, n_head_kv, get_size()*n_stream,
                ggml_row_size(layer.k->type, n_embd_head_k),
                ggml_row_size(layer.k->type, n_embd_k_gqa),
                ggml_row_size(layer.k->type, n_embd_nope));

        ggml_tensor * cur = build_rope_shift(cparams, ctx, k, inp->k_shift, layer.k_rot, rope_factors, freq_base_l, freq_scale_l, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

#ifdef KVEX_HOST_ATTN
void llama_kv_cache::kvex_write_store_rows(llama_io_write_i & io, const kv_layer & l, const cell_ranges_t & cr, bool is_k) const {
    // the handle resolves from the K base (register_layer keys on it): a shared
    // layer maps to its first registration, the state is identical
    const int32_t handle = kvex_kv_host_attn_handle(l.k->data);
    if (handle < 0) {
        throw std::runtime_error("kv_host_attn ring: the layer is not registered with the stream manager");
    }

    size_t bpt = 0;
    if (!kvex_kv_host_attn_state_bpt(kvex_cache_id, is_k, &bpt)) {
        throw std::runtime_error("kv_host_attn ring: the store bytes-per-token query failed");
    }

    const uint32_t il = l.il;
    const size_t size_row = ggml_row_size(is_k ? l.k->type : l.v->type,
                                          is_k ? hparams.n_embd_k_gqa(il) : hparams.n_embd_v_gqa(il));
    if (bpt != size_row) {
        throw std::runtime_error("kv_host_attn ring: the store row size does not match the cache tensor");
    }

    int64_t n_rows = 0;
    for (const auto & range : cr.data) {
        n_rows += range.second - range.first;
    }
    if (n_rows == 0) {
        return;
    }

    const int32_t n_kv = (int32_t) get_n_kv_stream(cr.strm);

    const int32_t n_ranges = (int32_t) cr.data.size();
    std::vector<int32_t> range_from(n_ranges), range_to(n_ranges);
    for (int32_t i = 0; i < n_ranges; ++i) {
        range_from[i] = (int32_t) cr.data[i].first;
        range_to[i]   = (int32_t) cr.data[i].second;
    }

    std::vector<uint8_t> buf((size_t) n_rows * bpt);
    if (!kvex_kv_host_attn_state_export(handle, (int32_t) cr.strm, is_k,
                                        range_from.data(), range_to.data(), n_ranges, n_kv, buf.data())) {
        throw std::runtime_error("kv_host_attn ring: the state export failed");
    }

    // the rows are in range order: the same layout the tensor path writes per
    // range (write_tensor of each contiguous run)
    size_t off = 0;
    for (const auto & range : cr.data) {
        const size_t buf_size = (size_t) (range.second - range.first) * bpt;
        io.write(buf.data() + off, buf_size);
        off += buf_size;
    }
}

bool llama_kv_cache::kvex_read_store_rows(llama_io_read_i & io, const kv_layer & l, uint32_t strm,
                                          const int32_t * range_from, const int32_t * range_to, int32_t n_ranges, bool is_k) {
    const int32_t handle = kvex_kv_host_attn_handle(l.k->data);
    if (handle < 0) {
        LLAMA_LOG_ERROR("%s: kv_host_attn ring: the layer is not registered with the stream manager\n", __func__);
        return false;
    }

    size_t bpt = 0;
    if (!kvex_kv_host_attn_state_bpt(kvex_cache_id, is_k, &bpt)) {
        LLAMA_LOG_ERROR("%s: kv_host_attn ring: the store bytes-per-token query failed\n", __func__);
        return false;
    }

    const uint32_t il = l.il;
    const size_t size_row = ggml_row_size(is_k ? l.k->type : l.v->type,
                                          is_k ? hparams.n_embd_k_gqa(il) : hparams.n_embd_v_gqa(il));
    if (bpt != size_row) {
        LLAMA_LOG_ERROR("%s: kv_host_attn ring: the store row size does not match the cache tensor\n", __func__);
        return false;
    }

    int64_t n_rows = 0;
    for (int32_t i = 0; i < n_ranges; ++i) {
        n_rows += range_to[i] - range_from[i];
    }
    if (n_rows == 0) {
        return true;
    }

    const int32_t n_kv = (int32_t) get_n_kv_stream(strm);

    std::vector<uint8_t> buf((size_t) n_rows * bpt);
    size_t off = 0;
    for (int32_t i = 0; i < n_ranges; ++i) {
        const size_t n = (size_t) (range_to[i] - range_from[i]) * bpt;
        io.read(buf.data() + off, n);
        off += n;
    }

    if (!kvex_kv_host_attn_state_import(handle, (int32_t) strm, is_k,
                                        range_from, range_to, n_ranges, n_kv, buf.data())) {
        LLAMA_LOG_ERROR("%s: kv_host_attn ring: the state import failed\n", __func__);
        return false;
    }
    return true;
}
#endif

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

#ifdef KVEX_HOST_ATTN
    // Kvex ring: the rows live in the store (pool/arena/chunk/ring), not in the
    // k/v tensors. The manager requires the token-major V layout
    if (kvex_ring_size > 0 && this->v_trans) {
        throw std::runtime_error("kv_host_attn ring: the transposed V layout is not supported for the state save");
    }
#endif

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

#ifdef KVEX_HOST_ATTN
        if (kvex_ring_size > 0) {
            kvex_write_store_rows(io, layer, cr, true);
            continue;
        }
#endif

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

#ifdef KVEX_HOST_ATTN
            if (kvex_ring_size > 0) {
                kvex_write_store_rows(io, layer, cr, false);
                continue;
            }
#endif

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

#ifdef KVEX_HOST_ATTN
    // Kvex ring: the rows live in the store (pool/arena/chunk/ring), not in the
    // k/v tensors. The manager requires the token-major V layout
    if (kvex_ring_size > 0 && this->v_trans) {
        LLAMA_LOG_ERROR("%s: kv_host_attn ring: the transposed V layout is not supported for the state restore\n", __func__);
        return false;
    }
#endif

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

#ifdef KVEX_HOST_ATTN
        if (kvex_ring_size > 0) {
            std::vector<int32_t> rf(runs.size()), rt(runs.size());
            for (size_t i = 0; i < runs.size(); ++i) {
                rf[i] = (int32_t) runs[i].from;
                rt[i] = (int32_t) runs[i].to;
            }
            if (!kvex_read_store_rows(io, layer, strm, rf.data(), rt.data(), (int32_t) runs.size(), true)) {
                return false;
            }
            continue;
        }
#endif

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

#ifdef KVEX_HOST_ATTN
            if (kvex_ring_size > 0) {
                std::vector<int32_t> rf(runs.size()), rt(runs.size());
                for (size_t i = 0; i < runs.size(); ++i) {
                    rf[i] = (int32_t) runs[i].from;
                    rt[i] = (int32_t) runs[i].to;
                }
                if (!kvex_read_store_rows(io, layer, strm, rf.data(), rt.data(), (int32_t) runs.size(), false)) {
                    return false;
                }
                continue;
            }
#endif

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

#ifdef KVEX_HOST_ATTN
    // Kvex ring: the store is the source of truth and the seq_rm above reset
    // the manager (chunks freed, metadata invalidated). the k/v tensors hold
    // only the ring window, cell indices can be above it, the tensor-path
    // zeroing would go out of bounds
    if (kvex_ring_size > 0) {
        return;
    }
#endif

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous) {
            llama_clear_tensor_data(k, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                llama_clear_tensor_data(k, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                llama_clear_tensor_data(v, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    llama_clear_tensor_data(v, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    llama_clear_tensor_data(v, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        llama_clear_tensor_data(v, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv = kv->get_n_kv(sinfos[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

llama_kv_cache_context::kvex_ubatch_state llama_kv_cache_context::get_kvex_ubatch_state() const {
    kvex_ubatch_state state;
    if (sinfos.empty()) {
        return state;
    }
    const auto & sinfo = sinfos[i_cur];
    state.s0 = sinfo.s0;
    state.ns = sinfo.n_stream();
    state.n_kv.resize(state.ns);
    for (uint32_t s = 0; s < state.ns; ++s) {
        state.n_kv[s] = (int) kv->get_n_kv_stream(sinfo.strm[s]);
    }
    return state;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_kq_mask(dst, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
