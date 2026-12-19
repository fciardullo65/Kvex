// Kvex Module B: C API between the llama library and the kv_stream_manager.
// This translation unit also makes the library a mixed CXX/CUDA target, which
// the MSVC CUDA toolchain needs to resolve the host compile settings.

#include "kvex-api.h"

#include "kv_stream_manager.h"
#include "kvex_byte_counter.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

kvex::kv_stream_manager & manager() {
    static kvex::kv_stream_manager mgr;
    return mgr;
}

// T1 measurement runs: with KVEX_COUNT_FILE set, the counter is reset here
// (at the first cache init) and dumped to the file at process exit. NOTE: the
// reset fires at the FIRST cache init, which under --fit (on by default) is the
// trial context, BEFORE the real weight upload - so hidden.h2d would include the
// weights. Use --fit off to reset after the real load. Bytes then cover prefill
// + decode.
static const char * kvex_count_path = nullptr;

static void kvex_count_dump_exit(void) {
    if (kvex_count_path) {
        (void) kvex_byte_counter_dump(kvex_count_path);
    }
}

void kvex_count_setup(const char * path) {
    static bool done = false;
    if (done) {
        return;
    }
    done = true;
    kvex_count_path = path;
    kvex::get_byte_counter().reset();
    atexit(kvex_count_dump_exit);
}

} // namespace

extern "C" {

bool kvex_kv_host_attn_init(int block_size, bool comp, double comp_vram_mib, int mat_streams) {
    if (const char * count_file = std::getenv("KVEX_COUNT_FILE")) {
        kvex_count_setup(count_file);
    }
    kvex::kv_host_params p;
    p.block_size      = block_size;
    p.comp            = comp;
    p.comp_vram_mib   = comp_vram_mib;
    p.mat_streams     = mat_streams;
    return manager().init(p);
}

bool kvex_kv_host_attn_ring_supported(void) {
    // the manager reads the K/V store from the device ring (see kv_stream_manager)
    return true;
}

int32_t kvex_kv_host_attn_register_cache(int n_stream, int n_layer, int64_t k_stream_stride, int64_t v_stream_stride,
                                         int n_head, int n_head_kv, int head_dim,
                                          bool k_q8, bool v_q8,
                                           uint32_t ring_size, uint32_t ctx_size) {
    return manager().register_cache(n_stream, n_layer, k_stream_stride, v_stream_stride, n_head, n_head_kv, head_dim,
                                    k_q8, v_q8, ring_size, ctx_size);
}

int32_t kvex_kv_host_attn_register_layer(const void * k, const void * v, int32_t cache_id) {
    return manager().register_layer(k, v, cache_id);
}

void kvex_kv_host_attn_reset(int32_t cache_id) {
    manager().reset(cache_id);
}

int32_t kvex_kv_host_attn_handle(const void * k) {
    return manager().handle_for(k);
}

bool kvex_kv_host_attn_is_ring(int32_t handle) {
    return manager().is_ring(handle);
}

void kvex_kv_host_attn_update_state(int32_t cache_id, int s0, const int * n_kv_per_stream, int n_stream) {
    manager().update_state(cache_id, s0, n_kv_per_stream, n_stream);
}

bool kvex_kv_host_attn_attn(int32_t handle, void * comp_stream,
        const float * q_dev, float * out_dev, int n_q, int n_stream,
        int64_t q_nb1, int64_t q_nb2, int64_t q_nb3, float scale) {
    return manager().attn(handle, comp_stream, q_dev, out_dev, n_q, n_stream, q_nb1, q_nb2, q_nb3, scale);
}

bool kvex_kv_host_attn_fill(int32_t handle, void * comp_stream) {
    return manager().fill_mat(handle, comp_stream);
}

bool kvex_kv_host_attn_mat_ptr(int32_t handle, int dev, void ** k, void ** v,
        size_t * k_stream_bytes, size_t * v_stream_bytes,
        size_t * bpt_k, size_t * bpt_v) {
    return manager().mat_ptr(handle, dev, k, v, k_stream_bytes, v_stream_bytes, bpt_k, bpt_v);
}

bool kvex_kv_host_attn_fill_ptrs(int32_t handle, void * comp_stream, void * k_out, void * v_out) {
    return manager().fill_mat_ptrs(handle, comp_stream, k_out, v_out);
}

bool kvex_kv_host_attn_mat_layout(int32_t handle,
        uint32_t * ctx_size, int * mat_streams,
        int * n_head_kv, int * head_dim,
        bool * k_q8, bool * v_q8) {
    return manager().mat_layout(handle, ctx_size, mat_streams, n_head_kv, head_dim, k_q8, v_q8);
}

void kvex_kv_host_attn_set_mat_tensors(int32_t handle, const void * k_mat, const void * v_mat) {
    manager().set_mat_tensors(handle, k_mat, v_mat);
}

bool kvex_kv_host_attn_mat_tensors(int32_t handle, const void ** k_mat, const void ** v_mat) {
    return manager().get_mat_tensors(handle, k_mat, v_mat);
}

void kvex_kv_host_attn_set_gather_pool(int32_t handle,
        const void * k_tensor, const void * k_base,
        const void * v_tensor, const void * v_base,
        uint32_t pool_ctx_k, uint32_t pool_ctx_v) {
    manager().set_gather_pool(handle, k_tensor, k_base, v_tensor, v_base, pool_ctx_k, pool_ctx_v);
}

bool kvex_kv_host_attn_gather_pool(int32_t handle,
        const void ** k_tensor, const void ** v_tensor,
        const void ** k_base, const void ** v_base,
        uint32_t * pool_ctx_k, uint32_t * pool_ctx_v) {
    return manager().get_gather_pool(handle, k_tensor, v_tensor, k_base, v_base, pool_ctx_k, pool_ctx_v);
}

bool kvex_kv_host_attn_gather_migrate(const void * old_k, const void * old_v,
        uint32_t old_pool_ctx_k, uint32_t old_pool_ctx_v,
        const void * new_k, const void * new_v,
        uint32_t new_pool_ctx_k, uint32_t new_pool_ctx_v,
        uint32_t n_stream, size_t bpt_k, size_t bpt_v) {
    return manager().gather_migrate(old_k, old_v, old_pool_ctx_k, old_pool_ctx_v,
            new_k, new_v, new_pool_ctx_k, new_pool_ctx_v, n_stream, bpt_k, bpt_v);
}

void kvex_kv_host_attn_grow_bytes(uint64_t * d2d_out, uint64_t * h2d_out) {
    const kvex::kv_stream_manager & m = manager();
    if (d2d_out) {
        *d2d_out = m.grow_bytes_d2d;
    }
    if (h2d_out) {
        *h2d_out = m.grow_bytes_h2d;
    }
}

bool kvex_kv_host_attn_gather_tiers(int32_t handle,
        uint32_t * n_vram_k, uint32_t * n_vram_v,
        const void ** ram_k_base, const void ** ram_v_base,
        uint32_t * ram_ctx_k, uint32_t * ram_ctx_v) {
    return manager().get_gather_tiers(handle, n_vram_k, n_vram_v, ram_k_base, ram_v_base, ram_ctx_k, ram_ctx_v);
}

bool kvex_kv_host_attn_arena_reserve(int32_t handle, uint32_t n_tok) {
    return manager().arena_reserve(handle, n_tok);
}

bool kvex_kv_host_attn_state_export(int32_t handle, int32_t s_abs, bool is_k,
        const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
        int32_t n_kv, void * out) {
    return manager().state_export(handle, s_abs, is_k, range_from, range_to, n_ranges, n_kv, out);
}

bool kvex_kv_host_attn_state_import(int32_t handle, int32_t s_abs, bool is_k,
        const int32_t * range_from, const int32_t * range_to, int32_t n_ranges,
        int32_t n_kv, const void * in) {
    return manager().state_import(handle, s_abs, is_k, range_from, range_to, n_ranges, n_kv, in);
}

bool kvex_kv_host_attn_state_bpt(int32_t cache_id, bool is_k, size_t * bpt) {
    return manager().state_bpt(cache_id, is_k, bpt);
}

void kvex_kv_host_attn_set_cache_obj(int32_t cache_id, void * cache_obj) {
    manager().set_cache_obj(cache_id, cache_obj);
}

void * kvex_kv_host_attn_cache_obj(int32_t handle) {
    return manager().cache_obj(handle);
}

void kvex_byte_counter_reset(void) {
    kvex::get_byte_counter().reset();
}

bool kvex_byte_counter_dump(const char * path) {
    const std::string json = kvex::get_byte_counter().to_json();
    FILE * f = fopen(path, "w");
    if (!f) {
        return false;
    }
    fputs(json.c_str(), f);
    fclose(f);
    return true;
}

void kvex_byte_counter_add_tokens(uint64_t n) {
    kvex::get_byte_counter().increment_token(n);
}

} // extern "C"
