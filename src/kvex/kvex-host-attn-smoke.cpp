// Kvex Module B smoke test.
// Forces GGML_OP_KV_HOST_ATTN through the CUDA backend and checks that the
// thin hook dispatches (expect "KV HOST ATTN CALLED BUT NOT IMPLEMENTED YET"
// on stderr) without crashing. The op is never emitted by the standard
// llama.cpp graph, so this is the only path that reaches it.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <vector>

int main() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "SMOKE: CUDA device 0 unavailable, trying device 1\n");
        backend = ggml_backend_cuda_init(1);
    }
    if (!backend) {
        fprintf(stderr, "SMOKE FAIL: CUDA backend init failed\n");
        return 1;
    }

    const int64_t head_dim = 128;
    const int64_t n_head   = 8;
    const int64_t n_q      = 4;
    const int64_t n_batch  = 1;
    const int64_t n_kv     = 4096;

    struct ggml_init_params params = {
        /*.mem_size   =*/ 0,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx = ggml_init(params);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_q, n_batch);
    ggml_set_name(q, "q");

    ggml_tensor * out = ggml_kv_host_attn(ctx, q, (int32_t) n_kv);
    ggml_set_name(out, "kv_host_attn_out");

    ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(backend, ggml_nbytes(q));
    if (!buf) {
        fprintf(stderr, "SMOKE FAIL: buffer alloc failed\n");
        return 1;
    }
    ggml_backend_tensor_alloc(buf, q, ggml_backend_buffer_get_base(buf));
    std::vector<float> qdata(head_dim * n_head * n_q, 0.01f);
    ggml_backend_tensor_set(q, qdata.data(), 0, ggml_nbytes(q));

    struct ggml_cgraph * gf = ggml_build_graph(ctx);

    fprintf(stderr, "SMOKE: computing graph with GGML_OP_KV_HOST_ATTN (expect the NOT IMPLEMENTED log)\n");
    enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    fprintf(stderr, "SMOKE: graph_compute status = %d\n", (int) status);

    ggml_graph_free(gf);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);

    if (status != GGML_STATUS_OK) {
        fprintf(stderr, "SMOKE FAIL: graph compute failed\n");
        return 1;
    }
    fprintf(stderr, "SMOKE OK\n");
    return 0;
}
