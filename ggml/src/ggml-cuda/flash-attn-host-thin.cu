#include "flash-attn-host-thin.cuh"

void ggml_cuda_kv_host_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);

    fprintf(stderr, "KV HOST ATTN CALLED BUT NOT IMPLEMENTED YET\n");
}
