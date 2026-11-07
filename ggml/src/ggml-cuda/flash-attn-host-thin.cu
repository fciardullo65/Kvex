#include "flash-attn-host-thin.cuh"

// Kvex Module B thin hook. The only CUDA entry point for GGML_OP_KV_HOST_ATTN:
// it forwards the op to the handler registered by the application (the kvex
// stream manager), passing the backend compute stream so the handler can
// enqueue the host->device streaming on it.
void ggml_cuda_kv_host_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // the backend context owns the device of this op; same as flash attention
    ggml_cuda_set_device(ctx.device);

    ggml_kv_host_attn_handler_t handler = ggml_kv_host_attn_get_handler();
    if (!handler) {
        GGML_ABORT("GGML_OP_KV_HOST_ATTN: no handler registered (the kvex stream manager must be loaded)");
    }

    handler(dst, (void *) ctx.stream());
}
