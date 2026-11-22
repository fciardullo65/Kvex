#include "moe-fill-thin.cuh"

// Expert-stream S2 thin hook. The only CUDA entry point for GGML_OP_MOE_FILL:
// it forwards the op to the handler registered by the application (the MoE
// cache), passing the backend compute stream so the handler can enqueue the
// expert uploads and the slot map publication on it.
void ggml_cuda_moe_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // the backend context owns the device of this op
    ggml_cuda_set_device(ctx.device);

    ggml_moe_fill_handler_t handler = ggml_moe_fill_get_handler();
    if (!handler) {
        GGML_ABORT("GGML_OP_MOE_FILL: no handler registered (the MoE cache must be loaded)");
    }

    handler(dst, (void *) ctx.stream());
}
