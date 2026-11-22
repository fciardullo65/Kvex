#include "common.cuh"

// Expert-stream S2 thin hook: the only CUDA entry point for GGML_OP_MOE_FILL.
// It forwards the op to the application-registered handler (the MoE cache)
// together with the backend compute stream.
void ggml_cuda_moe_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
