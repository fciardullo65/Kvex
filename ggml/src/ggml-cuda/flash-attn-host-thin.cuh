#include "common.cuh"

// Kvex Module B thin hook: the only CUDA entry point for GGML_OP_KV_HOST_ATTN.
// It forwards the op to the application-registered handler (the kvex stream
// manager) together with the backend compute stream.
void ggml_cuda_kv_host_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
