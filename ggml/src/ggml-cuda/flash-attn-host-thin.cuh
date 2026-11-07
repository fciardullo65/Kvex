#include "common.cuh"

// Kvex Module B thin hook: the only CUDA entry point for GGML_OP_KV_HOST_ATTN.
// The host KV store and the streaming pipeline live in the application-side
// kvex::kv_stream_manager; this is a placeholder until they are wired.
void ggml_cuda_kv_host_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
