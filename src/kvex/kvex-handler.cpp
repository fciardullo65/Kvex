// Kvex Module B: the application-side compute handler for GGML_OP_KV_HOST_ATTN.
// It is registered with the core (ggml_kv_host_attn_set_handler) when this DLL
// is loaded. The CUDA backend hook calls it with the op tensor and the backend
// compute stream; it reads the per-layer handle and kq_scale from the op params
// and runs the streaming attention in the kv_stream_manager.

#include "kvex-api.h"

#include "ggml.h"

#include <cstdint>

extern "C" {

void kvex_host_attn_handler(ggml_tensor * dst, void * comp_stream) {
    const int32_t handle = dst->op_params[0];
    const float   scale  = *(const float *) &dst->op_params[1];

    ggml_tensor * q = dst->src[0];
    kvex_kv_host_attn_attn(handle, comp_stream, (const float *) q->data, (float *) dst->data,
            (int) q->ne[1], (int) q->ne[3], (int64_t) q->nb[1], (int64_t) q->nb[2], (int64_t) q->nb[3], scale);
}

} // extern "C"

namespace {

struct kvex_handler_register {
    kvex_handler_register() {
        ggml_kv_host_attn_set_handler(&kvex_host_attn_handler);
    }
};

kvex_handler_register kvex_handler_register_instance;

} // namespace
