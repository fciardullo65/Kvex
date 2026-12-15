#include "common.cuh"

// Expert-stream leva D: the decode dispatch kernel (the GPU-side hit/miss
// decision, expert-stream/design/GPU_DISPATCH_DESIGN.md section 3.3). The MoE
// stream engine resolves this export through GetProcAddress (the core library
// does not link the backend DLL) and launches it on the compute stream, after
// the residency map H2D and before the hit subgraph. One thread per rank slot:
// a resident expert maps to its region row, a miss to the per-rank zero row
// (the exact zero contribution, the same semantics as the host dispatch) and
// is recorded in the miss list (-1 = hit). The miss list is written straight
// to the pinned host buffer (UVA); the host reads it after the event.

__global__ void moe_dispatch_kernel(const int32_t * sel, const int32_t * map,
                                    int32_t * ids_out, int32_t * miss, int k, int n_expert, int n_rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= k) {
        return;
    }
    // the clamp: a garbage sel (uninitialized router output) must not index
    // the map out of bounds; the host validates the list after the event
    const int32_t e   = sel[r];
    const int32_t row = (e >= 0 && e < n_expert) ? map[e] : 0;
    // the row clamp: a stale map row (>= n_rows) would read the hit weights
    // out of bounds (the 700s); it becomes a miss (the expert loads on demand)
    if (row > 0 && row < n_rows) {
        ids_out[r] = row;
        miss[r]    = -1;
    } else {
        ids_out[r] = r;
        miss[r]    = e;
    }
}

void ggml_cuda_moe_dispatch_launch(void * stream, const int32_t * sel, const int32_t * map,
                                    int32_t * ids_out, int32_t * miss, int k, int n_expert, int n_rows) {
    // one block, one thread per rank slot (k = n_expert_used, the engine
    // checks k <= 1024 at init)
    moe_dispatch_kernel<<<1, k, 0, (cudaStream_t) stream>>>(sel, map, ids_out, miss, k, n_expert, n_rows);
}