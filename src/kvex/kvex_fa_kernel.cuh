#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstddef>

// Kvex Module B streaming attention kernel.
// Port of the validated PoC (tests/poc-stream-attn) with these deltas:
// - Q is read as F32 and converted in-kernel (the graph tensor is F32)
// - kq_scale is applied to the scores after the dot product
// - finalize writes F32 in the FA output layout [head_dim, n_head, n_q]
// - no slot flags: the caller enqueues the H2D copies and the kernels on
//   the same stream, so stream ordering is the sync
//
// one CUDA block per (query row, head) pair, one thread per head_dim element
// (128 threads for head_dim 128, 256 for head_dim 256)
// the S tile of one KV block fits in shared memory, so the online-softmax
// rescale happens once per KV block, not once per position

static inline int kvex_fa_threads(int head_dim) {
    return head_dim <= 128 ? 128 : 256;
}

// S[B] + P[B] in float, q row in half, reduction slots for up to 8 warps + 1 broadcast
static inline size_t kvex_fa_smem_bytes(size_t block_size, size_t head_dim) {
    return 2 * block_size * sizeof(float) + head_dim * sizeof(half) + 9 * sizeof(float);
}

// consume one KV block with the online-softmax update
// Q: for (query i, head h) the head_dim F32 vector is at q + i*q_nb1 + h*q_nb2 (d contiguous)
// K_blk/V_blk: [head_dim, n_head_kv, B_actual] F16, element (d, h, p) at ((p*n_head_kv)+h)*head_dim + d
// Acc [n_q, n_head, head_dim], M_State/L_State [n_q, n_head] persist across calls
// b0 = global position of the first token of this block,
// row i may see positions <= row_limit_base + i
void kvex_fa_launch_block(const float * Q, const half * K_blk, const half * V_blk,
        float * Acc, float * M_State, float * L_State, float scale,
        int n_q, int n_head, int n_head_kv, int head_dim, int B_actual,
        int b0, int row_limit_base, int64_t q_nb1, int64_t q_nb2,
        size_t block_size, cudaStream_t s);

// out[d, h, i] = Acc / L, out [head_dim, n_head, n_q] in F32 (FA layout)
void kvex_fa_launch_finalize(const float * Acc, const float * L_State, float * Out,
        int n_q, int n_head, int head_dim, cudaStream_t s);

// reset the online-softmax state for a new pass: Acc/L to 0, M to -INFINITY
void kvex_fa_launch_reset(float * Acc, float * M_State, float * L_State,
        int n_q, int n_head, int head_dim, cudaStream_t s);

// dequantize one q8_0 KV block to F16, one thread per element. used when the
// host KV store is q8_0; the F16 attention kernel then runs on the result
// K_q8/K_f16 are the same logical layout, flat index (p*n_head_kv+h)*head_dim+d
void kvex_fa_launch_dequant_q8(const void * K_q8, half * K_f16, int n_elems, cudaStream_t s);
