#include "kvex_fa_kernel.cuh"

#include <cmath>

// -INFINITY for device code, independent of the host math headers
#define KVEX_FA_NEG_INF __int_as_float(0xff800000)

// q8_0 block, layout identical to ggml's block_q8_0 (a half delta + 32 int8)
struct kvex_q8_0_block {
    half   d;
    int8_t qs[32];
};
static_assert(sizeof(kvex_q8_0_block) == 34, "q8_0 block must be 34 bytes");

// block-wide reduction over up to 8 warps (256 threads)
// red[] holds the per-warp slots red[0..n_warps-1] plus the broadcast slot red[n_warps]
// back-to-back calls are safe: the broadcast slot is disjoint from the
// per-warp slots written by the next call
__device__ float kvex_fa_block_reduce(float v, float * red, bool is_max) {
    for (int off = 16; off > 0; off >>= 1) {
        const float n = __shfl_down_sync(0xffffffffu, v, off);
        v = is_max ? fmaxf(v, n) : v + n;
    }
    const int n_warps = (blockDim.x + 31) >> 5;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = (lane < n_warps) ? red[lane] : (is_max ? KVEX_FA_NEG_INF : 0.0f);
        for (int off = 4; off > 0; off >>= 1) {
            const float n = __shfl_down_sync(0xffffffffu, v, off);
            v = is_max ? fmaxf(v, n) : v + n;
        }
        if (lane == 0) {
            red[n_warps] = v;
        }
    }
    __syncthreads();
    return red[n_warps];
}

// one (query row i, head h) per block, thread tid owns output dim d = tid
//
// masked entries (b0 + j > row_limit_base + i) keep P = 0; including them in
// the block max is harmless because the softmax is shift-invariant
__global__ void kvex_fa_block_kernel(
        const float * __restrict__ Q,      // per (i, h) the head_dim vector at q + i*q_nb1 + h*q_nb2
        const half  * __restrict__ K_blk,  // [head_dim, B_actual, n_head_kv]
        const half  * __restrict__ V_blk,  // [head_dim, B_actual, n_head_kv]
        float * __restrict__ Acc,          // [n_q, n_head, head_dim]
        float * __restrict__ M_State,      // [n_q, n_head]
        float * __restrict__ L_State,      // [n_q, n_head]
        float scale,
        int n_q, int n_head, int n_head_kv, int head_dim, int B_actual,
        int b0, int row_limit_base,
        int64_t q_nb1, int64_t q_nb2)
{
    extern __shared__ char smem_raw[];
    float * S    = (float *) smem_raw;               // [B_actual]
    float * P    = S + B_actual;                     // [B_actual]
    half  * q_sh = (half *) (P + B_actual);          // [head_dim]
    float * red  = (float *) (q_sh + head_dim);      // [9]

    const int i    = blockIdx.x / n_head;
    const int h    = blockIdx.x % n_head;
    const int kv_h = h / (n_head / n_head_kv);
    const int tid  = threadIdx.x;

    const int  lim    = row_limit_base + i;
    const bool masked = (b0 + B_actual - 1) > lim;

    q_sh[tid] = __float2half(Q[i * q_nb1 + h * q_nb2 + tid]);
    __syncthreads();

    // S[j] = (q . K[:, j, kv_h]) * scale, one full dot product per thread
    for (int j = tid; j < B_actual; j += blockDim.x) {
        float s = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            s += __half2float(q_sh[d]) * __half2float(K_blk[(j * n_head_kv + kv_h) * head_dim + d]);
        }
        S[j] = s * scale;
    }
    __syncthreads();

    float m_part = KVEX_FA_NEG_INF;
    for (int j = tid; j < B_actual; j += blockDim.x) {
        m_part = fmaxf(m_part, S[j]);
    }
    const float m_block = kvex_fa_block_reduce(m_part, red, true);
    __syncthreads();

    float l_part = 0.0f;
    for (int j = tid; j < B_actual; j += blockDim.x) {
        float p = 0.0f;
        if (!masked || (b0 + j <= lim)) {
            p = expf(S[j] - m_block);
        }
        P[j] = p;
        l_part += p;
    }
    const float l_block = kvex_fa_block_reduce(l_part, red, false);
    __syncthreads();

    // online softmax update, one rescale per KV block
    // r rescales the old state, alpha the new block, both to the running max
    const size_t s_idx = (size_t) i * n_head + h;
    const float m_run  = M_State[s_idx];
    const float l_run  = L_State[s_idx];
    const float m_new  = fmaxf(m_run, m_block);
    const float r      = (m_run == KVEX_FA_NEG_INF) ? 0.0f : expf(m_run - m_new);
    const float alpha  = expf(m_block - m_new);

    float acc = Acc[s_idx * head_dim + tid] * r;
    for (int j = 0; j < B_actual; ++j) {
        acc += P[j] * alpha * __half2float(V_blk[(j * n_head_kv + kv_h) * head_dim + tid]);
    }

    M_State[s_idx] = m_new;
    L_State[s_idx] = l_run * r + alpha * l_block;
    Acc[s_idx * head_dim + tid] = acc;
}

__global__ void kvex_fa_finalize_kernel(
        const float * __restrict__ Acc,     // [n_q, n_head, head_dim]
        const float * __restrict__ L_State, // [n_q, n_head]
        float * __restrict__ Out,           // [head_dim, n_head, n_q] (FA layout)
        int n_q, int n_head, int head_dim)
{
    const size_t idx   = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n_q * n_head * head_dim;
    if (idx >= total) {
        return;
    }
    const float l = L_State[idx / head_dim];
    Out[idx] = (l > 0.0f) ? Acc[idx] / l : 0.0f;
}

__global__ void kvex_fa_reset_kernel(
        float * __restrict__ Acc,           // [n_q, n_head, head_dim]
        float * __restrict__ M_State,       // [n_q, n_head]
        float * __restrict__ L_State,       // [n_q, n_head]
        size_t n_acc, size_t n_m)
{
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_m) {
        M_State[idx] = KVEX_FA_NEG_INF;
        L_State[idx] = 0.0f;
    }
    if (idx < n_acc) {
        Acc[idx] = 0.0f;
    }
}

// dequantize one q8_0 KV block to F16; the head_dim is a multiple of 32, so the
// 32-element q8_0 blocks align with the d axis of the (p, h, d) layout
__global__ void kvex_fa_dequant_q8_kernel(
        const kvex_q8_0_block * __restrict__ in,
        half * __restrict__ out,
        int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const kvex_q8_0_block & b = in[i >> 5];
        out[i] = __float2half(__half2float(b.d) * (float) b.qs[i & 31]);
    }
}

void kvex_fa_launch_block(const float * Q, const half * K_blk, const half * V_blk,
        float * Acc, float * M_State, float * L_State, float scale,
        int n_q, int n_head, int n_head_kv, int head_dim, int B_actual,
        int b0, int row_limit_base, int64_t q_nb1, int64_t q_nb2,
        size_t block_size, cudaStream_t s)
{
    kvex_fa_block_kernel<<<n_q * n_head, kvex_fa_threads(head_dim), kvex_fa_smem_bytes(block_size, head_dim), s>>>(
            Q, K_blk, V_blk, Acc, M_State, L_State, scale,
            n_q, n_head, n_head_kv, head_dim, B_actual, b0, row_limit_base, q_nb1, q_nb2);
}

void kvex_fa_launch_finalize(const float * Acc, const float * L_State, float * Out,
        int n_q, int n_head, int head_dim, cudaStream_t s)
{
    const size_t total = (size_t) n_q * n_head * head_dim;
    const int threads  = 256;
    kvex_fa_finalize_kernel<<<(total + threads - 1) / threads, threads, 0, s>>>(Acc, L_State, Out, n_q, n_head, head_dim);
}

void kvex_fa_launch_reset(float * Acc, float * M_State, float * L_State,
        int n_q, int n_head, int head_dim, cudaStream_t s)
{
    const size_t n_acc = (size_t) n_q * n_head * (size_t) head_dim;
    const size_t n_m   = (size_t) n_q * n_head;
    const size_t total = n_acc > n_m ? n_acc : n_m;
    const int threads  = 256;
    kvex_fa_reset_kernel<<<(total + threads - 1) / threads, threads, 0, s>>>(Acc, M_State, L_State, n_acc, n_m);
}

void kvex_fa_launch_dequant_q8(const void * K_q8, half * K_f16, int n_elems, cudaStream_t s) {
    const int threads = 256;
    const int blocks  = (n_elems + threads - 1) / threads;
    kvex_fa_dequant_q8_kernel<<<blocks, threads, 0, s>>>((const kvex_q8_0_block *) K_q8, K_f16, n_elems);
}
