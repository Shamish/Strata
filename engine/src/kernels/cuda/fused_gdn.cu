// src/kernels/cuda/fused_gdn.cu - see include/strata/kernels/fused_gdn.hpp.
#include "strata/kernels/fused_gdn.hpp"
#include "strata/core/geometry.hpp"
#if !defined(__HIPCC__)
#include "strata/gigachat4/recurrent.cuh"
#endif

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // state size (rows = cols = 128)
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "fused_gdn is compiled for core/geometry.hpp");
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread

// SILU: the output gate is SiLU(z) (Qwen3.6, qwen35moe) instead of sigmoid(z) (Flash-Next); a compile-time flag, so
// the sigmoid instantiation is the kernel it was.
template <bool SILU, bool GIGACHAT = false, bool Checkpoint = false, bool Batch = false>
__global__ void __launch_bounds__(S * RG) gdn_step_norm_kernel(float* __restrict__ state, const float* __restrict__ q,
                                                               const float* __restrict__ k, const float* __restrict__ v,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               const float* __restrict__ z,
                                                               const float* __restrict__ gamma, float eps,
                                                               float* __restrict__ y, int h_k, int h_v,
                                                               float* __restrict__ checkpoint = nullptr, int rows = 1) {
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;          // 0..127
    const int rg = threadIdx.y;           // 0..3
    const int tid = rg * S + col;
    const int qh = GIGACHAT ? head / (h_v / h_k) : head % h_k;
    float s[RPG];
    const size_t state_offset = (static_cast<size_t>(rg * RPG) * h_v + head) * S + col;
    float* base = state + state_offset;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int row = 0; row < (Batch ? rows : 1); ++row) {
        const int row_qkv = Batch ? row * (2 * h_k + h_v) * S : 0;
        const int row_head = Batch ? row * h_v + head : head;
        if (tid < S) {
            sk[tid] = k[row_qkv + qh * S + tid];
            sq[tid] = q[row_qkv + qh * S + tid];
        }
        __syncthreads();
        const float g = __expf(gate[row_head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (v[row_qkv + head * S + col] - g * kv_col) * beta[row_head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
            if constexpr (!Batch) base[r * row_stride] = s[r];
            if constexpr (Checkpoint) checkpoint[state_offset + r * row_stride] = s[r];
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        // RMS over the head's 128 outputs: warps of row group 0 are threads 0..127.
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[row_head * S + col];
            if constexpr (SILU) y[row_head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
            else {
                const float gate_scale = GIGACHAT ? 2.0f : 1.0f;
                y[row_head * S + col] = gate_scale * (oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz))));
            }
        }
        if constexpr (Batch) __syncthreads();
    }
    if constexpr (Batch) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

template<bool Checkpoint = false, bool Batch = false>
__global__ void __launch_bounds__(S) gdn_conv_l2_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h,
                                                        int qk_heads, float eps, float* __restrict__ checkpoint = nullptr, int channels = 0) {
    __shared__ float part[S / 32];
    const int c = blockIdx.x * S + threadIdx.x;
    const int row = Batch ? blockIdx.y : 0;
    const auto tap = [&](int offset) {
        const int token = row - offset;
        return token < 0 ? hist[c * 3 + token + 3] : qkv[token * channels + c];
    };
    const float v0 = tap(3), v1 = tap(2), v2 = tap(1), x = qkv[row * channels + c];
    const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    if constexpr (!Batch) {
        hist[c * 3] = v1;
        hist[c * 3 + 1] = v2;
        hist[c * 3 + 2] = x;
    }
    if constexpr (Checkpoint) {
        checkpoint[c * 3] = v1;
        checkpoint[c * 3 + 1] = v2;
        checkpoint[c * 3 + 2] = x;
    }
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[row * channels + c] = y;
}

#if !defined(__HIPCC__)
// Launched after every convolution row has read its prefix from the old history.
__global__ void gdn_store_conv_history(float* history, const float* qkv, int channels, int rows) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int base = 3 * channel;
    for (int i = 0; i < 3; ++i) {
        const int row = rows - 3 + i;
        history[base + i] = row < 0 ? history[base + row + 3] : qkv[row * channels + channel];
    }
}

#endif

__global__ void __launch_bounds__(256) gdn_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                     const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                     const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                     float* __restrict__ beta, int n, int h_v) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = *reinterpret_cast<const float4*>(x + j * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + j * 8 + 4);
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc); acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc); acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc); acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc); acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane != 0) return;
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-acc));
    } else {
        const float v = acc + dt[r];
        const float sp = v > 20.0f ? v : log1pf(__expf(v));
        gate[r] = sp * ssm_a[r];
    }
}

}  // namespace

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_kernel<><<<(unsigned) (channels / S), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, qk_heads, eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_conv_l2: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
    gdn_ab_kernel<<<(unsigned) ((2 * h_v + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                     beta, n_embd, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_ab: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

namespace {
template <bool SILU>
void step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    gdn_step_norm_kernel<SILU><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, q, k, v, gate, beta,
                                                                                         z, gamma, eps, y, h_k, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_step_norm: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream) {
    step_norm<false>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream) {
    step_norm<true>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

}  // namespace strata::kernels

#if !defined(__HIPCC__)
namespace strata::gigachat4 {

cudaError_t recurrent_step_cuda(float* state, const float* q, const float* k, const float* v,
                               const float* log_decay, const float* beta, const float* z,
                               const float* rms_weight, float* output, float epsilon,
                               cudaStream_t stream, float* checkpoint) {
    if (!(epsilon > 0.0f)) return cudaErrorInvalidValue;
    constexpr int key_heads = 16;
    constexpr int value_heads = 32;
    const dim3 threads(kernels::S, kernels::RG);
    if (checkpoint) {
        kernels::gdn_step_norm_kernel<false, true, true><<<value_heads, threads, 0, stream>>>(
            state, q, k, v, log_decay, beta, z, rms_weight, epsilon, output, key_heads, value_heads, checkpoint);
    } else {
        kernels::gdn_step_norm_kernel<false, true><<<value_heads, threads, 0, stream>>>(
            state, q, k, v, log_decay, beta, z, rms_weight, epsilon, output, key_heads, value_heads);
    }
    return cudaGetLastError();
}

cudaError_t recurrent_conv_cuda(float* history, const float* qkv, const float* weights, float* output,
                               cudaStream_t stream, float* checkpoint) {
    constexpr int key_query_heads = 32;
    constexpr int channels = 8192;
    const int blocks = channels / kernels::S;
    if (checkpoint) {
        kernels::gdn_conv_l2_kernel<true><<<blocks, kernels::S, 0, stream>>>(
            history, qkv, weights, output, key_query_heads, 1e-6f, checkpoint);
    } else {
        kernels::gdn_conv_l2_kernel<><<<blocks, kernels::S, 0, stream>>>(
            history, qkv, weights, output, key_query_heads, 1e-6f);
    }
    return cudaGetLastError();
}


cudaError_t recurrent_batch_cuda(float* history, float* state, const float* qkv, const float* conv_weights,
                                 float* conv, const float* log_decay, const float* beta, const float* z,
                                 const float* rms_weight, float* output, float epsilon, int rows,
                                 cudaStream_t stream) {
    if (!(epsilon > 0.0f) || rows < 2 || rows > recurrent_batch_rows) return cudaErrorInvalidValue;
    constexpr int key_heads = 16;
    constexpr int value_heads = 32;
    constexpr int key_width = key_heads * kernels::S;
    constexpr int channels = 2 * key_width + value_heads * kernels::S;
    const dim3 grid(channels / kernels::S, rows);
    kernels::gdn_conv_l2_kernel<false, true><<<grid, kernels::S, 0, stream>>>(
        history, qkv, conv_weights, conv, 2 * key_heads, 1e-6f, nullptr, channels);
    if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
    const dim3 threads(kernels::S, kernels::RG);
    kernels::gdn_step_norm_kernel<false, true, false, true><<<value_heads, threads, 0, stream>>>(
        state, conv, conv + key_width, conv + 2 * key_width, log_decay, beta,
        z, rms_weight, epsilon, output, key_heads, value_heads, nullptr, rows);
    if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
    kernels::gdn_store_conv_history<<<channels / 256, 256, 0, stream>>>(history, qkv, channels, rows);
    return cudaGetLastError();
}

}  // namespace strata::gigachat4
#endif
