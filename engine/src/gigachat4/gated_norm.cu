#include "strata/gigachat4/gated_norm.cuh"

#include <algorithm>

namespace strata::gigachat4 {
namespace {

constexpr int threads = 256;
constexpr int gate_rank = 16;
constexpr int warp_size = 32;
constexpr int components = 4;
constexpr int cols_per_block = threads / components;

__device__ float warp_sum(float x) {
    for (int stride = warp_size / 2; stride > 0; stride /= 2) {
        x += __shfl_down_sync(0xffffffff, x, stride);
    }
    return x;
}

// Moving the row's RMS multiplier across the linear up projection lets each
// rank use its own SM. Rank zero also computes the shared RMS multiplier.
__global__ void rms_and_up(const float* input, const float* scale, const float* up,
                           float* scratch, int width, float epsilon) {
    __shared__ float up_sums[threads / warp_size], rms_sums[threads / warp_size];
    const int rank = blockIdx.x;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float* row = input + static_cast<size_t>(blockIdx.y) * width;
    const float* weights = up + rank * width;
    float squares = 0.0f, dot = 0.0f;
    for (int col = threadIdx.x; col < width; col += threads) {
        const float value = row[col];
        dot = fmaf(value * scale[col], weights[col], dot);
        if (rank == 0) squares = fmaf(value, value, squares);
    }
    dot = warp_sum(dot);
    if (rank == 0) squares = warp_sum(squares);
    if (lane == 0) {
        up_sums[warp] = dot;
        if (rank == 0) rms_sums[warp] = squares;
    }
    __syncthreads();
    if (warp != 0) return;

    const int warps = threads / warp_size;
    dot = warp_sum(lane < warps ? up_sums[lane] : 0.0f);
    if (rank == 0) squares = warp_sum(lane < warps ? rms_sums[lane] : 0.0f);
    if (lane == 0) {
        float* state = scratch + static_cast<size_t>(blockIdx.y) * gated_norm_scratch_floats_per_row;
        state[rank] = dot;
        if (rank == 0) state[gate_rank] = rsqrtf(squares / width + epsilon);
    }
}

__global__ void gate_down(const float* input, const float* scale, const float* down,
                          const float* scratch, float* output, int width) {
    __shared__ float gate[gate_rank];
    const float* state = scratch + static_cast<size_t>(blockIdx.y) * gated_norm_scratch_floats_per_row;
    const float rms = state[gate_rank];
    const int tid = threadIdx.x;
    if (tid < gate_rank) {
        const float u = state[tid] * rms;
        gate[tid] = u / (1.0f + expf(-u));
    }
    __syncthreads();

    const int col = blockIdx.x * cols_per_block + tid / components;
    if (col >= width) return;
    const int group_lane = tid % components;
    const float4 weight = reinterpret_cast<const float4*>(down + col * gate_rank)[group_lane];
    const int k = group_lane * components;
    float dot = weight.x * gate[k];
    dot = fmaf(weight.y, gate[k + 1], dot);
    dot = fmaf(weight.z, gate[k + 2], dot);
    dot = fmaf(weight.w, gate[k + 3], dot);
    // Supported widths are a multiple of cols_per_block, so all lanes take the shuffle.
    for (int stride = components / 2; stride > 0; stride /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, stride, components);
    }
    if (group_lane == 0) {
        const auto i = static_cast<size_t>(blockIdx.y) * width + col;
        output[i] = 2.0f * input[i] * rms * scale[col] / (1.0f + expf(-dot));
    }
}

}  // namespace

cudaError_t gated_norm_cuda(const float* input, const float* scale, const float* up,
                           const float* down, float* output, float* scratch, int width, int rows,
                           float epsilon, cudaStream_t stream) {
    if ((width != 512 && width != 1536 && width != 2560) || rows <= 0 || !(epsilon > 0.0f))
        return cudaErrorInvalidValue;
    constexpr int max_rows_per_launch = 65535;  // CUDA grid.y limit.
    for (int first = 0; first < rows;) {
        const int count = std::min(max_rows_per_launch, rows - first);
        const auto row_offset = static_cast<size_t>(first) * width;
        auto* chunk_scratch = scratch + static_cast<size_t>(first) * gated_norm_scratch_floats_per_row;
        rms_and_up<<<dim3(gate_rank, count), threads, 0, stream>>>(
            input + row_offset, scale, up, chunk_scratch, width, epsilon);
        if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
        gate_down<<<dim3(width / cols_per_block, count), threads, 0, stream>>>(
            input + row_offset, scale, down, chunk_scratch, output + row_offset, width);
        if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
        first += count;
    }
    return cudaSuccess;
}

}  // namespace strata::gigachat4
