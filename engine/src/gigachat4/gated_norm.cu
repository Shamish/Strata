#include "strata/gigachat4/gated_norm.cuh"

namespace strata::gigachat4 {
namespace {

constexpr int threads = 256;
constexpr int gate_rank = 16;

__global__ void gated_norm(const float* input, const float* scale, const float* up,
                           const float* down, float* output, int width, float epsilon) {
    extern __shared__ float normalized[];
    __shared__ float reduction[threads];
    __shared__ float gate[gate_rank];

    const int lane = threadIdx.x;
    const auto row = static_cast<size_t>(blockIdx.x) * width;
    float squares = 0.0f;
    for (int col = lane; col < width; col += threads) {
        const float x = input[row + col];
        squares = fmaf(x, x, squares);
    }
    reduction[lane] = squares;
    __syncthreads();

    for (int step = threads / 2; step > 0; step /= 2) {
        if (lane < step) reduction[lane] += reduction[lane + step];
        __syncthreads();
    }

    const float rms = rsqrtf(reduction[0] / width + epsilon);
    for (int col = lane; col < width; col += threads) {
        normalized[col] = input[row + col] * rms * scale[col];
    }
    __syncthreads();

    const int rank = lane / gate_rank;
    const int group_lane = lane % gate_rank;
    float value = 0.0f;
    for (int col = group_lane; col < width; col += gate_rank) {
        value = fmaf(up[rank * width + col], normalized[col], value);
    }
    for (int step = gate_rank / 2; step > 0; step /= 2) {
        value += __shfl_down_sync(0xffffffff, value, step, gate_rank);
    }
    if (group_lane == 0) gate[rank] = value / (1.0f + expf(-value));
    __syncthreads();

    for (int col = lane; col < width; col += threads) {
        float projected = 0.0f;
        for (int k = 0; k < gate_rank; ++k) {
            projected = fmaf(down[col * gate_rank + k], gate[k], projected);
        }
        output[row + col] = 2.0f * normalized[col] / (1.0f + expf(-projected));
    }
}

}  // namespace

cudaError_t gated_norm_cuda(const float* input, const float* scale, const float* up,
                           const float* down, float* output, int width, int rows,
                           float epsilon, cudaStream_t stream) {
    if ((width != 512 && width != 1536 && width != 2560) || rows <= 0 || !(epsilon > 0.0f)) {
        return cudaErrorInvalidValue;
    }
    gated_norm<<<rows, threads, width * sizeof(float), stream>>>(
        input, scale, up, down, output, width, epsilon);
    return cudaGetLastError();
}

}  // namespace strata::gigachat4
