#pragma once

#include <cuda_runtime_api.h>

namespace strata::gigachat4 {

// Rows and weights are device pointers. Input and output may be the same buffer.
// Projection weights follow the GGUF row layout: [16, width] and [width, 16].
cudaError_t gated_norm_cuda(const float* input, const float* scale, const float* up,
                           const float* down, float* output, int width, int rows,
                           float epsilon, cudaStream_t stream);

}  // namespace strata::gigachat4
