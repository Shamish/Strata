#pragma once

#include <cuda_runtime_api.h>

namespace strata::gigachat4 {

inline constexpr int gated_norm_scratch_floats_per_row = 17;

// Rows and weights are device pointers. Input and output may be the same buffer.
// Scratch is a disjoint device buffer sized for every row. The down projection
// must be aligned to 16 bytes. Projection weights follow the GGUF row layout: [16, width] and [width, 16].
cudaError_t gated_norm_cuda(const float* input, const float* scale, const float* up,
                           const float* down, float* output, float* scratch, int width, int rows,
                           float epsilon, cudaStream_t stream);

}  // namespace strata::gigachat4
