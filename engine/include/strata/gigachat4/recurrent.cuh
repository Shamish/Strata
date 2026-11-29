#pragma once

#include <cuda_runtime_api.h>

namespace strata::gigachat4 {

// One token of the 37B-A4B DeltaNet recurrence. State is [128, 32, 128] (key row,
// value head, value column); Q and K have 16 heads, V and Z have 32.
cudaError_t recurrent_step_cuda(float* state, const float* q, const float* k, const float* v,
                               const float* log_decay, const float* beta, const float* z,
                               const float* rms_weight, float* output, float epsilon,
                               cudaStream_t stream, float* checkpoint = nullptr);

// Four-tap convolution and Q/K L2 normalization for GigaChat4. Checkpoints
// store the updated history or state, using the same layout as the live buffer.
cudaError_t recurrent_conv_cuda(float* history, const float* qkv, const float* weights, float* output,
                               cudaStream_t stream, float* checkpoint = nullptr);

}  // namespace strata::gigachat4
