#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

inline constexpr int hidden_width = 2560;

// Single-sequence recurrent block with the dense feed-forward used in block 0.
// State starts at zero and is carried between step() calls. The stream must
// outlive the block. Calls and buffers belong to that stream's CUDA device.
// The caller validates the mapped GGUF with load_layout() before construction.
class DenseRecurrentBlock {
public:
    DenseRecurrentBlock(const GgufFile& file, cudaStream_t stream);
    ~DenseRecurrentBlock();
    void step(const float* input, float* output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
