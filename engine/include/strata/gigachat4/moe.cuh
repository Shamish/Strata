#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

// Routed and shared FFN for a single token or a prompt batch. The input is already normalized.
// Routing, expert selection and the weighted reduction stay on the GPU.
class MoeFeedForward {
public:
    MoeFeedForward(const GgufFile& file, int layer, cudaStream_t stream);
    ~MoeFeedForward();
    void step(const float* input, float* output, int rows = 1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
