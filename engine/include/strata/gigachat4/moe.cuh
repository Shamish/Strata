#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

// Single-token routed and shared FFN. The input is already normalized.
// Routing, expert selection and the weighted reduction stay on the GPU.
class MoeFeedForward {
public:
    MoeFeedForward(const GgufFile& file, int layer, cudaStream_t stream);
    ~MoeFeedForward();
    void step(const float* input, float* output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
