#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

// Reused by consecutive MoE layers on one CUDA stream.
class MoeWorkspace {
public:
    explicit MoeWorkspace(cudaStream_t stream);
    MoeWorkspace(cudaStream_t stream, int batch_rows);
    ~MoeWorkspace();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend class MoeFeedForward;
};

// Routed and shared FFN for a single token or a prompt batch. The input is already normalized.
// Routing, expert selection and the weighted reduction stay on the GPU.
class MoeFeedForward {
public:
    MoeFeedForward(const GgufFile& file, int layer);
    ~MoeFeedForward();
    void step(MoeWorkspace& workspace, const float* input, float* output, int rows = 1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
