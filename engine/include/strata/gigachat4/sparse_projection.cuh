#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

class SparseMlaWorkspace;

// Projection, YaRN, latent KV update, sparse attention, and output gate of
// a single sparse attention layer. The input has already passed its gated norm.
// This cache starts empty and advances one position per call.
class SparseAttention {
public:
    SparseAttention(const GgufFile& file, int layer, int context, cudaStream_t stream);
    ~SparseAttention();

    // Workspace and activations belong to the same CUDA device and stream.
    void step(SparseMlaWorkspace& workspace, const float* input, float* output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
