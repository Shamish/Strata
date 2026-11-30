#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

class SparseMlaWorkspace;

// Projection, YaRN, latent KV update, sparse attention, and output gate of
// a single sparse attention layer. The input has already passed its gated norm.
// This cache starts empty and advances by the number of input rows.
class SparseAttention {
public:
    SparseAttention(const GgufFile& file, int layer, int context, cudaStream_t stream);
    SparseAttention(const GgufFile& file, int layer, int context, cudaStream_t stream, int batch_rows);
    ~SparseAttention();

    // Workspace and activations belong to the same CUDA device and stream.
    // With a null output only the KV/index cache is populated.
    void step(SparseMlaWorkspace& workspace, const float* input, float* output, int rows = 1);
    void rewind(int position);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
