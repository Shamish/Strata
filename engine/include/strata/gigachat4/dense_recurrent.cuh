#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

inline constexpr int hidden_width = 2560;
inline constexpr int max_prefill_rows = 256;
inline constexpr int default_prefill_rows = 128;
inline constexpr int max_mtp_drafts = 3;

// Recurrent attention with persistent convolution and DeltaNet state.
// The input has already passed its gated norm.
class RecurrentAttention {
public:
    RecurrentAttention(const GgufFile& file, int layer, cudaStream_t stream);
    RecurrentAttention(const GgufFile& file, int layer, cudaStream_t stream, int batch_rows);
    ~RecurrentAttention();
    void step(const float* input, float* output, int rows = 1, bool capture = false);
    void enable_checkpoints();
    void reset();
    void restore_after(int rows);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Single-sequence recurrent block with the dense feed-forward used in block 0.
// State starts at zero and is carried between step() calls. The stream must
// outlive the block. Calls and buffers belong to that stream's CUDA device.
// The caller validates the mapped GGUF with load_layout() before construction.
class DenseRecurrentBlock {
public:
    DenseRecurrentBlock(const GgufFile& file, cudaStream_t stream);
    DenseRecurrentBlock(const GgufFile& file, cudaStream_t stream, int batch_rows);
    ~DenseRecurrentBlock();
    void step(const float* input, float* output, int rows = 1, bool capture = false);
    void enable_checkpoints();
    void reset();
    void restore_after(int rows);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
