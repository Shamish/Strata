#pragma once

#include "strata/gigachat4/dense_recurrent.cuh"

#include <cuda_runtime_api.h>
#include <array>
#include <memory>
#include <span>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

struct SpeculativeBatch {
    std::array<int, 4> tokens{};
    int accepted = 0;
    int proposed = 0;
    int next = 0;
};

// All 32 trunk layers on one GPU, one sequence. The GGUF mapping and stream
// must outlive the session. prefill() and decode() preserve recurrent and KV state.
class CudaSession {
public:
    CudaSession(const GgufFile& file, int context, cudaStream_t stream, bool mtp = false, int batch = default_prefill_rows);
    ~CudaSession();

    void prefill(std::span<const int> tokens);
    // Append context without producing logits. Finish with prefill() before generation.
    void prefill_context(std::span<const int> tokens);
    void decode(int token);
    void reset();
    void copy_logits(std::span<float> output) const;
    int greedy_token() const;
    // first is the last verified greedy prediction; the remaining tokens are
    // draft candidates. Only the verified prefix is kept in the session.
    SpeculativeBatch speculate(int first, int max_tokens);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
