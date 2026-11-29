#pragma once

#include <cuda_runtime_api.h>
#include <memory>
#include <span>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

// All 32 trunk layers on one GPU, one sequence. The GGUF mapping and stream
// must outlive the session. prefill() and decode() preserve recurrent and KV state.
class CudaSession {
public:
    CudaSession(const GgufFile& file, int context, cudaStream_t stream);
    ~CudaSession();

    void prefill(std::span<const int> tokens);
    void decode(int token);
    void copy_logits(std::span<float> output) const;
    int greedy_token() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
