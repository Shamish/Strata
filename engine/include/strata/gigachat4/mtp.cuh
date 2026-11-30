#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>
#include <memory>

namespace strata { class GgufFile; }

namespace strata::gigachat4 {

class SparseMlaWorkspace;
namespace detail { struct Weight; }

// The draft layer consumes each token with the normalized hidden state of its
// predecessor. Rows and outputs are on the session device and stream.
class MtpDraft {
public:
    MtpDraft(const GgufFile& file, int context, cudaStream_t stream);
    // Trunk weights on the same device, kept alive by the session.
    MtpDraft(const GgufFile& file, int context, cudaStream_t stream,
             const detail::Weight& trunk_embedding, const detail::Weight& trunk_head);
    MtpDraft(const GgufFile& file, int context, cudaStream_t stream,
             const detail::Weight& trunk_embedding, const detail::Weight& trunk_head, int batch_rows);
    ~MtpDraft();

    // hidden and logits are optional outputs. When supplied, they receive the
    // corresponding output for every token in this batch.
    void step(SparseMlaWorkspace& workspace, const int32_t* tokens, const float* previous,
              float* hidden, float* logits, int rows);
    void rewind(int position);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
