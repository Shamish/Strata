#include "strata/gigachat4/mtp.cuh"

#include "device_weights.cuh"
#include "strata/gigachat4/sparse_projection.cuh"
#include "strata/kernels/iq_kernels.hpp"

namespace strata::gigachat4 {
namespace {

using detail::Buffer;
using detail::Norm;
using detail::Weight;
using detail::check;

constexpr int threads = 256;
constexpr int draft_layer = 32;
constexpr int merged_width = 2 * hidden_width;

const TensorInfo& draft_weight(const GgufFile& f, const char* primary, const char* secondary) {
    if (const auto* t = f.find(primary)) return *t;
    return detail::tensor(f, secondary);
}

struct DraftWeights {
    std::unique_ptr<Weight> owned_embedding, owned_head;
    const Weight* embedding;
    const Weight* head;

    DraftWeights(const GgufFile& f, const Weight* trunk_embedding, const Weight* trunk_head) {
        const auto* separate_embedding = f.find("blk.32.nextn.embed_tokens.weight");
        const auto& embedding_tensor = separate_embedding ? *separate_embedding : detail::tensor(f, "token_embd.weight");
        if (separate_embedding || !trunk_embedding) {
            owned_embedding = std::make_unique<Weight>(f, embedding_tensor);
        }
        embedding = owned_embedding ? owned_embedding.get() : trunk_embedding;

        const auto* separate_head = f.find("blk.32.nextn.shared_head_head.weight");
        const auto& head_tensor = separate_head ? *separate_head : draft_weight(f, "output.weight", "token_embd.weight");
        if (&head_tensor == &embedding_tensor) {
            head = embedding;
        } else if (!separate_head && trunk_head) {
            head = trunk_head;
        } else {
            owned_head = std::make_unique<Weight>(f, head_tensor);
            head = owned_head.get();
        }
    }
};

__global__ void concat(const float* left, const float* right, float* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = i / hidden_width;
    const int col = i % hidden_width;
    dst[row * merged_width + col] = left[i];
    dst[row * merged_width + hidden_width + col] = right[i];
}

__global__ void softcap(float* logits, int count, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) logits[i] = limit * tanhf(logits[i] / limit);
}

float read_limit(const GgufFile& f) {
    const auto* v = f.get("gigachat4.final_logit_softcapping");
    if (!v || v->type != MetaType::F32 || !std::isfinite(v->f) || v->f <= 0)
        throw std::runtime_error("Invalid GigaChat4 draft logit softcap");
    return v->f;
}

}  // namespace

struct MtpDraft::Impl {
    cudaStream_t stream;
    const int batch_rows;
    float eps, limit;
    DraftWeights weights;
    Weight merge;
    Norm embedding_norm, hidden_norm, before_attn, after_attn, before_ffn, after_ffn, head_norm;
    SparseAttention attention;
    detail::DenseFeedForward ffn;
    Buffer e{hidden_width * batch_rows * sizeof(float)}, h{hidden_width * batch_rows * sizeof(float)},
        fused{merged_width * batch_rows * sizeof(float)}, residual{hidden_width * batch_rows * sizeof(float)},
        norm{hidden_width * batch_rows * sizeof(float)}, activation{hidden_width * batch_rows * sizeof(float)};
    Buffer quantized{kernels::native_q8_1_bytes(merged_width) * batch_rows};

    Impl(const GgufFile& f, int context, cudaStream_t s, const Weight* trunk_embedding, const Weight* trunk_head, int rows)
        : stream(s), batch_rows(detail::validated_batch_rows(rows)), eps(detail::epsilon(f)), limit(read_limit(f)), weights(f, trunk_embedding, trunk_head),
          merge(f, "blk.32.nextn.eh_proj.weight"),
          embedding_norm(f, "blk.32.nextn.enorm", batch_rows), hidden_norm(f, "blk.32.nextn.hnorm", batch_rows),
          before_attn(f, "blk.32.attn_norm", batch_rows), after_attn(f, "blk.32.post_attention_norm", batch_rows),
          before_ffn(f, "blk.32.ffn_norm", batch_rows), after_ffn(f, "blk.32.post_ffw_norm", batch_rows),
          head_norm(f, f.find("blk.32.nextn.shared_head_norm.weight")
                           ? "blk.32.nextn.shared_head_norm" : "output_norm", batch_rows),
          attention(f, draft_layer, context, s, batch_rows), ffn(f, draft_layer, s, batch_rows) {
        if (!stream || !kernels::embed_type_supported(weights.embedding->type))
            throw std::runtime_error("Unsupported GigaChat4 draft stream or embedding");
    }

    void step(SparseMlaWorkspace& workspace, const int32_t* tokens, const float* previous,
              float* hidden, float* logits, int rows) {
        if (!tokens || !previous || rows <= 0 || rows > batch_rows)
            throw std::runtime_error("Invalid GigaChat4 MTP inputs");
        const int n = hidden_width * rows;
        const int blocks = (n + threads - 1) / threads;
        const auto& embedding = *weights.embedding;
        kernels::iq_embed_rows(embedding.type, embedding.storage.data(), embedding.bytes / embedding.rows,
                               tokens, rows, hidden_width, e.floats(), stream);
        embedding_norm.apply(e.floats(), e.floats(), eps, stream, rows);
        hidden_norm.apply(previous, h.floats(), eps, stream, rows);
        concat<<<blocks, threads, 0, stream>>>(e.floats(), h.floats(), fused.floats(), n);
        check(cudaGetLastError());
        kernels::native_quantize_q8_1_batch(fused.floats(), quantized.data(), merged_width, rows, stream);
        merge.project(quantized.data(), residual.floats(), stream, rows);
        before_attn.apply(residual.floats(), norm.floats(), eps, stream, rows);
        const bool kv_only = !hidden && !logits;
        attention.step(workspace, norm.floats(), kv_only ? nullptr : activation.floats(), rows);
        // For a KV-only catch-up pass, the rest of the draft graph is unused.
        if (kv_only) return;
        after_attn.apply(activation.floats(), norm.floats(), eps, stream, rows);
        detail::residual_add<<<blocks, threads, 0, stream>>>(residual.floats(), norm.floats(), residual.floats(), n);
        check(cudaGetLastError());

        before_ffn.apply(residual.floats(), norm.floats(), eps, stream, rows);
        ffn.step(norm.floats(), activation.floats(), rows);
        after_ffn.apply(activation.floats(), norm.floats(), eps, stream, rows);
        detail::residual_add<<<blocks, threads, 0, stream>>>(residual.floats(), norm.floats(), residual.floats(), n);
        check(cudaGetLastError());
        float* normalized = hidden ? hidden : norm.floats();
        head_norm.apply(residual.floats(), normalized, eps, stream, rows);
        if (logits) {
            kernels::native_quantize_q8_1_batch(normalized, quantized.data(), hidden_width, rows, stream);
            const auto& head = *weights.head;
            head.project(quantized.data(), logits, stream, rows);
            const int values = head.rows * rows;
            softcap<<<(values + threads - 1) / threads, threads, 0, stream>>>(logits, values, limit);
            check(cudaGetLastError());
        }
    }
};

MtpDraft::MtpDraft(const GgufFile& f, int context, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(f, context, stream, nullptr, nullptr, default_prefill_rows)) {}

MtpDraft::MtpDraft(const GgufFile& f, int context, cudaStream_t stream, const Weight& trunk_embedding,
                   const Weight& trunk_head)
    : MtpDraft(f, context, stream, trunk_embedding, trunk_head, default_prefill_rows) {}
MtpDraft::MtpDraft(const GgufFile& f, int context, cudaStream_t stream, const Weight& trunk_embedding,
                   const Weight& trunk_head, int batch_rows)
    : impl_(std::make_unique<Impl>(f, context, stream, &trunk_embedding, &trunk_head, batch_rows)) {}
MtpDraft::~MtpDraft() = default;

void MtpDraft::step(SparseMlaWorkspace& w, const int32_t* tokens, const float* previous,
                    float* hidden, float* logits, int rows) {
    impl_->step(w, tokens, previous, hidden, logits, rows);
}

void MtpDraft::rewind(int position) { impl_->attention.rewind(position); }

}  // namespace strata::gigachat4
