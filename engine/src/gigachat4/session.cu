#include "strata/gigachat4/session.cuh"

#include "device_weights.cuh"
#include "strata/gigachat4/dense_recurrent.cuh"
#include "strata/gigachat4/model.hpp"
#include "strata/gigachat4/moe.cuh"
#include "strata/gigachat4/mtp.cuh"
#include "strata/gigachat4/sparse_mla.cuh"
#include "strata/gigachat4/sparse_projection.cuh"
#include "strata/kernels/iq_kernels.hpp"

namespace strata::gigachat4 {
namespace {

using detail::Buffer;
using detail::Norm;
using detail::Weight;
using detail::check;

constexpr int threads = 256;

struct BestToken {
    float score;
    int id;
};

__device__ BestToken better(BestToken a, BestToken b) {
    return (a.score > b.score || (a.score == b.score && a.id < b.id)) ? a : b;
}

__device__ BestToken reduce_best(BestToken value) {
    __shared__ BestToken values[threads];
    const int lane = threadIdx.x;
    values[lane] = value;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride /= 2) {
        if (lane < stride) values[lane] = better(values[lane], values[lane + stride]);
        __syncthreads();
    }
    return values[0];
}

__global__ void best_blocks(const float* logits, int n, BestToken* blocks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const BestToken best = reduce_best({i < n ? logits[row * n + i] : -INFINITY, i});
    if (threadIdx.x == 0) blocks[row * gridDim.x + blockIdx.x] = best;
}

__global__ void best_final(const BestToken* blocks, int n, int32_t* token) {
    blocks += blockIdx.x * n;
    BestToken best{-INFINITY, INT32_MAX};
    for (int i = threadIdx.x; i < n; i += threads) best = better(best, blocks[i]);
    best = reduce_best(best);
    if (threadIdx.x == 0) token[blockIdx.x] = best.id;
}

__global__ void write_candidate(int32_t* dst, int first) { *dst = first; }

struct TokenChunk { int32_t ids[max_prefill_rows]; };

__global__ void write_tokens(int32_t* output, TokenChunk input, int rows) {
    if (threadIdx.x < rows) output[threadIdx.x] = input.ids[threadIdx.x];
}

__global__ void softcap(float* logits, int count, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) logits[i] = limit * tanhf(logits[i] / limit);
}

float read_logit_limit(const GgufFile& f) {
    const auto* v = f.get("gigachat4.final_logit_softcapping");
    if (!v || v->type != MetaType::F32 || !std::isfinite(v->f) || v->f <= 0.0)
        throw std::runtime_error("Invalid GigaChat4 logit softcap");
    return v->f;
}

struct RoutedBlock {
    std::string prefix;
    Norm attn_norm, attn_post, ffn_norm, ffn_post;
    MoeFeedForward moe;
    std::unique_ptr<RecurrentAttention> recurrent;
    std::unique_ptr<SparseAttention> sparse;

    RoutedBlock(const GgufFile& f, int layer, LayerKind kind, int ctx, cudaStream_t stream, int batch_rows)
        : prefix("blk." + std::to_string(layer) + "."),
          attn_norm(f, prefix + "attn_norm", batch_rows), attn_post(f, prefix + "post_attention_norm", batch_rows),
          ffn_norm(f, prefix + "ffn_norm", batch_rows), ffn_post(f, prefix + "post_ffw_norm", batch_rows), moe(f, layer) {
        switch (kind) {
        case LayerKind::recurrent: recurrent = std::make_unique<RecurrentAttention>(f, layer, stream, batch_rows); break;
        case LayerKind::sparse: sparse = std::make_unique<SparseAttention>(f, layer, ctx, stream, batch_rows); break;
        default: throw std::runtime_error("Unexpected GigaChat4 trunk layer kind");
        }
    }

    void step(SparseMlaWorkspace& workspace, MoeWorkspace& moe_workspace, float* row, float* a, float* b, float eps,
              cudaStream_t stream, int rows, bool capture) {
        const int n = rows * hidden_width;
        const auto add = [&](const float* x) {
            detail::residual_add<<<(n + threads - 1) / threads, threads, 0, stream>>>(row, x, row, n);
            check(cudaGetLastError());
        };
        attn_norm.apply(row, a, eps, stream, rows);
        if (recurrent) recurrent->step(a, b, rows, capture);
        else sparse->step(workspace, a, b, rows);
        attn_post.apply(b, a, eps, stream, rows);
        add(a);
        ffn_norm.apply(row, a, eps, stream, rows);
        moe.step(moe_workspace, a, b, rows);
        ffn_post.apply(b, a, eps, stream, rows);
        add(a);
    }
};

constexpr int speculative_rows = max_mtp_drafts + 1;

struct MtpState {
    MtpDraft draft;
    Buffer previous;
    Buffer draft_hidden{hidden_width * sizeof(float)};
    Buffer draft_logits;
    Buffer candidates{2 * speculative_rows * sizeof(int32_t)};

    MtpState(const GgufFile& f, int context, int vocabulary, cudaStream_t stream,
             const Weight& trunk_embedding, const Weight& trunk_head, int batch_rows)
        : draft(f, context, stream, trunk_embedding, trunk_head, batch_rows),
          previous((batch_rows + 1) * hidden_width * sizeof(float)), draft_logits(vocabulary * sizeof(float)) {
        check(cudaMemsetAsync(previous.data(), 0, hidden_width * sizeof(float), stream));
    }
};

}  // namespace

struct CudaSession::Impl {
    ModelLayout layout;
    int capacity, prefill_batch, position = 0;
    const int batch_rows;
    cudaStream_t stream;
    float eps, limit;
    SparseMlaWorkspace workspace;
    MoeWorkspace moe_workspace;
    DenseRecurrentBlock first;
    std::vector<std::unique_ptr<RoutedBlock>> layers;
    Norm output_norm;
    Weight embedding;
    std::unique_ptr<Weight> output;
    Buffer token{batch_rows * sizeof(int32_t)}, row{batch_rows * hidden_width * sizeof(float)},
        a{batch_rows * hidden_width * sizeof(float)}, b{batch_rows * hidden_width * sizeof(float)};
    Buffer quantized;
    std::unique_ptr<MtpState> mtp;
    Buffer logits, winners, selected;
    bool logits_available = false;

    Impl(const GgufFile& f, int ctx, cudaStream_t s, bool enable_mtp, int batch)
        : layout(load_layout(f)), capacity(ctx), prefill_batch(detail::validated_batch_rows(batch)),
          batch_rows(std::max(prefill_batch, enable_mtp ? speculative_rows : 1)),
          stream(s), eps(detail::epsilon(f)), limit(read_logit_limit(f)),
          workspace(ctx, s, batch_rows), moe_workspace(s, batch_rows),
          first(f, s, batch_rows), output_norm(f, "output_norm", batch_rows), embedding(f, "token_embd.weight"),
          quantized(kernels::native_q8_1_bytes(hidden_width, enable_mtp ? speculative_rows : 1)),
          logits(layout.vocabulary * (enable_mtp ? speculative_rows : 1) * sizeof(float)),
          winners(((layout.vocabulary + threads - 1) / threads) * (enable_mtp ? speculative_rows : 1) * sizeof(BestToken)),
          selected((enable_mtp ? speculative_rows : 1) * sizeof(int32_t)) {
        if (!stream)
            throw std::runtime_error("Invalid GigaChat4 stream or prefill batch");
        if (!kernels::embed_type_supported(embedding.type))
            throw std::runtime_error("Unsupported GigaChat4 embedding type");
        if (const auto* tensor = f.find("output.weight")) output = std::make_unique<Weight>(f, *tensor);
        for (size_t i = 1; i + 1 < layout.layers.size(); ++i) {
            layers.push_back(std::make_unique<RoutedBlock>(f, i, layout.layers[i], ctx, stream, batch_rows));
        }
        if (enable_mtp) {
            mtp = std::make_unique<MtpState>(f, ctx, layout.vocabulary, stream, embedding, output ? *output : embedding, batch_rows);
            first.enable_checkpoints();
            for (auto& layer : layers) {
                if (layer->recurrent) layer->recurrent->enable_checkpoints();
            }
        }
    }

    void forward(std::span<const int> ids, bool capture) {
        const int rows = ids.size();
        TokenChunk chunk{};
        std::copy(ids.begin(), ids.end(), chunk.ids);
        write_tokens<<<1, max_prefill_rows, 0, stream>>>(token.as<int32_t>(), chunk, rows);
        check(cudaGetLastError());
        forward_device(token.as<int32_t>(), rows, capture);
    }

    void forward_device(const int32_t* ids, int rows, bool capture) {
        kernels::iq_embed_rows(embedding.type, embedding.storage.data(), embedding.bytes / layout.vocabulary,
                               ids, rows, hidden_width, row.floats(), stream);
        first.step(row.floats(), row.floats(), rows, capture);
        for (const auto& layer : layers)
            layer->step(workspace, moe_workspace, row.floats(), a.floats(), b.floats(), eps, stream, rows, capture);
        position += rows;
    }

    void project_logits(const float* hidden, int rows) {
        kernels::native_quantize_q8_1(hidden, quantized.data(), hidden_width, rows, stream);
        const auto& head = output ? *output : embedding;
        head.project(quantized.data(), logits.floats(), stream, rows);
        const int n = layout.vocabulary * rows;
        softcap<<<(n + threads - 1) / threads, threads, 0, stream>>>(logits.floats(), n, limit);
        check(cudaGetLastError());
    }

    void pick(const float* scores, int32_t* ids, int rows) const {
        const int n = layout.vocabulary;
        const int blocks = (n + threads - 1) / threads;
        best_blocks<<<dim3(blocks, rows), threads, 0, stream>>>(scores, n, winners.as<BestToken>());
        check(cudaGetLastError());
        best_final<<<rows, threads, 0, stream>>>(winners.as<BestToken>(), blocks, ids);
        check(cudaGetLastError());
    }

    void remember(int rows) {
        auto* previous = mtp->previous.floats();
        check(cudaMemcpyAsync(previous, previous + rows * hidden_width, hidden_width * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream));
    }

    void step(std::span<const int> ids, bool with_logits) {
        const int rows = ids.size();
        forward(ids, false);
        if (mtp) {
            auto* previous = mtp->previous.floats();
            output_norm.apply(row.floats(), previous + hidden_width, eps, stream, rows);
            mtp->draft.step(workspace, token.as<int32_t>(), previous, nullptr, nullptr, rows);
            remember(rows);
            if (with_logits) project_logits(previous, 1);
        } else if (with_logits) {
            output_norm.apply(row.floats() + (rows - 1) * hidden_width, a.floats(), eps, stream);
            project_logits(a.floats(), 1);
        }
        logits_available = with_logits;
    }

    void restore_after(int start, int accepted) {
        const int committed = start + accepted;
        first.restore_after(accepted);
        for (auto& layer : layers) {
            if (layer->recurrent) layer->recurrent->restore_after(accepted);
            else layer->sparse->rewind(committed);
        }
        position = committed;
    }

    SpeculativeBatch speculate(int first, int max_tokens) {
        static_assert(speculative_rows == SpeculativeBatch{}.tokens.size());
        if (!mtp || !logits_available || first < 0 || uint64_t(first) >= layout.vocabulary ||
            max_tokens < 1 || max_tokens > speculative_rows || max_tokens > capacity - position)
            throw std::runtime_error("Invalid GigaChat4 speculative input");
        SpeculativeBatch result;
        result.tokens[0] = first;
        if (max_tokens == 1) {
            step(std::span<const int>(result.tokens.data(), 1), true);
            result.accepted = 1;
            result.next = greedy();
            return result;
        }
        const int start = position;
        auto* candidate = mtp->candidates.as<int32_t>();
        const float* hidden = mtp->previous.floats();
        write_candidate<<<1, 1, 0, stream>>>(candidate, first);
        check(cudaGetLastError());
        for (int i = 0; i < max_tokens - 1; ++i) {
            mtp->draft.step(workspace, candidate + i, hidden, mtp->draft_hidden.floats(), mtp->draft_logits.floats(), 1);
            hidden = mtp->draft_hidden.floats();
            pick(mtp->draft_logits.floats(), candidate + i + 1, 1);
        }
        forward_device(candidate, max_tokens, true);
        auto* previous = mtp->previous.floats();
        output_norm.apply(row.floats(), previous + hidden_width, eps, stream, max_tokens);
        project_logits(previous + hidden_width, max_tokens);
        pick(logits.floats(), candidate + max_tokens, max_tokens);

        std::array<int32_t, 2 * speculative_rows> predictions{};
        check(cudaMemcpyAsync(predictions.data(), candidate, 2 * max_tokens * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        std::copy_n(predictions.begin(), max_tokens, result.tokens.begin());
        const auto* verified = predictions.data() + max_tokens;

        int accepted = 1;
        while (accepted < max_tokens && result.tokens[accepted] == verified[accepted - 1]) ++accepted;
        if (accepted < max_tokens) restore_after(start, accepted);
        result.accepted = accepted;
        result.proposed = max_tokens - 1;
        result.next = verified[accepted - 1];

        // The first draft KV entry used the last true target row. Later
        // accepted tokens need their draft KV refreshed from verified rows.
        mtp->draft.rewind(start + 1);
        if (accepted > 1)
            mtp->draft.step(workspace, candidate + 1, previous + hidden_width, nullptr, nullptr, accepted - 1);
        remember(accepted);
        if (accepted > 1) {
            const size_t vocab = layout.vocabulary;
            check(cudaMemcpyAsync(logits.data(), logits.floats() + (accepted - 1) * vocab,
                                  vocab * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        logits_available = true;
        return result;
    }

    int greedy() const {
        if (!logits_available) throw std::runtime_error("GigaChat4 logits are unavailable");
        pick(logits.floats(), selected.as<int32_t>(), 1);
        int32_t id;
        check(cudaMemcpyAsync(&id, selected.data(), sizeof(id), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return id;
    }

    void reset() {
        first.reset();
        for (auto& layer : layers) {
            if (layer->recurrent) layer->recurrent->reset();
            else layer->sparse->rewind(0);
        }
        if (mtp) {
            mtp->draft.rewind(0);
            check(cudaMemsetAsync(mtp->previous.data(), 0, hidden_width * sizeof(float), stream));
        }
        position = 0;
        logits_available = false;
    }

    void prefill(std::span<const int> ids, bool with_logits) {
        if (ids.empty() || ids.size() > static_cast<size_t>(capacity - position))
            throw std::runtime_error("GigaChat4 input exceeds the available context or is empty");
        for (int id : ids) {
            if (id < 0 || uint64_t(id) >= layout.vocabulary) throw std::runtime_error("GigaChat4 token ID out of range");
        }
        for (size_t i = 0; i < ids.size(); i += prefill_batch) {
            const auto count = std::min<size_t>(prefill_batch, ids.size() - i);
            step(ids.subspan(i, count), with_logits && i + count == ids.size());
        }
    }
};

CudaSession::CudaSession(const GgufFile& f, int ctx, cudaStream_t s, bool mtp, int batch)
    : impl_(std::make_unique<Impl>(f, ctx, s, mtp, batch)) {}
CudaSession::~CudaSession() = default;

void CudaSession::prefill(std::span<const int> tokens) { impl_->prefill(tokens, true); }
void CudaSession::prefill_context(std::span<const int> tokens) { impl_->prefill(tokens, false); }
void CudaSession::reset() { impl_->reset(); }
void CudaSession::decode(int token) { prefill({&token, 1}); }

int CudaSession::greedy_token() const { return impl_->greedy(); }

SpeculativeBatch CudaSession::speculate(int first, int max_tokens) { return impl_->speculate(first, max_tokens); }

void CudaSession::copy_logits(std::span<float> output) const {
    if (!impl_->logits_available || output.size() != impl_->layout.vocabulary)
        throw std::runtime_error("GigaChat4 logits are unavailable or output buffer has the wrong size");
    check(cudaMemcpyAsync(output.data(), impl_->logits.data(), output.size_bytes(), cudaMemcpyDeviceToHost, impl_->stream));
    check(cudaStreamSynchronize(impl_->stream));
}

}  // namespace strata::gigachat4
