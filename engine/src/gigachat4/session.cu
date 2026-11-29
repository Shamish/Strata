#include "strata/gigachat4/session.cuh"

#include "device_weights.cuh"
#include "strata/gigachat4/dense_recurrent.cuh"
#include "strata/gigachat4/model.hpp"
#include "strata/gigachat4/moe.cuh"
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
    const BestToken best = reduce_best({i < n ? logits[i] : -INFINITY, i});
    if (threadIdx.x == 0) blocks[blockIdx.x] = best;
}

__global__ void best_final(const BestToken* blocks, int n, int32_t* token) {
    BestToken best{-INFINITY, INT32_MAX};
    for (int i = threadIdx.x; i < n; i += threads) best = better(best, blocks[i]);
    best = reduce_best(best);
    if (threadIdx.x == 0) *token = best.id;
}

struct TokenChunk { int32_t ids[prefill_rows]; };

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

    RoutedBlock(const GgufFile& f, int layer, LayerKind kind, int ctx, cudaStream_t stream)
        : prefix("blk." + std::to_string(layer) + "."),
          attn_norm(f, prefix + "attn_norm"), attn_post(f, prefix + "post_attention_norm"),
          ffn_norm(f, prefix + "ffn_norm"), ffn_post(f, prefix + "post_ffw_norm"), moe(f, layer, stream) {
        switch (kind) {
        case LayerKind::recurrent: recurrent = std::make_unique<RecurrentAttention>(f, layer, stream); break;
        case LayerKind::sparse: sparse = std::make_unique<SparseAttention>(f, layer, ctx, stream); break;
        default: throw std::runtime_error("Unexpected GigaChat4 trunk layer kind");
        }
    }

    void step(SparseMlaWorkspace& workspace, float* row, float* a, float* b, float eps,
              cudaStream_t stream, int rows) {
        const int n = rows * hidden_width;
        const auto add = [&](const float* x) {
            detail::residual_add<<<(n + threads - 1) / threads, threads, 0, stream>>>(row, x, row, n);
            check(cudaGetLastError());
        };
        attn_norm.apply(row, a, eps, stream, rows);
        if (recurrent) recurrent->step(a, b, rows);
        else sparse->step(workspace, a, b, rows);
        attn_post.apply(b, a, eps, stream, rows);
        add(a);
        ffn_norm.apply(row, a, eps, stream, rows);
        moe.step(a, b, rows);
        ffn_post.apply(b, a, eps, stream, rows);
        add(a);
    }
};

}  // namespace

struct CudaSession::Impl {
    ModelLayout layout;
    int capacity, position = 0;
    cudaStream_t stream;
    float eps, limit;
    SparseMlaWorkspace workspace;
    DenseRecurrentBlock first;
    std::vector<std::unique_ptr<RoutedBlock>> layers;
    Norm output_norm;
    Weight embedding;
    std::unique_ptr<Weight> output;
    Buffer token{prefill_rows * sizeof(int32_t)}, row{prefill_rows * hidden_width * sizeof(float)},
        a{prefill_rows * hidden_width * sizeof(float)}, b{prefill_rows * hidden_width * sizeof(float)};
    Buffer quantized{kernels::native_q8_1_bytes(hidden_width)};
    Buffer logits, winners;
    bool logits_available = false;

    Impl(const GgufFile& f, int ctx, cudaStream_t s)
        : layout(load_layout(f)), capacity(ctx), stream(s), eps(detail::epsilon(f)), limit(read_logit_limit(f)),
          workspace(ctx, s), first(f, s), output_norm(f, "output_norm"), embedding(f, "token_embd.weight"),
          logits(layout.vocabulary * sizeof(float)), winners(((layout.vocabulary + threads - 1) / threads) * sizeof(BestToken)) {
        if (!stream) throw std::runtime_error("GigaChat4 requires a non-null CUDA stream");
        if (!kernels::embed_type_supported(embedding.type))
            throw std::runtime_error("Unsupported GigaChat4 embedding type");
        if (const auto* tensor = f.find("output.weight")) output = std::make_unique<Weight>(f, *tensor);
        for (size_t i = 1; i + 1 < layout.layers.size(); ++i) {
            layers.push_back(std::make_unique<RoutedBlock>(f, i, layout.layers[i], ctx, stream));
        }
    }

    void step(std::span<const int> ids, bool with_logits) {
        const int rows = ids.size();
        TokenChunk chunk{};
        std::copy(ids.begin(), ids.end(), chunk.ids);
        write_tokens<<<1, prefill_rows, 0, stream>>>(token.as<int32_t>(), chunk, rows);
        check(cudaGetLastError());
        kernels::iq_embed_rows(embedding.type, embedding.storage.data(), embedding.bytes / layout.vocabulary,
                               token.as<int32_t>(), rows, hidden_width, row.floats(), stream);
        first.step(row.floats(), row.floats(), rows);
        for (const auto& layer : layers) layer->step(workspace, row.floats(), a.floats(), b.floats(), eps, stream, rows);
        if (with_logits) {
            output_norm.apply(row.floats() + (rows - 1) * hidden_width, a.floats(), eps, stream);
            kernels::native_quantize_q8_1(a.floats(), quantized.data(), hidden_width, 1, stream);
            const auto& head = output ? *output : embedding;
            head.project(quantized.data(), logits.floats(), stream);
            const int n = layout.vocabulary;
            softcap<<<(n + threads - 1) / threads, threads, 0, stream>>>(logits.floats(), n, limit);
            check(cudaGetLastError());
        }
        position += rows;
        logits_available = with_logits;
    }

    void prefill(std::span<const int> ids) {
        if (ids.empty() || ids.size() > static_cast<size_t>(capacity - position))
            throw std::runtime_error("GigaChat4 input exceeds the available context or is empty");
        for (int id : ids) {
            if (id < 0 || uint64_t(id) >= layout.vocabulary) throw std::runtime_error("GigaChat4 token ID out of range");
        }
        for (size_t i = 0; i < ids.size(); i += prefill_rows) {
            const auto count = std::min<size_t>(prefill_rows, ids.size() - i);
            step(ids.subspan(i, count), i + count == ids.size());
        }
    }
};

CudaSession::CudaSession(const GgufFile& f, int ctx, cudaStream_t s) : impl_(std::make_unique<Impl>(f, ctx, s)) {}
CudaSession::~CudaSession() = default;

void CudaSession::prefill(std::span<const int> tokens) { impl_->prefill(tokens); }
void CudaSession::decode(int token) { prefill({&token, 1}); }

int CudaSession::greedy_token() const {
    if (!impl_->logits_available) throw std::runtime_error("GigaChat4 logits are unavailable");
    const int n = impl_->layout.vocabulary;
    const int blocks = (n + threads - 1) / threads;
    best_blocks<<<blocks, threads, 0, impl_->stream>>>(impl_->logits.floats(), n, impl_->winners.as<BestToken>());
    check(cudaGetLastError());
    best_final<<<1, threads, 0, impl_->stream>>>(impl_->winners.as<BestToken>(), blocks, impl_->token.as<int32_t>());
    check(cudaGetLastError());
    int32_t id;
    check(cudaMemcpyAsync(&id, impl_->token.data(), sizeof(id), cudaMemcpyDeviceToHost, impl_->stream));
    check(cudaStreamSynchronize(impl_->stream));
    return id;
}

void CudaSession::copy_logits(std::span<float> output) const {
    if (!impl_->logits_available || output.size() != impl_->layout.vocabulary)
        throw std::runtime_error("GigaChat4 logits are unavailable or output buffer has the wrong size");
    check(cudaMemcpyAsync(output.data(), impl_->logits.data(), output.size_bytes(), cudaMemcpyDeviceToHost, impl_->stream));
    check(cudaStreamSynchronize(impl_->stream));
}

}  // namespace strata::gigachat4
