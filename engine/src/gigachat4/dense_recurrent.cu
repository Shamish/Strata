#include "strata/gigachat4/dense_recurrent.cuh"

#include "device_weights.cuh"
#include "strata/gigachat4/recurrent.cuh"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/native_mmvq.hpp"

namespace strata::gigachat4 {
namespace {

using detail::Buffer;
using detail::Norm;
using detail::Weight;
using detail::check;
using detail::epsilon;

constexpr int head_width = 128;
constexpr int key_heads = 16;
constexpr int value_heads = 32;
constexpr int value_width = head_width * value_heads;
constexpr int key_width = head_width * key_heads;
constexpr int channels = 2 * key_width + value_width;
constexpr int ffn_width = 8192;
constexpr int threads = 256;

__global__ void prepare_decay(float* alpha, float* beta, const float* dt, const float* ssm_a) {
    const int head = threadIdx.x;
    const int i = blockIdx.x * value_heads + head;
    const float v = alpha[i] + dt[head];
    alpha[i] = (fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v)))) * ssm_a[head];
    beta[i] = 1.0f / (1.0f + expf(-beta[i]));
}

float dense_clamp(const GgufFile& f) {
    const auto* v = f.get("gigachat4.swiglu_clamp_shexp");
    if (!v || v->type != MetaType::ARRAY || v->elem != MetaType::F32 || v->items.empty() ||
        !std::isfinite(v->items.front().f) || v->items.front().f <= 0)
        throw std::runtime_error("Invalid GigaChat4 dense SwiGLU clamp");
    return v->items.front().f;
}

}  // namespace

struct RecurrentAttention::Impl {
    std::string prefix;
    cudaStream_t stream;
    float eps;
    Weight qkv_w, z_w, alpha_w, beta_w, conv_w, dt, a, gamma, attn_out;

    Buffer quantized{kernels::native_q8_1_bytes(value_width, prefill_rows)};
    Buffer qkv{channels * prefill_rows * sizeof(float)}, z{value_width * prefill_rows * sizeof(float)};
    Buffer alpha{value_heads * prefill_rows * sizeof(float)}, beta{value_heads * prefill_rows * sizeof(float)};
    Buffer conv{channels * sizeof(float)}, step_output{value_width * prefill_rows * sizeof(float)};
    Buffer history{channels * 3 * sizeof(float)}, state{head_width * head_width * value_heads * sizeof(float)};

    Impl(const GgufFile& f, int layer, cudaStream_t s)
        : prefix("blk." + std::to_string(layer) + "."), stream(s), eps(epsilon(f)),
          qkv_w(f, prefix + "attn_qkv.weight"), z_w(f, prefix + "attn_gate.weight"),
          alpha_w(f, prefix + "ssm_alpha.weight"), beta_w(f, prefix + "ssm_beta.weight"),
          conv_w(f, prefix + "ssm_conv1d.weight"), dt(f, prefix + "ssm_dt.bias"),
          a(f, prefix + "ssm_a"), gamma(f, prefix + "ssm_norm.weight"), attn_out(f, prefix + "ssm_out.weight") {
        check(cudaMemsetAsync(history.data(), 0, channels * 3 * sizeof(float), stream));
        check(cudaMemsetAsync(state.data(), 0, head_width * head_width * value_heads * sizeof(float), stream));
    }

    void step(const float* input, float* output, int rows) {
        if (rows <= 0 || rows > prefill_rows) throw std::runtime_error("Invalid GigaChat4 recurrent batch");
        const auto project = [&](const Weight& w, const Buffer& out) {
            w.project(quantized.data(), out.floats(), stream, rows);
        };
        kernels::native_quantize_q8_1(input, quantized.data(), hidden_width, rows, stream);
        project(qkv_w, qkv);
        project(z_w, z);
        project(alpha_w, alpha);
        project(beta_w, beta);
        prepare_decay<<<rows, value_heads, 0, stream>>>(alpha.floats(), beta.floats(), dt.storage.floats(), a.storage.floats());
        check(cudaGetLastError());
        for (int t = 0; t < rows; ++t) {
            kernels::fused_gdn_conv_l2(history.floats(), qkv.floats() + t * channels, conv_w.storage.floats(), conv.floats(),
                                       channels, 2 * key_heads, 1e-6f, stream);
            const float* q = conv.floats();
            check(recurrent_step_cuda(state.floats(), q, q + key_width, q + 2 * key_width,
                                      alpha.floats() + t * value_heads, beta.floats() + t * value_heads,
                                      z.floats() + t * value_width, gamma.storage.floats(),
                                      step_output.floats() + t * value_width, eps, stream));
        }
        kernels::native_quantize_q8_1(step_output.floats(), quantized.data(), value_width, rows, stream);
        attn_out.project(quantized.data(), output, stream, rows);
    }
};

RecurrentAttention::RecurrentAttention(const GgufFile& f, int layer, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(f, layer, stream)) {}
RecurrentAttention::~RecurrentAttention() = default;
void RecurrentAttention::step(const float* input, float* output, int rows) { impl_->step(input, output, rows); }

struct DenseRecurrentBlock::Impl {
    cudaStream_t stream;
    float eps, clamp;
    Norm before_attn, after_attn, before_ffn, after_ffn;
    RecurrentAttention attention;
    Weight ffn_gate, ffn_up, ffn_down;
    Buffer quantized{kernels::native_q8_1_bytes(ffn_width, prefill_rows)};
    Buffer norm{hidden_width * prefill_rows * sizeof(float)}, activation{hidden_width * prefill_rows * sizeof(float)}, residual{hidden_width * prefill_rows * sizeof(float)};
    Buffer ffn_a{ffn_width * prefill_rows * sizeof(float)}, ffn_b{ffn_width * prefill_rows * sizeof(float)};

    Impl(const GgufFile& f, cudaStream_t s)
        : stream(s), eps(epsilon(f)), clamp(dense_clamp(f)),
          before_attn(f, "blk.0.attn_norm"), after_attn(f, "blk.0.post_attention_norm"),
          before_ffn(f, "blk.0.ffn_norm"), after_ffn(f, "blk.0.post_ffw_norm"), attention(f, 0, s),
          ffn_gate(f, "blk.0.ffn_gate.weight"), ffn_up(f, "blk.0.ffn_up.weight"),
          ffn_down(f, "blk.0.ffn_down.weight") {}

    void step(const float* input, float* output, int rows) {
        if (rows <= 0 || rows > prefill_rows) throw std::runtime_error("Invalid GigaChat4 dense batch");
        const int n = hidden_width * rows;
        before_attn.apply(input, norm.floats(), eps, stream, rows);
        attention.step(norm.floats(), activation.floats(), rows);
        after_attn.apply(activation.floats(), norm.floats(), eps, stream, rows);
        detail::residual_add<<<(n + threads - 1) / threads, threads, 0, stream>>>(
            input, norm.floats(), residual.floats(), n);
        check(cudaGetLastError());

        before_ffn.apply(residual.floats(), norm.floats(), eps, stream, rows);
        kernels::native_quantize_q8_1(norm.floats(), quantized.data(), hidden_width, rows, stream);
        ffn_gate.project(quantized.data(), ffn_a.floats(), stream, rows);
        ffn_up.project(quantized.data(), ffn_b.floats(), stream, rows);
        detail::clamped_swiglu<<<ffn_width * rows / threads, threads, 0, stream>>>(
            ffn_a.floats(), ffn_b.floats(), clamp, ffn_width * rows);
        check(cudaGetLastError());
        kernels::native_quantize_q8_1(ffn_a.floats(), quantized.data(), ffn_width, rows, stream);
        ffn_down.project(quantized.data(), activation.floats(), stream, rows);
        after_ffn.apply(activation.floats(), norm.floats(), eps, stream, rows);
        detail::residual_add<<<(n + threads - 1) / threads, threads, 0, stream>>>(
            residual.floats(), norm.floats(), output, n);
        check(cudaGetLastError());
    }
};

DenseRecurrentBlock::DenseRecurrentBlock(const GgufFile& file, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(file, stream)) {}
DenseRecurrentBlock::~DenseRecurrentBlock() = default;
void DenseRecurrentBlock::step(const float* input, float* output, int rows) { impl_->step(input, output, rows); }

}  // namespace strata::gigachat4
