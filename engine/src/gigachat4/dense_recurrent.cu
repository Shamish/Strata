#include "strata/gigachat4/dense_recurrent.cuh"

#include "device_weights.cuh"
#include "strata/gigachat4/recurrent.cuh"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstdlib>
#include <string_view>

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
constexpr int threads = 256;

bool batched_recurrence_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_GIGACHAT_BATCH_RECURRENCE");
        return value && std::string_view(value) == "1";
    }();
    return enabled;
}

__global__ void prepare_decay(float* alpha, float* beta, const float* dt, const float* ssm_a) {
    const int head = threadIdx.x;
    const int i = blockIdx.x * value_heads + head;
    const float v = alpha[i] + dt[head];
    alpha[i] = (fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v)))) * ssm_a[head];
    beta[i] = 1.0f / (1.0f + expf(-beta[i]));
}

}  // namespace

struct RecurrentAttention::Impl {
    std::string prefix;
    cudaStream_t stream;
    const int batch_rows;
    float eps;
    Weight qkv_w, z_w, alpha_w, beta_w, conv_w, dt, a, gamma, attn_out;

    Buffer quantized{kernels::native_q8_1_bytes(value_width) * batch_rows};
    Buffer qkv{channels * batch_rows * sizeof(float)}, z{value_width * batch_rows * sizeof(float)};
    Buffer alpha{value_heads * batch_rows * sizeof(float)}, beta{value_heads * batch_rows * sizeof(float)};
    Buffer conv{channels * sizeof(float) * (batched_recurrence_enabled() ? recurrent_batch_rows : 1)};
    Buffer step_output{value_width * batch_rows * sizeof(float)};
    static constexpr size_t history_floats = channels * 3;
    static constexpr size_t state_floats = head_width * head_width * value_heads;
    static constexpr size_t checkpoint_stride = history_floats + state_floats;
    Buffer history{history_floats * sizeof(float)}, state{state_floats * sizeof(float)};
    std::unique_ptr<Buffer> checkpoints;
    int captured = 0;

    Impl(const GgufFile& f, int layer, cudaStream_t s, int rows)
        : prefix("blk." + std::to_string(layer) + "."), stream(s), batch_rows(detail::validated_batch_rows(rows)), eps(epsilon(f)),
          qkv_w(f, prefix + "attn_qkv.weight"), z_w(f, prefix + "attn_gate.weight"),
          alpha_w(f, prefix + "ssm_alpha.weight"), beta_w(f, prefix + "ssm_beta.weight"),
          conv_w(f, prefix + "ssm_conv1d.weight"), dt(f, prefix + "ssm_dt.bias"),
          a(f, prefix + "ssm_a"), gamma(f, prefix + "ssm_norm.weight"), attn_out(f, prefix + "ssm_out.weight") {
        reset();
    }

    void reset() {
        captured = 0;
        check(cudaMemsetAsync(history.data(), 0, history_floats * sizeof(float), stream));
        check(cudaMemsetAsync(state.data(), 0, state_floats * sizeof(float), stream));
    }

    void enable_checkpoints() {
        if (!checkpoints) checkpoints = std::make_unique<Buffer>(max_mtp_drafts * checkpoint_stride * sizeof(float));
    }

    void restore_after(int rows) {
        if (!checkpoints || rows < 1 || rows > captured) throw std::runtime_error("Invalid GigaChat4 recurrent rewind");
        const auto* checkpoint = checkpoints->floats() + (rows - 1) * checkpoint_stride;
        check(cudaMemcpyAsync(history.data(), checkpoint, history_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        check(cudaMemcpyAsync(state.data(), checkpoint + history_floats, state_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        captured = 0;
    }

    void step(const float* input, float* output, int rows, bool capture) {
        if (rows <= 0 || rows > batch_rows) throw std::runtime_error("Invalid GigaChat4 recurrent batch");
        if (capture && (!checkpoints || rows > max_mtp_drafts + 1))
            throw std::runtime_error("Invalid GigaChat4 checkpoint batch");
        captured = capture ? rows - 1 : 0;
        const auto project = [&](const Weight& w, const Buffer& out) {
            w.project(quantized.data(), out.floats(), stream, rows);
        };
        kernels::native_quantize_q8_1_batch(input, quantized.data(), hidden_width, rows, stream);
        project(qkv_w, qkv);
        project(z_w, z);
        project(alpha_w, alpha);
        project(beta_w, beta);
        prepare_decay<<<rows, value_heads, 0, stream>>>(alpha.floats(), beta.floats(), dt.storage.floats(), a.storage.floats());
        check(cudaGetLastError());
        const int batch_limit = !capture && batched_recurrence_enabled() ? recurrent_batch_rows : 1;
        for (int t = 0; t < rows;) {
            const int batch = std::min(rows - t, batch_limit);
            if (batch > 1) {
                check(recurrent_batch_cuda(history.floats(), state.floats(), qkv.floats() + t * channels,
                                           conv_w.storage.floats(), conv.floats(), alpha.floats() + t * value_heads,
                                           beta.floats() + t * value_heads, z.floats() + t * value_width,
                                           gamma.storage.floats(), step_output.floats() + t * value_width,
                                           eps, batch, stream));
                t += batch;
                continue;
            }
            auto* checkpoint = t < captured ? checkpoints->floats() + t * checkpoint_stride : nullptr;
            check(recurrent_conv_cuda(history.floats(), qkv.floats() + t * channels, conv_w.storage.floats(),
                                      conv.floats(), stream, checkpoint));
            const float* q = conv.floats();
            check(recurrent_step_cuda(state.floats(), q, q + key_width, q + 2 * key_width,
                                      alpha.floats() + t * value_heads, beta.floats() + t * value_heads,
                                      z.floats() + t * value_width, gamma.storage.floats(),
                                      step_output.floats() + t * value_width, eps, stream,
                                      checkpoint ? checkpoint + history_floats : nullptr));
            ++t;
        }
        kernels::native_quantize_q8_1_batch(step_output.floats(), quantized.data(), value_width, rows, stream);
        attn_out.project(quantized.data(), output, stream, rows);
    }
};

RecurrentAttention::RecurrentAttention(const GgufFile& f, int layer, cudaStream_t stream)
    : RecurrentAttention(f, layer, stream, default_prefill_rows) {}
RecurrentAttention::RecurrentAttention(const GgufFile& f, int layer, cudaStream_t stream, int batch_rows)
    : impl_(std::make_unique<Impl>(f, layer, stream, batch_rows)) {}
RecurrentAttention::~RecurrentAttention() = default;
void RecurrentAttention::step(const float* input, float* output, int rows, bool capture) { impl_->step(input, output, rows, capture); }
void RecurrentAttention::reset() { impl_->reset(); }
void RecurrentAttention::enable_checkpoints() { impl_->enable_checkpoints(); }
void RecurrentAttention::restore_after(int rows) { impl_->restore_after(rows); }

struct DenseRecurrentBlock::Impl {
    cudaStream_t stream;
    const int batch_rows;
    float eps;
    Norm before_attn, after_attn, before_ffn, after_ffn;
    RecurrentAttention attention;
    detail::DenseFeedForward ffn;
    Buffer norm{hidden_width * batch_rows * sizeof(float)}, activation{hidden_width * batch_rows * sizeof(float)}, residual{hidden_width * batch_rows * sizeof(float)};

    Impl(const GgufFile& f, cudaStream_t s, int rows)
        : stream(s), batch_rows(detail::validated_batch_rows(rows)), eps(epsilon(f)),
          before_attn(f, "blk.0.attn_norm", batch_rows), after_attn(f, "blk.0.post_attention_norm", batch_rows),
          before_ffn(f, "blk.0.ffn_norm", batch_rows), after_ffn(f, "blk.0.post_ffw_norm", batch_rows), attention(f, 0, s, batch_rows), ffn(f, 0, s, batch_rows) {}

    void step(const float* input, float* output, int rows, bool capture) {
        if (rows <= 0 || rows > batch_rows) throw std::runtime_error("Invalid GigaChat4 dense batch");
        const int n = hidden_width * rows;
        before_attn.apply(input, norm.floats(), eps, stream, rows);
        attention.step(norm.floats(), activation.floats(), rows, capture);
        after_attn.apply(activation.floats(), norm.floats(), eps, stream, rows);
        detail::residual_add<<<(n + threads - 1) / threads, threads, 0, stream>>>(
            input, norm.floats(), residual.floats(), n);
        check(cudaGetLastError());

        before_ffn.apply(residual.floats(), norm.floats(), eps, stream, rows);
        ffn.step(norm.floats(), activation.floats(), rows);
        after_ffn.apply(activation.floats(), norm.floats(), eps, stream, rows);
        detail::residual_add<<<(n + threads - 1) / threads, threads, 0, stream>>>(
            residual.floats(), norm.floats(), output, n);
        check(cudaGetLastError());
    }
};

DenseRecurrentBlock::DenseRecurrentBlock(const GgufFile& file, cudaStream_t stream)
    : DenseRecurrentBlock(file, stream, default_prefill_rows) {}
DenseRecurrentBlock::DenseRecurrentBlock(const GgufFile& file, cudaStream_t stream, int batch_rows)
    : impl_(std::make_unique<Impl>(file, stream, batch_rows)) {}
DenseRecurrentBlock::~DenseRecurrentBlock() = default;
void DenseRecurrentBlock::step(const float* input, float* output, int rows, bool capture) { impl_->step(input, output, rows, capture); }
void DenseRecurrentBlock::reset() { impl_->attention.reset(); }
void DenseRecurrentBlock::enable_checkpoints() { impl_->attention.enable_checkpoints(); }
void DenseRecurrentBlock::restore_after(int rows) { impl_->attention.restore_after(rows); }

}  // namespace strata::gigachat4
