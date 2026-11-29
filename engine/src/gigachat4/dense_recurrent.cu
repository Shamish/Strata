#include "strata/gigachat4/dense_recurrent.cuh"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/gigachat4/gated_norm.cuh"
#include "strata/gigachat4/recurrent.cuh"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/native_mmvq.hpp"

namespace strata::gigachat4 {
namespace {

constexpr int head_width = 128;
constexpr int key_heads = 16;
constexpr int value_heads = 32;
constexpr int value_width = head_width * value_heads;
constexpr int key_width = head_width * key_heads;
constexpr int channels = 2 * key_width + value_width;
constexpr int ffn_width = 8192;
constexpr int threads = 256;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class Buffer {
public:
    explicit Buffer(size_t bytes) { check(cudaMalloc(&data_, bytes)); }
    ~Buffer() { cudaFree(data_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void* data() const { return data_; }
    float* floats() const { return static_cast<float*>(data_); }

private:
    void* data_ = nullptr;
};

const TensorInfo& tensor(const GgufFile& model, const std::string& name) {
    const auto* t = model.find(name);
    if (!t) throw std::runtime_error("Missing GigaChat4 tensor " + name);
    return *t;
}

size_t tensor_bytes(const GgufFile& model, const TensorInfo& t) {
    int len = 0, bytes = 0;
    if (!block_geometry(t.type, len, bytes) || t.elements() % len)
        throw std::runtime_error("Invalid GigaChat4 tensor storage: " + t.name);
    const size_t size = t.elements() / len * bytes;
    const auto data_size = model.file_size() - model.data_start();
    if (t.offset > data_size || size > data_size - t.offset)
        throw std::runtime_error("Incomplete GigaChat4 tensor: " + t.name);
    return size;
}

struct Weight {
    const int type;
    const int width;
    const int rows;
    const size_t bytes;
    const Buffer storage;

    Weight(const GgufFile& f, const TensorInfo& t)
        : type(t.type), width(t.shape.at(0)), rows(t.shape.size() > 1 ? t.shape[1] : 1),
          bytes(tensor_bytes(f, t)), storage(bytes) {
        check(cudaMemcpy(storage.data(), f.tensor_data(t), bytes, cudaMemcpyHostToDevice));
    }
    Weight(const GgufFile& f, const std::string& name) : Weight(f, tensor(f, name)) {}

    void project(const void* quants, float* output, cudaStream_t stream) const {
        switch (type) {
        case 12: kernels::native_q4_k_mmvq(storage.data(), quants, output, width, rows, 1, stream); break;
        case 14: kernels::native_q6_k_mmvq(storage.data(), quants, output, width, rows, 1, stream); break;
        default: throw std::runtime_error("Unsupported GigaChat4 CUDA projection type " + std::to_string(type));
        }
    }
};

struct Norm {
    Weight scale, up, down;
    Norm(const GgufFile& f, const std::string& stem)
        : scale(f, stem + ".weight"), up(f, stem + "_gate_up.weight"), down(f, stem + "_gate_down.weight") {}

    void apply(const float* input, float* output, float epsilon, cudaStream_t stream) const {
        check(gated_norm_cuda(input, scale.storage.floats(), up.storage.floats(), down.storage.floats(),
                              output, scale.width, 1, epsilon, stream));
    }
};

__global__ void prepare_decay(float* alpha, float* beta, const float* dt, const float* ssm_a) {
    const int h = threadIdx.x;
    const float v = alpha[h] + dt[h];
    alpha[h] = (fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v)))) * ssm_a[h];
    beta[h] = 1.0f / (1.0f + expf(-beta[h]));
}

__global__ void swiglu(float* gate, const float* up, float limit, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(gate[i], limit);
    gate[i] = g / (1.0f + expf(-g)) * fminf(fmaxf(up[i], -limit), limit);
}

__global__ void residual_add(const float* a, const float* b, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden_width) output[i] = a[i] + b[i];
}

float epsilon(const GgufFile& f) {
    const auto* v = f.get("gigachat4.attention.layer_norm_rms_epsilon");
    if (!v || v->type != MetaType::F32 || !std::isfinite(v->f) || v->f <= 0)
        throw std::runtime_error("Invalid GigaChat4 normalization epsilon");
    return v->f;
}

float dense_clamp(const GgufFile& f) {
    const auto* v = f.get("gigachat4.swiglu_clamp_shexp");
    if (!v || v->type != MetaType::ARRAY || v->elem != MetaType::F32 || v->items.empty() ||
        !std::isfinite(v->items.front().f) || v->items.front().f <= 0)
        throw std::runtime_error("Invalid GigaChat4 dense SwiGLU clamp");
    return v->items.front().f;
}

}  // namespace

struct DenseRecurrentBlock::Impl {
    cudaStream_t stream;
    float eps, clamp;
    Norm before_attn, after_attn, before_ffn, after_ffn;
    Weight qkv_w, z_w, alpha_w, beta_w, conv_w, dt, a, gamma, attn_out;
    Weight ffn_gate, ffn_up, ffn_down;

    Buffer quantized{kernels::native_q8_1_bytes(ffn_width)};
    Buffer norm{hidden_width * sizeof(float)}, activation{hidden_width * sizeof(float)}, residual{hidden_width * sizeof(float)};
    Buffer qkv{channels * sizeof(float)}, z{value_width * sizeof(float)};
    Buffer alpha{value_heads * sizeof(float)}, beta{value_heads * sizeof(float)};
    Buffer conv{channels * sizeof(float)}, step_output{value_width * sizeof(float)};
    Buffer history{channels * 3 * sizeof(float)}, state{head_width * head_width * value_heads * sizeof(float)};
    Buffer ffn_a{ffn_width * sizeof(float)}, ffn_b{ffn_width * sizeof(float)};

    Impl(const GgufFile& f, cudaStream_t s)
        : stream(s), eps(epsilon(f)), clamp(dense_clamp(f)),
          before_attn(f, "blk.0.attn_norm"), after_attn(f, "blk.0.post_attention_norm"),
          before_ffn(f, "blk.0.ffn_norm"), after_ffn(f, "blk.0.post_ffw_norm"),
          qkv_w(f, "blk.0.attn_qkv.weight"), z_w(f, "blk.0.attn_gate.weight"),
          alpha_w(f, "blk.0.ssm_alpha.weight"), beta_w(f, "blk.0.ssm_beta.weight"),
          conv_w(f, "blk.0.ssm_conv1d.weight"), dt(f, "blk.0.ssm_dt.bias"),
          a(f, "blk.0.ssm_a"), gamma(f, "blk.0.ssm_norm.weight"), attn_out(f, "blk.0.ssm_out.weight"),
          ffn_gate(f, "blk.0.ffn_gate.weight"), ffn_up(f, "blk.0.ffn_up.weight"),
          ffn_down(f, "blk.0.ffn_down.weight") {
        check(cudaMemsetAsync(history.data(), 0, channels * 3 * sizeof(float), stream));
        check(cudaMemsetAsync(state.data(), 0, head_width * head_width * value_heads * sizeof(float), stream));
    }

    void quantize(const float* input, int width) {
        kernels::native_quantize_q8_1(input, quantized.data(), width, 1, stream);
    }

    void project(const Weight& w, const Buffer& out) {
        w.project(quantized.data(), out.floats(), stream);
    }

    void step(const float* input, float* output) {
        before_attn.apply(input, norm.floats(), eps, stream);
        quantize(norm.floats(), hidden_width);
        project(qkv_w, qkv);
        project(z_w, z);
        project(alpha_w, alpha);
        project(beta_w, beta);
        prepare_decay<<<1, value_heads, 0, stream>>>(alpha.floats(), beta.floats(), dt.storage.floats(), a.storage.floats());
        check(cudaGetLastError());
        kernels::fused_gdn_conv_l2(history.floats(), qkv.floats(), conv_w.storage.floats(), conv.floats(),
                                   channels, 2 * key_heads, 1e-6f, stream);
        const float* q = conv.floats();
        check(recurrent_step_cuda(state.floats(), q, q + key_width, q + 2 * key_width,
                                  alpha.floats(), beta.floats(), z.floats(), gamma.storage.floats(),
                                  step_output.floats(), eps, stream));
        quantize(step_output.floats(), value_width);
        project(attn_out, activation);
        after_attn.apply(activation.floats(), norm.floats(), eps, stream);
        residual_add<<<(hidden_width + threads - 1) / threads, threads, 0, stream>>>(input, norm.floats(), residual.floats());
        check(cudaGetLastError());

        before_ffn.apply(residual.floats(), norm.floats(), eps, stream);
        quantize(norm.floats(), hidden_width);
        project(ffn_gate, ffn_a);
        project(ffn_up, ffn_b);
        swiglu<<<ffn_width / threads, threads, 0, stream>>>(ffn_a.floats(), ffn_b.floats(), clamp, ffn_width);
        check(cudaGetLastError());
        quantize(ffn_a.floats(), ffn_width);
        project(ffn_down, activation);
        after_ffn.apply(activation.floats(), norm.floats(), eps, stream);
        residual_add<<<(hidden_width + threads - 1) / threads, threads, 0, stream>>>(residual.floats(), norm.floats(), output);
        check(cudaGetLastError());
    }
};

DenseRecurrentBlock::DenseRecurrentBlock(const GgufFile& file, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(file, stream)) {}
DenseRecurrentBlock::~DenseRecurrentBlock() = default;
void DenseRecurrentBlock::step(const float* input, float* output) { impl_->step(input, output); }

}  // namespace strata::gigachat4
