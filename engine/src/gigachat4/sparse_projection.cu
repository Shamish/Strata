#include "strata/gigachat4/sparse_projection.cuh"

#include "device_weights.cuh"
#include "strata/gigachat4/sparse_mla.cuh"
#include "strata/quant/dequant.hpp"

#include <cublas_v2.h>
#include <numbers>

namespace strata::gigachat4 {
namespace {

using detail::Buffer;
using detail::Norm;
using detail::Projection;
using detail::Weight;
using detail::check;
using detail::epsilon;

constexpr int embedding = 2560;
constexpr int q_rank = 1536;
constexpr int ordinary_width = 128;
constexpr int rope_width = 64;
constexpr int q_width = ordinary_width + rope_width;
constexpr int expanded_value_width = mla_heads * ordinary_width;
constexpr int threads = 256;

float metadata_float(const GgufFile& f, const char* key) {
    const auto* v = f.get(key);
    if (!v || v->type != MetaType::F32 || !std::isfinite(v->f) || v->f <= 0)
        throw std::runtime_error(std::string("Invalid GigaChat4 metadata: ") + key);
    return v->f;
}

struct RopeParameters {
    float frequency[rope_width / 2]{};
    float attention_scale;
};

RopeParameters yarn(const GgufFile& f) {
    const auto* original = f.get("gigachat4.rope.scaling.original_context_length");
    const auto* scaling = f.get("gigachat4.rope.scaling.type");
    if (!original || original->type != MetaType::U32 || original->u == 0 ||
        !scaling || scaling->type != MetaType::STRING || scaling->s != "yarn")
        throw std::runtime_error("Unsupported GigaChat4 RoPE configuration");
    const float base = metadata_float(f, "gigachat4.rope.freq_base");
    const float factor = metadata_float(f, "gigachat4.rope.scaling.factor");
    if (base <= 1.0f || factor < 1.0f) throw std::runtime_error("Invalid GigaChat4 YaRN frequencies");
    const auto boundary = [&](const char* key) {
        const float beta = metadata_float(f, key);
        return rope_width * std::log(original->u / (2 * std::numbers::pi_v<float> * beta)) / (2 * std::log(base));
    };
    const float low = std::max(0.0f, std::floor(boundary("gigachat4.rope.scaling.yarn_beta_fast")));
    const float high = std::min(float(rope_width - 1), std::ceil(boundary("gigachat4.rope.scaling.yarn_beta_slow")));
    RopeParameters rope;
    for (int i = 0; i < rope_width / 2; ++i) {
        const float blend = 1 - std::clamp((i - low) / std::max(0.001f, high - low), 0.0f, 1.0f);
        rope.frequency[i] = std::pow(base, -2.0f * i / rope_width) * ((1 - blend) / factor + blend);
    }
    const float magnitude = 1 + metadata_float(f, "gigachat4.rope.scaling.yarn_log_multiplier") * std::log(factor);
    rope.attention_scale = magnitude * magnitude / std::sqrt(float(q_width));
    return rope;
}

int validated_context(int context) {
    if (context <= 0 || context > 1048576) throw std::runtime_error("Invalid GigaChat4 sparse context");
    return context;
}

std::string validated_layer(int layer) {
    if (layer < 3 || layer > 32 || (layer % 4 != 3 && layer != 32))
        throw std::runtime_error("GigaChat4 layer does not use sparse attention");
    return "blk." + std::to_string(layer) + ".";
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("GigaChat4 MLA cuBLAS error " + std::to_string(status));
}

struct Blas {
    explicit Blas(cudaStream_t stream) {
        check_blas(cublasCreate(&handle));
        const auto status = cublasSetStream(handle, stream);
        if (status != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handle);
            check_blas(status);
        }
    }
    ~Blas() { cublasDestroy(handle); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    cublasHandle_t handle = nullptr;
};

struct HeadMatrix {
    int input_width, output_width;
    Buffer weights;

    HeadMatrix(const GgufFile& f, const TensorInfo& t)
        : input_width(t.shape.at(0)), output_width(t.shape.at(1)), weights(t.elements() * sizeof(__half)) {
        const auto bytes = detail::tensor_bytes(f, t);
        const auto row_bytes = bytes / (output_width * mla_heads);
        const auto type = static_cast<quant::Type>(t.type);
        const uint8_t* source = f.tensor_data(t);
        std::vector<__half> values(t.elements());
        std::vector<float> row(input_width);
        for (size_t r = 0; r < static_cast<size_t>(output_width) * mla_heads; ++r) {
            if (!quant::dequant_row(type, source + r * row_bytes, row.data(), input_width))
                throw std::runtime_error("Unsupported GigaChat4 head projection: " + t.name);
            std::transform(row.begin(), row.end(), values.begin() + r * input_width,
                           [](float v) { return __float2half_rn(v); });
        }
        check(cudaMemcpy(weights.data(), values.data(), values.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }

    void project(cublasHandle_t handle, const __half* input, float* output, int stride) const {
        constexpr float alpha = 1, beta = 0;
        check_blas(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            output_width, 1, input_width, &alpha,
            weights.data(), CUDA_R_16F, input_width, input_width * output_width,
            input, CUDA_R_16F, input_width, input_width,
            &beta, output, CUDA_R_32F, output_width, stride, mla_heads,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
};

__device__ void rotate(float a, float b, float freq, int pos, float& x, float& y) {
    float s, c;
    sincosf(pos * freq, &s, &c);
    x = a * c - b * s;
    y = a * s + b * c;
}

__global__ void scale_f32(float* x, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

__global__ void prepare_query(const float* q, __half* nope, float* query, RopeParameters rope, int position) {
    const int head = blockIdx.x;
    const int i = threadIdx.x;
    const float* row = q + head * q_width;
    nope[head * ordinary_width + i] = __float2half_rn(row[i]);
    if (i < rope_width / 2) {
        const int j = 2 * i;
        auto* tail = query + head * mla_key_width + latent_width;
        rotate(row[ordinary_width + j], row[ordinary_width + j + 1], rope.frequency[i], position, tail[j], tail[j + 1]);
    }
}

__global__ void append_key(const float* compressed, const float* raw, __half* dst,
                           RopeParameters rope, int pos, float scale) {
    const int i = threadIdx.x;
    for (int j = i; j < latent_width; j += blockDim.x) dst[j] = __float2half_rn(compressed[j] * scale);
    if (i < rope_width / 2) {
        const int r = latent_width + 2 * i;
        float x, y;
        rotate(raw[r], raw[r + 1], rope.frequency[i], pos, x, y);
        dst[r] = __float2half_rn(x);
        dst[r + 1] = __float2half_rn(y);
    }
}

__global__ void prep_index(const float* raw, const float* norm, __half* output,
                           RopeParameters rope, int position) {
    for (int i = threadIdx.x; i < indexer_width; i += blockDim.x) {
        const int row = blockIdx.x * indexer_width;
        float v = raw[row + i];
        if (norm) v *= norm[i];
        if (i >= rope_width) {
            output[row + i] = __float2half_rn(v);
        } else if (i < rope_width / 2) {
            const int j = i + rope_width / 2;
            float b = raw[row + j];
            if (norm) b *= norm[j];
            float x, y;
            rotate(v, b, rope.frequency[i], position, x, y);
            output[row + i] = __float2half_rn(x);
            output[row + j] = __float2half_rn(y);
        }
    }
}

__global__ void index_key_rms(float* key) {
    __shared__ float sums[indexer_width];
    const int i = threadIdx.x;
    sums[i] = key[i] * key[i];
    __syncthreads();
    for (int stride = indexer_width / 2; stride > 0; stride /= 2) {
        if (i < stride) sums[i] += sums[i + stride];
        __syncthreads();
    }
    key[i] *= rsqrtf(sums[0] / indexer_width + 1e-6f);
}

__global__ void to_half(const float* source, __half* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(source[i]);
}

__global__ void apply_gate(float* x, const float* gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] /= 1 + expf(-gate[i]);
}

}  // namespace

struct SparseAttention::Impl {
    std::string prefix;
    int context, position = 0;
    const int batch_rows;
    cudaStream_t stream;
    Blas blas;
    RopeParameters rope;
    float eps;
    Norm q_norm, kv_norm;
    Projection q_a, q_b, kv_a, index_q, index_k;
    Weight index_norm;
    Projection index_w, gate_w, out_w;
    HeadMatrix k_b, v_b;
    Buffer keys, index_keys;
    Buffer quantized{kernels::native_q8_1_bytes(expanded_value_width) * batch_rows};
    Buffer qr{q_rank * batch_rows * sizeof(float)}, q_raw{mla_heads * q_width * batch_rows * sizeof(float)};
    Buffer q_nope{mla_heads * ordinary_width * sizeof(__half)}, q{mla_heads * mla_key_width * batch_rows * sizeof(float)};
    Buffer kv_raw{mla_key_width * batch_rows * sizeof(float)}, kv{latent_width * sizeof(float)};
    Buffer iq_raw{indexer_heads * indexer_width * batch_rows * sizeof(float)}, iq{indexer_heads * indexer_width * batch_rows * sizeof(__half)};
    Buffer ik{indexer_width * batch_rows * sizeof(float)}, iw{indexer_heads * batch_rows * sizeof(float)};
    Buffer attn{mla_heads * latent_width * batch_rows * sizeof(float)}, attn_half{mla_heads * latent_width * sizeof(__half)};
    Buffer expanded{expanded_value_width * batch_rows * sizeof(float)}, gate{expanded_value_width * batch_rows * sizeof(float)};

    Impl(const GgufFile& f, int layer, int cap, cudaStream_t s, int rows)
        : prefix(validated_layer(layer)), context(validated_context(cap)), batch_rows(detail::validated_batch_rows(rows)),
          stream(s), blas(s), rope(yarn(f)), eps(epsilon(f)),
          q_norm(f, prefix + "attn_q_a_norm", batch_rows), kv_norm(f, prefix + "attn_kv_a_norm", batch_rows),
          q_a(f, prefix + "attn_q_a.weight"), q_b(f, prefix + "attn_q_b.weight"),
          kv_a(f, prefix + "attn_kv_a_mqa.weight"), index_q(f, prefix + "indexer.attn_q_b.weight"),
          index_k(f, prefix + "indexer.attn_k.weight"), index_norm(f, prefix + "indexer.k_norm.weight"),
          index_w(f, prefix + "indexer.proj.weight"), gate_w(f, prefix + "attn_gate.weight"),
          out_w(f, prefix + "attn_output.weight"),
          k_b(f, detail::tensor(f, prefix + "attn_k_b.weight")), v_b(f, detail::tensor(f, prefix + "attn_v_b.weight")),
          keys(static_cast<size_t>(context) * mla_key_width * sizeof(__half)),
          index_keys(static_cast<size_t>(context) * indexer_width * sizeof(__half)) {}

    void step(SparseMlaWorkspace& workspace, const float* input, float* output, int rows) {
        if (rows <= 0 || rows > batch_rows || rows > context - position)
            throw std::runtime_error("Invalid GigaChat4 sparse attention batch or context exhausted");
        const bool uses_index = output && position + rows > indexer_top_k;
        const auto quantize = [&](const float* source, int width) {
            kernels::native_quantize_q8_1_batch(source, quantized.data(), width, rows, stream);
        };
        const auto project = [&](const Weight& weight, const Buffer& destination) {
            weight.project(quantized.data(), destination.floats(), stream, rows);
        };
        quantize(input, embedding);
        project(kv_a, kv_raw);
        project(index_k, ik);
        if (output) {
            project(q_a, qr);
            project(gate_w, gate);
            if (uses_index) project(index_w, iw);

            q_norm.apply(qr.floats(), qr.floats(), eps, stream, rows);
            const int qr_size = q_rank * rows;
            scale_f32<<<(qr_size + threads - 1) / threads, threads, 0, stream>>>(
                qr.floats(), qr_size, std::sqrt(float(embedding) / q_rank));
            check(cudaGetLastError());
            quantize(qr.floats(), q_rank);
            project(q_b, q_raw);
            if (uses_index) project(index_q, iq_raw);
        }

        for (int t = 0; t < rows; ++t) {
            const int pos = position + t;
            const auto* raw_value = kv_raw.floats() + t * mla_key_width;
            kv_norm.apply(raw_value, kv.floats(), eps, stream);
            append_key<<<1, threads, 0, stream>>>(kv.floats(), raw_value,
                keys.as<__half>() + static_cast<size_t>(pos) * mla_key_width, rope, pos,
                std::sqrt(float(embedding) / latent_width));
            check(cudaGetLastError());
            auto* index_key = ik.floats() + t * indexer_width;
            index_key_rms<<<1, indexer_width, 0, stream>>>(index_key);
            check(cudaGetLastError());
            prep_index<<<1, indexer_width, 0, stream>>>(index_key, index_norm.storage.floats(),
                index_keys.as<__half>() + static_cast<size_t>(pos) * indexer_width, rope, pos);
            check(cudaGetLastError());
            if (!output) continue;
            if (pos >= indexer_top_k) {
                prep_index<<<indexer_heads, indexer_width, 0, stream>>>(
                    iq_raw.floats() + t * indexer_heads * indexer_width, nullptr, iq.as<__half>() + t * indexer_heads * indexer_width, rope, pos);
                check(cudaGetLastError());
            }
            prepare_query<<<mla_heads, ordinary_width, 0, stream>>>(
                q_raw.floats() + t * mla_heads * q_width, q_nope.as<__half>(), q.floats() + t * mla_heads * mla_key_width, rope, pos);
            check(cudaGetLastError());
            k_b.project(blas.handle, q_nope.as<__half>(), q.floats() + t * mla_heads * mla_key_width, mla_key_width);

        }

        const int past = position;
        position += rows;
        if (!output) return;
        // Each query sees only its causal prefix, although all its batch's keys are already in the cache.
        workspace.attend_batch(keys.as<__half>(), q.floats(), index_keys.as<__half>(), iq.as<__half>(),
                               iw.floats(), attn.floats(), past, rows, rope.attention_scale);
        for (int t = 0; t < rows; ++t) {
            to_half<<<mla_heads * latent_width / threads, threads, 0, stream>>>(
                attn.floats() + t * mla_heads * latent_width, attn_half.as<__half>(), mla_heads * latent_width);
            check(cudaGetLastError());
            v_b.project(blas.handle, attn_half.as<__half>(), expanded.floats() + t * expanded_value_width, ordinary_width);
        }
        const int values = expanded_value_width * rows;
        apply_gate<<<values / threads, threads, 0, stream>>>(expanded.floats(), gate.floats(), values);
        check(cudaGetLastError());
        quantize(expanded.floats(), expanded_value_width);
        out_w.project(quantized.data(), output, stream, rows);
    }
};

SparseAttention::SparseAttention(const GgufFile& f, int layer, int context, cudaStream_t stream)
    : SparseAttention(f, layer, context, stream, default_prefill_rows) {}
SparseAttention::SparseAttention(const GgufFile& f, int layer, int context, cudaStream_t stream, int batch_rows)
    : impl_(std::make_unique<Impl>(f, layer, context, stream, batch_rows)) {}
SparseAttention::~SparseAttention() = default;
void SparseAttention::step(SparseMlaWorkspace& w, const float* input, float* output, int rows) { impl_->step(w, input, output, rows); }

void SparseAttention::rewind(int position) {
    if (position < 0 || position > impl_->position) throw std::runtime_error("Invalid GigaChat4 KV rewind");
    impl_->position = position;
}

}  // namespace strata::gigachat4
