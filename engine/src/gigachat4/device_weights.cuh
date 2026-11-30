#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/gigachat4/gated_norm.cuh"
#include "strata/gigachat4/dense_recurrent.cuh"
#include "strata/kernels/native_mmvq.hpp"

namespace strata::gigachat4::detail {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline int validated_batch_rows(int rows) {
    if (rows < 1 || rows > max_prefill_rows) throw std::runtime_error("Invalid GigaChat4 workspace batch size");
    return rows;
}

class Buffer {
public:
    explicit Buffer(size_t bytes) { check(cudaMalloc(&data_, bytes)); }
    ~Buffer() { cudaFree(data_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void* data() const { return data_; }
    template <class T> T* as() const { return static_cast<T*>(data_); }
    float* floats() const { return as<float>(); }

private:
    void* data_ = nullptr;
};

inline const TensorInfo& tensor(const GgufFile& model, const std::string& name) {
    const auto* t = model.find(name);
    if (!t) throw std::runtime_error("Missing GigaChat4 tensor " + name);
    return *t;
}

inline size_t tensor_bytes(const GgufFile& model, const TensorInfo& t) {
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
    void project(const void* quants, float* output, cudaStream_t stream, int columns = 1) const {
        constexpr int projection_rows = 8;
        const auto* input = static_cast<const uint8_t*>(quants);
        const auto row_bytes = kernels::native_q8_1_bytes(width);
        for (int offset = 0; offset < columns; offset += projection_rows) {
            const int count = std::min(projection_rows, columns - offset);
            kernels::native_mmvq(type, storage.data(), input + offset * row_bytes,
                                 output + static_cast<size_t>(offset) * rows, width, rows, count, stream);
        }
    }
};

inline const TensorInfo& require_mmvq_projection(const TensorInfo& t) {
    if (!kernels::native_mmvq_supported(t.type)) {
        throw std::runtime_error("Unsupported GigaChat4 projection type " + std::to_string(t.type) + " for " + t.name);
    }
    return t;
}

struct Projection : Weight {
    Projection(const GgufFile& f, const std::string& name)
        : Weight(f, require_mmvq_projection(tensor(f, name))) {}
};

struct Norm {
    Weight scale, up, down;
    Buffer scratch;
    Norm(const GgufFile& f, const std::string& stem, int batch_rows)
        : scale(f, stem + ".weight"), up(f, stem + "_gate_up.weight"), down(f, stem + "_gate_down.weight"),
          scratch(batch_rows * gated_norm_scratch_floats_per_row * sizeof(float)) {}

    void apply(const float* input, float* output, float epsilon, cudaStream_t stream, int rows = 1) const {
        check(gated_norm_cuda(input, scale.storage.floats(), up.storage.floats(), down.storage.floats(),
                              output, scratch.floats(), scale.width, rows, epsilon, stream));
    }
};

inline float epsilon(const GgufFile& f) {
    const auto* v = f.get("gigachat4.attention.layer_norm_rms_epsilon");
    if (!v || v->type != MetaType::F32 || !std::isfinite(v->f) || v->f <= 0)
        throw std::runtime_error("Invalid GigaChat4 normalization epsilon");
    return v->f;
}

static __global__ void clamped_swiglu(float* gate, const float* up, float limit, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(gate[i], limit);
    gate[i] = g / (1.0f + expf(-g)) * fminf(fmaxf(up[i], -limit), limit);
}

static __global__ void residual_add(const float* a, const float* b, float* output, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) output[i] = a[i] + b[i];
}

// The trunk's first block and the NextN block use the same dense SwiGLU.
class DenseFeedForward {
public:
    DenseFeedForward(const GgufFile& f, int layer, cudaStream_t stream, int batch_rows)
        : stream_(stream), clamp_(clamp_for(f, layer)), prefix_("blk." + std::to_string(layer) + "."),
          gate_(f, prefix_ + "ffn_gate.weight"), up_(f, prefix_ + "ffn_up.weight"),
          down_(f, prefix_ + "ffn_down.weight"),
          quantized_(kernels::native_q8_1_bytes(ffn_width) * batch_rows),
          a_(ffn_width * batch_rows * sizeof(float)), b_(ffn_width * batch_rows * sizeof(float)) {}

    void step(const float* input, float* output, int rows) {
        kernels::native_quantize_q8_1_batch(input, quantized_.data(), hidden_width, rows, stream_);
        gate_.project(quantized_.data(), a_.floats(), stream_, rows);
        up_.project(quantized_.data(), b_.floats(), stream_, rows);
        clamped_swiglu<<<ffn_width * rows / threads, threads, 0, stream_>>>(
            a_.floats(), b_.floats(), clamp_, ffn_width * rows);
        check(cudaGetLastError());
        kernels::native_quantize_q8_1_batch(a_.floats(), quantized_.data(), ffn_width, rows, stream_);
        down_.project(quantized_.data(), output, stream_, rows);
    }

private:
    static constexpr int ffn_width = 8192;
    static constexpr int threads = 256;

    static float clamp_for(const GgufFile& f, int layer) {
        const auto* v = f.get("gigachat4.swiglu_clamp_shexp");
        if (!v || v->type != MetaType::ARRAY || v->elem != MetaType::F32 ||
            v->items.size() <= static_cast<size_t>(layer) ||
            !std::isfinite(v->items[layer].f) || v->items[layer].f <= 0)
            throw std::runtime_error("Invalid GigaChat4 dense SwiGLU clamp");
        return v->items[layer].f;
    }

    cudaStream_t stream_;
    float clamp_;
    std::string prefix_;
    Weight gate_, up_, down_;
    Buffer quantized_, a_, b_;
};

}  // namespace strata::gigachat4::detail
