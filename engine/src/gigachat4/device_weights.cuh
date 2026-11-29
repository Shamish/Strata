#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/gigachat4/gated_norm.cuh"
#include "strata/gigachat4/dense_recurrent.cuh"
#include "strata/kernels/native_mmvq.hpp"

namespace strata::gigachat4::detail {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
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
        kernels::native_mmvq(type, storage.data(), quants, output, width, rows, columns, stream);
    }
};

struct Norm {
    Weight scale, up, down;
    Buffer scratch{prefill_rows * gated_norm_scratch_floats_per_row * sizeof(float)};
    Norm(const GgufFile& f, const std::string& stem)
        : scale(f, stem + ".weight"), up(f, stem + "_gate_up.weight"), down(f, stem + "_gate_down.weight") {}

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

}  // namespace strata::gigachat4::detail
