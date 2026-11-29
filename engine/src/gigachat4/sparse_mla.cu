#include "strata/gigachat4/sparse_mla.cuh"

#include <cublas_v2.h>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::gigachat4 {
namespace {

constexpr int threads = 256;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("GigaChat4 cuBLAS error " + std::to_string(status));
    }
}

template <class T>
class DeviceArray {
public:
    ~DeviceArray() { cudaFree(data_); }
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    void allocate(size_t count) {
        if (count) check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)));
    }
    T* data() const { return data_; }

private:
    T* data_ = nullptr;
};

class Blas {
public:
    explicit Blas(cudaStream_t stream) {
        check(cublasCreate(&handle));
        const auto status = cublasSetStream(handle, stream);
        if (status != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handle);
            check(status);
        }
    }
    ~Blas() { cublasDestroy(handle); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    cublasHandle_t handle = nullptr;
};

__global__ void weighted_relu(const float* dots, const float* weights, int n, float* scores, int* ids) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    float score = 0;
    for (int h = 0; h < indexer_heads; ++h) {
        score = fmaf(fmaxf(0.0f, dots[h * n + row]), weights[h], score);
    }
    scores[row] = score;
    ids[row] = row;
}

__global__ void latent_attention(const __half* cache, const float* query, const int* top_ids,
                                 float* output, int n, float scale) {
    __shared__ float logits[indexer_top_k];
    __shared__ float scratch[threads];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float* q = query + blockIdx.x * mla_key_width;

    for (int i = warp; i < n; i += threads / 32) {
        const __half* row = cache + static_cast<size_t>(top_ids ? top_ids[i] : i) * mla_key_width;
        float score = 0;
        for (int j = lane; j < mla_key_width; j += 32) {
            score = fmaf(__half2float(row[j]), q[j], score);
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            score += __shfl_down_sync(0xffffffff, score, offset);
        }
        if (lane == 0) logits[i] = score * scale;
    }
    __syncthreads();

    float maximum = -INFINITY;
    for (int i = threadIdx.x; i < n; i += threads) maximum = fmaxf(maximum, logits[i]);
    scratch[threadIdx.x] = maximum;
    __syncthreads();
    for (int step = threads / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + step]);
        __syncthreads();
    }

    const float global_max = scratch[0];
    __syncthreads();
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += threads) {
        const float weight = expf(logits[i] - global_max);
        logits[i] = weight;
        sum += weight;
    }
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int step = threads / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x + step];
        __syncthreads();
    }

    for (int j = threadIdx.x; j < latent_width; j += threads) {
        float value = 0;
        for (int i = 0; i < n; ++i) {
            const auto row = static_cast<size_t>(top_ids ? top_ids[i] : i) * mla_key_width;
            value = fmaf(logits[i], __half2float(cache[row + j]), value);
        }
        output[blockIdx.x * latent_width + j] = value / scratch[0];
    }
}

}  // namespace

struct SparseMlaWorkspace::Impl {
    int capacity;
    cudaStream_t stream;
    Blas blas;
    DeviceArray<float> dots, scores, sorted_scores;
    DeviceArray<int> ids, sorted_ids;
    DeviceArray<unsigned char> sort_memory;
    size_t sort_bytes = 0;

    Impl(int context, cudaStream_t s) : capacity(context), stream(s), blas(s) {
        if (capacity <= 0 || capacity > 1048576) throw std::runtime_error("Invalid GigaChat4 MLA context");
        if (capacity <= indexer_top_k) return;
        dots.allocate(static_cast<size_t>(indexer_heads) * capacity);
        scores.allocate(capacity);
        sorted_scores.allocate(capacity);
        ids.allocate(capacity);
        sorted_ids.allocate(capacity);
        check(cub::DeviceRadixSort::SortPairsDescending(nullptr, sort_bytes, scores.data(), sorted_scores.data(),
                                                       ids.data(), sorted_ids.data(), capacity, 0, 32, stream));
        sort_memory.allocate(sort_bytes);
    }

    const int* select(const __half* index_keys, const __half* index_query,
                      const float* index_weights, int count) {
        if (count <= indexer_top_k) return nullptr;
        constexpr float alpha = 1.0f, beta = 0.0f;
        check(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, count, indexer_heads, indexer_width,
                           &alpha, index_keys, CUDA_R_16F, indexer_width, index_query, CUDA_R_16F, indexer_width,
                           &beta, dots.data(), CUDA_R_32F, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        weighted_relu<<<(count + threads - 1) / threads, threads, 0, stream>>>(
            dots.data(), index_weights, count, scores.data(), ids.data());
        check(cudaGetLastError());
        size_t bytes = sort_bytes;
        check(cub::DeviceRadixSort::SortPairsDescending(sort_memory.data(), bytes, scores.data(),
                                                       sorted_scores.data(), ids.data(), sorted_ids.data(),
                                                       count, 0, 32, stream));
        return sorted_ids.data();
    }

    void attend(const __half* keys, const float* query, const __half* index_keys,
                const __half* index_query, const float* index_weights, float* output, int count, float scale) {
        if (count <= 0 || count > capacity || !std::isfinite(scale) || scale <= 0.0f)
            throw std::runtime_error("Invalid GigaChat4 MLA step");
        const int* chosen = select(index_keys, index_query, index_weights, count);
        latent_attention<<<mla_heads, threads, 0, stream>>>(
            keys, query, chosen, output, std::min(count, indexer_top_k), scale);
        check(cudaGetLastError());
    }
};

SparseMlaWorkspace::SparseMlaWorkspace(int context, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(context, stream)) {}
SparseMlaWorkspace::~SparseMlaWorkspace() = default;

void SparseMlaWorkspace::attend(const __half* keys, const float* query, const __half* index_keys,
                                const __half* index_query, const float* index_weights,
                                float* output, int count, float scale) {
    impl_->attend(keys, query, index_keys, index_query, index_weights, output, count, scale);
}

}  // namespace strata::gigachat4
