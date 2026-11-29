#include "strata/gigachat4/sparse_mla.cuh"
#include "strata/gigachat4/dense_recurrent.cuh"

#include <cublas_v2.h>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::gigachat4 {
namespace {

constexpr int threads = 256;
constexpr int index_query_tile = 8;
constexpr int keys_per_tile = 128;
constexpr int max_tiles = (indexer_top_k + keys_per_tile - 1) / keys_per_tile;
constexpr int tile_stride = latent_width + 2;
constexpr int split_threshold = 1024;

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

__global__ void weighted_relu(const float* dots, const float* weights, int stride, int n, float* scores, int* ids) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    float score = 0;
    for (int h = 0; h < indexer_heads; ++h) {
        score = fmaf(fmaxf(0.0f, dots[h * stride + row]), weights[h], score);
    }
    scores[row] = score;
    ids[row] = row;
}

template <bool Split>
__global__ void latent_attention(const __half* cache, const float* query, const int* top_ids,
                                 float* output, int n, float scale) {
    __shared__ float logits[Split ? keys_per_tile : indexer_top_k];
    __shared__ float scratch[threads];
    const int first = Split ? blockIdx.y * keys_per_tile : 0;
    if constexpr (Split) n = min(n - first, keys_per_tile);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float* q = query + blockIdx.x * mla_key_width;

    for (int i = warp; i < n; i += threads / 32) {
        const __half* row = cache + static_cast<size_t>(top_ids ? top_ids[first + i] : first + i) * mla_key_width;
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

    float* out = output + blockIdx.x * latent_width;
    if constexpr (Split) {
        out = output + (blockIdx.x * gridDim.y + blockIdx.y) * tile_stride;
        if (threadIdx.x == 0) {
            out[latent_width] = global_max;
            out[latent_width + 1] = scratch[0];
        }
    }
    for (int j = threadIdx.x; j < latent_width; j += threads) {
        float value = 0;
        for (int i = 0; i < n; ++i) {
            const auto row = static_cast<size_t>(top_ids ? top_ids[first + i] : first + i) * mla_key_width;
            value = fmaf(logits[i], __half2float(cache[row + j]), value);
        }
        out[j] = Split ? value : value / scratch[0];
    }
}

// Rebase each partial softmax to the same maximum before combining its
// unnormalized value sums. No materialized [heads, context] scores are needed.
__global__ void merge_attention(const float* partial, float* output, int tiles) {
    __shared__ float factors[max_tiles], denominator;
    const float* head = partial + blockIdx.x * tiles * tile_stride;
    if (threadIdx.x == 0) {
        float maximum = -INFINITY;
        for (int t = 0; t < tiles; ++t) maximum = fmaxf(maximum, head[t * tile_stride + latent_width]);
        float sum = 0.0f;
        for (int t = 0; t < tiles; ++t) {
            const float* row = head + t * tile_stride;
            factors[t] = expf(row[latent_width] - maximum);
            sum = fmaf(factors[t], row[latent_width + 1], sum);
        }
        denominator = sum;
    }
    __syncthreads();

    for (int col = threadIdx.x; col < latent_width; col += threads) {
        float value = 0.0f;
        for (int t = 0; t < tiles; ++t) value = fmaf(factors[t], head[t * tile_stride + col], value);
        output[blockIdx.x * latent_width + col] = value / denominator;
    }
}

}  // namespace

struct SparseMlaWorkspace::Impl {
    int capacity;
    cudaStream_t stream;
    Blas blas;
    DeviceArray<float> dots, scores, sorted_scores, partial;
    DeviceArray<int> ids, sorted_ids;
    DeviceArray<unsigned char> sort_memory;
    size_t sort_bytes = 0;

    Impl(int context, cudaStream_t s) : capacity(context), stream(s), blas(s) {
        if (capacity <= 0 || capacity > 1048576) throw std::runtime_error("Invalid GigaChat4 MLA context");
        if (capacity >= split_threshold) partial.allocate(mla_heads * max_tiles * tile_stride);
        if (capacity <= indexer_top_k) return;
        dots.allocate(static_cast<size_t>(indexer_heads) * capacity * index_query_tile);
        scores.allocate(capacity);
        sorted_scores.allocate(capacity);
        ids.allocate(capacity);
        sorted_ids.allocate(capacity);
        check(cub::DeviceRadixSort::SortPairsDescending(nullptr, sort_bytes, scores.data(), sorted_scores.data(),
                                                       ids.data(), sorted_ids.data(), capacity, 0, 32, stream));
        sort_memory.allocate(sort_bytes);
    }

    const int* select(const float* index_dots, const float* index_weights, int stride, int count) {
        if (count <= indexer_top_k) return nullptr;
        weighted_relu<<<(count + threads - 1) / threads, threads, 0, stream>>>(
            index_dots, index_weights, stride, count, scores.data(), ids.data());
        check(cudaGetLastError());
        size_t bytes = sort_bytes;
        check(cub::DeviceRadixSort::SortPairsDescending(sort_memory.data(), bytes, scores.data(),
                                                       sorted_scores.data(), ids.data(), sorted_ids.data(),
                                                       count, 0, 32, stream));
        return sorted_ids.data();
    }

    void finish(const __half* keys, const float* query, const int* chosen, float* output, int count, float scale) {
        const int selected = std::min(count, indexer_top_k);
        if (selected < split_threshold) {
            latent_attention<false><<<mla_heads, threads, 0, stream>>>(keys, query, chosen, output, selected, scale);
        } else {
            const int tiles = (selected + keys_per_tile - 1) / keys_per_tile;
            latent_attention<true><<<dim3(mla_heads, tiles), threads, 0, stream>>>(
                keys, query, chosen, partial.data(), selected, scale);
            check(cudaGetLastError());
            merge_attention<<<mla_heads, threads, 0, stream>>>(partial.data(), output, tiles);
        }
        check(cudaGetLastError());
    }

    void attend_batch(const __half* keys, const float* query, const __half* index_keys,
                      const __half* index_query, const float* index_weights, float* output,
                      int past, int rows, float scale) {
        if (past < 0 || rows <= 0 || rows > max_prefill_rows || rows > capacity - past ||
            !std::isfinite(scale) || scale <= 0.0f) {
            throw std::runtime_error("Invalid GigaChat4 MLA batch");
        }
        for (int offset = 0; offset < rows; offset += index_query_tile) {
            const int count = std::min(index_query_tile, rows - offset);
            attend_tile(keys, query + offset * mla_heads * mla_key_width, index_keys,
                        index_query + offset * indexer_heads * indexer_width,
                        index_weights + offset * indexer_heads, output + offset * mla_heads * latent_width,
                        past + offset, count, scale);
        }
    }

    void attend_tile(const __half* keys, const float* query, const __half* index_keys,
                     const __half* index_query, const float* index_weights, float* output,
                     int past, int rows, float scale) {
        const int count = past + rows;
        const int first_sparse = std::clamp(indexer_top_k - past, 0, rows);
        if (first_sparse < rows) {
            constexpr float alpha = 1.0f, beta = 0.0f;
            check(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, count,
                (rows - first_sparse) * indexer_heads, indexer_width, &alpha,
                index_keys, CUDA_R_16F, indexer_width,
                index_query + first_sparse * indexer_heads * indexer_width, CUDA_R_16F, indexer_width,
                &beta, dots.data(), CUDA_R_32F, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        for (int row = 0; row < rows; ++row) {
            const int length = past + row + 1;
            const int* chosen = nullptr;
            if (row >= first_sparse) {
                chosen = select(dots.data() + static_cast<size_t>(row - first_sparse) * count * indexer_heads,
                                index_weights + row * indexer_heads, count, length);
            }
            finish(keys, query + row * mla_heads * mla_key_width, chosen,
                   output + row * mla_heads * latent_width, length, scale);
        }
    }
};

SparseMlaWorkspace::SparseMlaWorkspace(int context, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(context, stream)) {}
SparseMlaWorkspace::~SparseMlaWorkspace() = default;

void SparseMlaWorkspace::attend(const __half* keys, const float* query, const __half* index_keys,
                                const __half* index_query, const float* index_weights,
                                float* output, int count, float scale) {
    if (count <= 0) throw std::runtime_error("Invalid GigaChat4 MLA step");
    impl_->attend_batch(keys, query, index_keys, index_query, index_weights, output, count - 1, 1, scale);
}

void SparseMlaWorkspace::attend_batch(const __half* keys, const float* query, const __half* index_keys,
                                      const __half* index_query, const float* index_weights, float* output,
                                      int past, int rows, float scale) {
    impl_->attend_batch(keys, query, index_keys, index_query, index_weights, output, past, rows, scale);
}

}  // namespace strata::gigachat4
