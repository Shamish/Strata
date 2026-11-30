#include "sparse_top_k.cuh"

#include "strata/gigachat4/sparse_mla.cuh"

#include <algorithm>
#include <cstdint>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cub/iterator/transform_input_iterator.cuh>
#include <stdexcept>

namespace strata::gigachat4 {
namespace {

constexpr int threads = 256;
constexpr int bins = 256;
constexpr int warps = threads / 32;
constexpr int filter_threshold = 32768;
static_assert(indexer_top_k < filter_threshold);

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
class DeviceArray {
public:
    DeviceArray() = default;
    ~DeviceArray() { cudaFree(data_); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    void allocate(size_t n) {
        if (n) check(cudaMalloc(reinterpret_cast<void**>(&data_), n * sizeof(T)));
    }
    T* data() const { return data_; }

private:
    T* data_ = nullptr;
};

struct Boundary {
    uint32_t key;
    int rank;
};

__device__ uint32_t ordered_key(float value) {
    // CUB treats signed zeros as equal. Preserve that tie when selecting the boundary.
    const uint32_t bits = value == 0.0f ? 0 : __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

__global__ void start_boundary(Boundary* boundary, int* histogram) {
    histogram[threadIdx.x] = 0;
    if (threadIdx.x == 0) *boundary = {0, indexer_top_k};
}

// Find the next radix digit using a histogram, without scattering every
// prefix key/value pair through the entire radix sort.
__global__ void count_digit(const float* scores, int size, const Boundary* boundary, int shift, int* histogram) {
    __shared__ int local[warps][bins];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int w = 0; w < warps; ++w) local[w][threadIdx.x] = 0;
    __syncthreads();

    const uint32_t prefix = boundary->key;
    // shift + 8 is 32 on the first pass; a 64-bit mask avoids a 32-bit shift overflow.
    const uint32_t mask = static_cast<uint32_t>(0xffffffffull << (shift + 8));
    const int stride = gridDim.x * blockDim.x;
    for (int block = blockIdx.x * blockDim.x; block < size; block += stride) {
        const int i = block + threadIdx.x;
        const uint32_t key = i < size ? ordered_key(scores[i]) : 0;
        const bool include = i < size && (key & mask) == prefix;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const unsigned enabled = __ballot_sync(0xffffffffu, include);
#endif
        if (include) {
            const int digit = int((key >> shift) & (bins - 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const unsigned peers = __match_any_sync(enabled, digit);
            if (lane == __ffs(peers) - 1) atomicAdd(&local[warp][digit], __popc(peers));
#else
            atomicAdd(&local[warp][digit], 1);
#endif
        }
    }
    __syncthreads();

    int total = 0;
    for (int w = 0; w < warps; ++w) total += local[w][threadIdx.x];
    if (total) atomicAdd(histogram + threadIdx.x, total);
}

__global__ void select_digit(Boundary* boundary, int shift, int* histogram) {
    if (threadIdx.x == 0) {
        int rank = boundary->rank;
        for (int digit = bins - 1; digit >= 0; --digit) {
            const int n = histogram[digit];
            if (rank <= n) {
                boundary->key |= uint32_t(digit) << shift;
                boundary->rank = rank;
                break;
            }
            rank -= n;
        }
    }
    __syncthreads();
    histogram[threadIdx.x] = 0;
}

struct Counts {
    const float* scores;
    const Boundary* boundary;
    int count;

    __device__ uint64_t operator()(int i) const {
        if (i == count) return 0;
        const auto key = ordered_key(scores[i]);
        if (key > boundary->key) return 1;
        return key == boundary->key ? uint64_t{1} << 32 : 0;
    }
};

using Rows = cub::CountingInputIterator<int>;
using CountRows = cub::TransformInputIterator<uint64_t, Counts, Rows>;

__global__ void gather_top(const float* scores, const int* ids, int count, const Boundary* boundary,
                           const uint64_t* prefix, float* selected_scores, int* selected_ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const auto key = ordered_key(scores[i]);
    const uint64_t before = prefix[i];
    int destination;
    if (key > boundary->key) {
        destination = int(uint32_t(before));
    } else if (key == boundary->key && int(before >> 32) < boundary->rank) {
        destination = int(uint32_t(prefix[count])) + int(before >> 32);
    } else {
        return;
    }

    selected_scores[destination] = scores[i];
    selected_ids[destination] = ids[i];
}

}  // namespace

struct SparseTopK::Impl {
    int capacity;
    cudaStream_t stream;
    DeviceArray<float> sorted_scores, selected_scores;
    DeviceArray<int> sorted_ids, selected_ids, histogram;
    DeviceArray<Boundary> boundary;
    DeviceArray<uint64_t> prefix;
    DeviceArray<unsigned char> scratch;
    size_t sort_bytes = 0, scan_bytes = 0;

    Impl(int size, cudaStream_t s) : capacity(size), stream(s) {
        if (capacity <= indexer_top_k) throw std::runtime_error("Invalid sparse index capacity");
        // Above the threshold, only the selected indexer_top_k entries are sorted.
        const int sort_capacity = std::min(capacity, filter_threshold - 1);
        sorted_scores.allocate(sort_capacity);
        sorted_ids.allocate(sort_capacity);
        check(cub::DeviceRadixSort::SortPairsDescending(nullptr, sort_bytes,
            static_cast<const float*>(nullptr), sorted_scores.data(), static_cast<const int*>(nullptr),
            sorted_ids.data(), sort_capacity, 0, 32, stream));
        if (capacity >= filter_threshold) {
            selected_scores.allocate(indexer_top_k);
            selected_ids.allocate(indexer_top_k);
            histogram.allocate(bins);
            boundary.allocate(1);
            prefix.allocate(static_cast<size_t>(capacity) + 1);
            CountRows rows(Rows(0), Counts{nullptr, boundary.data(), capacity});
            check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, rows, prefix.data(), capacity + 1, stream));
        }
        scratch.allocate(std::max(sort_bytes, scan_bytes));
    }

    const int* select(const float* scores, const int* ids, int count) {
        if (count < indexer_top_k || count > capacity) throw std::runtime_error("Invalid sparse index length");
        if (count >= filter_threshold) {
            start_boundary<<<1, bins, 0, stream>>>(boundary.data(), histogram.data());
            check(cudaGetLastError());
            const int blocks = std::min(256, (count + threads - 1) / threads);
            for (int shift = 24; shift >= 0; shift -= 8) {
                count_digit<<<blocks, threads, 0, stream>>>(scores, count, boundary.data(), shift, histogram.data());
                check(cudaGetLastError());
                select_digit<<<1, bins, 0, stream>>>(boundary.data(), shift, histogram.data());
                check(cudaGetLastError());
            }
            CountRows rows(Rows(0), Counts{scores, boundary.data(), count});
            size_t bytes = scan_bytes;
            check(cub::DeviceScan::ExclusiveSum(scratch.data(), bytes, rows, prefix.data(), count + 1, stream));
            gather_top<<<(count + threads - 1) / threads, threads, 0, stream>>>(
                scores, ids, count, boundary.data(), prefix.data(), selected_scores.data(), selected_ids.data());
            check(cudaGetLastError());
            scores = selected_scores.data();
            ids = selected_ids.data();
            count = indexer_top_k;
        }
        size_t bytes = sort_bytes;
        check(cub::DeviceRadixSort::SortPairsDescending(scratch.data(), bytes, scores, sorted_scores.data(),
                                                       ids, sorted_ids.data(), count, 0, 32, stream));
        return sorted_ids.data();
    }
};

SparseTopK::SparseTopK(int capacity, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(capacity, stream)) {}
SparseTopK::~SparseTopK() = default;
const int* SparseTopK::select(const float* scores, const int* ids, int count) { return impl_->select(scores, ids, count); }

}  // namespace strata::gigachat4
