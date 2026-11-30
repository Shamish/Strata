#include "sparse_top_k.cuh"
#include "strata/gigachat4/sparse_mla.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Device {
    T* data = nullptr;
    explicit Device(size_t count) { check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T))); }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

struct Stream {
    cudaStream_t handle = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
};

template<class Launch>
float micros(cudaStream_t stream, Launch launch) {
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (int i = 0; i < 3; ++i) launch();
    check(cudaEventRecord(begin, stream));
    for (int i = 0; i < 20; ++i) launch();
    check(cudaEventRecord(end, stream));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, begin, end));
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    return ms * 50.0f;
}

void verify(int n, int mode, int capacity = 0) {
    using namespace strata::gigachat4;
    std::vector<float> scores(n);
    std::vector<int> ids(n);
    uint32_t seed = 113;
    for (int i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float value = (int(seed % 2001) - 1000) * 0.125f;
        scores[i] = mode == 0 ? value
                  : mode == 1 ? (i % 2 ? -0.0f : 0.0f)
                  : mode == 2 ? (i % 11 == 0 ? 1.0f : -5.0f)
                              : std::cos(i * 0.154839f);
        ids[i] = n - i;  // ties must keep input order rather than sorting IDs.
    }

    Stream stream;
    Device<float> raw_scores(n), full_scores(n);
    Device<int> raw_ids(n), full_ids(n);
    check(cudaMemcpyAsync(raw_scores.data, scores.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream.handle));
    check(cudaMemcpyAsync(raw_ids.data, ids.data(), n * sizeof(int), cudaMemcpyHostToDevice, stream.handle));
    SparseTopK top(std::max(n, capacity), stream.handle);

    std::vector<int> selected(indexer_top_k), expected(indexer_top_k);
    size_t bytes = 0;
    check(cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes, raw_scores.data, full_scores.data,
        raw_ids.data, full_ids.data, n, 0, 32, stream.handle));
    Device<unsigned char> scratch(bytes);
    const auto full = [&] {
        size_t provided = bytes;
        check(cub::DeviceRadixSort::SortPairsDescending(scratch.data, provided, raw_scores.data, full_scores.data,
            raw_ids.data, full_ids.data, n, 0, 32, stream.handle));
    };
    const auto filtered = [&] { return top.select(raw_scores.data, raw_ids.data, n); };
    full();
    const int* out = filtered();
    check(cudaMemcpyAsync(selected.data(), out, selected.size() * sizeof(int), cudaMemcpyDeviceToHost, stream.handle));
    check(cudaMemcpyAsync(expected.data(), full_ids.data, expected.size() * sizeof(int), cudaMemcpyDeviceToHost, stream.handle));
    check(cudaStreamSynchronize(stream.handle));
    const auto compare = [&](const char* oracle, const std::vector<int>& reference) {
        const auto [actual, wanted] = std::mismatch(selected.begin(), selected.end(), reference.begin());
        if (actual != selected.end()) {
            std::fprintf(stderr, "count=%d distribution=%d rank=%td selected=%d expected=%d oracle=%s\n",
                         n, mode, actual - selected.begin(), *actual, *wanted, oracle);
            throw std::runtime_error("Sparse top-k mismatch");
        }
    };
    compare("full CUB sort", expected);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return scores[n-a] > scores[n-b]; });
    compare("stable CPU sort", ids);
    const auto full_time = micros(stream.handle, full);
    const auto filtered_time = micros(stream.handle, filtered);
    std::printf("count=%d capacity=%d distribution=%d full_sort_us=%.2f topk_us=%.2f exact=true\n",
        n, std::max(n, capacity), mode, full_time, filtered_time);
}

}  // namespace

int main() {
    try {
        for (int n : {32767, 32768, 65539, 131072, 262144}) {
            for (int pattern = 0; pattern < 4; ++pattern) verify(n, pattern);
        }
        verify(32767, 0, 327680);
        verify(327680, 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
