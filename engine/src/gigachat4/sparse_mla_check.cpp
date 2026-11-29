#include "strata/gigachat4/sparse_mla.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using namespace strata::gigachat4;

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template <class T>
struct Device {
    T* data = nullptr;
    explicit Device(const std::vector<T>& host) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), host.size() * sizeof(T)));
        const auto error = cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
        if (error != cudaSuccess) {
            cudaFree(data);
            check(error);
        }
    }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

struct Stream {
    cudaStream_t handle = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

void verify(int count) {
    constexpr float scale = 1.0f / 16.0f;
    std::vector<__half> keys(count * mla_key_width);
    std::vector<float> query(mla_heads * mla_key_width);
    std::vector<__half> index_keys(count * indexer_width, __float2half(0.0f));
    std::vector<__half> index_query(indexer_heads * indexer_width, __float2half(0.0f));
    std::vector<float> index_weights(indexer_heads);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = __float2half(std::sin(i * 0.0153) * 0.2);
    for (size_t i = 0; i < query.size(); ++i) query[i] = std::cos(i * 0.031) * 0.7;
    for (int i = 0; i < count; ++i) {
        index_keys[i * indexer_width] = __float2half((i - 100) / 4096.0f);
        index_keys[i * indexer_width + 1] = __float2half(std::sin(i * 0.048) * 0.004);
    }
    index_query[0] = __float2half(1.0f);
    index_query[indexer_width + 1] = __float2half(1.0f);
    index_query[2 * indexer_width] = __float2half(-1.0f);
    index_weights[0] = 0.5f;
    index_weights[1] = -0.25f;
    index_weights[2] = 0.75f;

    std::vector<int> selected(count);
    std::iota(selected.begin(), selected.end(), 0);
    if (count > indexer_top_k) {
        std::vector<double> score(count);
        for (int i = 0; i < count; ++i) {
            for (int h = 0; h < indexer_heads; ++h) {
                double dot = 0;
                for (int k = 0; k < indexer_width; ++k) {
                    dot += double(__half2float(index_keys[i * indexer_width + k])) *
                           __half2float(index_query[h * indexer_width + k]);
                }
                score[i] += std::max(0.0, dot) * index_weights[h];
            }
        }
        std::stable_sort(selected.begin(), selected.end(), [&](int a, int b) { return score[a] > score[b]; });
        selected.resize(indexer_top_k);
    }

    Stream stream;
    SparseMlaWorkspace workspace(count, stream.handle);
    Device d_keys(keys), d_i_keys(index_keys), d_i_query(index_query);
    Device d_query(query), d_i_weights(index_weights);
    std::vector<float> result(mla_heads * latent_width);
    Device d_output(result);
    workspace.attend(d_keys.data, d_query.data, d_i_keys.data, d_i_query.data, d_i_weights.data,
                     d_output.data, count, scale);
    check(cudaMemcpyAsync(result.data(), d_output.data, result.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream.handle));
    check(cudaStreamSynchronize(stream.handle));

    double maximum = 0.0;
    for (int head = 0; head < mla_heads; ++head) {
        std::vector<double> scores;
        scores.reserve(selected.size());
        for (int i : selected) {
            double score = 0;
            for (int j = 0; j < mla_key_width; ++j) {
                score += __half2float(keys[i * mla_key_width + j]) * double(query[head * mla_key_width + j]);
            }
            scores.push_back(score * scale);
        }
        const double max_score = *std::max_element(scores.begin(), scores.end());
        for (auto& s : scores) s = std::exp(s - max_score);
        const double sum = std::accumulate(scores.begin(), scores.end(), 0.0);
        for (int j = 0; j < latent_width; ++j) {
            double expected = 0;
            for (size_t i = 0; i < selected.size(); ++i) {
                expected += scores[i] * __half2float(keys[selected[i] * mla_key_width + j]);
            }
            const double error = std::abs(result[head * latent_width + j] - expected / sum);
            if (!std::isfinite(error) || error > 1e-6) throw std::runtime_error("CUDA/CPU MLA mismatch");
            maximum = std::max(maximum, error);
        }
    }
    std::printf("causal prefix %d, selected %zu, max absolute error %.3g\n", count, selected.size(), maximum);
}

}  // namespace

int main() {
    try {
        verify(17);
        verify(1025);
        verify(2176);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
