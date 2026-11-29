#include "strata/gigachat4/model.hpp"
#include "strata/gigachat4/mtp.cuh"
#include "strata/gigachat4/sparse_mla.cuh"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t handle = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
};

template<class T> struct Device {
    T* data = nullptr;
    explicit Device(size_t count) { check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T))); }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

std::vector<float> read(const std::filesystem::path& path, size_t count) {
    std::vector<float> row(count);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(row.data()), count * sizeof(float)) || in.peek() != EOF)
        throw std::runtime_error("Cannot read " + path.string());
    return row;
}

double error(const std::vector<float>& a, const std::vector<float>& b) {
    double residual = 0, energy = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("Non-finite MTP result");
        const double d = double(a[i]) - b[i];
        residual += d * d;
        energy += double(b[i]) * b[i];
    }
    return std::sqrt(residual / energy);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: strata-gigachat4-mtp-check MODEL.gguf LLAMA_REFERENCE_DIR\n";
        return 2;
    }
    try {
        const strata::GgufFile file(argv[1]);
        const auto layout = strata::gigachat4::load_layout(file);
        const std::filesystem::path directory(argv[2]);
        constexpr std::array<int32_t, 4> tokens{345, 1219, 72, 922};
        Stream stream;
        strata::gigachat4::SparseMlaWorkspace workspace(16, stream.handle);
        strata::gigachat4::MtpDraft draft(file, 16, stream.handle);
        Device<int32_t> token(tokens.size());
        Device<float> previous(tokens.size() * layout.embedding), hidden(layout.embedding), logits(layout.vocabulary);
        std::vector<float> h(layout.embedding), l(layout.vocabulary);
        std::array<std::vector<float>, tokens.size()> expected_replay;
        check(cudaMemcpy(token.data, tokens.data(), sizeof(tokens), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto prefix = directory / std::to_string(i);
            const auto p = read(prefix.string() + "-previous-hidden.f32", layout.embedding);
            check(cudaMemcpy(previous.data + i * layout.embedding, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        const auto step = [&](size_t row) {
            draft.step(workspace, token.data + row, previous.data + row * layout.embedding, hidden.data, logits.data, 1);
            check(cudaMemcpyAsync(h.data(), hidden.data, h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.handle));
            check(cudaMemcpyAsync(l.data(), logits.data, l.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.handle));
            check(cudaStreamSynchronize(stream.handle));
        };
        bool matches = true;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto prefix = directory / std::to_string(i);
            step(i);
            expected_replay[i] = l;
            const auto rh = read(prefix.string() + "-draft-hidden.f32", layout.embedding);
            const auto rl = read(prefix.string() + "-draft-logits.f32", layout.vocabulary);
            const auto h_err = error(h, rh), l_err = error(l, rl);
            const auto best = std::max_element(l.begin(), l.end()) - l.begin();
            const auto ref_best = std::max_element(rl.begin(), rl.end()) - rl.begin();
            std::cout << "step=" << i << " hidden_nrmse=" << h_err << " logit_nrmse=" << l_err
                      << " top=" << best << " reference_top=" << ref_best << std::endl;
            matches &= h_err <= 0.06 && l_err <= 0.06 && best == ref_best;
        }
        draft.rewind(2);
        step(2);
        if (l != expected_replay[2]) throw std::runtime_error("MTP rewind changed retained KV");
        draft.rewind(0);
        draft.step(workspace, token.data, previous.data, nullptr, nullptr, 3);
        step(3);
        if (l != expected_replay[3]) throw std::runtime_error("MTP batch KV catch-up changed output");
        std::cout << "rewind=exact batch_kv_catch_up=exact" << std::endl;
        if (!matches) throw std::runtime_error("MTP logits differ from the llama.cpp reference");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
