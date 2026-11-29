#include "strata/gigachat4/dense_recurrent.cuh"
#include "strata/gigachat4/model.hpp"
#include "strata/gigachat4/moe.cuh"
#include "strata/gigachat4/sparse_mla.cuh"
#include "strata/gigachat4/sparse_projection.cuh"
#include "strata/quant/dequant.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace {

using Row = std::array<float, strata::gigachat4::hidden_width>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Runner {
    cudaStream_t stream = nullptr;
    float* device = nullptr;
    Runner() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto status = cudaMalloc(reinterpret_cast<void**>(&device), sizeof(Row));
        if (status != cudaSuccess) {
            cudaStreamDestroy(stream);
            check(status);
        }
    }
    ~Runner() { cudaFree(device); cudaStreamDestroy(stream); }
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;
};

Row read_row(const std::filesystem::path& path) {
    Row r;
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(r.data()), sizeof(r)) || input.peek() != EOF) {
        throw std::runtime_error("Unexpected size for reference " + path.string());
    }
    return r;
}

void compare(const Row& actual, const Row& expected, const char* label, size_t index) {
    double error = 0.0, signal = 0.0, dot = 0.0, power = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i], b = expected[i];
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("Non-finite block output");
        error += (a - b) * (a - b);
        signal += b * b;
        dot += a * b;
        power += a * a;
    }
    const double nrmse = std::sqrt(error / signal);
    const double cosine = dot / std::sqrt(signal * power);
    std::printf("token %zu: %s relative RMS error %.5f, cosine %.6f\n", index, label, nrmse, cosine);
    if (!std::isfinite(nrmse) || nrmse > 0.04) throw std::runtime_error("Block output differs from CPU reference");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        std::fprintf(stderr, "usage: strata-gigachat4-block-check MODEL.gguf LLAMA_REFERENCE_DIR [LLAMA_MLA_REFERENCE_DIR [LLAMA_MOE_REFERENCE_DIR]]\n");
        return 2;
    }
    try {
        const strata::GgufFile file(argv[1]);
        const auto layout = strata::gigachat4::load_layout(file);
        const auto* embedding = file.find("token_embd.weight");
        int elements = 0, bytes = 0;
        if (!strata::block_geometry(embedding->type, elements, bytes)) {
            throw std::runtime_error("Invalid embedding type");
        }
        const auto stride = layout.embedding / elements * bytes;
        const auto type = static_cast<strata::quant::Type>(embedding->type);
        Runner runner;
        strata::gigachat4::DenseRecurrentBlock block(file, runner.stream);
        constexpr std::array tokens{345, 1219, 72, 922};
        for (size_t i = 0; i < tokens.size(); ++i) {
            Row row;
            if (!strata::quant::dequant_row(type, file.tensor_data(*embedding) + stride * tokens[i],
                                          row.data(), row.size())) {
                throw std::runtime_error("Unsupported embedding type");
            }
            check(cudaMemcpyAsync(runner.device, row.data(), sizeof(row), cudaMemcpyHostToDevice, runner.stream));
            block.step(runner.device, runner.device);
            check(cudaMemcpyAsync(row.data(), runner.device, sizeof(row), cudaMemcpyDeviceToHost, runner.stream));
            check(cudaStreamSynchronize(runner.stream));
            const auto path = std::filesystem::path(argv[2]) / (std::to_string(i) + "-l_out-0.f32");
            compare(row, read_row(path), "block 0", i);
        }
        if (argc >= 4) {
            strata::gigachat4::SparseMlaWorkspace workspace(16, runner.stream);
            strata::gigachat4::SparseAttention attention(file, 3, 16, runner.stream);
            for (size_t i = 0; i < tokens.size(); ++i) {
                const auto prefix = std::filesystem::path(argv[3]) / (std::to_string(i) + "-");
                auto row = read_row(prefix.string() + "attn_norm-3.f32");
                check(cudaMemcpyAsync(runner.device, row.data(), sizeof(row), cudaMemcpyHostToDevice, runner.stream));
                attention.step(workspace, runner.device, runner.device);
                check(cudaMemcpyAsync(row.data(), runner.device, sizeof(row), cudaMemcpyDeviceToHost, runner.stream));
                check(cudaStreamSynchronize(runner.stream));
                compare(row, read_row(prefix.string() + "attn_out-3.f32"), "sparse attention 3", i);
            }
        }
        if (argc == 5) {
            strata::gigachat4::MoeWorkspace workspace(runner.stream);
            strata::gigachat4::MoeFeedForward moe(file, 3);
            for (size_t i = 0; i < tokens.size(); ++i) {
                const auto prefix = std::filesystem::path(argv[4]) / (std::to_string(i) + "-");
                auto row = read_row(prefix.string() + "ffn_norm-3.f32");
                check(cudaMemcpyAsync(runner.device, row.data(), sizeof(row), cudaMemcpyHostToDevice, runner.stream));
                moe.step(workspace, runner.device, runner.device);
                check(cudaMemcpyAsync(row.data(), runner.device, sizeof(row), cudaMemcpyDeviceToHost, runner.stream));
                check(cudaStreamSynchronize(runner.stream));
                compare(row, read_row(prefix.string() + "ffn_out-3.f32"), "MoE 3", i);
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
