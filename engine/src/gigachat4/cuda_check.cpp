#include "strata/gigachat4/model.hpp"
#include "strata/gigachat4/gated_norm.cuh"
#include "strata/gigachat4/recurrent.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceFloats {
    float* data = nullptr;
    explicit DeviceFloats(const std::vector<float>& host) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), host.size() * sizeof(float)));
        const auto status = cudaMemcpy(data, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            cudaFree(data);
            check(status);
        }
    }
    ~DeviceFloats() { cudaFree(data); }
    DeviceFloats(const DeviceFloats&) = delete;
    DeviceFloats& operator=(const DeviceFloats&) = delete;
};

std::vector<float> read(const strata::GgufFile& file, const std::string& name, size_t count) {
    const auto* tensor = file.find(name);
    if (!tensor || tensor->type != 0 || tensor->elements() != count) throw std::runtime_error(name);
    std::vector<float> out(count);
    std::memcpy(out.data(), file.tensor_data(*tensor), count * sizeof(float));
    return out;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

void compare(const strata::GgufFile& file, const char* prefix, int width) {
    constexpr int rows = 5;
    constexpr int rank = 16;
    constexpr float epsilon = 1e-6f;
    const std::string name(prefix);
    const auto scale = read(file, name + ".weight", width);
    const auto up = read(file, name + "_gate_up.weight", width * rank);
    const auto down = read(file, name + "_gate_down.weight", width * rank);
    std::vector<float> input(rows * width);
    for (int row = 1; row < rows; ++row) {
        const double amplitude = std::pow(10.0, row - 3);
        for (int col = 0; col < width; ++col) {
            input[row * width + col] = amplitude * std::sin((row * width + col) * 0.17);
        }
    }

    DeviceFloats data(input), s(scale), u(up), d(down);
    DeviceFloats scratch(std::vector<float>(rows * strata::gigachat4::gated_norm_scratch_floats_per_row));
    check(strata::gigachat4::gated_norm_cuda(data.data, s.data, u.data, d.data, data.data, scratch.data,
                                           width, rows, epsilon, nullptr));
    std::vector<float> result(input.size());
    check(cudaMemcpy(result.data(), data.data, result.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_error = 0.0;
    for (int row = 0; row < rows; ++row) {
        const auto begin = input.begin() + row * width;
        const double ss = std::inner_product(begin, begin + width, begin, 0.0);
        const double rms = std::sqrt(ss / width + epsilon);
        std::vector<double> norm(width), gate(rank);
        for (int col = 0; col < width; ++col) norm[col] = begin[col] * scale[col] / rms;
        for (int k = 0; k < rank; ++k) {
            const double v = std::inner_product(norm.begin(), norm.end(), up.begin() + k * width, 0.0);
            gate[k] = v * sigmoid(v);
        }
        for (int col = 0; col < width; ++col) {
            const double p = std::inner_product(gate.begin(), gate.end(), down.begin() + col * rank, 0.0);
            const double expected = 2 * norm[col] * sigmoid(p);
            const double error = std::abs(result[row * width + col] - expected);
            if (!std::isfinite(error) || error > 4e-5 * std::max(1.0, std::abs(expected))) {
                throw std::runtime_error(name + ": CUDA differs from CPU reference");
            }
            max_error = std::max(max_error, error);
        }
    }
    std::printf("%s: width=%d, rows=%d, max absolute error %.3g\n", prefix, width, rows, max_error);
}

void compare_large_norm() {
    constexpr int rows = 65537;
    constexpr int width = 512;
    constexpr int rank = 16;
    constexpr float epsilon = 1e-6f;
    const auto magnitude = [](int row) { return (row % 19 + 1) * 0.0625f; };
    std::vector<float> input(static_cast<size_t>(rows) * width);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < width; ++col) {
            input[static_cast<size_t>(row) * width + col] = col % 2 ? -magnitude(row) : magnitude(row);
        }
    }

    DeviceFloats data(input), scale(std::vector<float>(width, 1.0f)), gates(std::vector<float>(rank * width));
    DeviceFloats scratch(std::vector<float>(rows * strata::gigachat4::gated_norm_scratch_floats_per_row));
    check(strata::gigachat4::gated_norm_cuda(data.data, scale.data, gates.data, gates.data, data.data,
                                            scratch.data, width, rows, epsilon, nullptr));

    std::vector<float> output(width);
    for (int row : {0, 65534, 65535, 65536}) {
        check(cudaMemcpy(output.data(), data.data + static_cast<size_t>(row) * width,
                         width * sizeof(float), cudaMemcpyDeviceToHost));
        const float x = magnitude(row);
        const float expected = x / std::sqrt(x * x + epsilon);
        for (int col = 0; col < width; ++col) {
            const float error = std::abs(output[col] - (col % 2 ? -expected : expected));
            if (!(error < 2e-6f)) throw std::runtime_error("GigaChat4 large in-place norm differs from reference");
        }
    }
    std::printf("GigaChat4 in-place gated norm: %d rows across grid.y boundary\n", rows);
}

void compare_recurrence(const strata::GgufFile& file) {
    constexpr int dim = 128;
    constexpr int key_heads = 16;
    constexpr int value_heads = 32;
    constexpr float epsilon = 1e-6f;
    const auto rms_weight = read(file, "blk.0.ssm_norm.weight", dim);
    std::vector<float> state(dim * value_heads * dim);
    std::vector<float> q(key_heads * dim), k(key_heads * dim);
    std::vector<float> v(value_heads * dim), z(v.size()), output(v.size());
    std::vector<float> log_decay(value_heads), beta(value_heads);
    DeviceFloats dstate(state), dq(q), dk(k), dv(v), dz(z);
    DeviceFloats ddecay(log_decay), dbeta(beta), dw(rms_weight), dout(output);
    std::vector<double> reference(state.size());

    const auto put = [](const DeviceFloats& device, const std::vector<float>& host) {
        check(cudaMemcpy(device.data, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    };
    double maximum = 0.0;
    for (int token = 0; token < 4; ++token) {
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = 0.1f * std::sin((i + 31 * token) * 0.037);
            k[i] = 0.1f * std::cos((i + 7 * token) * 0.021);
        }
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = std::sin((i + 21 * token) * 0.083);
            z[i] = std::cos((i + 13 * token) * 0.051);
        }
        for (int head = 0; head < value_heads; ++head) {
            log_decay[head] = -0.03f * (head + 1);
            beta[head] = 0.1f + 0.8f * head / value_heads;
        }
        put(dq, q);
        put(dk, k);
        put(dv, v);
        put(dz, z);
        put(ddecay, log_decay);
        put(dbeta, beta);
        check(strata::gigachat4::recurrent_step_cuda(dstate.data, dq.data, dk.data, dv.data, ddecay.data,
                                                    dbeta.data, dz.data, dw.data, dout.data, epsilon, nullptr));
        check(cudaMemcpy(output.data(), dout.data, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int head = 0; head < value_heads; ++head) {
            const int key_head = head / (value_heads / key_heads);
            const double decay = std::exp(static_cast<double>(log_decay[head]));
            std::vector<double> raw(dim);
            for (int col = 0; col < dim; ++col) {
                double previous = 0.0;
                for (int row = 0; row < dim; ++row) {
                    const size_t idx = (row * value_heads + head) * dim + col;
                    reference[idx] *= decay;
                    previous += reference[idx] * k[key_head * dim + row];
                }
                const double delta = (v[head * dim + col] - previous) * beta[head];
                for (int row = 0; row < dim; ++row) {
                    const size_t idx = (row * value_heads + head) * dim + col;
                    reference[idx] += k[key_head * dim + row] * delta;
                    raw[col] += reference[idx] * q[key_head * dim + row] / std::sqrt(dim);
                }
            }
            const double rms = std::sqrt(std::inner_product(raw.begin(), raw.end(), raw.begin(), 0.0) / dim + epsilon);
            for (int col = 0; col < dim; ++col) {
                const int off = head * dim + col;
                const double expected = 2 * raw[col] / rms * rms_weight[col] * sigmoid(z[off]);
                const double error = std::abs(output[off] - expected);
                if (!std::isfinite(error) || error > 4e-5 * std::max(1.0, std::abs(expected))) {
                    throw std::runtime_error("CUDA DeltaNet output differs from CPU reference");
                }
                maximum = std::max(maximum, error);
            }
        }
    }
    check(cudaMemcpy(state.data(), dstate.data, state.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < state.size(); ++i) {
        if (!std::isfinite(state[i]) || std::abs(state[i] - reference[i]) > 1e-6) {
            throw std::runtime_error("CUDA DeltaNet state differs from CPU reference");
        }
    }
    std::printf("DeltaNet: 4 tokens, 16 key heads, 32 value heads, max absolute output error %.3g\n", maximum);
}

void compare_batched_recurrence(const strata::GgufFile& file) {
    using namespace strata::gigachat4;
    constexpr int width = 128;
    constexpr int key_width = 16 * width;
    constexpr int heads = 32;
    constexpr int value_width = heads * width;
    constexpr int channels = 2 * key_width + value_width;
    constexpr int rows = 2 + recurrent_batch_rows + 5;
    constexpr float eps = 1e-6f;
    const auto wave = [](size_t size, float scale, double frequency) {
        std::vector<float> values(size);
        for (size_t i = 0; i < size; ++i) values[i] = scale * std::sin(i * frequency);
        return values;
    };

    const auto history = wave(3 * channels, 0.1f, 0.011);
    const auto state = wave(width * value_width, 0.01f, 0.017);
    const auto rms_weight = read(file, "blk.0.ssm_norm.weight", width);
    const auto weights = read(file, "blk.0.ssm_conv1d.weight", 4 * channels);
    const std::vector<float> empty_conv(rows * channels), empty_output(rows * value_width);
    const DeviceFloats qkv(wave(rows * channels, 0.5f, 0.007));
    const DeviceFloats z(wave(rows * value_width, 0.8f, 0.013));
    const DeviceFloats gate(std::vector<float>(rows * heads, -0.08f)), beta(std::vector<float>(rows * heads, 0.69f));
    const DeviceFloats dw(weights), rms(rms_weight);
    const DeviceFloats ref_history(history), ref_state(state), ref_conv(empty_conv), ref_out(empty_output);
    const DeviceFloats batch_history(history), batch_state(state), batch_conv(empty_conv), batch_out(empty_output);

    for (int i = 0; i < rows; ++i) {
        float* conv = ref_conv.data + i * channels;
        check(recurrent_conv_cuda(ref_history.data, qkv.data + i * channels, dw.data, conv, nullptr));
        check(recurrent_step_cuda(ref_state.data, conv, conv + key_width, conv + 2 * key_width,
                                  gate.data + i * heads, beta.data + i * heads, z.data + i * value_width,
                                  rms.data, ref_out.data + i * value_width, eps, nullptr));
    }
    int offset = 0;
    for (int count : {2, recurrent_batch_rows, 5}) {
        check(recurrent_batch_cuda(batch_history.data, batch_state.data, qkv.data + offset * channels, dw.data,
                                   batch_conv.data + offset * channels, gate.data + offset * heads,
                                   beta.data + offset * heads, z.data + offset * value_width,
                                   rms.data, batch_out.data + offset * value_width, eps, count, nullptr));
        offset += count;
    }

    const auto identical = [](const char* name, const DeviceFloats& expected, const DeviceFloats& actual, size_t count) {
        std::vector<float> reference(count), output(count);
        const size_t bytes = count * sizeof(float);
        check(cudaMemcpy(reference.data(), expected.data, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(output.data(), actual.data, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(reference.data(), output.data(), bytes) != 0) throw std::runtime_error(name);
    };
    identical("batched convolution mismatch", ref_conv, batch_conv, empty_conv.size());
    identical("batched convolution history mismatch", ref_history, batch_history, history.size());
    identical("batched recurrence output mismatch", ref_out, batch_out, empty_output.size());
    identical("batched recurrence state mismatch", ref_state, batch_state, state.size());
    std::printf("batched GigaChat4 GDN bit-exact over %d rows (2 + %d + 5)\n", rows, recurrent_batch_rows);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: strata-gigachat4-cuda-check MODEL.gguf\n");
        return 2;
    }
    try {
        const strata::GgufFile file(argv[1]);
        strata::gigachat4::load_layout(file);
        compare(file, "blk.3.attn_kv_a_norm", 512);
        compare(file, "blk.3.attn_q_a_norm", 1536);
        compare(file, "blk.0.attn_norm", 2560);
        compare_large_norm();
        compare_recurrence(file);
        compare_batched_recurrence(file);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
