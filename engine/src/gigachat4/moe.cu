#include "strata/gigachat4/moe.cuh"

#include "device_weights.cuh"
#include "strata/kernels/native_moe.hpp"
#include <cublas_v2.h>

namespace strata::gigachat4 {
namespace {

using detail::Buffer;
using detail::Weight;
using detail::check;

constexpr int embedding = 2560;
constexpr int expert_count = 192;
constexpr int expert_width = 768;
constexpr int selected = 8;
constexpr int threads = 256;

std::string prefix_for(int layer) {
    if (layer <= 0 || layer >= 32) throw std::runtime_error("GigaChat4 layer has no routed experts");
    return "blk." + std::to_string(layer) + ".";
}

float clamp_value(const GgufFile& f, const char* name, int layer) {
    const auto* v = f.get(name);
    if (!v || v->type != MetaType::ARRAY || v->elem != MetaType::F32 ||
        v->items.size() <= static_cast<size_t>(layer) ||
        !std::isfinite(v->items[layer].f) || v->items[layer].f <= 0)
        throw std::runtime_error(std::string("Invalid GigaChat4 clamp: ") + name);
    return v->items[layer].f;
}

float routing_scale(const GgufFile& f) {
    const auto* scale = f.get("gigachat4.expert_weights_scale");
    const auto* norm = f.get("gigachat4.expert_weights_norm");
    if (!scale || scale->type != MetaType::F32 || !std::isfinite(scale->f) || scale->f <= 0 ||
        !norm || norm->type != MetaType::BOOL || !norm->u) {
        throw std::runtime_error("Invalid GigaChat4 expert normalization");
    }
    return scale->f;
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("GigaChat4 router cuBLAS error " + std::to_string(status));
}

struct Blas {
    explicit Blas(cudaStream_t stream) {
        check_blas(cublasCreate(&handle));
        const auto status = cublasSetStream(handle, stream);
        if (status != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handle);
            check_blas(status);
        }
    }
    ~Blas() { cublasDestroy(handle); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    cublasHandle_t handle = nullptr;
};

__global__ void route(const float* logits, const float* bias, int32_t* ids, float* weights, float scale) {
    __shared__ float score[threads], probability[expert_count];
    __shared__ int index[threads];
    const int i = threadIdx.x;
    logits += blockIdx.x * expert_count;
    ids += blockIdx.x * selected;
    weights += blockIdx.x * selected;
    float s = -INFINITY;
    if (i < expert_count) {
        const float p = 1.0f / (1.0f + expf(-logits[i]));
        probability[i] = p;
        s = p + bias[i];
    }
    score[i] = s;
    index[i] = i;
    __syncthreads();

    for (int width = 2; width <= threads; width *= 2) {
        for (int stride = width / 2; stride > 0; stride /= 2) {
            const int j = i ^ stride;
            if (i < j) {
                const bool i_preferred = score[i] > score[j] || (score[i] == score[j] && index[i] < index[j]);
                if (i_preferred != ((i & width) == 0)) {
                    const float other_score = score[j];
                    const int other_index = index[j];
                    score[j] = score[i];
                    index[j] = index[i];
                    score[i] = other_score;
                    index[i] = other_index;
                }
            }
            __syncthreads();
        }
    }

    if (i < selected) {
        float total = 0.0f;
        for (int j = 0; j < selected; ++j) total += probability[index[j]];
        ids[i] = index[i];
        weights[i] = probability[index[i]] * (scale / fmaxf(total, 6.103515625e-5f));
    }
}

}  // namespace

struct MoeFeedForward::Impl {
    std::string prefix;
    cudaStream_t stream;
    Blas blas;
    float expert_clamp, shared_clamp, weight_scale;
    Weight router, bias, gate, up, down, shared_gate, shared_up, shared_down;

    Buffer quantized{prefill_rows * std::max(kernels::native_q8_1_bytes(embedding),
                                              kernels::native_q8_1_bytes(expert_width, selected))};
    Buffer logits{expert_count * prefill_rows * sizeof(float)}, ids{selected * prefill_rows * sizeof(int32_t)}, weights{selected * prefill_rows * sizeof(float)};
    Buffer routed_gate{expert_width * selected * prefill_rows * sizeof(float)}, routed_up{expert_width * selected * prefill_rows * sizeof(float)};
    Buffer routed_down{embedding * selected * prefill_rows * sizeof(float)};
    Buffer shared_a{expert_width * prefill_rows * sizeof(float)}, shared_b{expert_width * prefill_rows * sizeof(float)}, shared_out{embedding * prefill_rows * sizeof(float)};

    Impl(const GgufFile& f, int layer, cudaStream_t s)
        : prefix(prefix_for(layer)), stream(s), blas(s),
          expert_clamp(clamp_value(f, "gigachat4.swiglu_clamp_exp", layer)),
          shared_clamp(clamp_value(f, "gigachat4.swiglu_clamp_shexp", layer)),
          weight_scale(routing_scale(f)), router(f, prefix + "ffn_gate_inp.weight"), bias(f, prefix + "exp_probs_b.bias"),
          gate(f, prefix + "ffn_gate_exps.weight"), up(f, prefix + "ffn_up_exps.weight"),
          down(f, prefix + "ffn_down_exps.weight"), shared_gate(f, prefix + "ffn_gate_shexp.weight"),
          shared_up(f, prefix + "ffn_up_shexp.weight"), shared_down(f, prefix + "ffn_down_shexp.weight") {
        if (router.type != 0 || (gate.type != 12 && gate.type != 14) || (up.type != 12 && up.type != 14) ||
            (down.type != 12 && down.type != 14))
            throw std::runtime_error("Unsupported GigaChat4 MoE tensor quantization");
    }

    void project_routed(const Weight& weight, Buffer& output, int slots, int slots_per_input) {
        kernels::native_mmvq_q4_q6_indexed(weight.type, weight.storage.data(), quantized.data(), output.floats(),
            ids.as<int32_t>(), weight.width, weight.rows, slots, slots_per_input, stream);
    }

    void step(const float* input, float* output, int rows) {
        if (rows <= 0 || rows > prefill_rows) throw std::runtime_error("Invalid GigaChat4 MoE batch");
        constexpr float alpha = 1.0f, beta = 0.0f;
        // Use the decode accumulator for routing. Small score differences can change the selected experts.
        for (int row = 0; row < rows; ++row) {
            check_blas(cublasSgemv(blas.handle, CUBLAS_OP_T, embedding, expert_count,
                &alpha, router.storage.floats(), embedding, input + row * embedding, 1,
                &beta, logits.floats() + row * expert_count, 1));
        }
        route<<<rows, threads, 0, stream>>>(logits.floats(), bias.storage.floats(), ids.as<int32_t>(),
                                            weights.floats(), weight_scale);
        check(cudaGetLastError());

        kernels::native_quantize_q8_1(input, quantized.data(), embedding, rows, stream);
        const int slots = selected * rows;
        project_routed(gate, routed_gate, slots, selected);
        project_routed(up, routed_up, slots, selected);
        shared_gate.project(quantized.data(), shared_a.floats(), stream, rows);
        shared_up.project(quantized.data(), shared_b.floats(), stream, rows);

        const int routed_values = expert_width * slots;
        detail::clamped_swiglu<<<routed_values / threads, threads, 0, stream>>>(
            routed_gate.floats(), routed_up.floats(), expert_clamp, routed_values);
        check(cudaGetLastError());
        kernels::native_quantize_q8_1_batch(routed_gate.floats(), quantized.data(), expert_width, slots, stream);
        project_routed(down, routed_down, slots, 1);

        const int shared_values = expert_width * rows;
        detail::clamped_swiglu<<<shared_values / threads, threads, 0, stream>>>(
            shared_a.floats(), shared_b.floats(), shared_clamp, shared_values);
        check(cudaGetLastError());
        kernels::native_quantize_q8_1(shared_a.floats(), quantized.data(), expert_width, rows, stream);
        shared_down.project(quantized.data(), shared_out.floats(), stream, rows);

        kernels::native_moe_combine_multi(routed_down.floats(), weights.floats(), shared_out.floats(),
                                         output, embedding, selected, rows, stream);
    }
};

MoeFeedForward::MoeFeedForward(const GgufFile& f, int layer, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(f, layer, stream)) {}
MoeFeedForward::~MoeFeedForward() = default;
void MoeFeedForward::step(const float* input, float* output, int rows) { impl_->step(input, output, rows); }

}  // namespace strata::gigachat4
