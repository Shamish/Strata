#include "strata/gigachat4/moe.cuh"

#include "device_weights.cuh"
#include "strata/kernels/native_moe.hpp"
#include <cublas_v2.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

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
constexpr int route_threads = 128;
constexpr int route_items = 2;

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
    using Sort = cub::BlockRadixSort<float, route_threads, route_items, int>;
    __shared__ Sort::TempStorage sort;
    __shared__ float probability[expert_count];
    __shared__ int chosen[selected];
    const int lane = threadIdx.x, row = blockIdx.x;
    float scores[route_items];
    int indices[route_items];

#pragma unroll
    for (int j = 0; j < route_items; ++j) {
        const int i = lane * route_items + j;
        indices[j] = i;
        scores[j] = -INFINITY;
        if (i < expert_count) {
            const float p = 1.0f / (1.0f + expf(-logits[row * expert_count + i]));
            probability[i] = p;
            scores[j] = p + bias[i];
        }
    }
    // Radix sort is stable, so equal scores retain expert-ID order.
    Sort(sort).SortDescending(scores, indices);
#pragma unroll
    for (int j = 0; j < route_items; ++j) {
        const int i = lane * route_items + j;
        if (i < selected) chosen[i] = indices[j];
    }
    __syncthreads();
    if (lane < selected) {
        float total = 0.0f;
        for (int j = 0; j < selected; ++j) total += probability[chosen[j]];
        ids[row * selected + lane] = chosen[lane];
        weights[row * selected + lane] = probability[chosen[lane]] * (scale / fmaxf(total, 6.103515625e-5f));
    }
}

// Each selected slot contributes one bit. A scan compacts groups of up to
// four slots for each expert. Scatter destinations retain their original order.
template <int MaxRows, int Shards>
__global__ void group_experts(const int32_t* ids, int slots, kernels::IndexedExpertGroup* groups, int32_t* group_count) {
    static_assert(expert_count % Shards == 0);
    constexpr int experts_per_shard = expert_count / Shards;
    constexpr int mask_words = (selected * MaxRows + 63) / 64;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ Scan::TempStorage scan;
    __shared__ unsigned long long by_expert[experts_per_shard][mask_words];
    __shared__ int first_group;
    const int lane = threadIdx.x;
    const int first_expert = blockIdx.x * experts_per_shard;
    if (lane < experts_per_shard) {
        for (int i = 0; i < mask_words; ++i) by_expert[lane][i] = 0;
    }
    __syncthreads();
    for (int slot = lane; slot < slots; slot += threads) {
        const int local_expert = ids[slot] - first_expert;
        if (local_expert >= 0 && local_expert < experts_per_shard) {
            atomicOr(&by_expert[local_expert][slot / 64], 1ull << (slot % 64));
        }
    }
    __syncthreads();

    const int words = (slots + 63) / 64;
    unsigned long long masks[mask_words]{};
    int occurrences = 0;
    if (lane < experts_per_shard) {
        for (int i = 0; i < words; ++i) {
            masks[i] = by_expert[lane][i];
            occurrences += __popcll(masks[i]);
        }
    }
    constexpr int members = kernels::expert_group_slots;
    const int n = (occurrences + members - 1) / members;
    int offset, total;
    Scan(scan).ExclusiveSum(n, offset, total);
    if constexpr (Shards == 1) {
        if (lane == 0) *group_count = total;
    } else {
        if (lane == 0) first_group = atomicAdd(group_count, total);
        __syncthreads();
        offset += first_group;
    }

    int word = 0;
    for (int j = 0; j < n; ++j) {
        kernels::IndexedExpertGroup group;
        group.expert = first_expert + lane;
        for (int i = 0; i < members; ++i) {
            while (word < words && !masks[word]) ++word;
            group.slots[i] = word < words ? word * 64 + __ffsll(masks[word]) - 1 : -1;
            if (word < words) masks[word] &= masks[word] - 1;
        }
        groups[offset + j] = group;
    }
}

}  // namespace

struct MoeWorkspace::Impl {
    cudaStream_t stream;
    const int batch_rows;
    Blas blas;

    Buffer quantized{batch_rows * std::max(kernels::native_q8_1_bytes(embedding),
                                              kernels::native_q8_1_bytes(expert_width, selected))};
    Buffer groups{selected * batch_rows * sizeof(kernels::IndexedExpertGroup)}, group_count{sizeof(int32_t)};
    Buffer logits{expert_count * batch_rows * sizeof(float)}, ids{selected * batch_rows * sizeof(int32_t)}, weights{selected * batch_rows * sizeof(float)};
    Buffer routed_gate{expert_width * selected * batch_rows * sizeof(float)}, routed_up{expert_width * selected * batch_rows * sizeof(float)};
    Buffer routed_down{embedding * selected * batch_rows * sizeof(float)};
    Buffer shared_a{expert_width * batch_rows * sizeof(float)}, shared_b{expert_width * batch_rows * sizeof(float)}, shared_out{embedding * batch_rows * sizeof(float)};

    Impl(cudaStream_t s, int rows) : stream(s), batch_rows(detail::validated_batch_rows(rows)), blas(s) {}
};

struct MoeFeedForward::Impl {
    std::string prefix;
    float expert_clamp, shared_clamp, weight_scale;
    Weight router, bias, gate, up, down, shared_gate, shared_up, shared_down;

    Impl(const GgufFile& f, int layer)
        : prefix(prefix_for(layer)),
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

    void project_routed(MoeWorkspace::Impl& scratch, const Weight& weight, Buffer& output, int slots, int slots_per_input, bool grouped) {
        const auto stream = scratch.stream;
        if (grouped) {
            kernels::native_mmvq_q4_q6_grouped(weight.type, weight.storage.data(), scratch.quantized.data(), output.floats(),
                scratch.groups.as<kernels::IndexedExpertGroup>(), scratch.group_count.as<int32_t>(), weight.width, weight.rows,
                slots, slots_per_input, stream);
        } else {
            kernels::native_mmvq_q4_q6_indexed(weight.type, weight.storage.data(), scratch.quantized.data(), output.floats(),
                scratch.ids.as<int32_t>(), weight.width, weight.rows, slots, slots_per_input, stream);
        }
    }

    void step(MoeWorkspace::Impl& scratch, const float* input, float* output, int rows) {
        if (rows <= 0 || rows > scratch.batch_rows) throw std::runtime_error("Invalid GigaChat4 MoE batch");
        const auto stream = scratch.stream;
        constexpr float alpha = 1.0f, beta = 0.0f;
        // Use the decode accumulator for routing. Small score differences can change the selected experts.
        for (int row = 0; row < rows; ++row) {
            check_blas(cublasSgemv(scratch.blas.handle, CUBLAS_OP_T, embedding, expert_count,
                &alpha, router.storage.floats(), embedding, input + row * embedding, 1,
                &beta, scratch.logits.floats() + row * expert_count, 1));
        }
        route<<<rows, route_threads, 0, stream>>>(scratch.logits.floats(), bias.storage.floats(), scratch.ids.as<int32_t>(),
                                            scratch.weights.floats(), weight_scale);
        check(cudaGetLastError());

        kernels::native_quantize_q8_1_batch(input, scratch.quantized.data(), embedding, rows, stream);
        const int slots = selected * rows;
        const bool grouped = rows > max_mtp_drafts + 1 && gate.type == 12 && up.type == 12;
        if (grouped) {
            const auto* ids = scratch.ids.as<int32_t>();
            auto* groups = scratch.groups.as<kernels::IndexedExpertGroup>();
            auto* count = scratch.group_count.as<int32_t>();
            if (rows <= 128) {
                group_experts<128, 1><<<1, threads, 0, stream>>>(ids, slots, groups, count);
            } else {
                // Split the masks to keep the same shared-memory footprint at 256 rows.
                check(cudaMemsetAsync(count, 0, sizeof(*count), stream));
                group_experts<max_prefill_rows, 2><<<2, threads, 0, stream>>>(ids, slots, groups, count);
            }
            check(cudaGetLastError());
        }
        project_routed(scratch, gate, scratch.routed_gate, slots, selected, grouped);
        project_routed(scratch, up, scratch.routed_up, slots, selected, grouped);
        shared_gate.project(scratch.quantized.data(), scratch.shared_a.floats(), stream, rows);
        shared_up.project(scratch.quantized.data(), scratch.shared_b.floats(), stream, rows);

        const int routed_values = expert_width * slots;
        detail::clamped_swiglu<<<routed_values / threads, threads, 0, stream>>>(
            scratch.routed_gate.floats(), scratch.routed_up.floats(), expert_clamp, routed_values);
        check(cudaGetLastError());
        kernels::native_quantize_q8_1_batch(scratch.routed_gate.floats(), scratch.quantized.data(), expert_width, slots, stream);
        project_routed(scratch, down, scratch.routed_down, slots, 1, grouped);

        const int shared_values = expert_width * rows;
        detail::clamped_swiglu<<<shared_values / threads, threads, 0, stream>>>(
            scratch.shared_a.floats(), scratch.shared_b.floats(), shared_clamp, shared_values);
        check(cudaGetLastError());
        kernels::native_quantize_q8_1_batch(scratch.shared_a.floats(), scratch.quantized.data(), expert_width, rows, stream);
        shared_down.project(scratch.quantized.data(), scratch.shared_out.floats(), stream, rows);

        kernels::native_moe_combine_multi(scratch.routed_down.floats(), scratch.weights.floats(), scratch.shared_out.floats(),
                                         output, embedding, selected, rows, stream);
    }
};

MoeWorkspace::MoeWorkspace(cudaStream_t stream) : MoeWorkspace(stream, default_prefill_rows) {}
MoeWorkspace::MoeWorkspace(cudaStream_t stream, int batch_rows)
    : impl_(std::make_unique<Impl>(stream, batch_rows)) {}
MoeWorkspace::~MoeWorkspace() = default;

MoeFeedForward::MoeFeedForward(const GgufFile& f, int layer) : impl_(std::make_unique<Impl>(f, layer)) {}
MoeFeedForward::~MoeFeedForward() = default;
void MoeFeedForward::step(MoeWorkspace& workspace, const float* input, float* output, int rows) {
    impl_->step(*workspace.impl_, input, output, rows);
}

}  // namespace strata::gigachat4
