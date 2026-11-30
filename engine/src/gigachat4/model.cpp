#include "strata/gigachat4/model.hpp"

#include <initializer_list>
#include <string>
#include <utility>

namespace strata::gigachat4 {
namespace {

constexpr uint64_t block_count = 33;
constexpr uint64_t embedding = 2560;
constexpr uint64_t vocab = 128256;
constexpr uint64_t gate_rank = 16;
constexpr uint64_t dense_width = 8192;
constexpr uint64_t expert_width = 768;
constexpr uint64_t experts = 192;
constexpr uint64_t query_rank = 1536;
constexpr uint64_t kv_rank = 512;
constexpr uint64_t heads = 32;
constexpr uint64_t rope_dim = 64;
constexpr uint64_t value_dim = 128;
constexpr uint64_t index_heads = 64;
constexpr uint64_t index_dim = 128;

void expect_number(const GgufFile& file, const char* suffix, uint64_t expected) {
    const std::string key = std::string("gigachat4.") + suffix;
    const auto* entry = file.get(key);
    if (!entry || entry->type != MetaType::U32 || entry->u != expected) {
        throw std::runtime_error("GigaChat4: expected " + key + " = " + std::to_string(expected));
    }
}

const std::vector<MetaValue>& flags(const GgufFile& file, const char* name, size_t count) {
    const auto* entry = file.get(name);
    if (!entry || entry->type != MetaType::ARRAY || entry->elem != MetaType::BOOL || entry->items.size() != count) {
        throw std::runtime_error(std::string("GigaChat4: invalid layer flags in ") + name);
    }
    return entry->items;
}

void expect_tensor(const GgufFile& file, const std::string& name, std::initializer_list<uint64_t> shape,
                   bool fp32 = false) {
    const auto* tensor = file.find(name);
    if (!tensor || !std::equal(shape.begin(), shape.end(), tensor->shape.begin(), tensor->shape.end())) {
        throw std::runtime_error("GigaChat4: missing tensor or incorrect shape: " + name);
    }
    int block_elements = 0;
    int block_bytes = 0;
    if ((fp32 && tensor->type != 0) ||
        !block_geometry(tensor->type, block_elements, block_bytes) || *shape.begin() % block_elements != 0) {
        throw std::runtime_error("GigaChat4: unsupported tensor storage: " + name);
    }
    const uint64_t bytes = tensor->elements() / block_elements * block_bytes;
    const uint64_t data_bytes = file.file_size() - file.data_start();
    if (tensor->offset > data_bytes || bytes > data_bytes - tensor->offset) {
        throw std::runtime_error("GigaChat4: incomplete tensor data: " + name);
    }
}

void expect_norm(const GgufFile& file, const std::string& name, uint64_t width) {
    expect_tensor(file, name + ".weight", {width}, true);
    expect_tensor(file, name + "_gate_up.weight", {width, gate_rank}, true);
    expect_tensor(file, name + "_gate_down.weight", {gate_rank, width}, true);
}

void expect_sparse_attention(const GgufFile& f, const std::string& p) {
    expect_norm(f, p + "attn_q_a_norm", query_rank);
    expect_norm(f, p + "attn_kv_a_norm", kv_rank);
    expect_tensor(f, p + "attn_q_a.weight", {embedding, query_rank});
    expect_tensor(f, p + "attn_q_b.weight", {query_rank, heads * (value_dim + rope_dim)});
    expect_tensor(f, p + "attn_kv_a_mqa.weight", {embedding, kv_rank + rope_dim});
    expect_tensor(f, p + "attn_k_b.weight", {value_dim, kv_rank, heads});
    expect_tensor(f, p + "attn_v_b.weight", {kv_rank, value_dim, heads});
    expect_tensor(f, p + "attn_gate.weight", {embedding, heads * value_dim});
    expect_tensor(f, p + "attn_output.weight", {heads * value_dim, embedding});
    expect_tensor(f, p + "indexer.attn_q_b.weight", {query_rank, index_heads * index_dim});
    expect_tensor(f, p + "indexer.attn_k.weight", {embedding, index_dim});
    expect_tensor(f, p + "indexer.k_norm.weight", {index_dim}, true);
    expect_tensor(f, p + "indexer.proj.weight", {embedding, index_heads});
}

void expect_recurrent_attention(const GgufFile& f, const std::string& p) {
    expect_tensor(f, p + "attn_qkv.weight", {embedding, 8192});
    expect_tensor(f, p + "attn_gate.weight", {embedding, 4096});
    expect_tensor(f, p + "ssm_conv1d.weight", {4, 8192}, true);
    expect_tensor(f, p + "ssm_a", {32}, true);
    expect_tensor(f, p + "ssm_dt.bias", {32}, true);
    expect_tensor(f, p + "ssm_alpha.weight", {embedding, 32});
    expect_tensor(f, p + "ssm_beta.weight", {embedding, 32});
    expect_tensor(f, p + "ssm_norm.weight", {128}, true);
    expect_tensor(f, p + "ssm_out.weight", {4096, embedding});
}

void expect_experts(const GgufFile& f, const std::string& p) {
    expect_tensor(f, p + "ffn_gate_inp.weight", {embedding, experts});
    expect_tensor(f, p + "exp_probs_b.bias", {experts}, true);
    expect_tensor(f, p + "ffn_gate_exps.weight", {embedding, expert_width, experts});
    expect_tensor(f, p + "ffn_up_exps.weight", {embedding, expert_width, experts});
    expect_tensor(f, p + "ffn_down_exps.weight", {expert_width, embedding, experts});
    expect_tensor(f, p + "ffn_gate_shexp.weight", {embedding, expert_width});
    expect_tensor(f, p + "ffn_up_shexp.weight", {embedding, expert_width});
    expect_tensor(f, p + "ffn_down_shexp.weight", {expert_width, embedding});
}

}  // namespace

ModelLayout load_layout(const GgufFile& file) {
    const auto* arch = file.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "gigachat4") {
        throw std::runtime_error("GigaChat4: expected general.architecture = gigachat4");
    }
    for (const auto& [key, value] : std::initializer_list<std::pair<const char*, uint64_t>>{
             {"block_count", block_count}, {"nextn_predict_layers", 1}, {"leading_dense_block_count", 1},
             {"context_length", 1048576}, {"embedding_length", embedding}, {"vocab_size", vocab},
             {"norm_gate_rank", gate_rank}, {"feed_forward_length", dense_width}, {"expert_count", experts},
             {"expert_used_count", 8}, {"expert_gating_func", 2}, {"expert_feed_forward_length", expert_width},
             {"expert_shared_count", 1}, {"expert_shared_feed_forward_length", expert_width},
             {"attention.head_count", heads}, {"attention.head_count_kv", 1},
             {"attention.q_lora_rank", query_rank}, {"attention.kv_lora_rank", kv_rank},
             {"attention.key_length", kv_rank + rope_dim}, {"attention.value_length", kv_rank},
             {"attention.key_length_mla", value_dim + rope_dim}, {"attention.value_length_mla", value_dim},
             {"rope.dimension_count", rope_dim}, {"attention.indexer.head_count", index_heads},
             {"attention.indexer.key_length", index_dim}, {"attention.indexer.top_k", 2048},
             {"ssm.conv_kernel", 4}, {"ssm.state_size", 128}, {"ssm.group_count", 16},
             {"ssm.time_step_rank", 32}, {"ssm.inner_size", 4096}}) {
        expect_number(file, key, value);
    }

    const auto& recurrent = flags(file, "gigachat4.attention.recurrent_layers", block_count);
    const auto& indexer = flags(file, "gigachat4.attention.indexer.types", block_count - 1);
    expect_tensor(file, "token_embd.weight", {embedding, vocab});
    if (file.find("output.weight")) expect_tensor(file, "output.weight", {embedding, vocab});
    expect_norm(file, "output_norm", embedding);

    ModelLayout layout{embedding, vocab, 1048576, 2048, {}};
    for (size_t i = 0; i < block_count; ++i) {
        const bool draft = i == block_count - 1;
        const bool linear = !draft && i % 4 != 3;
        if (bool(recurrent[i].u) != linear || (!draft && bool(indexer[i].u) == linear)) {
            throw std::runtime_error("GigaChat4: incorrect attention flags in block " + std::to_string(i));
        }
        const std::string p = "blk." + std::to_string(i) + ".";
        for (const char* norm : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"}) {
            expect_norm(file, p + norm, embedding);
        }
        if (linear) expect_recurrent_attention(file, p);
        else expect_sparse_attention(file, p);
        if (i == 0 || draft) {
            expect_tensor(file, p + "ffn_up.weight", {embedding, dense_width});
            expect_tensor(file, p + "ffn_gate.weight", {embedding, dense_width});
            expect_tensor(file, p + "ffn_down.weight", {dense_width, embedding});
        } else {
            expect_experts(file, p);
        }
        if (draft) {
            expect_tensor(file, p + "nextn.eh_proj.weight", {2 * embedding, embedding});
            expect_norm(file, p + "nextn.enorm", embedding);
            expect_norm(file, p + "nextn.hnorm", embedding);
            const auto head_norm = p + "nextn.shared_head_norm";
            if (file.find(head_norm + ".weight") || file.find(head_norm + "_gate_up.weight") ||
                file.find(head_norm + "_gate_down.weight")) {
                expect_norm(file, head_norm, embedding);
            }
            if (file.find(p + "nextn.embed_tokens.weight")) {
                expect_tensor(file, p + "nextn.embed_tokens.weight", {embedding, vocab});
            }
            if (file.find(p + "nextn.shared_head_head.weight")) {
                expect_tensor(file, p + "nextn.shared_head_head.weight", {embedding, vocab});
            }
        }
        layout.layers.push_back(draft ? LayerKind::mtp : linear ? LayerKind::recurrent : LayerKind::sparse);
    }
    return layout;
}

}  // namespace strata::gigachat4
