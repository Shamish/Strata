#pragma once

#include <cuda_fp16.h>
#include <memory>

namespace strata::gigachat4 {

inline constexpr int mla_heads = 32;
inline constexpr int latent_width = 512;
inline constexpr int mla_key_width = 576;
inline constexpr int indexer_heads = 64;
inline constexpr int indexer_width = 128;
inline constexpr int indexer_top_k = 2048;
inline constexpr int indexer_query_tile = 8;

// Single-token MLA with absorbed keys and no expanded value cache. All tensor
// pointers are on the device. Both cache matrices contain exactly the causal
// prefix, in order. Q and indexer Q are stored head-major.
class SparseMlaWorkspace {
public:
    // Larger input batches are split into tiles bounded by query_rows.
    SparseMlaWorkspace(int context, cudaStream_t stream, int query_rows = indexer_query_tile);
    ~SparseMlaWorkspace();

    void attend(const __half* keys, const float* query, const __half* index_keys,
                const __half* index_query, const float* index_weights, float* output,
                int count, float scale);

    // Query row i attends through cache position past + i, inclusive.
    void attend_batch(const __half* keys, const float* query, const __half* index_keys,
                      const __half* index_query, const float* index_weights, float* output,
                      int past, int rows, float scale);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
