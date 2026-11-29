#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <vector>

namespace strata::gigachat4 {

enum class LayerKind { recurrent, sparse, mtp };

struct ModelLayout {
    uint64_t embedding;
    uint64_t vocabulary;
    uint64_t context;
    uint64_t index_top_k;
    std::vector<LayerKind> layers;
};

// This loader targets the layout of the 37B-A4B GGUF with an embedded draft block.
ModelLayout load_layout(const GgufFile& file);

}  // namespace strata::gigachat4
