#include "strata/gigachat4/model.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: strata-gigachat4-check MODEL.gguf\n");
        return 2;
    }
    try {
        const strata::GgufFile file(argv[1]);
        const auto layout = strata::gigachat4::load_layout(file);
        using strata::gigachat4::LayerKind;
        const auto layers = [&](LayerKind kind) { return std::count(layout.layers.begin(), layout.layers.end(), kind); };
        std::printf("gigachat4: %zu tensors, %td recurrent, %td sparse, %td MTP, context %llu\n",
                    file.tensors().size(), layers(LayerKind::recurrent), layers(LayerKind::sparse),
                    layers(LayerKind::mtp), static_cast<unsigned long long>(layout.context));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
