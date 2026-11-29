#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace strata::gigachat4 {

class SparseTopK {
public:
    SparseTopK(int capacity, cudaStream_t stream);
    ~SparseTopK();

    // Scores and IDs are on the device. IDs must be in input order. Ties
    // retain that order, just as in CUB's stable descending radix sort.
    const int* select(const float* scores, const int* ids, int count);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::gigachat4
