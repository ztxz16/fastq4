#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace q4_gguf_mmq {
// Shared Q8_0 projection interface. Resident experts can use three work
// lists, while streaming experts use the existing 16-row routing table.
struct Q8Projection {
    const uint8_t *const *weights;
    const void *input;
    void *output;
    const int *counts, *offsets, *tiles;
    int part, columns, width, capacity, tileCount;
    const int *routes = nullptr;
    int topk = 0;
    const int *middle = nullptr, *tileCounts = nullptr;
    int experts = 0, totalRoutes = 0;
    bool interleavedGate = false;
    // Optional streamed FP32 down projection, one writer per top-k slot.
    const int *destinations = nullptr;
    uint8_t *valid = nullptr;
};

// A device may be executing a binary built for a lower virtual SM.
bool HasQ8Mma();
void ProjectQ8(const Q8Projection &p, bool halfOutput, cudaStream_t stream);
} // namespace q4_gguf_mmq
