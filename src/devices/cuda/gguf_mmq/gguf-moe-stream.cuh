#pragma once

#include "cuda_common.cuh"
#include <cuda_runtime_api.h>

namespace q4_gguf_mmq {
// Padded routes, not input tokens. Both are tile-aligned and below grid.y's
// 65535 limit. Keep hybrid_auto.py's streamed scratch bounds in sync.
constexpr int kV41StreamedRoutes = 4096;
constexpr int kV41DiskStreamedRoutes = 2048;
struct StreamedMoeBatch {
    int experts = 0, rows = 0;
    const uint8_t *const *weights = nullptr;
    const int *counts = nullptr, *offsets = nullptr, *tileExperts = nullptr, *routes = nullptr;
    int tiles[3]{}; // Compact 128, 64, 32-row tasks for direct D4 input.
    bool directD4 = false;
    bool compactScratch = false; // Valid routes replace full partial-output clearing.
    bool interleavedGate = false; // The projection reads native (gate,up) pairs in place.
    bool diskIQ1M = false; // Ordinary canonical disk gate; other callers retain MMQ policy.
};
enum class StreamedMoePhase { Prepare, Compute, Finish };
size_t StreamedMoeWorkspaceBytes(int rows, int hidden, int inter, int topk, int capacity, bool nativeV41 = false, bool compactScratch = false);
bool RunStreamedMoe(StreamedMoePhase phase, const q4core::Data &input,
    q4core::Data &gate, q4core::Data &output, void *workspace, int capacity,
    int hidden, int inter, int topk, int gateType, int downType,
    const StreamedMoeBatch &batch, const float *scores, bool glm5 = false,
    float swigluLimit = 0.0f, const int32_t *indices = nullptr, bool nativeV41 = false);

// Streamed experts can upload down weights while gate/up is computing.
// A null event means all weights are already ready on the calling stream.
bool RunGrouped(const q4core::Data &input, q4core::Data &gate,
    q4core::Data &output, const void *weightPointers, const int32_t *indices,
    const float *scores, void *workspace, int gateType, int downType,
    int hidden, int inter, int experts, int topk, bool deepSeekV41,
    float swigluLimit, cudaEvent_t downWeightsReady);
}
