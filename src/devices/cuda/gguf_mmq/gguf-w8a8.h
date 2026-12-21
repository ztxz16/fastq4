#pragma once
#include "core/environment.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct Q4CudaGGUFProjectionHooks;

namespace q4_gguf_mmq {

// DP4A MMQ quantizes activations. The SM120 TMA path also requantizes weights.
inline bool GgufW8A8Enabled() {
    static const bool enabled = [] {
        const char *value = ::q4core::Environment("FASTQ4_GGUF_W8A8");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

// Cold-expert compact Stream-K MMQ helper implemented in gguf-moe-grouped.cu.
void LaunchColdMmqStreamKCompactHalf(
    int type, const uint8_t *const *weights, int part,
    const void *qMmqIn, half *products,
    const int *counts, const int *coldOffsets,
    const int *tileExperts, const int *cursors, const int *tileMeta,
    int experts, int routes, int coldCapTiles, int columns, int width,
    int coldCapacity, int hotThresh, cudaStream_t stream);

size_t PrefillW8A8Sm120WorkspaceBytes(
    int gt, int dt, int rows, int hidden, int inter, int experts, int topk);

bool RunPrefillW8A8Sm120(
    const half *input, half *output, const uint8_t *const *weights,
    const int *indices, const float *scores, void *workspace, size_t workspaceBytes,
    int gt, int dt, int rows, int hidden, int inter, int experts, int topk,
    cudaEvent_t downWeightsReady, cudaStream_t stream);

bool TryRunDenseLinearW8A8Sm120(
    const half *input, const void *const *weights, half *const *outputs,
    const int *types, const int *widths, int jobs,
    int rows, int cols, size_t maxScratchBytes,
    const Q4CudaGGUFProjectionHooks *hooks, cudaStream_t stream);

} // namespace q4_gguf_mmq
