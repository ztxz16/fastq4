#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace fastq4 {
// Row-major FP32 logits. The optional per-row masks replace the scalar mask.
// Greedy scratch needs 2048 bytes per row and is reusable for confidence.
cudaError_t filterLogitsRows(const float *, float *, int, const uint8_t *, int, int rows=1, const int *masks=nullptr);
cudaError_t confidenceRows(const float *, int, int *, float *, int rows=1, float *peaks=nullptr);
cudaError_t greedyRows(const float *, int, void *, int *, const uint8_t *, int, int rows=1, const int *masks=nullptr);

// Immutable per-slot addresses. Convolution checkpoints occupy the first
// entries. Remaining entries describe the partial group of each QSA layer.
struct VerifyState {
    void *state, *backup;
    void *positions = nullptr;
    const void *raw = nullptr;
};
struct VerifyLayout {
    int conv, tails, convFloats, ratio, keyDim;
    const VerifyState *entries;
    const float *positions;
};
bool prepareVerifyState();
bool saveVerifyState(VerifyLayout layout);
bool repairVerifyTail(VerifyLayout layout, int position, int committed);
}
