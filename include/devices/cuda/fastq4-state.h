#pragma once

namespace fastq4 {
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
