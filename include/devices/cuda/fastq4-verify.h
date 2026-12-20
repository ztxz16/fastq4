#pragma once
#include <cstdint>

namespace fastq4 {
// A DFlash block contains at most seven proposals and one bonus row.
struct VerifyCandidates {
    static constexpr int rows = 8, width = 64;
    int count[rows], ids[rows][width];
    float scores[rows][width];
};

struct VerifyFilter {
    int mask[VerifyCandidates::rows];
    float temperature;
    int k;
};

// The caller owns both scratch areas and the pinned result through completion
// on the per-thread stream. Neither the logits nor the proposal are overwritten.
bool collectCandidates(const float *logits, const uint8_t *blocked, VerifyFilter filter,
        int rows, int vocab, float *scratch, void *radix, VerifyCandidates *device,
        VerifyCandidates *host);
}
