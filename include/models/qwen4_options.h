#pragma once

namespace fastq4 {
// Copied to each model and TP rank before InitParams. The strict replay
// scheduler owns prefix reuse and selects from pre-captured draft widths.
struct Qwen4Options {
    int tp = 1, ep = 1, patches = 0;
    int mtp = 0, block = 0;
    float minP = 0.f; // -1 selects adaptive verification.
    bool strict = false, prefix = false;
    bool dspine2 = false;

    bool allowsTp2Mtp3Fusion() const noexcept {
        return tp == 2 && mtp == 3 && minP == 0.f && !strict;
    }
};
}
