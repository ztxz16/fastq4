#pragma once

#include <algorithm>

namespace fastq4 {
// Every full window has a fixed KV offset. Bound the number we retain,
// independently of the configured context length.
constexpr int maxPrefillWindows = 32;
constexpr int prefillGroupSize = 4;
constexpr int servingChunk(int context, int chunk, bool strict) {
    return std::min({context, chunk, strict ? 2048 : 256});
}
constexpr int servingPrefillRows(int context, int chunk) {
    return std::min(context, chunk * maxPrefillWindows);
}

// Full windows are followed by up to six short shapes at offset zero.
// For large batches avoid multiplying optional tail graphs by every slot.
constexpr int prefillGraphLimit(int full, int batch) {
    return batch > 16 ? std::max(14, full + 6) : std::max(24, full + 6);
}

// Strict replay can drain intermediate batches with a second graph.
// Keep the complete small-batch set and the peak batch. Otherwise the
// product of batch sizes, MTP widths and QSA layouts crowds out prefill.
constexpr int strictMtpStride(int batch, int context, int drafts) {
    return batch > 16 && (context > 8192 || drafts > 3) ? 8 : 1;
}

// Eight full windows fit the base batch allowance. Each additional
// executable costs about 8 MiB per slot, excluding shared scratch.
constexpr int extraGraphMiB(int context, int chunk, int batch) {
    if (chunk < 16) return 0;
    const int full = (servingPrefillRows(context, chunk) + chunk - 1) / chunk;
    const int base = prefillGraphLimit(8, batch);
    return std::max(0, prefillGraphLimit(full, batch) - base) * batch * 8;
}

constexpr int batchWorkspaceMiB(int batch) {
    return batch > 16 ? 2560 : batch >= 8 ? 1280 : 0;
}

constexpr int draftWorkspaceMiB(int batch, int context, int drafts, bool strictMtp) {
    if (!drafts) return 0;
    // Only discount the batch-dependent part of the estimate. Single
    // request graphs and the largest verifier still need full scratch.
    const int stride = strictMtp ? strictMtpStride(batch, context, drafts) : 1;
    return batch * ((stride > 1 ? 48 : 96) + 16 * drafts);
}
}
