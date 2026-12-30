#pragma once

#include <algorithm>

namespace fastq4 {
// Every full window has a fixed KV offset. Bound the number we retain,
// independently of the configured context length.
constexpr int maxPrefillWindows = 32;
// One FP16 expert stack (gate, up, down), shared by all prefill layers.
constexpr int expertStageMiB = 256 * 3 * 512 * 2048 / (1024 * 1024 / 2);
// Include the packed prefill workspace and the MTP weights that do not
// participate in expert placement. Keep the same expert budget when a
// resident N-gram table enables a wider window.
constexpr int stackedWorkspaceMiB(int chunk) {
    return expertStageMiB + 2048 + std::max(0, 4096 - chunk) * 270 / 1024;
}
constexpr int stackedPrefillRows(int context) {
    return std::min(context, 16384);
}
constexpr int prefillGroupSize = 4;
constexpr int servingChunk(int context, int chunk, bool strict, int batch, bool hostTable) {
    // Multi-slot graphs share the 2K grouped prefill path. A single pinned
    // table can feed a full 4K graph without doubling the disk read batch.
    const int limit = !strict ? 256 : batch == 1 && hostTable && chunk >= 4096 ? 4096 : 2048;
    return std::min({context, chunk, limit});
}
constexpr int servingPrefillRows(int context, int chunk) {
    return std::min(context, chunk * maxPrefillWindows);
}

// Avoid multiplying optional tail graphs by every slot in a batch.
constexpr int fineTailSpan(int rows, int batch, int chunk) {
    return batch == 1 && (chunk == 2048 || chunk == 4096) ? std::min(rows, 8192) : 0;
}

// Spend spare memory only after the normal captures. Stop on the first
// failure. Bound the number of extra graphs independently of context size.
template<class Add>
void extraPrefillWindows(int rows, int fine, bool prefix, Add add) {
    if (!fine) return;
    const int span = std::min(rows, 24576);
    // Bridge odd 1K boundaries to the next 2K/4K window.
    if (prefix)
        for (int at = 1024; at + 1024 <= span; at += 2048)
            if (!add(at, 1024)) return;
    // A binary remainder can use n rows at any multiple of 2*n. Prefer
    // coarse tails since they avoid the most small verification launches.
    for (int n = 1024; n >= 256; n /= 2) {
        const int end = n == 1024 ? std::min(rows, 32768) : span;
        for (int at = fine; at + n < end; at += 2*n)
            if (!add(at, n)) return;
    }
    for (int at = 2048; at + 32 <= span; at += 2048)
        if (!add(at, 32)) return;
}

// Windows are ordered by absolute offset, widest first at each offset.
// This same walk plans a cache hit and replays it without allocating.
template<class Windows, class Visit>
int walkPrefill(const Windows &windows, int position, int end, Visit visit) {
    for (const auto &w : windows) {
        if (w->start > position) break;
        if (w->start != position || w->rows > end - position) continue;
        visit(*w);
        position += w->rows;
        if (position == end) break;
    }
    return position;
}

template<class Windows>
bool reusePrefill(const Windows &windows, int cached, int end) {
    if (!cached || cached == end || windows.empty()) return cached != 0;
    auto ignore = [](const auto &) {};
    const int warm = walkPrefill(windows, cached, end, ignore);
    if (warm == end) return true;
    const int cold = walkPrefill(windows, 0, end, ignore);
    // A small verification row can cost tens of times a full prefill row.
    // Compare *additional* uncovered rows, not the suffix common to both.
    constexpr int tailRowCost = 32;
    return cold - warm <= cached / tailRowCost;
}

// After two full MTP matches skip the confidence reduction and D2H copy
// until the first miss. Never use a partially filled round to enter this path.
struct FullDraftStreak {
    int matches = 0;
    bool active() const { return matches >= 2; }
    void observe(int limit, int accepted) {
        matches = accepted == limit ? std::min(matches + 1, 2) : 0;
    }
};

constexpr int prefillGraphLimit(int full, int batch, int chunk) {
    // Besides offset zero, an n-row tail can follow any multiple of 2*n.
    const int span = fineTailSpan(full * chunk, batch, chunk);
    const int fine = span ? span/2048 + span/1024 + span/512 - 3 : (chunk == 4096 ? 1 : 0);
    const int tails = (chunk == 4096 ? std::min(full * 2, maxPrefillWindows) : 0) + fine;
    return batch > 16 ? std::max(14, full + 6) : std::max(24, full + 6 + tails);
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
    const int base = batch > 16 ? 14 : 24;
    return std::max(0, prefillGraphLimit(full, batch, chunk) - base) * batch * 8;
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
