#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>

// Borrowed per-rank activation workspace. No weights or allocations are owned
// by this descriptor. Its producer and consumer use the same ordered stream.
struct Q4MoePreparedInput {
    uint8_t *values = nullptr, *scales = nullptr;
    int *counters = nullptr;
    uint64_t *epoch = nullptr;
    int rows = 0;
    bool routed = false;
    // An EP consumer owns 32 full experts and consumes swizzled eight-row K32 tiles.
    int epRank = -1;
    // Consumer preference decided during backend setup, before graph capture.
    bool preferFusedSelection = false;
    bool overlapVerifyGate = false;
    int *indices = nullptr, *jobs = nullptr, *count = nullptr;
    int *unique = nullptr, *experts = nullptr, *members = nullptr, *rowCounts = nullptr;
    float *scores = nullptr;
    const float *bias = nullptr;
    int needNorm = 1;
    float routeScale = 1.f;
    // Optional block-128 image in the consumer's existing gate scratch.
    // Eight or sixteen rows with 4112-byte stride, followed by 32 x capacity
    // FP32 scales. Wide producers write only this image, not the legacy xq/xs.
    uint8_t *block128 = nullptr;
    static constexpr size_t Block128Bytes = 33920;
    size_t Block128Size() const { return Block128Bytes * (rows > 8 ? 2 : 1); }
    struct Range { const void *data; size_t bytes; };
    void Ranges(Range (&ranges)[4]) const {
        ranges[0] = {values, size_t(values && rows > 0 ? (epRank >= 0 ? 8 : rows) : 0) * 4096};
        ranges[1] = {scales, size_t(scales && rows > 0 ? (epRank >= 0 ? 8 : rows) : 0) * (epRank >= 0 ? 2048 : 128)};
        ranges[2] = {counters, size_t(epRank >= 0 ? 2048 : 256) * sizeof(int)};
        ranges[3] = {epoch, sizeof(uint64_t)};
    }
    void RoutingRanges(Range (&ranges)[9]) const {
        ranges[0] = {indices, size_t(rows > 0 ? rows : 0) * 8 * sizeof(int)};
        ranges[1] = {scores, size_t(rows > 0 ? rows : 0) * 8 * sizeof(float)};
        ranges[2] = {jobs, size_t(epRank >= 0 ? 0 : 64) * sizeof(int)};
        ranges[3] = {count, epRank >= 0 ? 0 : sizeof(int)};
        ranges[4] = {unique, sizeof(int)};
        const size_t maxExperts = epRank >= 0 ? 32 : 64;
        ranges[5] = {experts, maxExperts * sizeof(int)};
        ranges[6] = {members, maxExperts * 8 * sizeof(int)};
        ranges[7] = {rowCounts, size_t(epRank >= 0 ? 0 : 64) * sizeof(int)};
        ranges[8] = {bias, bias ? 256 * sizeof(float) : 0};
    }
    static bool Disjoint(Range a, Range b) {
        if (!a.bytes || !b.bytes) return true;
        const uintptr_t x = uintptr_t(a.data), y = uintptr_t(b.data);
        return x <= y ? y - x >= a.bytes : x - y >= b.bytes;
    }
    bool Disjoint(const void *data, size_t bytes) const {
        Range ranges[4]; Ranges(ranges);
        for (auto range : ranges) if (!Disjoint(range, {data, bytes})) return false;
        if (block128 && !Disjoint({block128, Block128Size()}, {data, bytes})) return false;
        if (routed) {
            Range routing[9]; RoutingRanges(routing);
            for (auto range : routing) if (!Disjoint(range, {data, bytes})) return false;
        }
        return true;
    }
    bool Valid(int count) const {
        if (epRank < -1 || (epRank >= 0 && (epRank >= 8 || count > 8 || !routed || block128))) return false;
        if (count < 2 || count > 16 || rows != count || !counters || !epoch ||
            (uintptr_t(values) & 15) || (uintptr_t(scales) & 3) ||
            (uintptr_t(counters) & 3) || (uintptr_t(epoch) & 7)) return false;
        // A wide descriptor cannot advertise the separate eight-row buffers.
        if (rows > 8 ? (values || scales || !block128 || routed) : (!values || !scales)) return false;
        Range ranges[4]; Ranges(ranges);
        for (int i = 0; i < 4; ++i) {
            if (uintptr_t(ranges[i].data) > UINTPTR_MAX - ranges[i].bytes) return false;
            for (int j = 0; j < i; ++j) if (!Disjoint(ranges[i], ranges[j])) return false;
        }
        if (block128) {
            if (rows < 4 || (uintptr_t(block128) & 15) ||
                uintptr_t(block128) > UINTPTR_MAX - Block128Size()) return false;
            for (auto base : ranges) if (!Disjoint(base, {block128, Block128Size()})) return false;
        }
        if (routed) {
            if (!std::isfinite(routeScale)) return false;
            Range routing[9]; RoutingRanges(routing);
            for (int i = 0; i < 9; ++i) {
                const auto range = routing[i];
                if (!range.bytes) continue;
                if (!range.data || (uintptr_t(range.data) & 3) ||
                    uintptr_t(range.data) > UINTPTR_MAX - range.bytes) return false;
                if (block128 && !Disjoint(range, {block128, Block128Size()})) return false;
                for (auto base : ranges) if (!Disjoint(base, range)) return false;
                for (int j = 0; j < i; ++j) if (!Disjoint(routing[j], range)) return false;
            }
        }
        return true;
    }
};

// Built-in SM103 specializations. Admission probes never allocate weights or
// launch kernels. The caller must select one backend for the entire TP group.
