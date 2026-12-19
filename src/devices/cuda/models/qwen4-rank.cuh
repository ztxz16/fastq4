#pragma once
#include "qwen4-cache-address.cuh"
namespace {
    __device__ __forceinline__ uint32_t Qwen4QSAOrderedFloatBits(
            float value) {
        uint32_t bits = __float_as_uint(value);
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    }

    // Cache a decode row in registers across the four radix passes and
    // compaction. Each warp owns a contiguous block range and reads adjacent
    // scores in each iteration. cachedItems == 0 handles arbitrary row sizes.
    template <int cachedItems, int threads = 256>
    __device__ __forceinline__ void Qwen4QSARadixSelectRow(
            const float *row, int32_t *output, int rowBlocks, int selectedK) {
        constexpr int warps = threads / 32;
        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        if (rowBlocks <= selectedK) {
            for (int block = threadIdx.x; block < selectedK;
                 block += blockDim.x) {
                output[block] = block < rowBlocks ? block : -1;
            }
            return;
        }

        const int items = cachedItems > 0
            ? cachedItems : (rowBlocks + blockDim.x - 1) / blockDim.x;
        const int begin = warp * items * 32 + lane;
        uint32_t keys[cachedItems > 0 ? cachedItems : 1];
#pragma unroll
        for (int item = 0; item < cachedItems; item++) {
            const int block = begin + item * 32;
            keys[item] = block < rowBlocks
                ? Qwen4QSAOrderedFloatBits(row[block]) : 0u;
        }
        auto keyAt = [&](int item) {
            const int block = begin + item * 32;
            return cachedItems > 0 ? keys[item] : (block < rowBlocks
                ? Qwen4QSAOrderedFloatBits(row[block]) : 0u);
        };
        // Private warp histograms avoid inter-warp atomic contention.
        __shared__ uint32_t histogram[warps][256];
        __shared__ uint32_t prefix;
        __shared__ uint32_t remaining;
        __shared__ uint32_t foundUnique;
        __shared__ typename cub::BlockScan<uint32_t, threads>::TempStorage scan;
        __shared__ uint32_t warpHigher[warps];
        __shared__ uint32_t warpEqual[warps];
        __shared__ uint32_t warpPivotChosen[warps];
        __shared__ uint32_t warpOutputOffset[warps];
        if (threadIdx.x == 0) {
            prefix = 0;
            remaining = selectedK;
            foundUnique = 0;
        }
        __syncthreads();
        // Expanding all radix passes also keeps their derived keys live and
        // causes large register spills at long-context capacities.
#pragma unroll 1
        for (int round = 0; round < 4; round++) {
#pragma unroll
            for (int i = threadIdx.x; i < warps * 256; i += threads) {
                histogram[i / 256][i % 256] = 0;
            }
            __syncthreads();
            const int shift = 24 - round * 8;
            const uint32_t mask = round == 0
                ? 0u : (~0u << (32 - round * 8));
            const uint32_t currentPrefix = prefix;
#pragma unroll
            for (int item = 0; item < items; item++) {
                const int block = begin + item * 32;
                const uint32_t ordered = keyAt(item);
                if (block < rowBlocks &&
                    (ordered & mask) == currentPrefix) {
                    atomicAdd(
                        &histogram[warp][(ordered >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            const int bucket = 255 - threadIdx.x;
            const uint32_t currentRemaining = remaining;
            uint32_t count = 0;
            if (threadIdx.x < 256) {
#pragma unroll
                for (int w = 0; w < warps; w++) {
                    count += histogram[w][bucket];
                }
            }
            uint32_t higher;
            cub::BlockScan<uint32_t, threads>(scan).ExclusiveSum(count, higher);
            if (higher < currentRemaining &&
                higher + count >= currentRemaining) {
                prefix = currentPrefix | ((uint32_t)bucket << shift);
                remaining = currentRemaining - higher;
                if (count == 1 && round < 3) foundUnique = 1;
            }
            __syncthreads();
            if (foundUnique) {
                const uint32_t nextMask = ~0u << shift;
                const uint32_t target = prefix;
                __syncthreads(); // All warps read the same prefix before publishing the full key.
#pragma unroll
                for (int item = 0; item < items; item++) {
                    const int block = begin + item * 32;
                    if (block < rowBlocks) {
                        const uint32_t ordered = keyAt(item);
                        if ((ordered & nextMask) == target) {
                            prefix = ordered;
                        }
                    }
                }
                __syncthreads();
                break;
            }
        }

        const uint32_t pivot = prefix;
        uint32_t higher = 0;
        uint32_t equal = 0;
#pragma unroll
        for (int item = 0; item < items; item++) {
            const int block = begin + item * 32;
            const uint32_t ordered = keyAt(item);
            higher += block < rowBlocks && ordered > pivot;
            equal += block < rowBlocks && ordered == pivot;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            higher += __shfl_down_sync(0xffffffffu, higher, offset);
            equal += __shfl_down_sync(0xffffffffu, equal, offset);
        }
        if (lane == 0) {
            warpHigher[warp] = higher;
            warpEqual[warp] = equal;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t higherTotal = 0;
#pragma unroll
            for (int w = 0; w < warps; w++) {
                higherTotal += warpHigher[w];
            }
            uint32_t pivotRemaining = selectedK - higherTotal;
            uint32_t outputOffset = 0;
#pragma unroll
            for (int w = 0; w < warps; w++) {
                const uint32_t chosen = min(warpEqual[w], pivotRemaining);
                warpPivotChosen[w] = chosen;
                warpOutputOffset[w] = outputOffset;
                outputOffset += warpHigher[w] + chosen;
                pivotRemaining -= chosen;
            }
        }
        __syncthreads();

        // Compact in physical cache order. Earlier block ids win pivot ties,
        // both across warps and across successive ballots within a warp.
        uint32_t outputOffset = warpOutputOffset[warp];
        uint32_t pivotRemaining = warpPivotChosen[warp];
        const uint32_t lowerLanes = (1u << lane) - 1u;
#pragma unroll
        for (int item = 0; item < items; item++) {
            const int block = begin + item * 32;
            const uint32_t ordered = keyAt(item);
            const uint32_t equalMask = __ballot_sync(
                0xffffffffu, block < rowBlocks && ordered == pivot);
            const bool chosen = block < rowBlocks &&
                (ordered > pivot ||
                 (ordered == pivot &&
                  __popc(equalMask & lowerLanes) < pivotRemaining));
            const uint32_t chosenMask = __ballot_sync(0xffffffffu, chosen);
            if (chosen) {
                output[outputOffset + __popc(chosenMask & lowerLanes)] = block;
            }
            outputOffset += __popc(chosenMask);
            pivotRemaining -= min(pivotRemaining, (uint32_t)__popc(equalMask));
        }
    }

    // Two-pass 12-bit radix Top-K for multi-row prefill (SM70+).
    // Pass 1 builds a 4096-bin SMEM histogram over bits [31..20] using vectorized
    // float4 loads and warp-coalesced atomics on uniform runs. When the pivot bin
    // has <= MAX_CAND entries (the common case), Pass 2 collects strictly-higher
    // indices and pivot-bin candidates in a single global pass, resolves exact
    // 32-bit pivot & ascending-block-ID ties in SMEM, and bitonic-sorts the final
    // selectedK <= 512 indices. Skewed/constant rows fall back to exact 32-bit
    // multi-pass radix with identical tie-breaking and physical-order output.
    template <int THREADS = 512, int MAX_CAND = 2048>
    __device__ __forceinline__ void Qwen4QSARadixSelectFast2PassRow(
            const float * __restrict__ row, int32_t * __restrict__ output,
            int rowBlocks, int selectedK) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (rowBlocks <= selectedK) {
            for (int b = threadIdx.x; b < selectedK; b += THREADS) {
                output[b] = b < rowBlocks ? b : -1;
            }
            return;
        }

        constexpr int BINS = 4096;
        constexpr int WARPS = THREADS / 32;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;

        union SharedMem {
            uint32_t hist[BINS];
            struct {
                uint32_t candKey[MAX_CAND];
                int32_t  candIdx[MAX_CAND];
            } cand;
        };
        __shared__ SharedMem sm;
        __shared__ uint32_t subHist[256];
        __shared__ int32_t  outBuf[512];
        __shared__ typename cub::BlockScan<uint32_t, THREADS>::TempStorage scan;
        __shared__ uint32_t shPivotBin, shStrictHigher, shBucketCount, shZeroCount;
        __shared__ uint32_t shHiCount, shCandCount, shPrefix, shRem, shTiesTaken;
        __shared__ uint32_t shMinOrd, shMaxOrd;
        __shared__ uint32_t shWarpHigher[WARPS], shWarpEqual[WARPS];
        __shared__ uint32_t shWarpChosen[WARPS], shWarpOff[WARPS];

#pragma unroll
        for (int i = tid; i < BINS; i += THREADS) sm.hist[i] = 0;
        if (tid == 0) shZeroCount = 0;
        __syncthreads();

        const int vecCount = rowBlocks >> 2;
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        uint32_t localZero = 0;
        if (aligned16) {
            for (int i = tid; i < vecCount; i += THREADS) {
                const float4 v = row4[i];
                const uint32_t o0 = Qwen4QSAOrderedFloatBits(v.x);
                const uint32_t o1 = Qwen4QSAOrderedFloatBits(v.y);
                const uint32_t o2 = Qwen4QSAOrderedFloatBits(v.z);
                const uint32_t o3 = Qwen4QSAOrderedFloatBits(v.w);
                localZero += (o0 == 0x80000000u) + (o1 == 0x80000000u) +
                             (o2 == 0x80000000u) + (o3 == 0x80000000u);
                const uint32_t b0 = o0 >> 20;
                const uint32_t b1 = o1 >> 20;
                const uint32_t b2 = o2 >> 20;
                const uint32_t b3 = o3 >> 20;
                if (b0 == b1 && b1 == b2 && b2 == b3) {
                    const unsigned m = __match_any_sync(__activemask(), b0);
                    if (lane == (__ffs(m) - 1)) atomicAdd(&sm.hist[b0], 4u * __popc(m));
                } else {
                    atomicAdd(&sm.hist[b0], 1u);
                    atomicAdd(&sm.hist[b1], 1u);
                    atomicAdd(&sm.hist[b2], 1u);
                    atomicAdd(&sm.hist[b3], 1u);
                }
            }
            const int tailBase = vecCount << 2;
            if (tailBase + tid < rowBlocks) {
                const uint32_t o = Qwen4QSAOrderedFloatBits(row[tailBase + tid]);
                localZero += (o == 0x80000000u);
                atomicAdd(&sm.hist[o >> 20], 1u);
            }
        } else {
            for (int i = tid; i < rowBlocks; i += THREADS) {
                const uint32_t o = Qwen4QSAOrderedFloatBits(row[i]);
                localZero += (o == 0x80000000u);
                atomicAdd(&sm.hist[o >> 20], 1u);
            }
        }
        for (int off = 16; off > 0; off >>= 1) localZero += __shfl_down_sync(0xffffffffu, localZero, off);
        if (lane == 0 && localZero) atomicAdd(&shZeroCount, localZero);
        __syncthreads();

        constexpr int BPT = BINS / THREADS;
        const int baseBin = (BINS - 1) - tid * BPT;
        uint32_t localSum = 0;
        uint32_t vals[BPT];
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            vals[j] = sm.hist[baseBin - j];
            localSum += vals[j];
        }
        uint32_t prefixHigher = 0;
        cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(localSum, prefixHigher);
        if (prefixHigher < (uint32_t)selectedK && prefixHigher + localSum >= (uint32_t)selectedK) {
            uint32_t acc = prefixHigher;
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                const uint32_t c = vals[j];
                if (acc < (uint32_t)selectedK && acc + c >= (uint32_t)selectedK) {
                    shPivotBin = baseBin - j;
                    shStrictHigher = acc;
                    shBucketCount = c;
                    break;
                }
                acc += c;
            }
        }
        if (tid == 0) { shHiCount = 0; shCandCount = 0; }
        __syncthreads();

        const uint32_t pivotBin = shPivotBin;
        const uint32_t bucketCount = shBucketCount;

        if (bucketCount <= (uint32_t)MAX_CAND && selectedK <= 512) {
            auto emitItem = [&](uint32_t ord, int32_t idx) {
                const uint32_t bin = ord >> 20;
                if (bin > pivotBin) {
                    const uint32_t pos = atomicAdd(&shHiCount, 1u);
                    outBuf[pos] = idx;
                } else if (bin == pivotBin) {
                    const uint32_t pos = atomicAdd(&shCandCount, 1u);
                    sm.cand.candKey[pos] = ord;
                    sm.cand.candIdx[pos] = idx;
                }
            };
            if (aligned16) {
                for (int i = tid; i < vecCount; i += THREADS) {
                    const float4 v = row4[i];
                    const int base = i << 2;
                    emitItem(Qwen4QSAOrderedFloatBits(v.x), base + 0);
                    emitItem(Qwen4QSAOrderedFloatBits(v.y), base + 1);
                    emitItem(Qwen4QSAOrderedFloatBits(v.z), base + 2);
                    emitItem(Qwen4QSAOrderedFloatBits(v.w), base + 3);
                }
                const int tailBase = vecCount << 2;
                if (tailBase + tid < rowBlocks) {
                    emitItem(Qwen4QSAOrderedFloatBits(row[tailBase + tid]), tailBase + tid);
                }
            } else {
                for (int i = tid; i < rowBlocks; i += THREADS) {
                    emitItem(Qwen4QSAOrderedFloatBits(row[i]), i);
                }
            }
            __syncthreads();

            const uint32_t candN = shCandCount;
            const uint32_t need = (uint32_t)selectedK - shHiCount;

            if (need == candN) {
                for (uint32_t i = tid; i < candN; i += THREADS) {
                    outBuf[shHiCount + i] = sm.cand.candIdx[i];
                }
            } else {
                if (tid == 0) { shPrefix = pivotBin << 20; shRem = need; }
                __syncthreads();
                constexpr int shifts[3] = {16, 8, 0};
                constexpr uint32_t masks[3] = {0xfff00000u, 0xffff0000u, 0xffffff00u};
                constexpr uint32_t bitMask[3] = {0x0fu, 0xffu, 0xffu};
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int nb = (r == 0) ? 16 : 256;
                    if (tid < nb) subHist[tid] = 0;
                    __syncthreads();
                    const uint32_t curP = shPrefix;
                    const uint32_t curRem = shRem;
                    for (uint32_t i = tid; i < candN; i += THREADS) {
                        const uint32_t k = sm.cand.candKey[i];
                        if ((k & masks[r]) == curP) atomicAdd(&subHist[(k >> shifts[r]) & bitMask[r]], 1u);
                    }
                    __syncthreads();
                    const int b = (nb - 1) - tid;
                    const uint32_t c = (tid < nb) ? subHist[b] : 0u;
                    uint32_t hi = 0;
                    cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(c, hi);
                    if (tid < nb && hi < curRem && hi + c >= curRem) {
                        shPrefix = curP | ((uint32_t)b << shifts[r]);
                        shRem = curRem - hi;
                    }
                    __syncthreads();
                }
                const uint32_t pivot = shPrefix;
                if (tid == 0) shBucketCount = 0;
                __syncthreads();
                for (uint32_t i = tid; i < candN; i += THREADS) {
                    const uint32_t k = sm.cand.candKey[i];
                    if (k > pivot) {
                        const uint32_t pos = atomicAdd(&shHiCount, 1u);
                        outBuf[pos] = sm.cand.candIdx[i];
                    } else if (k == pivot) {
                        atomicAdd(&shBucketCount, 1u);
                    }
                }
                __syncthreads();
                const uint32_t tiesNeeded = (uint32_t)selectedK - shHiCount;
                const uint32_t eqCount = shBucketCount;
                if (tiesNeeded > 0) {
                    if (tiesNeeded == eqCount) {
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            if (sm.cand.candKey[i] == pivot) {
                                const uint32_t pos = atomicAdd(&shHiCount, 1u);
                                outBuf[pos] = sm.cand.candIdx[i];
                            }
                        }
                    } else {
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            sm.cand.candKey[i] = (sm.cand.candKey[i] == pivot)
                                ? (uint32_t)sm.cand.candIdx[i] : 0xffffffffu;
                        }
                        __syncthreads();
                        if (tid == 0) { shPrefix = 0; shRem = tiesNeeded; }
                        __syncthreads();
                        for (int r = 0; r < 4; ++r) {
                            const int shift = 24 - r * 8;
                            const uint32_t mask = (r == 0) ? 0u : (~0u << (32 - r * 8));
                            if (tid < 256) subHist[tid] = 0;
                            __syncthreads();
                            const uint32_t curP = shPrefix;
                            const uint32_t curRem = shRem;
                            for (uint32_t i = tid; i < candN; i += THREADS) {
                                const uint32_t idx = sm.cand.candKey[i];
                                if (idx != 0xffffffffu && (idx & mask) == curP) {
                                    atomicAdd(&subHist[(idx >> shift) & 0xffu], 1u);
                                }
                            }
                            __syncthreads();
                            const uint32_t c = (tid < 256) ? subHist[tid] : 0u;
                            uint32_t lo = 0;
                            cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(c, lo);
                            if (tid < 256 && lo < curRem && lo + c >= curRem) {
                                shPrefix = curP | ((uint32_t)tid << shift);
                                shRem = curRem - lo;
                            }
                            __syncthreads();
                        }
                        const uint32_t cutoffIdx = shPrefix;
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            const uint32_t idx = sm.cand.candKey[i];
                            if (idx <= cutoffIdx) {
                                const uint32_t pos = atomicAdd(&shHiCount, 1u);
                                outBuf[pos] = (int32_t)idx;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (tid >= selectedK) outBuf[tid] = 0x7fffffff;
            __syncthreads();
            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const int32_t a = outBuf[tid];
                        const int32_t b = outBuf[ixj];
                        const bool asc = ((tid & k) == 0);
                        if ((a > b) == asc) { outBuf[tid] = b; outBuf[ixj] = a; }
                    }
                    __syncthreads();
                }
            }
            if (tid < selectedK) output[tid] = outBuf[tid];
            return;
        }

        // Fast vectorized fallback when pivot bin exceeds MAX_CAND (e.g. ReLU=0 or tied rows).
        if (tid == 0) {
            shPrefix = pivotBin << 20;
            shRem = (uint32_t)selectedK - shStrictHigher;
            shMinOrd = 0xffffffffu;
            shMaxOrd = 0u;
        }
        __syncthreads();
        const bool allExactZero = (pivotBin == 0x800u && shZeroCount == bucketCount);
        if (allExactZero) {
            if (tid == 0) shPrefix = 0x80000000u;
            __syncthreads();
        } else {
            // Pass 2a: 12-bit histogram on bits [19..8] using sm.hist[4096] + min/max check.
#pragma unroll
            for (int i = tid; i < BINS; i += THREADS) sm.hist[i] = 0;
            __syncthreads();
            const uint32_t curP12 = shPrefix;
            const uint32_t curRem12 = shRem;
            uint32_t lMin = 0xffffffffu, lMax = 0u;
            auto acc12 = [&](uint32_t ord) {
                if ((ord & 0xfff00000u) == curP12) {
                    lMin = min(lMin, ord);
                    lMax = max(lMax, ord);
                    atomicAdd(&sm.hist[(ord >> 8) & 0xfffu], 1u);
                }
            };
            if (aligned16) {
                for (int i = tid; i < vecCount; i += THREADS) {
                    const float4 v = row4[i];
                    const uint32_t o0 = Qwen4QSAOrderedFloatBits(v.x);
                    const uint32_t o1 = Qwen4QSAOrderedFloatBits(v.y);
                    const uint32_t o2 = Qwen4QSAOrderedFloatBits(v.z);
                    const uint32_t o3 = Qwen4QSAOrderedFloatBits(v.w);
                    if (o0 == o1 && o1 == o2 && o2 == o3) {
                        if ((o0 & 0xfff00000u) == curP12) {
                            lMin = min(lMin, o0);
                            lMax = max(lMax, o0);
                            const uint32_t b = (o0 >> 8) & 0xfffu;
                            const unsigned m = __match_any_sync(__activemask(), b);
                            if (lane == (__ffs(m) - 1)) atomicAdd(&sm.hist[b], 4u * __popc(m));
                        }
                    } else {
                        acc12(o0); acc12(o1); acc12(o2); acc12(o3);
                    }
                }
                const int tailBase = vecCount << 2;
                if (tailBase + tid < rowBlocks) acc12(Qwen4QSAOrderedFloatBits(row[tailBase + tid]));
            } else {
                for (int i = tid; i < rowBlocks; i += THREADS) acc12(Qwen4QSAOrderedFloatBits(row[i]));
            }
            for (int off = 16; off > 0; off >>= 1) {
                lMin = min(lMin, __shfl_down_sync(0xffffffffu, lMin, off));
                lMax = max(lMax, __shfl_down_sync(0xffffffffu, lMax, off));
            }
            if (lane == 0) {
                if (lMin != 0xffffffffu) atomicMin(&shMinOrd, lMin);
                if (lMax != 0u) atomicMax(&shMaxOrd, lMax);
            }
            __syncthreads();
            if (shMinOrd == shMaxOrd) {
                if (tid == 0) shPrefix = shMinOrd;
                __syncthreads();
            } else {
                uint32_t lSum = 0;
#pragma unroll
                for (int j = 0; j < BPT; ++j) {
                    vals[j] = sm.hist[baseBin - j];
                    lSum += vals[j];
                }
                uint32_t pref = 0;
                cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(lSum, pref);
                if (pref < curRem12 && pref + lSum >= curRem12) {
                    uint32_t acc = pref;
#pragma unroll
                    for (int j = 0; j < BPT; ++j) {
                        const uint32_t c = vals[j];
                        if (acc < curRem12 && acc + c >= curRem12) {
                            shPrefix = curP12 | ((uint32_t)(baseBin - j) << 8);
                            shStrictHigher += acc;
                            shRem = curRem12 - acc;
                            break;
                        }
                        acc += c;
                    }
                }
                __syncthreads();
                // Pass 2b: 8-bit histogram on bits [7..0] using subHist[256].
                if (tid < 256) subHist[tid] = 0;
                __syncthreads();
                const uint32_t curP8 = shPrefix;
                const uint32_t curRem8 = shRem;
                auto acc8 = [&](uint32_t ord) {
                    if ((ord & 0xffffff00u) == curP8) {
                        const uint32_t b = ord & 0xffu;
                        const unsigned m = __match_any_sync(__activemask(), b);
                        if (lane == (__ffs(m) - 1)) atomicAdd(&subHist[b], __popc(m));
                    }
                };
                if (aligned16) {
                    for (int i = tid; i < vecCount; i += THREADS) {
                        const float4 v = row4[i];
                        acc8(Qwen4QSAOrderedFloatBits(v.x));
                        acc8(Qwen4QSAOrderedFloatBits(v.y));
                        acc8(Qwen4QSAOrderedFloatBits(v.z));
                        acc8(Qwen4QSAOrderedFloatBits(v.w));
                    }
                    const int tailBase = vecCount << 2;
                    if (tailBase + tid < rowBlocks) acc8(Qwen4QSAOrderedFloatBits(row[tailBase + tid]));
                } else {
                    for (int i = tid; i < rowBlocks; i += THREADS) acc8(Qwen4QSAOrderedFloatBits(row[i]));
                }
                __syncthreads();
                const int b8 = 255 - tid;
                const uint32_t c8 = (tid < 256) ? subHist[b8] : 0u;
                uint32_t hi8 = 0;
                cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(c8, hi8);
                if (tid < 256 && hi8 < curRem8 && hi8 + c8 >= curRem8) {
                    shPrefix = curP8 | (uint32_t)b8;
                    shStrictHigher += hi8;
                    shRem = curRem8 - hi8;
                }
                __syncthreads();
            }
        }
        const uint32_t pivot = shPrefix;
        if (selectedK <= 512) {
            const uint32_t tiesNeeded = (uint32_t)selectedK - shStrictHigher;
            if (tid == 0) { shHiCount = 0; shTiesTaken = 0; }
            __syncthreads();
            for (int base = 0; base < rowBlocks; base += THREADS) {
                const int b = base + tid;
                const bool valid = (b < rowBlocks);
                const uint32_t ord = valid ? Qwen4QSAOrderedFloatBits(row[b]) : 0u;
                if (valid && ord > pivot) {
                    const uint32_t pos = atomicAdd(&shHiCount, 1u);
                    outBuf[pos] = b;
                }
                const uint32_t taken = shTiesTaken;
                if (taken < tiesNeeded) {
                    const uint32_t needTies = tiesNeeded - taken;
                    const bool isEq = valid && (ord == pivot);
                    const uint32_t m = __ballot_sync(0xffffffffu, isEq);
                    if (lane == 0) shWarpEqual[warp] = __popc(m);
                    __syncthreads();
                    if (warp == 0) {
                        uint32_t c = (lane < WARPS) ? shWarpEqual[lane] : 0u;
                        uint32_t sum = c;
#pragma unroll
                        for (int s = 1; s < WARPS; s <<= 1) {
                            uint32_t v = __shfl_up_sync(0xffffffffu, sum, s);
                            if (lane >= s) sum += v;
                        }
                        if (lane < WARPS) shWarpOff[lane] = sum - c;
                        if (lane == WARPS - 1) shWarpChosen[0] = sum;
                    }
                    __syncthreads();
                    if (isEq) {
                        const uint32_t rk = shWarpOff[warp] + __popc(m & ((1u << lane) - 1u));
                        if (rk < needTies) {
                            const uint32_t pos = atomicAdd(&shHiCount, 1u);
                            outBuf[pos] = b;
                        }
                    }
                    if (tid == 0) shTiesTaken = taken + min(shWarpChosen[0], needTies);
                    __syncthreads();
                    if (shHiCount >= (uint32_t)selectedK) break;
                }
            }
            __syncthreads();
            if (tid >= selectedK) outBuf[tid] = 0x7fffffff;
            __syncthreads();
            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const int32_t a = outBuf[tid];
                        const int32_t b = outBuf[ixj];
                        const bool asc = ((tid & k) == 0);
                        if ((a > b) == asc) { outBuf[tid] = b; outBuf[ixj] = a; }
                    }
                    __syncthreads();
                }
            }
            if (tid < selectedK) output[tid] = outBuf[tid];
            return;
        }
        const int items = (rowBlocks + THREADS - 1) / THREADS;
        const int begin = warp * items * 32 + lane;
        uint32_t higher = 0, equal = 0;
        for (int item = 0; item < items; ++item) {
            const int b = begin + item * 32;
            if (b < rowBlocks) {
                const uint32_t ord = Qwen4QSAOrderedFloatBits(row[b]);
                higher += (ord > pivot);
                equal += (ord == pivot);
            }
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            higher += __shfl_down_sync(0xffffffffu, higher, offset);
            equal += __shfl_down_sync(0xffffffffu, equal, offset);
        }
        if (lane == 0) { shWarpHigher[warp] = higher; shWarpEqual[warp] = equal; }
        __syncthreads();
        if (tid == 0) {
            uint32_t ht = 0;
            for (int w = 0; w < WARPS; ++w) ht += shWarpHigher[w];
            uint32_t prem = (uint32_t)selectedK - ht, off = 0;
            for (int w = 0; w < WARPS; ++w) {
                const uint32_t ch = min(shWarpEqual[w], prem);
                shWarpChosen[w] = ch;
                shWarpOff[w] = off;
                off += shWarpHigher[w] + ch;
                prem -= ch;
            }
        }
        __syncthreads();
        uint32_t off = shWarpOff[warp], prem = shWarpChosen[warp];
        const uint32_t lowerLanes = (1u << lane) - 1u;
        for (int item = 0; item < items; ++item) {
            const int b = begin + item * 32;
            const uint32_t ord = b < rowBlocks ? Qwen4QSAOrderedFloatBits(row[b]) : 0u;
            const uint32_t eqMask = __ballot_sync(0xffffffffu, b < rowBlocks && ord == pivot);
            const bool chosen = b < rowBlocks &&
                (ord > pivot || (ord == pivot && __popc(eqMask & lowerLanes) < prem));
            const uint32_t chMask = __ballot_sync(0xffffffffu, chosen);
            if (chosen) output[off + __popc(chMask & lowerLanes)] = b;
            off += __popc(chMask);
            prem -= min(prem, (uint32_t)__popc(eqMask));
        }
#else
        Qwen4QSARadixSelectRow<0, THREADS>(row, output, rowBlocks, selectedK);
#endif
    }

} // namespace

