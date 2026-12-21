// Vocabulary sampling, draft proposals and target rejection.
#define FASTQ4_CUDA_NO_MALLOC_CHECK_MACRO
#include "cuda_common.cuh"
#include "devices/cuda/sampling_api.cuh"
#include "qwen4-layout.cuh"
#include "cuda-mtp.cuh"
#include "devices/cuda/qwen4-fusion-kernels.h"
#include <math_constants.h>
#include <cooperative_groups.h>
#include "devices/cuda/cuda-device-scope.h"
#include "devices/cuda/cuda-token-constraint.h"
#include "devices/cuda/cuda-event.h"
#include "devices/cuda/cuda-graph-workspace.h"
#include "utils/dflash_sampling.h"
#include "devices/cuda/fastq4-verify.h"
#include "utils/utils.h"
#include <random>
#include <chrono>
#include <mutex>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <vector>
#include <cuda_fp8.h>
#include "sampling.cuh"

struct Q4FloatSoftmaxInput {
    const float *data;
    __device__ float operator()(int row, int index, int vocab) const {
        return data[(size_t)row * vocab + index];
    }
};
struct Q4BF16BiasSoftmaxInput {
    const __nv_bfloat16 *base, *bias;
    const uint32_t *mask;
    int step, steps;
    __device__ float operator()(int row, int index, int vocab) const {
        if (!(mask[(size_t)row * ((vocab + 31) / 32) + index / 32] & (uint32_t(1) << (index % 32))))
            return -INFINITY;
        float value = __bfloat162float(base[((size_t)row * steps + step) * vocab + index]) +
                      __bfloat162float(bias[(size_t)row * vocab + index]);
        // Preserve the existing BF16 bias addition before FP32 temperature softmax.
        return __bfloat162float(__float2bfloat16_rn(value));
    }
};
template <int BLOCK_THREADS, typename Input>
__device__ void Q4TemperatureSoftmaxBody(Input input, float *probs,
                                            const float *temperatures, int vocabSize) {
    int bid = blockIdx.x;
    float invTemp = temperatures ? 1.0f / temperatures[bid] : 1.0f;
    float *output = probs + (long long)bid * vocabSize;

    __shared__ float sMaxVal;
    __shared__ float sSumExp;

    float localMax = -1e30f;
    for (int i = threadIdx.x; i < vocabSize; i += BLOCK_THREADS) {
        localMax = fmaxf(localMax, input(bid, i, vocabSize) * invTemp);
    }
    typedef cub::BlockReduce<float, BLOCK_THREADS> BlockReduce;
    __shared__ typename BlockReduce::TempStorage tempStorage;
    float blockMax = BlockReduce(tempStorage).Reduce(localMax, MaxReduceOp{});
    if (threadIdx.x == 0) sMaxVal = blockMax;
    __syncthreads();
    float maxVal = sMaxVal;

    float localSum = 0.0f;
    for (int i = threadIdx.x; i < vocabSize; i += BLOCK_THREADS) {
        localSum += expf(__fmul_rn(input(bid, i, vocabSize), invTemp) - maxVal);
    }
    __syncthreads();
    float blockSum = BlockReduce(tempStorage).Sum(localSum);
    if (threadIdx.x == 0) sSumExp = blockSum;
    __syncthreads();
    float sumExp = sSumExp;

    float invSum = 1.0f / sumExp;
    for (int i = threadIdx.x; i < vocabSize; i += BLOCK_THREADS) {
        output[i] = expf(__fmul_rn(input(bid, i, vocabSize), invTemp) - maxVal) * invSum;
    }
}
template <int BLOCK_THREADS>
__global__ void Q4TemperatureSoftmaxKernel(float *logits, float *probs, float *temperatures, int vocabSize) {
    Q4TemperatureSoftmaxBody<BLOCK_THREADS>(Q4FloatSoftmaxInput{logits}, probs, temperatures, vocabSize);
}
__global__ void Q4BF16BiasTemperatureSoftmaxKernel(Q4BF16BiasSoftmaxInput input,
        float *probs, const float *temperatures, int vocabSize) {
    Q4TemperatureSoftmaxBody<1024>(input, probs, temperatures, vocabSize);
}

// Parallelize wide proposal rows without changing the 1024-lane sum or the
// Philox draw. The final pass writes directly into the retained rejection chain.
constexpr int kProposalTile = 4096;
__global__ void Q4ProposalTileMax(Q4BF16BiasSoftmaxInput input, const float *temperatures,
        float *maxima, int vocab) {
    const int row = blockIdx.y, first = blockIdx.x * kProposalTile;
    const float invTemp = 1.f / temperatures[row];
    float largest = -1.e30f;
    for (int i = first + threadIdx.x; i < min(vocab, first + kProposalTile); i += blockDim.x)
        largest = fmaxf(largest, input(row, i, vocab) * invTemp);
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    const float maximum = Reduce(storage).Reduce(largest, MaxReduceOp{});
    if (threadIdx.x == 0) maxima[size_t(row) * gridDim.x + blockIdx.x] = maximum;
}
// Warps read separate vocabulary stripes in parallel. The first warp then
// sums each of its 32 lanes in the original order, including across tiles.
constexpr int kProposalLanes = 32, kProposalThreads = 256, kProposalMaxStripes = 256;
__global__ void Q4ProposalLaneSums(Q4BF16BiasSoftmaxInput input, const float *temperatures,
        const float *maxima, float *sums, float *probs, int vocab, int tiles, int stride) {
    const int row = blockIdx.y, tid = threadIdx.x;
    const int lane = blockIdx.x * kProposalLanes + tid % kProposalLanes;
    float maximum = -1.e30f;
    for (int i = tid; i < tiles; i += kProposalThreads)
        maximum = fmaxf(maximum, maxima[size_t(row) * tiles + i]);
    using Reduce = cub::BlockReduce<float, kProposalThreads>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float rowMax;
    maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
    if (tid == 0) rowMax = maximum;
    __syncthreads();
    extern __shared__ float values[];
    const float invTemp = 1.f / temperatures[row];
    const int stripes = (vocab - 1) / 1024 + 1;
    float sum = 0.f;
    for (int first = 0; first < stripes; first += kProposalMaxStripes) {
        const int count = min(stripes - first, kProposalMaxStripes);
        for (int stripe = tid / kProposalLanes; stripe < count; stripe += kProposalThreads / kProposalLanes) {
            const int i = (first + stripe) * 1024 + lane;
            const float value = i < vocab ? expf(__fmul_rn(input(row, i, vocab), invTemp) - rowMax) : 0.f;
            values[stripe * kProposalLanes + tid % kProposalLanes] = value;
            if (i < vocab) probs[size_t(row) * stride + i] = value;
        }
        __syncthreads();
        if (tid < kProposalLanes)
            for (int stripe = 0; stripe < count; ++stripe) sum += values[stripe * kProposalLanes + tid];
        if (first + count < stripes) __syncthreads();
    }
    if (tid < kProposalLanes) sums[size_t(row) * 1024 + lane] = sum;
}
__global__ void Q4NormalizeProposal(const float *sums, float *probs, int *sampleRows,
        int vocab, int stride) {
    const int row = blockIdx.y, first = blockIdx.x * kProposalTile;
    using Reduce = cub::BlockReduce<float, 1024>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float inverse;
    const float sum = Reduce(storage).Sum(sums[size_t(row) * 1024 + threadIdx.x]);
    if (threadIdx.x == 0) {
        inverse = 1.f / sum;
        if (!blockIdx.x) sampleRows[row] = row * (stride / vocab);
    }
    __syncthreads();
    for (int i = first + threadIdx.x; i < min(vocab, first + kProposalTile); i += 1024)
        probs[size_t(row) * stride + i] *= inverse;
}

__device__ __forceinline__ float2 Q4AddBf16PairToFloat2(uint32_t aBits, uint32_t bBits) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162 *>(&aBits);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(&bBits);
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(__hadd2(a, b));
#else
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    return make_float2(__bfloat162float(__float2bfloat16_rn(fa.x + fb.x)),
                       __bfloat162float(__float2bfloat16_rn(fa.y + fb.y)));
#endif
}

template<int THREADS, int TILE>
__global__ void Q4ProposalPartialKernel(Q4BF16BiasSoftmaxInput input, const float *temperatures,
        float2 *partials, int vocab, int chunks) {
    static_assert(TILE == THREADS * 16);
    const int row = blockIdx.y, begin = blockIdx.x * TILE;
    const float invTemp = 1.0f / temperatures[row];
    const size_t baseOff = (size_t(row) * input.steps + input.step) * vocab;
    const size_t biasOff = size_t(row) * vocab;
    const size_t maskOff = size_t(row) * ((vocab + 31) / 32);
    const bool vecAligned = ((uintptr_t(input.base + baseOff) | uintptr_t(input.bias + biasOff)) & 15) == 0 && (vocab & 7) == 0;
    float values[16];
    float maximum = -INFINITY;
    if (vecAligned) {
        const auto *baseVec = reinterpret_cast<const uint4 *>(input.base + baseOff);
        const auto *biasVec = reinterpret_cast<const uint4 *>(input.bias + biasOff);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int v = begin + (g * THREADS + threadIdx.x) * 8;
            if (v < vocab) {
                const uint4 a = baseVec[v >> 3];
                const uint4 b = biasVec[v >> 3];
                const uint32_t m = input.mask[maskOff + (v >> 5)] >> (v & 24);
                const float2 p0 = Q4AddBf16PairToFloat2(a.x, b.x);
                const float2 p1 = Q4AddBf16PairToFloat2(a.y, b.y);
                const float2 p2 = Q4AddBf16PairToFloat2(a.z, b.z);
                const float2 p3 = Q4AddBf16PairToFloat2(a.w, b.w);
                const float raw[8] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float val = (m & (1u << k)) ? raw[k] : -INFINITY;
                    values[g * 8 + k] = val;
                    maximum = fmaxf(maximum, val);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) values[g * 8 + k] = -INFINITY;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int v = begin + threadIdx.x + i * THREADS;
            values[i] = v < vocab ? input(row, v, vocab) : -INFINITY;
            maximum = fmaxf(maximum, values[i]);
        }
    }
    using Reduce = cub::BlockReduce<float, THREADS>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float tileMax;
    maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
    if (threadIdx.x == 0) tileMax = maximum;
    __syncthreads();
    float sum = 0.0f;
    if (isfinite(tileMax)) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) sum += __expf((values[i] - tileMax) * invTemp);
    }
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[size_t(row) * chunks + blockIdx.x] = make_float2(tileMax, sum);
}

template<int THREADS, int TILE>
__global__ void Q4ProposalNormalizeKernel(Q4BF16BiasSoftmaxInput input, const float *temperatures,
        const float2 *partials, float *probs, int *sampleRows, int vocab, int chunks, int stride) {
    static_assert(TILE == THREADS * 16);
    const int row = blockIdx.y, begin = blockIdx.x * TILE;
    const float invTemp = 1.0f / temperatures[row];
    const float2 *stats = partials + size_t(row) * chunks;
    float maximum = -INFINITY;
    for (int i = threadIdx.x; i < chunks; i += THREADS) maximum = fmaxf(maximum, stats[i].x);
    using Reduce = cub::BlockReduce<float, THREADS>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float rowMax, inverseSum;
    maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
    if (threadIdx.x == 0) {
        rowMax = maximum;
        if (!blockIdx.x) sampleRows[row] = row * (stride / vocab);
    }
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < chunks; i += THREADS)
        if (stats[i].y > 0.0f) sum += stats[i].y * expf((stats[i].x - rowMax) * invTemp);
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) inverseSum = sum > 0.0f ? 1.0f / sum : 0.0f;
    __syncthreads();
    const size_t baseOff = (size_t(row) * input.steps + input.step) * vocab;
    const size_t biasOff = size_t(row) * vocab;
    const size_t maskOff = size_t(row) * ((vocab + 31) / 32);
    float *outRow = probs + size_t(row) * stride;
    const bool vecAligned = ((uintptr_t(input.base + baseOff) | uintptr_t(input.bias + biasOff) | uintptr_t(outRow)) & 15) == 0 && (vocab & 7) == 0;
    if (vecAligned) {
        const auto *baseVec = reinterpret_cast<const uint4 *>(input.base + baseOff);
        const auto *biasVec = reinterpret_cast<const uint4 *>(input.bias + biasOff);
        auto *outVec = reinterpret_cast<float4 *>(outRow);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int v = begin + (g * THREADS + threadIdx.x) * 8;
            if (v < vocab) {
                const uint4 a = baseVec[v >> 3];
                const uint4 b = biasVec[v >> 3];
                const uint32_t m = input.mask[maskOff + (v >> 5)] >> (v & 24);
                const float2 p0 = Q4AddBf16PairToFloat2(a.x, b.x);
                const float2 p1 = Q4AddBf16PairToFloat2(a.y, b.y);
                const float2 p2 = Q4AddBf16PairToFloat2(a.z, b.z);
                const float2 p3 = Q4AddBf16PairToFloat2(a.w, b.w);
                float4 o0, o1;
                o0.x = (m & 1u)   ? __expf((p0.x - rowMax) * invTemp) * inverseSum : 0.0f;
                o0.y = (m & 2u)   ? __expf((p0.y - rowMax) * invTemp) * inverseSum : 0.0f;
                o0.z = (m & 4u)   ? __expf((p1.x - rowMax) * invTemp) * inverseSum : 0.0f;
                o0.w = (m & 8u)   ? __expf((p1.y - rowMax) * invTemp) * inverseSum : 0.0f;
                o1.x = (m & 16u)  ? __expf((p2.x - rowMax) * invTemp) * inverseSum : 0.0f;
                o1.y = (m & 32u)  ? __expf((p2.y - rowMax) * invTemp) * inverseSum : 0.0f;
                o1.z = (m & 64u)  ? __expf((p3.x - rowMax) * invTemp) * inverseSum : 0.0f;
                o1.w = (m & 128u) ? __expf((p3.y - rowMax) * invTemp) * inverseSum : 0.0f;
                outVec[(v >> 2)]     = o0;
                outVec[(v >> 2) + 1] = o1;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int v = begin + threadIdx.x + i * THREADS;
            if (v < vocab) outRow[v] = __expf((input(row, v, vocab) - rowMax) * invTemp) * inverseSum;
        }
    }
}


struct MinIntReduceOp {
    __device__ __forceinline__ int operator()(int a, int b) const { return a < b ? a : b; }
};
struct MaxIntReduceOp {
    __device__ __forceinline__ int operator()(int a, int b) const { return a > b ? a : b; }
};

template<int THREADS, int TILE>
__global__ void Q4ProposalNormalizeSampleKernel(Q4BF16BiasSoftmaxInput input, const float *temperatures,
        const float2 *partials, float *probs, const uint64_t *seed, uint64_t offset, float *deviceToken,
        int vocab, int chunks, int stride) {
    static_assert(TILE == THREADS * 16);
    const int row = blockIdx.y, begin = blockIdx.x * TILE, tid = threadIdx.x;
    const float invTemp = 1.0f / temperatures[row];
    const float2 *stats = partials + size_t(row) * chunks;
    const bool hasChunk = tid < chunks;
    const float2 st = hasChunk ? stats[tid] : make_float2(-INFINITY, 0.0f);
    using ReduceF = cub::BlockReduce<float, THREADS>;
    using ReduceI = cub::BlockReduce<int, THREADS>;
    using ScanF = cub::BlockScan<float, THREADS>;
    __shared__ union {
        typename ReduceF::TempStorage reduceF;
        typename ReduceI::TempStorage reduceI;
        typename ScanF::TempStorage scanF;
    } temp;
    __shared__ float rowMax, inverseSum, winRem, total0Shared, total1Shared;
    __shared__ float sTileMass[THREADS], sTilePrefix[THREADS];
    __shared__ int winTile, winThread;
    const float maximum = ReduceF(temp.reduceF).Reduce(st.x, MaxReduceOp{});
    if (tid == 0) rowMax = maximum;
    __syncthreads();
    const float tileMass = (hasChunk && st.y > 0.0f && isfinite(rowMax))
        ? st.y * expf((st.x - rowMax) * invTemp) : 0.0f;
    float tilePrefix = 0.0f, totalMass = 0.0f;
    ScanF(temp.scanF).ExclusiveSum(tileMass, tilePrefix, totalMass);
    sTileMass[tid] = tileMass;
    sTilePrefix[tid] = tilePrefix;
    __syncthreads();
    if (tid == 0) {
        inverseSum = totalMass > 0.0f ? 1.0f / totalMass : 0.0f;
        curandStatePhilox4_32_10_t rng;
        curand_init(*seed, row, offset, &rng);
        const float u = curand_uniform(&rng);
        const float target = u * totalMass;
        int lastPos = 0, chosen = -1;
        for (int i = 0; i < chunks; ++i) {
            if (sTileMass[i] > 0.0f) {
                lastPos = i;
                if (chosen < 0 && sTilePrefix[i] + sTileMass[i] >= target) chosen = i;
            }
        }
        const int wt = chosen >= 0 ? chosen : lastPos;
        winTile = wt;
        float rem = (target - sTilePrefix[wt]) * inverseSum;
        winRem = rem > 0.0f ? rem : 0.0f;
    }
    __syncthreads();
    const size_t baseOff = (size_t(row) * input.steps + input.step) * vocab;
    const size_t biasOff = size_t(row) * vocab;
    const size_t maskOff = size_t(row) * ((vocab + 31) / 32);
    float *outRow = probs + size_t(row) * stride;
    const auto *baseVec = reinterpret_cast<const uint4 *>(input.base + baseOff);
    const auto *biasVec = reinterpret_cast<const uint4 *>(input.bias + biasOff);
    auto *outVec = reinterpret_cast<float4 *>(outRow);
    float p0[8], p1[8];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int v = begin + (g * THREADS + tid) * 8;
        float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (v < vocab) {
            const uint4 a = baseVec[v >> 3];
            const uint4 b = biasVec[v >> 3];
            const uint32_t m = input.mask[maskOff + (v >> 5)] >> (v & 24);
            const float2 q0 = Q4AddBf16PairToFloat2(a.x, b.x);
            const float2 q1 = Q4AddBf16PairToFloat2(a.y, b.y);
            const float2 q2 = Q4AddBf16PairToFloat2(a.z, b.z);
            const float2 q3 = Q4AddBf16PairToFloat2(a.w, b.w);
            o0.x = (m & 1u)   ? __expf((q0.x - rowMax) * invTemp) * inverseSum : 0.0f;
            o0.y = (m & 2u)   ? __expf((q0.y - rowMax) * invTemp) * inverseSum : 0.0f;
            o0.z = (m & 4u)   ? __expf((q1.x - rowMax) * invTemp) * inverseSum : 0.0f;
            o0.w = (m & 8u)   ? __expf((q1.y - rowMax) * invTemp) * inverseSum : 0.0f;
            o1.x = (m & 16u)  ? __expf((q2.x - rowMax) * invTemp) * inverseSum : 0.0f;
            o1.y = (m & 32u)  ? __expf((q2.y - rowMax) * invTemp) * inverseSum : 0.0f;
            o1.z = (m & 64u)  ? __expf((q3.x - rowMax) * invTemp) * inverseSum : 0.0f;
            o1.w = (m & 128u) ? __expf((q3.y - rowMax) * invTemp) * inverseSum : 0.0f;
            outVec[(v >> 2)]     = o0;
            outVec[(v >> 2) + 1] = o1;
        }
        float *dst = g == 0 ? p0 : p1;
        dst[0] = o0.x; dst[1] = o0.y; dst[2] = o0.z; dst[3] = o0.w;
        dst[4] = o1.x; dst[5] = o1.y; dst[6] = o1.z; dst[7] = o1.w;
    }
    if (int(blockIdx.x) != winTile) return;
    const float sum0 = (p0[0] + p0[1]) + (p0[2] + p0[3]) + (p0[4] + p0[5]) + (p0[6] + p0[7]);
    const float sum1 = (p1[0] + p1[1]) + (p1[2] + p1[3]) + (p1[4] + p1[5]) + (p1[6] + p1[7]);
    float off0 = 0.0f, total0 = 0.0f;
    ScanF(temp.scanF).ExclusiveSum(sum0, off0, total0);
    if (tid == 0) total0Shared = total0;
    __syncthreads();
    float off1 = 0.0f, total1 = 0.0f;
    ScanF(temp.scanF).ExclusiveSum(sum1, off1, total1);
    if (tid == 0) total1Shared = total1;
    __syncthreads();
    const bool useG0 = (winRem <= total0Shared && total0Shared > 0.0f) || total1Shared == 0.0f;
    const float halfRem = useG0 ? winRem : (winRem - total0Shared);
    const float mySum = useG0 ? sum0 : sum1;
    const float myOff = useG0 ? off0 : off1;
    const int firstHit = ReduceI(temp.reduceI).Reduce(
        (mySum > 0.0f && myOff + mySum >= halfRem) ? tid : THREADS, MinIntReduceOp{});
    __syncthreads();
    const int lastPosThread = ReduceI(temp.reduceI).Reduce(
        mySum > 0.0f ? tid : -1, MaxIntReduceOp{});
    if (tid == 0) winThread = firstHit < THREADS ? firstHit : (lastPosThread >= 0 ? lastPosThread : 0);
    __syncthreads();
    if (tid == winThread) {
        const float *p = useG0 ? p0 : p1;
        const int baseTok = begin + ((useG0 ? 0 : THREADS) + tid) * 8;
        float acc = myOff;
        int localIdx = -1, lastIdx = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (baseTok + k < vocab && p[k] > 0.0f) {
                lastIdx = k;
                acc += p[k];
                if (localIdx < 0 && acc >= halfRem) localIdx = k;
            }
        }
        const int tok = baseTok + (localIdx >= 0 ? localIdx : lastIdx);
        deviceToken[row] = float(tok < vocab ? tok : 0);
    }
}

// Compact only large probabilities. This is an exact top-p shortcut when the
// retained mass covers p: omitted values are strictly below the cutoff. Broad
// distributions, overflowing candidate lists, and numerically ambiguous
// boundaries use the original full-vocabulary implementation.
constexpr int kMtpTopPFastCapacity = 1024;
constexpr int kMtpTopPCapacity = 4096;
constexpr float kMtpTopPMinProbability = 1e-5f;
constexpr int kMtpTopPHistBins = 512;
constexpr uint64_t kMtpTopPFixedScale = 1ull << 31;
constexpr double kMtpTopPInvFixedScale = 1.0 / double(1ull << 31);

__device__ __forceinline__ int Q4MtpTopPHistBin(float v) {
    if (v <= 0.f) return 0;
    const uint32_t u = __float_as_uint(v);
    const int k = int(u >> 19) - (96 << 4);
    return k <= 0 ? 0 : (k >= kMtpTopPHistBins - 1 ? kMtpTopPHistBins - 1 : k);
}

struct Q4MtpTopPState {
    int count;
    int histBin;
    double higherMass;
    uint32_t histCount[kMtpTopPHistBins];
    unsigned long long histMass[kMtpTopPHistBins];
    uint32_t histMaxBits[kMtpTopPHistBins];
    float values[kMtpTopPCapacity];
};

// Small decode batches cannot fill the GPU with one CTA per vocabulary row.
// Keep compact per-tile statistics in the second probability scratch buffer;
// the following normalization pass reuses those statistics from cache.
struct Q4SoftmaxSlotMap {
    int slots[kQ4MtpMaxTargetSlotMap];
    int width;
    bool active;
    bool compactStride;
};

template<int THREADS, int TILE, bool Bf16Input = false>
__global__ void Q4TemperatureSoftmaxPartialKernel(const float *logits, float2 *partials,
        const float *temperatures, float temperature, int vocab, int chunks, const int *done = nullptr,
        Q4MtpTopPState *topPState = nullptr, float2 *topPCuts = nullptr,
        Q4SoftmaxSlotMap slotMap = {}) {
    const int row = blockIdx.y, begin = blockIdx.x * TILE;
    if (topPState && blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            topPState[row].count = 0;
            topPState[row].histBin = -1;
            topPState[row].higherMass = 0.0;
            topPCuts[row] = make_float2(done && done[row] ? INFINITY : 0.f, 0.f);
        }
        for (int i = threadIdx.x; i < kMtpTopPHistBins; i += THREADS) {
            topPState[row].histCount[i] = 0u;
            topPState[row].histMass[i] = 0ull;
            topPState[row].histMaxBits[i] = 0u;
        }
    }
    if (done && done[row]) return;
    const float invTemp = 1.0f / (temperatures ? temperatures[row] : temperature);
    float values[TILE / THREADS], maximum = -INFINITY;
    const int srcRow = slotMap.active
        ? slotMap.slots[row / slotMap.width] * slotMap.width + (row % slotMap.width) : row;
    const float *rowLogits = logits + (size_t)srcRow * vocab;
    if constexpr (Bf16Input) {
        const __nv_bfloat16 *rowBf16 = slotMap.compactStride
            ? reinterpret_cast<const __nv_bfloat16 *>(logits) + (size_t)srcRow * vocab
            : reinterpret_cast<const __nv_bfloat16 *>(rowLogits);
        if constexpr (TILE % (THREADS * 8) == 0) {
            if ((uintptr_t(rowBf16) & 15) == 0 && (vocab & 7) == 0) {
                const uint4 *vecLogits = reinterpret_cast<const uint4 *>(rowBf16);
                constexpr int vecIters = TILE / (THREADS * 8);
                #pragma unroll
                for (int i = 0; i < vecIters; ++i) {
                    const int v = begin + (i * THREADS + threadIdx.x) * 8;
                    if (v < vocab) {
                        const uint4 raw = vecLogits[v >> 3];
                        const __nv_bfloat162 *pairs = reinterpret_cast<const __nv_bfloat162 *>(&raw);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f = __bfloat1622float2(pairs[j]);
                            values[i * 8 + j * 2 + 0] = f.x;
                            values[i * 8 + j * 2 + 1] = f.y;
                            maximum = fmaxf(maximum, fmaxf(f.x, f.y));
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) values[i * 8 + j] = -INFINITY;
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < TILE / THREADS; ++i) {
                    const int v = begin + threadIdx.x + i * THREADS;
                    values[i] = v < vocab ? __bfloat162float(rowBf16[v]) : -INFINITY;
                    maximum = fmaxf(maximum, values[i]);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < TILE / THREADS; ++i) {
                const int v = begin + threadIdx.x + i * THREADS;
                values[i] = v < vocab ? __bfloat162float(rowBf16[v]) : -INFINITY;
                maximum = fmaxf(maximum, values[i]);
            }
        }
    } else if constexpr (TILE % (THREADS * 4) == 0) {
        if ((uintptr_t(rowLogits) & 15) == 0 && (vocab & 3) == 0) {
            const float4 *vecLogits = reinterpret_cast<const float4 *>(rowLogits);
            constexpr int vecIters = TILE / (THREADS * 4);
            #pragma unroll
            for (int i = 0; i < vecIters; ++i) {
                const int v = begin + (i * THREADS + threadIdx.x) * 4;
                if (v < vocab) {
                    const float4 q = vecLogits[v >> 2];
                    values[i * 4 + 0] = q.x; values[i * 4 + 1] = q.y;
                    values[i * 4 + 2] = q.z; values[i * 4 + 3] = q.w;
                    maximum = fmaxf(maximum, fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
                } else {
                    values[i * 4 + 0] = -INFINITY; values[i * 4 + 1] = -INFINITY;
                    values[i * 4 + 2] = -INFINITY; values[i * 4 + 3] = -INFINITY;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < TILE / THREADS; ++i) {
                const int v = begin + threadIdx.x + i * THREADS;
                values[i] = v < vocab ? rowLogits[v] : -INFINITY;
                maximum = fmaxf(maximum, values[i]);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < TILE / THREADS; ++i) {
            const int v = begin + threadIdx.x + i * THREADS;
            values[i] = v < vocab ? rowLogits[v] : -INFINITY;
            maximum = fmaxf(maximum, values[i]);
        }
    }
    typedef cub::BlockReduce<float, THREADS> Reduce;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float tileMax;
    maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
    if (threadIdx.x == 0) tileMax = maximum;
    __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < TILE / THREADS; ++i)
        if (isfinite(tileMax)) sum += __expf((values[i] - tileMax) * invTemp);
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[(size_t)row * chunks + blockIdx.x] = make_float2(tileMax, sum);
}

template<int THREADS, int TILE, bool Bf16Input = false>
__global__ void Q4TemperatureSoftmaxNormalizeKernel(const float *logits, float *probs,
        const float2 *partials, const float *temperatures, float temperature, int vocab, int chunks,
        const int *done = nullptr, Q4MtpTopPState *topPState = nullptr,
        Q4SoftmaxSlotMap slotMap = {}) {
    const int row = blockIdx.y, begin = blockIdx.x * TILE;
    if (done && done[row]) return;
    const float invTemp = 1.0f / (temperatures ? temperatures[row] : temperature);
    const float2 *stats = partials + (size_t)row * chunks;
    float maximum = -INFINITY;
    for (int i = threadIdx.x; i < chunks; i += THREADS) maximum = fmaxf(maximum, stats[i].x);
    typedef cub::BlockReduce<float, THREADS> Reduce;
    __shared__ typename Reduce::TempStorage reduceStorage;
    __shared__ float rowMax, inverseSum;
    maximum = Reduce(reduceStorage).Reduce(maximum, MaxReduceOp{});
    if (threadIdx.x == 0) rowMax = maximum;
    __syncthreads();
    float sum = 0;
    for (int i = threadIdx.x; i < chunks; i += THREADS)
        if (stats[i].y > 0) sum += stats[i].y * expf((stats[i].x - rowMax) * invTemp);
    sum = Reduce(reduceStorage).Sum(sum);
    if (threadIdx.x == 0) inverseSum = sum > 0 ? 1.0f / sum : 0;
    __syncthreads();
    const int srcRow = slotMap.active
        ? slotMap.slots[row / slotMap.width] * slotMap.width + (row % slotMap.width) : row;
    const float *rowLogits = logits + (size_t)srcRow * vocab;
    const __nv_bfloat16 *rowBf16 = slotMap.compactStride
        ? reinterpret_cast<const __nv_bfloat16 *>(logits) + (size_t)srcRow * vocab
        : reinterpret_cast<const __nv_bfloat16 *>(rowLogits);
    float *rowProbs = probs + (size_t)row * vocab;
    const bool vecAligned = Bf16Input
        ? ((TILE % (THREADS * 8) == 0) && ((uintptr_t(rowBf16) | uintptr_t(rowProbs)) & 15) == 0 && (vocab & 7) == 0)
        : ((TILE % (THREADS * 4) == 0) && ((uintptr_t(rowLogits) | uintptr_t(rowProbs)) & 15) == 0 && (vocab & 3) == 0);
    if (!topPState) {
        if constexpr (Bf16Input) {
            if (vecAligned) {
                const uint4 *vecLogits = reinterpret_cast<const uint4 *>(rowBf16);
                float4 *vecProbs = reinterpret_cast<float4 *>(rowProbs);
                constexpr int vecIters = TILE / (THREADS * 8);
                #pragma unroll
                for (int i = 0; i < vecIters; ++i) {
                    const int v = begin + (i * THREADS + threadIdx.x) * 8;
                    if (v < vocab) {
                        const uint4 raw = vecLogits[v >> 3];
                        const __nv_bfloat162 *pairs = reinterpret_cast<const __nv_bfloat162 *>(&raw);
                        const float2 f0 = __bfloat1622float2(pairs[0]);
                        const float2 f1 = __bfloat1622float2(pairs[1]);
                        const float2 f2 = __bfloat1622float2(pairs[2]);
                        const float2 f3 = __bfloat1622float2(pairs[3]);
                        vecProbs[(v >> 2) + 0] = make_float4(
                            __expf((f0.x - rowMax) * invTemp) * inverseSum,
                            __expf((f0.y - rowMax) * invTemp) * inverseSum,
                            __expf((f1.x - rowMax) * invTemp) * inverseSum,
                            __expf((f1.y - rowMax) * invTemp) * inverseSum);
                        vecProbs[(v >> 2) + 1] = make_float4(
                            __expf((f2.x - rowMax) * invTemp) * inverseSum,
                            __expf((f2.y - rowMax) * invTemp) * inverseSum,
                            __expf((f3.x - rowMax) * invTemp) * inverseSum,
                            __expf((f3.y - rowMax) * invTemp) * inverseSum);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < TILE / THREADS; ++i) {
                    const int v = begin + threadIdx.x + i * THREADS;
                    if (v < vocab) rowProbs[v] = __expf((__bfloat162float(rowBf16[v]) - rowMax) * invTemp) * inverseSum;
                }
            }
        } else if (vecAligned) {
            const float4 *vecLogits = reinterpret_cast<const float4 *>(rowLogits);
            float4 *vecProbs = reinterpret_cast<float4 *>(rowProbs);
            constexpr int vecIters = TILE / (THREADS * 4);
            #pragma unroll
            for (int i = 0; i < vecIters; ++i) {
                const int v = begin + (i * THREADS + threadIdx.x) * 4;
                if (v < vocab) {
                    const float4 q = vecLogits[v >> 2];
                    vecProbs[v >> 2] = make_float4(
                        __expf((q.x - rowMax) * invTemp) * inverseSum,
                        __expf((q.y - rowMax) * invTemp) * inverseSum,
                        __expf((q.z - rowMax) * invTemp) * inverseSum,
                        __expf((q.w - rowMax) * invTemp) * inverseSum);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < TILE / THREADS; ++i) {
                const int v = begin + threadIdx.x + i * THREADS;
                if (v < vocab) rowProbs[v] = __expf((rowLogits[v] - rowMax) * invTemp) * inverseSum;
            }
        }
        return;
    }
    // Fused 512-bin histogram + per-bin max accumulation directly during softmax normalization.
    // Eliminates separate Q4MtpTopPCut and Q4MtpTopPHistAccum passes.
    __shared__ uint32_t sCount[kMtpTopPHistBins];
    __shared__ uint32_t sMass[kMtpTopPHistBins];
    __shared__ uint32_t sMaxBits[kMtpTopPHistBins];
    for (int i = threadIdx.x; i < kMtpTopPHistBins; i += THREADS) {
        sCount[i] = 0u;
        sMass[i] = 0u;
        sMaxBits[i] = 0u;
    }
    __syncthreads();
    auto accumBin = [&](float p) {
        if (p > 0.f) {
            const int b = Q4MtpTopPHistBin(p);
            atomicAdd(&sCount[b], 1u);
            atomicAdd(&sMass[b], (uint32_t)__float2uint_rn(p * float(kMtpTopPFixedScale)));
            atomicMax(&sMaxBits[b], __float_as_uint(p));
        }
    };
    if constexpr (Bf16Input) {
        if (vecAligned) {
            const uint4 *vecLogits = reinterpret_cast<const uint4 *>(rowBf16);
            float4 *vecProbs = reinterpret_cast<float4 *>(rowProbs);
            constexpr int vecIters = TILE / (THREADS * 8);
            #pragma unroll
            for (int i = 0; i < vecIters; ++i) {
                const int v = begin + (i * THREADS + threadIdx.x) * 8;
                if (v < vocab) {
                    const uint4 raw = vecLogits[v >> 3];
                    const __nv_bfloat162 *pairs = reinterpret_cast<const __nv_bfloat162 *>(&raw);
                    const float2 f0 = __bfloat1622float2(pairs[0]);
                    const float2 f1 = __bfloat1622float2(pairs[1]);
                    const float2 f2 = __bfloat1622float2(pairs[2]);
                    const float2 f3 = __bfloat1622float2(pairs[3]);
                    const float p0 = __expf((f0.x - rowMax) * invTemp) * inverseSum;
                    const float p1 = __expf((f0.y - rowMax) * invTemp) * inverseSum;
                    const float p2 = __expf((f1.x - rowMax) * invTemp) * inverseSum;
                    const float p3 = __expf((f1.y - rowMax) * invTemp) * inverseSum;
                    const float p4 = __expf((f2.x - rowMax) * invTemp) * inverseSum;
                    const float p5 = __expf((f2.y - rowMax) * invTemp) * inverseSum;
                    const float p6 = __expf((f3.x - rowMax) * invTemp) * inverseSum;
                    const float p7 = __expf((f3.y - rowMax) * invTemp) * inverseSum;
                    vecProbs[(v >> 2) + 0] = make_float4(p0, p1, p2, p3);
                    vecProbs[(v >> 2) + 1] = make_float4(p4, p5, p6, p7);
                    accumBin(p0); accumBin(p1); accumBin(p2); accumBin(p3);
                    accumBin(p4); accumBin(p5); accumBin(p6); accumBin(p7);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < TILE / THREADS; ++i) {
                const int v = begin + threadIdx.x + i * THREADS;
                float p = 0.f;
                if (v < vocab) {
                    p = __expf((__bfloat162float(rowBf16[v]) - rowMax) * invTemp) * inverseSum;
                    rowProbs[v] = p;
                }
            accumBin(p);
            }
        }
    } else if (vecAligned) {
        const float4 *vecLogits = reinterpret_cast<const float4 *>(rowLogits);
        float4 *vecProbs = reinterpret_cast<float4 *>(rowProbs);
        constexpr int vecIters = TILE / (THREADS * 4);
        #pragma unroll
        for (int i = 0; i < vecIters; ++i) {
            const int v = begin + (i * THREADS + threadIdx.x) * 4;
            if (v < vocab) {
                const float4 q = vecLogits[v >> 2];
                const float p0 = __expf((q.x - rowMax) * invTemp) * inverseSum;
                const float p1 = __expf((q.y - rowMax) * invTemp) * inverseSum;
                const float p2 = __expf((q.z - rowMax) * invTemp) * inverseSum;
                const float p3 = __expf((q.w - rowMax) * invTemp) * inverseSum;
                vecProbs[v >> 2] = make_float4(p0, p1, p2, p3);
                accumBin(p0); accumBin(p1); accumBin(p2); accumBin(p3);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < TILE / THREADS; ++i) {
            const int v = begin + threadIdx.x + i * THREADS;
            float p = 0.f;
            if (v < vocab) {
                p = __expf((rowLogits[v] - rowMax) * invTemp) * inverseSum;
                rowProbs[v] = p;
            }
            accumBin(p);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kMtpTopPHistBins; i += THREADS) {
        if (sCount[i]) {
            atomicAdd(&topPState[row].histCount[i], sCount[i]);
            atomicAdd(&topPState[row].histMass[i], (unsigned long long)sMass[i]);
            atomicMax(&topPState[row].histMaxBits[i], sMaxBits[i]);
        }
    }
}

// Split long vocabulary rows across CTAs. Each tile contributes a stable
// (maximum, exponential sum); the second pass combines them and normalizes.
// This is portable CUDA. Short rows and large batches keep the single-CTA path.
template <class Input>
__device__ __forceinline__ void MtpTileStats(Input input, const float *temperatures,
                                              float2 *partials, int vocab, int tiles, float (&values)[16]) {
    float invTemp = (temperatures ? 1.0f / temperatures[blockIdx.y] : 1.0f), maximum = -1e30f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int i = blockIdx.x * 4096 + threadIdx.x + j * 256;
        values[j] = i < vocab ? __fmul_rn(input(blockIdx.y, i, vocab), invTemp) : -INFINITY;
        maximum = fmaxf(maximum, values[j]);
    }
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float tileMax;
    maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
    if (threadIdx.x == 0) tileMax = maximum;
    __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) sum += expf(values[j] - tileMax);
    __syncthreads();
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.y * tiles + blockIdx.x] = make_float2(tileMax, sum);
}

__device__ __forceinline__ void MtpRowStats(const float2 *partials, int tiles, float &rowMax, float &invSum) {
    float maximum = -1e30f;
    for (int i = threadIdx.x; i < tiles; i += 256) maximum = fmaxf(maximum, partials[i].x);
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
    if (threadIdx.x == 0) rowMax = maximum;
    __syncthreads();
    float sum = 0;
    for (int i = threadIdx.x; i < tiles; i += 256)
        sum += partials[i].y * expf(partials[i].x - rowMax);
    __syncthreads();
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) invSum = 1.0f / sum;
    __syncthreads();
}

__global__ void Q4MtpSoftmaxPartialKernel(const float *input, const float *temperatures,
                                               float2 *partials, int vocab, int tiles) {
    const int base = blockIdx.x * 4096;
    if (base + 4096 <= vocab && (vocab & 3) == 0 && ((uintptr_t)input & 15) == 0) {
        const float invTemp = temperatures ? 1.0f / temperatures[blockIdx.y] : 1.0f;
        const float4 *rowVec = reinterpret_cast<const float4 *>(input + (size_t)blockIdx.y * vocab + base);
        float values[16], maximum = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 v = rowVec[threadIdx.x + j * 256];
            values[j * 4 + 0] = __fmul_rn(v.x, invTemp);
            values[j * 4 + 1] = __fmul_rn(v.y, invTemp);
            values[j * 4 + 2] = __fmul_rn(v.z, invTemp);
            values[j * 4 + 3] = __fmul_rn(v.w, invTemp);
            maximum = fmaxf(maximum, fmaxf(fmaxf(values[j * 4 + 0], values[j * 4 + 1]),
                                           fmaxf(values[j * 4 + 2], values[j * 4 + 3])));
        }
        using Reduce = cub::BlockReduce<float, 256>;
        __shared__ typename Reduce::TempStorage storage;
        __shared__ float tileMax;
        maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
        if (threadIdx.x == 0) tileMax = maximum;
        __syncthreads();
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) sum += expf(values[j] - tileMax);
        __syncthreads();
        sum = Reduce(storage).Sum(sum);
        if (threadIdx.x == 0) partials[blockIdx.y * tiles + blockIdx.x] = make_float2(tileMax, sum);
        return;
    }
    float values[16];
    MtpTileStats(Q4FloatSoftmaxInput{input}, temperatures, partials, vocab, tiles, values);
}
__global__ void Q4MtpSoftmaxNormalizeKernel(const float *input, const float *temperatures,
                                                 const float2 *partials, float *probs, int vocab, int tiles) {
    __shared__ float rowMax, invSum;
    MtpRowStats(partials + blockIdx.y * tiles, tiles, rowMax, invSum);
    const float invTemp = temperatures ? 1.0f / temperatures[blockIdx.y] : 1.0f;
    const auto row = (long long)blockIdx.y * vocab;
    const int base = blockIdx.x * 4096;
    if (base + 4096 <= vocab && (vocab & 3) == 0 && (((uintptr_t)input | (uintptr_t)probs) & 15) == 0) {
        const float4 *inVec = reinterpret_cast<const float4 *>(input + row + base);
        float4 *outVec = reinterpret_cast<float4 *>(probs + row + base);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 v = inVec[threadIdx.x + j * 256];
            float4 o;
            o.x = expf(__fmul_rn(v.x, invTemp) - rowMax) * invSum;
            o.y = expf(__fmul_rn(v.y, invTemp) - rowMax) * invSum;
            o.z = expf(__fmul_rn(v.z, invTemp) - rowMax) * invSum;
            o.w = expf(__fmul_rn(v.w, invTemp) - rowMax) * invSum;
            outVec[threadIdx.x + j * 256] = o;
        }
        return;
    }
    for (int i = base + threadIdx.x; i < min(base + 4096, vocab); i += 256)
        probs[row + i] = expf(__fmul_rn(input[row + i], invTemp) - rowMax) * invSum;
}

__global__ void Q4BF16BiasSoftmaxPartialKernel(Q4BF16BiasSoftmaxInput input,
                                                    const float *temperatures,
                                                    float2 *partials, int vocab, int tiles) {
    const int row = blockIdx.y;
    const int base = blockIdx.x * 4096;
    if (base + 4096 <= vocab && (vocab & 7) == 0 &&
        (((uintptr_t)input.base | (uintptr_t)input.bias) & 15) == 0) {
        const float invTemp = temperatures ? 1.0f / temperatures[row] : 1.0f;
        const uint4 *baseVec = reinterpret_cast<const uint4 *>(
            input.base + ((size_t)row * input.steps + input.step) * vocab + base);
        const uint4 *biasVec = reinterpret_cast<const uint4 *>(
            input.bias + (size_t)row * vocab + base);
        const uint32_t *maskRow = input.mask + (size_t)row * ((vocab + 31) / 32) + (base >> 5);
        float values[16], maximum = -1e30f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vIdx = threadIdx.x + j * 256;
            const uint32_t mByte = (maskRow[vIdx >> 2] >> ((vIdx & 3) * 8)) & 0xffu;
            const uint4 rawA = baseVec[vIdx];
            const uint4 rawB = biasVec[vIdx];
            const uint32_t aWords[4] = {rawA.x, rawA.y, rawA.z, rawA.w};
            const uint32_t bWords[4] = {rawB.x, rawB.y, rawB.z, rawB.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&aWords[k]));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bWords[k]));
                const float v0 = (mByte & (1u << (k * 2 + 0)))
                    ? __fmul_rn(__bfloat162float(__float2bfloat16_rn(fa.x + fb.x)), invTemp) : -INFINITY;
                const float v1 = (mByte & (1u << (k * 2 + 1)))
                    ? __fmul_rn(__bfloat162float(__float2bfloat16_rn(fa.y + fb.y)), invTemp) : -INFINITY;
                values[j * 8 + k * 2 + 0] = v0;
                values[j * 8 + k * 2 + 1] = v1;
                maximum = fmaxf(maximum, fmaxf(v0, v1));
            }
        }
        using Reduce = cub::BlockReduce<float, 256>;
        __shared__ typename Reduce::TempStorage storage;
        __shared__ float tileMax;
        maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
        if (threadIdx.x == 0) tileMax = maximum;
        __syncthreads();
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) sum += expf(values[j] - tileMax);
        __syncthreads();
        sum = Reduce(storage).Sum(sum);
        if (threadIdx.x == 0) partials[(size_t)row * tiles + blockIdx.x] = make_float2(tileMax, sum);
        return;
    }
    float values[16];
    MtpTileStats(input, temperatures, partials, vocab, tiles, values);
}

__global__ void Q4BF16BiasSoftmaxNormalizeStridedKernel(Q4BF16BiasSoftmaxInput input,
                                                             const float *temperatures,
                                                             const float2 *partials,
                                                             float *probs, int *sampleRows,
                                                             int vocab, int tiles, int stride) {
    const int row = blockIdx.y;
    __shared__ float rowMax, invSum;
    MtpRowStats(partials + (size_t)row * tiles, tiles, rowMax, invSum);
    if (blockIdx.x == 0 && threadIdx.x == 0 && sampleRows) {
        sampleRows[row] = row * (stride / vocab);
    }
    const float invTemp = temperatures ? 1.0f / temperatures[row] : 1.0f;
    const int base = blockIdx.x * 4096;
    float *outRow = probs + (size_t)row * stride;
    if (base + 4096 <= vocab && (vocab & 7) == 0 &&
        (((uintptr_t)input.base | (uintptr_t)input.bias | (uintptr_t)(outRow + base)) & 15) == 0) {
        const uint4 *baseVec = reinterpret_cast<const uint4 *>(
            input.base + ((size_t)row * input.steps + input.step) * vocab + base);
        const uint4 *biasVec = reinterpret_cast<const uint4 *>(
            input.bias + (size_t)row * vocab + base);
        const uint32_t *maskRow = input.mask + (size_t)row * ((vocab + 31) / 32) + (base >> 5);
        float4 *outVec = reinterpret_cast<float4 *>(outRow + base);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vIdx = threadIdx.x + j * 256;
            const uint32_t mByte = (maskRow[vIdx >> 2] >> ((vIdx & 3) * 8)) & 0xffu;
            const uint4 rawA = baseVec[vIdx];
            const uint4 rawB = biasVec[vIdx];
            const uint32_t aWords[4] = {rawA.x, rawA.y, rawA.z, rawA.w};
            const uint32_t bWords[4] = {rawB.x, rawB.y, rawB.z, rawB.w};
            float out8[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&aWords[k]));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bWords[k]));
                const float s0 = (mByte & (1u << (k * 2 + 0)))
                    ? __fmul_rn(__bfloat162float(__float2bfloat16_rn(fa.x + fb.x)), invTemp) : -INFINITY;
                const float s1 = (mByte & (1u << (k * 2 + 1)))
                    ? __fmul_rn(__bfloat162float(__float2bfloat16_rn(fa.y + fb.y)), invTemp) : -INFINITY;
                out8[k * 2 + 0] = expf(s0 - rowMax) * invSum;
                out8[k * 2 + 1] = expf(s1 - rowMax) * invSum;
            }
            outVec[vIdx * 2 + 0] = make_float4(out8[0], out8[1], out8[2], out8[3]);
            outVec[vIdx * 2 + 1] = make_float4(out8[4], out8[5], out8[6], out8[7]);
        }
        return;
    }
    for (int i = base + threadIdx.x; i < min(base + 4096, vocab); i += 256)
        outRow[i] = expf(__fmul_rn(input(row, i, vocab), invTemp) - rowMax) * invSum;
}

__global__ __launch_bounds__(256) void DraftProposalSoftmax(Q4BF16BiasSoftmaxInput input,
        const float *temperatures, float2 *partials, float *probs, int vocab, int tiles) {
    const int base = blockIdx.x * 4096;
    const bool vec8 = (base + 4096 <= vocab) && ((vocab & 7) == 0) &&
        ((((uintptr_t)input.base | (uintptr_t)input.bias | (uintptr_t)(probs + base)) & 15) == 0);
    float values[16];
    if (vec8) {
        const float invTemp = temperatures ? 1.0f / temperatures[0] : 1.0f;
        const uint4 *baseVec = reinterpret_cast<const uint4 *>(
            input.base + (size_t)input.step * vocab + base);
        const uint4 *biasVec = reinterpret_cast<const uint4 *>(input.bias + base);
        const uint32_t *maskRow = input.mask + (base >> 5);
        float maximum = -1e30f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vIdx = threadIdx.x + j * 256;
            const uint32_t mByte = (maskRow[vIdx >> 2] >> ((vIdx & 3) * 8)) & 0xffu;
            const uint4 rawA = baseVec[vIdx];
            const uint4 rawB = biasVec[vIdx];
            const uint32_t aWords[4] = {rawA.x, rawA.y, rawA.z, rawA.w};
            const uint32_t bWords[4] = {rawB.x, rawB.y, rawB.z, rawB.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&aWords[k]));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bWords[k]));
                const float v0 = (mByte & (1u << (k * 2 + 0)))
                    ? __fmul_rn(__bfloat162float(__float2bfloat16_rn(fa.x + fb.x)), invTemp) : -INFINITY;
                const float v1 = (mByte & (1u << (k * 2 + 1)))
                    ? __fmul_rn(__bfloat162float(__float2bfloat16_rn(fa.y + fb.y)), invTemp) : -INFINITY;
                values[j * 8 + k * 2 + 0] = v0;
                values[j * 8 + k * 2 + 1] = v1;
                maximum = fmaxf(maximum, fmaxf(v0, v1));
            }
        }
        using Reduce = cub::BlockReduce<float, 256>;
        __shared__ typename Reduce::TempStorage storage;
        __shared__ float tileMax;
        maximum = Reduce(storage).Reduce(maximum, MaxReduceOp{});
        if (threadIdx.x == 0) tileMax = maximum;
        __syncthreads();
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) sum += expf(values[j] - tileMax);
        __syncthreads();
        sum = Reduce(storage).Sum(sum);
        if (threadIdx.x == 0) partials[blockIdx.x] = make_float2(tileMax, sum);
    } else {
        MtpTileStats(input, temperatures, partials, vocab, tiles, values);
    }
    cooperative_groups::this_grid().sync();
    __shared__ float rowMax, invSum;
    MtpRowStats(partials, tiles, rowMax, invSum);
    if (vec8) {
        float4 *outVec = reinterpret_cast<float4 *>(probs + base);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vIdx = threadIdx.x + j * 256;
            outVec[vIdx * 2 + 0] = make_float4(
                expf(values[j * 8 + 0] - rowMax) * invSum,
                expf(values[j * 8 + 1] - rowMax) * invSum,
                expf(values[j * 8 + 2] - rowMax) * invSum,
                expf(values[j * 8 + 3] - rowMax) * invSum);
            outVec[vIdx * 2 + 1] = make_float4(
                expf(values[j * 8 + 4] - rowMax) * invSum,
                expf(values[j * 8 + 5] - rowMax) * invSum,
                expf(values[j * 8 + 6] - rowMax) * invSum,
                expf(values[j * 8 + 7] - rowMax) * invSum);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int i = base + threadIdx.x + 256 * j;
            if (i < vocab) probs[i] = expf(values[j] - rowMax) * invSum;
        }
    }
}

template <int BLOCK_THREADS>
__global__ void Q4TypicalAcceptanceKernel(
        const float *probs, const int *candidateIds,
        const int *candidateRows,
        const int *topKArr, const float *topPArr,
        unsigned char *accepted, int *recoveredIds,
        int vocabSize, float posteriorThreshold, float posteriorAlpha) {
    int candidateIndex = blockIdx.x;
    int rowIndex = candidateRows[candidateIndex];
    int tid = threadIdx.x;
    const float *row = probs + (long long)rowIndex * vocabSize;
    int candidateId = candidateIds[candidateIndex];
    float candidateProb = candidateId >= 0 && candidateId < vocabSize ?
                          row[candidateId] : 0.0f;

    float localEntropy = 0.0f;
    float localGreaterMass = 0.0f;
    float localGreaterCount = 0.0f;
    float localMax = -1.0f;
    int localMaxId = 0;
    for (int i = tid; i < vocabSize; i += BLOCK_THREADS) {
        float p = row[i];
        localEntropy -= p * logf(p + 1.0e-5f);
        if (p > candidateProb) {
            localGreaterMass += p;
            localGreaterCount += 1.0f;
        }
        if (p > localMax) {
            localMax = p;
            localMaxId = i;
        }
    }

    typedef cub::BlockReduce<float, BLOCK_THREADS> BlockReduce;
    __shared__ typename BlockReduce::TempStorage reduceStorage;
    __shared__ float entropy;
    __shared__ float greaterMass;
    __shared__ float greaterCount;
    float blockEntropy = BlockReduce(reduceStorage).Sum(localEntropy);
    if (tid == 0) {
        entropy = blockEntropy;
    }
    __syncthreads();
    float blockGreaterMass = BlockReduce(reduceStorage).Sum(localGreaterMass);
    if (tid == 0) {
        greaterMass = blockGreaterMass;
    }
    __syncthreads();
    float blockGreaterCount = BlockReduce(reduceStorage).Sum(localGreaterCount);
    if (tid == 0) {
        greaterCount = blockGreaterCount;
    }
    __syncthreads();

    __shared__ float maxData[BLOCK_THREADS];
    __shared__ int maxIdData[BLOCK_THREADS];
    maxData[tid] = localMax;
    maxIdData[tid] = localMaxId;
    __syncthreads();
    for (int stride = BLOCK_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride && maxData[tid] < maxData[tid + stride]) {
            maxData[tid] = maxData[tid + stride];
            maxIdData[tid] = maxIdData[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        // Medusa/vLLM typical acceptance: p(candidate) > min(epsilon, alpha * exp(-H)).
        float dynamicThreshold = fminf(
            posteriorThreshold, expf(-entropy) * posteriorAlpha);
        bool allowedByTopK = topKArr[rowIndex] <= 0 ||
                             greaterCount < topKArr[rowIndex];
        bool allowedByTopP = topPArr[rowIndex] >= 1.0f ||
                             greaterMass < topPArr[rowIndex];
        accepted[candidateIndex] = allowedByTopK && allowedByTopP &&
                                   candidateProb > dynamicThreshold ? 1 : 0;
        recoveredIds[candidateIndex] = maxIdData[0];
    }
}


// FlashInfer supplies radix top-k and nucleus sampling. Preserve fastq4's
// finite-top-k ordering (scaled score, then token ID) at equal-score boundaries.
size_t Q4CudaTopKFirstSamplingWorkspaceBytes(int batch) {
    if (batch <= 0) return 0;
    return Q4CudaAlignBytes(size_t(batch) * sizeof(flashinfer::sampling::RadixRowState), 256);
}
namespace {
__global__ void ScaleTopKFirstLogits(const float *input, float *output,
        const float *temperatures, int batch, int vocab) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned row = blockIdx.y; row < (unsigned)batch; row += gridDim.y) {
        if (col < vocab) output[size_t(row) * vocab + col] =
            input[size_t(row) * vocab + col] * (1.f / temperatures[row]);
    }
}
__global__ void ScaleTopKFirstLogitsVec4(const float *input, float *output,
        const float *temperatures, int batch, int vocab) {
    const int vecs = vocab / 4;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned row = blockIdx.y; row < (unsigned)batch; row += gridDim.y) {
        if (col < vecs) {
            const float inv = 1.f / temperatures[row];
            const float4 v = reinterpret_cast<const float4 *>(input + size_t(row) * vocab)[col];
            reinterpret_cast<float4 *>(output + size_t(row) * vocab)[col] =
                make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
}
// After radix masking, only the smallest finite score can have excess ties.
// Summaries over contiguous token ranges let each CTA determine its exact
// share of that score, keeping ascending token ID as the tie breaker.
struct TopKBoundary {
    float minimum;
    int finite, equal, positiveInf;
};
struct JoinTopKBoundary {
    __device__ TopKBoundary operator()(TopKBoundary a, TopKBoundary b) const {
        const float m = fminf(a.minimum, b.minimum);
        return {m, a.finite + b.finite, (a.minimum == m ? a.equal : 0) + (b.minimum == m ? b.equal : 0),
                a.positiveInf + b.positiveInf};
    }
};
constexpr int TopKTieThreads = 256;
using TopKTieReduce = cub::BlockReduce<TopKBoundary, TopKTieThreads>;

__device__ TopKBoundary TopKTileSummary(const float *row, int64_t begin, int64_t end,
                                        TopKTieReduce::TempStorage &scratch) {
    TopKBoundary item{INFINITY, 0, 0, 0};
    for (int64_t j = begin + threadIdx.x; j < end; j += blockDim.x) {
        const float x = row[j];
        if (isfinite(x)) {
            ++item.finite;
            if (x < item.minimum) { item.minimum = x; item.equal = 1; }
            else if (x == item.minimum) ++item.equal;
        } else if (x == INFINITY) ++item.positiveInf;
    }
    return TopKTieReduce(scratch).Reduce(item, JoinTopKBoundary{});
}

__global__ void CountTopKBoundaryTiles(const float *logits, int vocab, TopKBoundary *tiles, const int *topKs) {
    if (topKs[blockIdx.x] >= vocab) return;
    __shared__ TopKTieReduce::TempStorage scratch;
    const int64_t begin = int64_t(vocab) * blockIdx.y / gridDim.y;
    const int64_t end = int64_t(vocab) * (blockIdx.y + 1) / gridDim.y;
    const auto stats = TopKTileSummary(logits + size_t(blockIdx.x) * vocab, begin, end, scratch);
    if (!threadIdx.x) tiles[size_t(blockIdx.x) * gridDim.y + blockIdx.y] = stats;
}

template<bool SingleTile>
__global__ void TrimTopKBoundaryTies(float *logits, const int *topKs, int vocab, const TopKBoundary *tiles) {
    const int row = blockIdx.x, k = topKs[row], tile = blockIdx.y;
    if (k <= 0 || k >= vocab) return;
    using Sum = cub::BlockReduce<int, TopKTieThreads>;
    using Scan = cub::BlockScan<int, TopKTieThreads>;
    __shared__ union { TopKTieReduce::TempStorage stats; Sum::TempStorage sum; Scan::TempStorage scan; } scratch;
    __shared__ TopKBoundary total;
    __shared__ int keep;
    float *values = logits + size_t(row) * vocab;
    const int64_t begin = int64_t(vocab) * tile / gridDim.y, end = int64_t(vocab) * (tile + 1) / gridDim.y;
    TopKBoundary item{INFINITY, 0, 0, 0}, aggregate;
    if constexpr (SingleTile) {
        aggregate = TopKTileSummary(values, begin, end, scratch.stats);
    } else {
        tiles += size_t(row) * gridDim.y;
        if (threadIdx.x < gridDim.y) item = tiles[threadIdx.x];
        aggregate = TopKTieReduce(scratch.stats).Reduce(item, JoinTopKBoundary{});
    }
    if (!threadIdx.x) total = aggregate;
    __syncthreads();
    if (total.finite <= k) return;
    const int quota = k - (total.finite - total.equal + total.positiveInf);
    if constexpr (SingleTile) {
        if (!threadIdx.x) keep = quota;
    } else {
        if (tiles[tile].minimum != total.minimum) return;
        int before = Sum(scratch.sum).Sum(threadIdx.x < tile && item.minimum == total.minimum ? item.equal : 0);
        if (!threadIdx.x) keep = quota - before;
    }
    __syncthreads();
    if constexpr (!SingleTile) {
        if (keep >= tiles[tile].equal) return;
    }
    if (keep <= 0) {
        for (int64_t j = begin + threadIdx.x; j < end; j += blockDim.x)
            if (values[j] == total.minimum) values[j] = -INFINITY;
        return;
    }
    for (int64_t base = begin; base < end; base += blockDim.x) {
        const int64_t j = base + threadIdx.x;
        const int equal = j < end && values[j] == total.minimum;
        int rank, n;
        Scan(scratch.scan).ExclusiveSum(equal, rank, n);
        if (equal && rank >= keep) values[j] = -INFINITY;
        __syncthreads();
        if (!threadIdx.x) keep -= n;
        __syncthreads();
    }
}
bool RadixMaskTopKLogits(const float *logits, float *filtered, const float *temperatures, int *topKs,
        int batch, int vocab, flashinfer::sampling::RadixRowState *states) {
    if (!logits || !filtered || !temperatures || !topKs || !states || batch <= 0 || vocab <= 0) return false;
    cudaStream_t stream = cudaStreamPerThread;
    if ((vocab & 3) == 0 && (((uintptr_t)logits | (uintptr_t)filtered) & 15) == 0) {
        ScaleTopKFirstLogitsVec4<<<dim3((vocab / 4 + 255) / 256, std::min(batch, 65535)), 256, 0, stream>>>(
            logits, filtered, temperatures, batch, vocab);
    } else {
        ScaleTopKFirstLogits<<<dim3((vocab + 255) / 256, std::min(batch, 65535)), 256, 0, stream>>>(
            logits, filtered, temperatures, batch, vocab);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    cudaError_t status = cudaMemsetAsync(states, 0, size_t(batch) * sizeof(*states), stream);
    if (status == cudaSuccess)
        status = flashinfer::sampling::RadixTopKMaskLogitsMultiCTA<float, int>(
            filtered, filtered, topKs, batch, 0, vocab, states, stream);
    return status == cudaSuccess;
}
bool TrimMaskedTopK(float *filtered, const int *topKs, int batch, int vocab, flashinfer::sampling::RadixRowState *states,
                    cudaStream_t stream = cudaStreamPerThread) {
    // Reuse the radix workspace after its last read. Limit scratch, not vocab
    // or batch: the tile ranges grow to cover arbitrarily wide rows.
    constexpr int maxTiles = std::min<size_t>(TopKTieThreads, sizeof(*states) / sizeof(TopKBoundary));
    const int tiles = std::min(maxTiles, 1 + (vocab - 1) / 4096);
    if (tiles == 1) {
        TrimTopKBoundaryTies<true><<<batch, TopKTieThreads, 0, stream>>>(filtered, topKs, vocab, nullptr);
    } else {
        auto *summaries = reinterpret_cast<TopKBoundary *>(states);
        dim3 grid(batch, tiles);
        CountTopKBoundaryTiles<<<grid, TopKTieThreads, 0, stream>>>(filtered, vocab, summaries, topKs);
        TrimTopKBoundaryTies<false><<<grid, TopKTieThreads, 0, stream>>>(filtered, topKs, vocab, summaries);
    }
    return cudaGetLastError() == cudaSuccess;
}
bool MaskTopKFirstLogits(const float *logits, float *filtered, const float *temperatures, int *topKs,
                         int batch, int vocab, flashinfer::sampling::RadixRowState *states) {
    return RadixMaskTopKLogits(logits, filtered, temperatures, topKs, batch, vocab, states) &&
           TrimMaskedTopK(filtered, topKs, batch, vocab, states);
}

}

static bool Q4CudaTopKTopPSamplingImpl(
                                  float *logits, float *temperatures,
                                  int *topKArr, float *topPArr,
                                  int *output,
                                  int batch, int vocabSize,
                                  const int *typicalCandidateIds,
                                  const int *typicalCandidateRows,
                                  unsigned char *typicalAccepted,
                                  int *typicalRecoveredIds,
                                  int typicalCount,
                                  float typicalPosteriorThreshold,
                                  float typicalPosteriorAlpha, bool topKFirst) {
    if (topKFirst && typicalCount > 0) return false;
    size_t probsBytes = (size_t)batch * vocabSize * sizeof(float);
    int actualTypicalCount = typicalCandidateIds != nullptr &&
                             typicalAccepted != nullptr &&
                             typicalRecoveredIds != nullptr ?
                             std::max(0, std::min(typicalCount, batch)) : 0;
    if (typicalCandidateRows != nullptr) {
        for (int i = 0; i < actualTypicalCount; i++) {
            if (typicalCandidateRows[i] < 0 ||
                typicalCandidateRows[i] >= batch) {
                return false;
            }
        }
    }

    // temperatures | top-k | top-p | sampled ids | candidates | candidate rows |
    // recovered ids | accepted flags | FlashInfer sampling-valid flags
    size_t paramBytes = batch * (sizeof(float) + sizeof(int) + sizeof(float) + sizeof(int)) +
                        actualTypicalCount * (sizeof(int) + sizeof(int) + sizeof(int) +
                                              sizeof(unsigned char)) +
                        batch * sizeof(bool);
    const bool needTopKMask = topKFirst && std::any_of(topKArr, topKArr + batch,
        [vocabSize](int k) { return k > 0 && k < vocabSize; });
    const size_t topKWorkspaceOffset = Q4CudaAlignBytes(paramBytes, 256);
    if (needTopKMask) paramBytes = topKWorkspaceOffset + Q4CudaTopKFirstSamplingWorkspaceBytes(batch);
    size_t alignedProbsBytes = Q4CudaAlignBytes(probsBytes, 256);
    size_t alignedParamBytes = Q4CudaAlignBytes(paramBytes, 256);
    size_t scratchBytes = 0;
    bool scratchOwn = false;
    uint8_t *scratch = (uint8_t *)Q4BorrowDequantScratch(
        alignedProbsBytes + alignedParamBytes, &scratchBytes, &scratchOwn);
    if (scratch == nullptr || scratchBytes < alignedProbsBytes + alignedParamBytes) {
        Q4ReleaseDequantScratch(scratch, scratchOwn);
        printf("Q4CudaTopKTopPSampling: failed to borrow CUDA temp buffer.\n");
        fflush(stdout);
        return false;
    }
    float *cudaProbs = (float *)scratch;
    uint8_t *cudaParamBuf = scratch + alignedProbsBytes;
    float *cudaTemperatures = (float *)(cudaParamBuf);
    int   *cudaTopKArr      = (int   *)(cudaParamBuf + batch * sizeof(float));
    float *cudaTopPArr      = (float *)(cudaParamBuf + batch * (sizeof(float) + sizeof(int)));
    int   *cudaOutput       = (int   *)(cudaParamBuf + batch * (sizeof(float) + sizeof(int) + sizeof(float)));
    int   *cudaTypicalCandidates = cudaOutput + batch;
    int   *cudaTypicalRows = cudaTypicalCandidates + actualTypicalCount;
    int   *cudaTypicalRecovered = cudaTypicalRows + actualTypicalCount;
    unsigned char *cudaTypicalAccepted =
        (unsigned char *)(cudaTypicalRecovered + actualTypicalCount);
    bool *cudaSamplingValid =
        (bool *)(cudaTypicalAccepted + actualTypicalCount);

    static thread_local std::vector<uint8_t> hostParamBuf;
    hostParamBuf.resize(batch * (sizeof(float) + sizeof(int) + sizeof(float)));
    memcpy(hostParamBuf.data(), temperatures, batch * sizeof(float));
    memcpy(hostParamBuf.data() + batch * sizeof(float), topKArr, batch * sizeof(int));
    memcpy(hostParamBuf.data() + batch * (sizeof(float) + sizeof(int)), topPArr, batch * sizeof(float));
    Q4CudaCopyFromHostToDevice(cudaParamBuf, hostParamBuf.data(), hostParamBuf.size());
    if (actualTypicalCount > 0) {
        Q4CudaCopyFromHostToDevice(cudaTypicalCandidates,
                                        (void*)typicalCandidateIds,
                                        actualTypicalCount * sizeof(int));
        if (typicalCandidateRows != nullptr) {
            Q4CudaCopyFromHostToDevice(cudaTypicalRows,
                                            (void*)typicalCandidateRows,
                                            actualTypicalCount * sizeof(int));
        } else {
            static thread_local std::vector<int> identityTypicalRows;
            identityTypicalRows.resize(actualTypicalCount);
            for (int i = 0; i < actualTypicalCount; i++) {
                identityTypicalRows[i] = i;
            }
            Q4CudaCopyFromHostToDevice(cudaTypicalRows,
                                            identityTypicalRows.data(),
                                            actualTypicalCount * sizeof(int));
        }
    }

    if (needTopKMask) {
        auto *states = reinterpret_cast<flashinfer::sampling::RadixRowState *>(cudaParamBuf + topKWorkspaceOffset);
        if (!MaskTopKFirstLogits(logits, cudaProbs, cudaTemperatures, cudaTopKArr, batch, vocabSize, states)) {
            Q4ReleaseDequantScratch(scratch, scratchOwn);
            return false;
        }
        Q4TemperatureSoftmaxKernel<1024><<<batch, 1024>>>(cudaProbs, cudaProbs, nullptr, vocabSize);
    } else {
        Q4TemperatureSoftmaxKernel<1024><<<batch, 1024>>>(logits, cudaProbs, cudaTemperatures, vocabSize);
    }
    if (actualTypicalCount > 0) {
        Q4TypicalAcceptanceKernel<1024><<<actualTypicalCount, 1024>>>(
            cudaProbs, cudaTypicalCandidates, cudaTypicalRows,
            cudaTopKArr, cudaTopPArr,
            cudaTypicalAccepted, cudaTypicalRecovered, vocabSize,
            typicalPosteriorThreshold, typicalPosteriorAlpha);
    }

    static thread_local std::mt19937 rng(std::random_device{}());
    uint64_t seed = rng();

    cudaError_t samplingState =
        flashinfer::sampling::TopKTopPSamplingFromProb<float, int, 0>(
        cudaProbs, cudaTopKArr, cudaTopPArr, cudaOutput,
        cudaSamplingValid,
        (int *)nullptr,
        (uint32_t)batch, (int)0, 0.0f,
        (uint32_t)vocabSize, false,
        (uint64_t *)nullptr, seed,
        (uint64_t *)nullptr, 0, 0);
    if (samplingState != cudaSuccess) {
        Q4ReleaseDequantScratch(scratch, scratchOwn);
        printf("Q4CudaTopKTopPSampling: launch failed: %s\n",
               cudaGetErrorString(samplingState));
        fflush(stdout);
        return false;
    }

    Q4CudaCopyFromDeviceToHost(output, cudaOutput, batch * sizeof(int));
    if (actualTypicalCount > 0) {
        Q4CudaCopyFromDeviceToHost(typicalAccepted, cudaTypicalAccepted,
                                        actualTypicalCount * sizeof(unsigned char));
        Q4CudaCopyFromDeviceToHost(typicalRecoveredIds,
                                        cudaTypicalRecovered,
                                        actualTypicalCount * sizeof(int));
    }
    DeviceSync();

    Q4ReleaseDequantScratch(scratch, scratchOwn);
    return true;
}

bool Q4CudaTopKTopPSamplingWithTypicalAcceptance(
        float *logits, float *temperatures, int *topKArr, float *topPArr, int *output,
        int batch, int vocabSize, const int *typicalCandidateIds, const int *typicalCandidateRows,
        unsigned char *typicalAccepted, int *typicalRecoveredIds, int typicalCount,
        float typicalPosteriorThreshold, float typicalPosteriorAlpha) {
    return Q4CudaTopKTopPSamplingImpl(logits, temperatures, topKArr, topPArr, output,
        batch, vocabSize, typicalCandidateIds, typicalCandidateRows, typicalAccepted,
        typicalRecoveredIds, typicalCount, typicalPosteriorThreshold, typicalPosteriorAlpha, false);
}

bool Q4CudaTopKFirstSampling(float *logits, float *temperatures,
        int *topKs, float *topPs, int *output, int batch, int vocab) {
    return Q4CudaTopKTopPSamplingImpl(logits, temperatures, topKs, topPs, output,
        batch, vocab, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, true);
}

#include "devices/cuda/dflash-graph.h"
#include "devices/cuda/mapped-experts.h"
#include "devices/cuda/fp8-block-batch.cuh"
#include "dflash-selector.cuh"

void FastQ4DraftHead(const void *input, const void *weight, const void *scales,
                     void *scores, int rows, int vocab, const Q4DFlashSelection *selection) {
    q4core::fp8block::BlockFp8MmaBatch<8, 4, true><<<(vocab+15)/16, 128, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(input), static_cast<const uint8_t *>(weight),
        static_cast<const float *>(scales), nullptr, static_cast<__nv_bfloat16 *>(scores),
        rows, 2048, vocab, 128, 128, &selection->tiles);
}

__global__ void Q4DFlashScatterDraftProbsKernel(
        float *draftProbs, const int *candidateIds,
        const float *candidateProbs, int rows, int topK,
        int vocabSize, int tokensPerRequest, int *invalidProposal) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * topK;
    if (index >= total) {
        return;
    }
    int row = index / topK;
    int token = candidateIds[index];
    if (token >= 0 && token < vocabSize) {
        draftProbs[(long long)row * vocabSize + token] =
            candidateProbs[index];
    } else if (invalidProposal) {
        // The sampler adds each request's accepted length to its own counter.
        atomicExch(invalidProposal + row / tokensPerRequest, INT_MIN);
    }
}

template<bool AddResidual, typename InT, typename OutT>
__global__ void Q4DFlashDynamicConvBf16Kernel(
        const InT *__restrict__ source,
        const __nv_bfloat16 *__restrict__ dynamicProjection,
        const __nv_bfloat16 *__restrict__ baseKernel,
        OutT *__restrict__ output,
        int side, int tokenCount, int blockSize, int hiddenSize,
        int groupSize, int kernelSize) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = tokenCount * hiddenSize;
    if (index >= total) {
        return;
    }

    int flatToken = index / hiddenSize;
    int token = flatToken % blockSize;
    int channel = index - flatToken * hiddenSize;
    int group = channel / groupSize;
    int groups = hiddenSize / groupSize;
    __nv_bfloat16 accumulated = __float2bfloat16_rn(0.0f);
    for (int tap = 0; tap < kernelSize && tap <= token; tap++) {
        size_t dynamicIndex =
            (((size_t)flatToken * 2 + side) * kernelSize + tap) * groups +
            group;
        size_t baseIndex =
            ((size_t)side * kernelSize + tap) * hiddenSize + channel;
        __nv_bfloat16 coefficient = __float2bfloat16_rn(
            __bfloat162float(dynamicProjection[dynamicIndex]) +
            __bfloat162float(baseKernel[baseIndex]));
        const InT input = source[(flatToken - tap) * hiddenSize + channel];
        __nv_bfloat16 rounded;
        if constexpr (std::is_same_v<InT, half>)
            rounded = __float2bfloat16_rn(__half2float(input));
        else
            rounded = input;
        __nv_bfloat16 product = __float2bfloat16_rn(__bfloat162float(rounded) * __bfloat162float(coefficient));
        if (tap == 0) {
            accumulated = product;
        } else {
            accumulated = __float2bfloat16_rn(
                __bfloat162float(accumulated) + __bfloat162float(product));
        }
    }
    static_assert(!AddResidual || std::is_same_v<OutT, __nv_bfloat16>);
    if constexpr (AddResidual)
        accumulated = __float2bfloat16_rn(__bfloat162float(output[index]) + __bfloat162float(accumulated));
    if constexpr (std::is_same_v<OutT, half>)
        output[index] = __float2half_rn(__bfloat162float(accumulated));
    else
        output[index] = accumulated;
}

struct alignas(16) DFlashBf16Channels {
    __nv_bfloat162 pairs[4];
};

struct alignas(16) DFlashHalfChannels {
    half2 pairs[4];
};

__global__ void Q4DFlashReducePeerKernel(const DFlashHalfChannels *local,
        const DFlashHalfChannels *peer, DFlashBf16Channels *output, size_t packs) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= packs) return;
    const auto a = local[i], b = peer[i];
    DFlashBf16Channels result;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        // Preserve FP16 partial addition followed by BF16 conversion.
        result.pairs[j] = __float22bfloat162_rn(__half22float2(__hadd2(a.pairs[j], b.pairs[j])));
    }
    output[i] = result;
}

bool Q4CudaDFlashReducePeer(const q4core::Data &local, const q4core::Data &peer,
                                 q4core::Data &output) {
    if (local.dataType != q4core::FLOAT16 || peer.dataType != q4core::FLOAT16 ||
        output.dataType != q4core::BFLOAT16 || local.dims.empty() ||
        peer.dims != local.dims || output.dims != local.dims ||
        !Q4CudaDataHasDenseStrides(local) || !Q4CudaDataHasDenseStrides(peer) ||
        !Q4CudaDataHasDenseStrides(output) || !local.cudaData || !peer.cudaData || !output.cudaData ||
        ((uintptr_t(local.cudaData) | uintptr_t(peer.cudaData) | uintptr_t(output.cudaData)) & 15) != 0 ||
        Q4CudaRuntimeArch() < 80) return false;
    const size_t count = local.Count(0);
    if (count == 0 || count % 8 != 0) return false;
    constexpr int threads = 128;
    const size_t packs = count / 8;
    Q4DFlashReducePeerKernel<<<(packs + threads - 1) / threads, threads, 0, cudaStreamPerThread>>>(
        static_cast<const DFlashHalfChannels *>(local.cudaData), static_cast<const DFlashHalfChannels *>(peer.cudaData),
        static_cast<DFlashBf16Channels *>(output.cudaData), packs);
    checkCudaErrors("DFlash peer partial reduction", cudaGetLastError());
    return true;
}

namespace {
struct DFlashPeerPartials { const __nv_bfloat16 *ptrs[8]; };
struct alignas(16) DFlashU16x8 { uint16_t v[8]; };

__device__ __forceinline__ float DFlashFastBf16ToFloat(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t DFlashFastFloatToBf16Rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__global__ void DFlashSumPeerPartials4Vec8(const DFlashU16x8 * __restrict__ p0,
                                           const DFlashU16x8 * __restrict__ p1,
                                           const DFlashU16x8 * __restrict__ p2,
                                           const DFlashU16x8 * __restrict__ p3,
                                           DFlashU16x8 * __restrict__ out, size_t packs) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= packs) return;
    const DFlashU16x8 a = p0[i], b = p1[i], c = p2[i], d = p3[i];
    DFlashU16x8 res;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint16_t s = DFlashFastFloatToBf16Rn(DFlashFastBf16ToFloat(a.v[j]) + DFlashFastBf16ToFloat(b.v[j]));
        s = DFlashFastFloatToBf16Rn(DFlashFastBf16ToFloat(s) + DFlashFastBf16ToFloat(c.v[j]));
        s = DFlashFastFloatToBf16Rn(DFlashFastBf16ToFloat(s) + DFlashFastBf16ToFloat(d.v[j]));
        res.v[j] = s;
    }
    out[i] = res;
}

__global__ void DFlashSumPeerPartials(DFlashPeerPartials partials, int ranks,
                                     __nv_bfloat16 *out, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    __nv_bfloat16 sum = partials.ptrs[0][i];
    for (int r = 1; r < ranks; ++r)
        sum = __float2bfloat16_rn(__bfloat162float(sum) + __bfloat162float(partials.ptrs[r][i]));
    out[i] = sum;
}
}
bool Q4CudaDFlashSumPeers(const std::vector<const q4core::Data *> &partials, q4core::Data &out) {
    if (partials.size() < 2 || partials.size() > 8 || out.dataType != q4core::BFLOAT16 ||
        !out.cudaData || !Q4CudaDataHasDenseStrides(out)) return false;
    DFlashPeerPartials args{};
    for (size_t i = 0; i < partials.size(); ++i) {
        const auto *p = partials[i];
        if (!p || p->dataType != out.dataType || p->dims != out.dims || !p->cudaData ||
            !Q4CudaDataHasDenseStrides(*p)) return false;
        args.ptrs[i] = static_cast<const __nv_bfloat16 *>(p->cudaData);
    }
    const size_t count = out.Count(0);
    if (!count) return false;
    if (Q4CudaRuntimeArch() == 70 && partials.size() == 4 && (count & 7) == 0 &&
        ((uintptr_t(out.cudaData) | uintptr_t(args.ptrs[0]) | uintptr_t(args.ptrs[1]) |
          uintptr_t(args.ptrs[2]) | uintptr_t(args.ptrs[3])) & 15) == 0) {
        const size_t packs = count >> 3;
        DFlashSumPeerPartials4Vec8<<<(packs + 127) / 128, 128, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const DFlashU16x8 *>(args.ptrs[0]),
            reinterpret_cast<const DFlashU16x8 *>(args.ptrs[1]),
            reinterpret_cast<const DFlashU16x8 *>(args.ptrs[2]),
            reinterpret_cast<const DFlashU16x8 *>(args.ptrs[3]),
            reinterpret_cast<DFlashU16x8 *>(out.cudaData), packs);
    } else {
        DFlashSumPeerPartials<<<(count+255)/256,256,0,cudaStreamPerThread>>>(
            args, partials.size(), static_cast<__nv_bfloat16 *>(out.cudaData), count);
    }
    checkCudaErrors("DFlash peer partial sum", cudaGetLastError());
    return true;
}

__global__ void Q4DFlashCopyPeerVec16Kernel(uint4 * __restrict__ dst, const uint4 * __restrict__ src, size_t vecs) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < vecs) dst[i] = src[i];
}

bool Q4CudaDFlashCopyFromPeer(void *dst, const void *src, size_t bytes) {
    if (Q4CudaRuntimeArch() != 70 || !dst || !src || bytes == 0 || bytes > (512ull << 10) ||
        (bytes & 15) != 0 || (uintptr_t(dst) & 15) != 0 || (uintptr_t(src) & 15) != 0) {
        return false;
    }
    const size_t vecs = bytes >> 4;
    const int threads = 128;
    const int blocks = int((vecs + threads - 1) / threads);
    Q4DFlashCopyPeerVec16Kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
        static_cast<uint4 *>(dst), static_cast<const uint4 *>(src), vecs);
    checkCudaErrors("DFlash SM70 peer vector copy", cudaGetLastError());
    return true;
}

__device__ __forceinline__ __nv_bfloat162 DFlashBf16Add2Exact(__nv_bfloat162 a, __nv_bfloat162 b) {
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    return __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
}
__device__ __forceinline__ __nv_bfloat162 DFlashBf16Mul2Exact(__nv_bfloat162 a, __nv_bfloat162 b) {
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    return __floats2bfloat162_rn(fa.x * fb.x, fa.y * fb.y);
}

struct alignas(8) DFlashU16x4 {
    uint16_t v[4];
};

template<bool SrcHalf>
__device__ __forceinline__ float DFlashConvSource(uint16_t bits) {
    if constexpr (SrcHalf) bits = DFlashFastFloatToBf16Rn(__half2float(__ushort_as_half(bits)));
    return DFlashFastBf16ToFloat(bits);
}

template<bool SrcHalf>
__global__ __launch_bounds__(512, 2)
void Q4DFlashConvAddRmsNormBf16Kernel(
        const DFlashBf16Channels * __restrict__ src,
        const __nv_bfloat16 * __restrict__ dyn,
        const DFlashBf16Channels * __restrict__ base,
        DFlashBf16Channels * __restrict__ residualInOut,
        const float * __restrict__ normW,
        DFlashBf16Channels * __restrict__ normOut,
        int blockSize, int packsPerRow4, int packsPerGroup4, float eps) {
    const int row = blockIdx.x;
    const int pack = threadIdx.x; // 0..511 (hidden=2048 -> 512 packs of 4 BF16s)
    const int lane = pack & 31, warp = pack >> 5;
    const size_t idx = size_t(row) * packsPerRow4 + pack;
    const int groups = packsPerRow4 / packsPerGroup4;
    const uint16_t *dPtr = reinterpret_cast<const uint16_t *>(dyn) + (size_t(row) * 4 + 2) * groups + pack / packsPerGroup4;
    const DFlashU16x4 *bPtr = reinterpret_cast<const DFlashU16x4 *>(base) + size_t(2) * packsPerRow4 + pack;

    const DFlashU16x4 sv = reinterpret_cast<const DFlashU16x4 *>(src)[idx];
    const DFlashU16x4 b0 = *bPtr;
    const float del0 = DFlashFastBf16ToFloat(*dPtr);
    uint16_t val[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t c0 = DFlashFastFloatToBf16Rn(DFlashFastBf16ToFloat(b0.v[i]) + del0);
        val[i] = DFlashFastFloatToBf16Rn(DFlashConvSource<SrcHalf>(sv.v[i]) * DFlashFastBf16ToFloat(c0));
    }
    if (row % blockSize != 0) {
        const DFlashU16x4 prev = reinterpret_cast<const DFlashU16x4 *>(src)[idx - packsPerRow4];
        const DFlashU16x4 b1 = bPtr[packsPerRow4];
        const float del1 = DFlashFastBf16ToFloat(dPtr[groups]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t c1 = DFlashFastFloatToBf16Rn(DFlashFastBf16ToFloat(b1.v[i]) + del1);
            const uint16_t p1 = DFlashFastFloatToBf16Rn(DFlashConvSource<SrcHalf>(prev.v[i]) * DFlashFastBf16ToFloat(c1));
            val[i] = DFlashFastFloatToBf16Rn(DFlashFastBf16ToFloat(val[i]) + DFlashFastBf16ToFloat(p1));
        }
    }
    DFlashU16x4 res = reinterpret_cast<const DFlashU16x4 *>(residualInOut)[idx];
    float sq = 0.0f;
    float fv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        res.v[i] = DFlashFastFloatToBf16Rn(DFlashFastBf16ToFloat(res.v[i]) + DFlashFastBf16ToFloat(val[i]));
        fv[i] = DFlashFastBf16ToFloat(res.v[i]);
        sq = fmaf(fv[i], fv[i], sq);
    }
    reinterpret_cast<DFlashU16x4 *>(residualInOut)[idx] = res;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    __shared__ float sWarp[16];
    if (lane == 0) sWarp[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += sWarp[w];
    const float inv = rsqrtf(tot / float(packsPerRow4 * 4) + eps);
    const float4 nw = __ldg(reinterpret_cast<const float4 *>(normW + pack * 4));
    DFlashU16x4 nout;
    nout.v[0] = DFlashFastFloatToBf16Rn(fv[0] * inv * nw.x);
    nout.v[1] = DFlashFastFloatToBf16Rn(fv[1] * inv * nw.y);
    nout.v[2] = DFlashFastFloatToBf16Rn(fv[2] * inv * nw.z);
    nout.v[3] = DFlashFastFloatToBf16Rn(fv[3] * inv * nw.w);
    reinterpret_cast<DFlashU16x4 *>(normOut)[idx] = nout;
}

// One eight-token block. Preserve the BF16 rounding of both taps and
// the strided pair order of Q4RMSNormKernelInner1<512>.
template<bool SrcHalf>
__global__ void Q4DFlashConvNorm2048(
        const void *__restrict__ source, const __nv_bfloat16 *__restrict__ dynamic,
        const __nv_bfloat162 *__restrict__ base, __nv_bfloat162 *__restrict__ residual,
        const float2 *__restrict__ weight, __nv_bfloat162 *__restrict__ output,
        float eps) {
    constexpr int pairs = 2048 / 2, pairsPerGroup = 16 / 2;
    constexpr int groups = pairs / pairsPerGroup;
    const int row = blockIdx.x, tid = threadIdx.x;
    dynamic += (row * 4 + 2) * groups;
    float2 x[2], w[2];
    float sum = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col = tid + p * 512, i = row * pairs + col;
        w[p] = __ldg(weight + col);
        auto tap = [&](int t) {
            const int off = i - pairs * t;
            __nv_bfloat162 v;
            if constexpr (SrcHalf)
                v = __float22bfloat162_rn(__half22float2(static_cast<const half2 *>(source)[off]));
            else
                v = static_cast<const __nv_bfloat162 *>(source)[off];
            const auto delta = __bfloat162bfloat162(dynamic[t * groups + col / pairsPerGroup]);
            return __hmul2_rn(v, __hadd2_rn(base[(2 + t) * pairs + col], delta));
        };
        auto v = tap(0);
        if (row > 0) v = __hadd2_rn(v, tap(1));
        v = __hadd2_rn(residual[i], v);
        residual[i] = v;
        x[p] = __bfloat1622float2(v);
        sum += x[p].x * x[p].x + x[p].y * x[p].y;
    }
    __shared__ float partial[16];
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    const int lane = tid & 31;
    if (lane == 0) partial[tid >> 5] = sum;
    __syncthreads();
    sum = lane < 16 ? partial[lane] : 0.f;
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    const float inv = rsqrtf(__shfl_sync(0xffffffffu, sum, 0) / 2048.f + eps);
#pragma unroll
    for (int p = 0; p < 2; ++p)
        output[row * pairs + tid + p * 512] = __floats2bfloat162_rn(
            x[p].x * inv * w[p].x, x[p].y * inv * w[p].y);
}

bool Q4CudaDFlashConvAddRmsNorm(const q4core::Data &source, const q4core::Data &dynamicProjection,
                                     const q4core::Data &baseKernel, q4core::Data &residualInOut,
                                     const q4core::Data &normWeight, q4core::Data &normOut,
                                     int blockSize, int groupSize, float eps) {
    const int arch = Q4CudaRuntimeArch();
    if (arch != 70 && arch != 75 && arch != 89 && arch != 120) return false;
    const bool halfSource = arch != 70 && source.dataType == q4core::FLOAT16;
    if ((!halfSource && source.dataType != q4core::BFLOAT16) || dynamicProjection.dataType != q4core::BFLOAT16 ||
        baseKernel.dataType != q4core::BFLOAT16 || residualInOut.dataType != q4core::BFLOAT16 ||
        normWeight.dataType != q4core::FLOAT32) {
        return false;
    }
    if (!source.cudaData || !dynamicProjection.cudaData || !baseKernel.cudaData ||
        !residualInOut.cudaData || !normWeight.cudaData ||
        !Q4CudaDataHasDenseStrides(source) || !Q4CudaDataHasDenseStrides(dynamicProjection) ||
        !Q4CudaDataHasDenseStrides(baseKernel) || !Q4CudaDataHasDenseStrides(residualInOut) ||
        !Q4CudaDataHasDenseStrides(normWeight)) {
        return false;
    }
    if (source.dims.size() < 2 || residualInOut.dims != source.dims || blockSize <= 0 ||
        groupSize <= 0 || (groupSize % 8) != 0) {
        return false;
    }
    const int hiddenSize = source.dims.back();
    if (hiddenSize != 2048 || (hiddenSize % groupSize) != 0 ||
        baseKernel.Count(0) != uint64_t(4) * hiddenSize ||
        normWeight.Count(0) != uint64_t(hiddenSize)) {
        return false;
    }
    const uint64_t tokenCount = source.Count(0) / hiddenSize;
    if (arch == 120 && (blockSize != 8 || tokenCount != 8 || groupSize != 16)) return false;
    const int groups = hiddenSize / groupSize;
    if (tokenCount == 0 || tokenCount > 64 ||
        dynamicProjection.Count(0) != tokenCount * 4 * groups) {
        return false;
    }
    if ((uintptr_t(source.cudaData) & 15) != 0 || (uintptr_t(baseKernel.cudaData) & 15) != 0 ||
        (uintptr_t(residualInOut.cudaData) & 15) != 0 || (uintptr_t(normWeight.cudaData) & 15) != 0) {
        return false;
    }
    if (normOut.cudaData == residualInOut.cudaData) return false;
    normOut.dataType = q4core::BFLOAT16;
    normOut.UpdateUnitSize();
    normOut.dataDevice = q4core::DataDevice::CUDA;
    normOut.dataDeviceIds = residualInOut.dataDeviceIds;
    normOut.Resize(residualInOut.dims);
    normOut.Allocate(false);
    if (!normOut.cudaData || (uintptr_t(normOut.cudaData) & 15) != 0) return false;
    auto launch = [&](auto srcHalf) {
        if (arch == 120) {
            Q4DFlashConvNorm2048<decltype(srcHalf)::value><<<int(tokenCount), 512, 0, cudaStreamPerThread>>>(
                source.cudaData, static_cast<const __nv_bfloat16 *>(dynamicProjection.cudaData),
                static_cast<const __nv_bfloat162 *>(baseKernel.cudaData),
                static_cast<__nv_bfloat162 *>(residualInOut.cudaData),
                static_cast<const float2 *>(normWeight.cudaData),
                static_cast<__nv_bfloat162 *>(normOut.cudaData), eps);
            return;
        }
        Q4DFlashConvAddRmsNormBf16Kernel<decltype(srcHalf)::value><<<int(tokenCount), 512, 0, cudaStreamPerThread>>>(
            static_cast<const DFlashBf16Channels *>(source.cudaData),
            static_cast<const __nv_bfloat16 *>(dynamicProjection.cudaData),
            static_cast<const DFlashBf16Channels *>(baseKernel.cudaData),
            static_cast<DFlashBf16Channels *>(residualInOut.cudaData),
            static_cast<const float *>(normWeight.cudaData),
            static_cast<DFlashBf16Channels *>(normOut.cudaData),
            blockSize, hiddenSize / 4, groupSize / 4, eps);
    };
    if (halfSource) launch(std::true_type{});
    else launch(std::false_type{});
    checkCudaErrors("DFlash fused conv+add+rmsnorm", cudaGetLastError());
    return true;
}

// Eight adjacent channels share each dynamic coefficient. Keep the BF16
// rounding after the coefficient, product and sum, including the first tap.
struct alignas(16) DFlashConvHalfChannels {
    half2 pairs[4];
};

__device__ __forceinline__ DFlashBf16Channels DFlashLoadAsBf16Channels(const void *ptr, size_t index, bool srcHalf) {
    if (!srcHalf) return static_cast<const DFlashBf16Channels *>(ptr)[index];
    const DFlashConvHalfChannels h = static_cast<const DFlashConvHalfChannels *>(ptr)[index];
    DFlashBf16Channels out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h.pairs[i]);
        out.pairs[i] = __floats2bfloat162_rn(f.x, f.y);
    }
    return out;
}

template<bool AddResidual, bool SrcHalf = false, bool OutHalf = false>
__global__ void Q4DFlashConvTwoTapKernel(
        const void *__restrict__ source,
        const __nv_bfloat16 *__restrict__ dynamic,
        const DFlashBf16Channels *__restrict__ base,
        void *__restrict__ output,
        int side, int blockSize, int packsPerRow, int packsPerGroup) {
    const int pack = blockIdx.y * blockDim.x + threadIdx.x;
    if (pack >= packsPerRow) return;
    const int row = blockIdx.x;
    const size_t index = size_t(row) * packsPerRow + pack;
    const int groups = packsPerRow / packsPerGroup;
    dynamic += (size_t(row) * 4 + side * 2) * groups + pack / packsPerGroup;
    base += size_t(side * 2) * packsPerRow + pack;
    DFlashBf16Channels value = DFlashLoadAsBf16Channels(source, index, SrcHalf);
    const DFlashBf16Channels base0 = *base;
    const __nv_bfloat162 delta0 = __bfloat162bfloat162(*dynamic);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        value.pairs[i] = __hmul2_rn(value.pairs[i], __hadd2_rn(base0.pairs[i], delta0));
    if (row % blockSize != 0) {
        const DFlashBf16Channels previous = DFlashLoadAsBf16Channels(source, index - packsPerRow, SrcHalf);
        const DFlashBf16Channels base1 = base[packsPerRow];
        const __nv_bfloat162 delta1 = __bfloat162bfloat162(dynamic[groups]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto product = __hmul2_rn(previous.pairs[i], __hadd2_rn(base1.pairs[i], delta1));
            value.pairs[i] = __hadd2_rn(value.pairs[i], product);
        }
    }
    if constexpr (AddResidual) {
        const DFlashBf16Channels residual = static_cast<const DFlashBf16Channels *>(output)[index];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            value.pairs[i] = __hadd2_rn(residual.pairs[i], value.pairs[i]);
    }
    if constexpr (OutHalf) {
        DFlashConvHalfChannels outH;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(value.pairs[i]);
            outH.pairs[i] = __float22half2_rn(f);
        }
        static_cast<DFlashConvHalfChannels *>(output)[index] = outH;
    } else {
        static_cast<DFlashBf16Channels *>(output)[index] = value;
    }
}

template<bool AddResidual>
static bool DFlashDynamicConv(
        const q4core::Data &source,
        const q4core::Data &dynamicProjection,
        const q4core::Data &baseKernel,
        q4core::Data &output,
        int side, int blockSize, int hiddenSize,
        int groupSize, int kernelSize) {
    if (side < 0 || side >= 2 || blockSize <= 0 || hiddenSize <= 0 ||
        groupSize <= 0 || kernelSize <= 0 ||
        hiddenSize % groupSize != 0 ||
        (source.dataType != q4core::DataType::BFLOAT16 &&
         !(AddResidual && source.dataType == q4core::DataType::FLOAT16)) ||
        dynamicProjection.dataType != q4core::DataType::BFLOAT16 ||
        baseKernel.dataType != q4core::DataType::BFLOAT16 ||
        (output.dataType != q4core::DataType::BFLOAT16 &&
         !(!AddResidual && output.dataType == q4core::DataType::FLOAT16)) ||
        source.Count(0) == 0 ||
        source.Count(0) % ((uint64_t)blockSize * hiddenSize) != 0 ||
        dynamicProjection.Count(0) !=
            (source.Count(0) / hiddenSize) * 2 * kernelSize *
                (hiddenSize / groupSize) ||
        baseKernel.Count(0) !=
            (uint64_t)2 * kernelSize * hiddenSize ||
        output.Count(0) != source.Count(0) ||
        !Q4CudaDataHasDenseStrides(source) ||
        !Q4CudaDataHasDenseStrides(dynamicProjection) ||
        !Q4CudaDataHasDenseStrides(baseKernel) ||
        !Q4CudaDataHasDenseStrides(output) ||
        !Q4CudaDataCanShareDevice(source, dynamicProjection) ||
        !Q4CudaDataCanShareDevice(source, baseKernel) ||
        !Q4CudaDataCanShareDevice(source, output)) {
        return false;
    }
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(source, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }

    if (AddResidual && (output.cudaData == source.cudaData ||
                        output.cudaData == dynamicProjection.cudaData || output.cudaData == baseKernel.cudaData)) return false;
    const int tokenCount = source.Count(0) / hiddenSize;
    const bool srcHalf = (source.dataType == q4core::DataType::FLOAT16);
    const bool outHalf = (output.dataType == q4core::DataType::FLOAT16);
    if (kernelSize == 2 && groupSize % 8 == 0 &&
        ((uintptr_t(source.cudaData) | uintptr_t(baseKernel.cudaData) | uintptr_t(output.cudaData)) & 15) == 0 &&
        Q4CudaRuntimeArch() >= 80) {
        constexpr int threads = 128;
        const int packs = hiddenSize / 8;
        const dim3 grid(tokenCount, (packs + threads - 1) / threads);
        if (srcHalf) {
            Q4DFlashConvTwoTapKernel<AddResidual, true, false><<<grid, threads, 0, cudaStreamPerThread>>>(
                source.cudaData, static_cast<const __nv_bfloat16 *>(dynamicProjection.cudaData),
                static_cast<const DFlashBf16Channels *>(baseKernel.cudaData),
                output.cudaData, side, blockSize, packs, groupSize / 8);
        } else if (outHalf) {
            Q4DFlashConvTwoTapKernel<AddResidual, false, true><<<grid, threads, 0, cudaStreamPerThread>>>(
                source.cudaData, static_cast<const __nv_bfloat16 *>(dynamicProjection.cudaData),
                static_cast<const DFlashBf16Channels *>(baseKernel.cudaData),
                output.cudaData, side, blockSize, packs, groupSize / 8);
        } else {
            Q4DFlashConvTwoTapKernel<AddResidual, false, false><<<grid, threads, 0, cudaStreamPerThread>>>(
                source.cudaData, static_cast<const __nv_bfloat16 *>(dynamicProjection.cudaData),
                static_cast<const DFlashBf16Channels *>(baseKernel.cudaData),
                output.cudaData, side, blockSize, packs, groupSize / 8);
        }
    } else {
        const int total = tokenCount * hiddenSize;
        auto launch = [&](const auto *src, auto *dst) {
            Q4DFlashDynamicConvBf16Kernel<AddResidual><<<(total + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                src, static_cast<const __nv_bfloat16 *>(dynamicProjection.cudaData),
                static_cast<const __nv_bfloat16 *>(baseKernel.cudaData), dst,
                side, tokenCount, blockSize, hiddenSize, groupSize, kernelSize);
        };
        if constexpr (AddResidual) {
            auto *dst = static_cast<__nv_bfloat16 *>(output.cudaData);
            if (srcHalf) launch(static_cast<const half *>(source.cudaData), dst);
            else launch(static_cast<const __nv_bfloat16 *>(source.cudaData), dst);
        } else {
            const auto *src = static_cast<const __nv_bfloat16 *>(source.cudaData);
            if (outHalf) launch(src, static_cast<half *>(output.cudaData));
            else launch(src, static_cast<__nv_bfloat16 *>(output.cudaData));
        }
    }
    cudaError_t state = cudaPeekAtLastError();
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}


bool Q4CudaDFlashDynamicConv(
        const q4core::Data &source,
        const q4core::Data &dynamicProjection,
        const q4core::Data &baseKernel,
        q4core::Data &output,
        int side, int blockSize, int hiddenSize,
        int groupSize, int kernelSize) {
    return DFlashDynamicConv<false>(source, dynamicProjection, baseKernel, output, side, blockSize, hiddenSize, groupSize, kernelSize);
}

bool Q4CudaDFlashDynamicConvAdd(
        const q4core::Data &source,
        const q4core::Data &dynamicProjection,
        const q4core::Data &baseKernel,
        q4core::Data &output,
        int side, int blockSize, int hiddenSize,
        int groupSize, int kernelSize) {
    return DFlashDynamicConv<true>(source, dynamicProjection, baseKernel, output, side, blockSize, hiddenSize, groupSize, kernelSize);
}

// A position-independent frequency vector preserves the former host powf
// rounding. Evaluate only the requested positions; no context-sized table or
// pointers that change at position-capacity boundaries are needed.
__device__ __forceinline__ void Q4DFlashRopeSinCos(
        int position, float inverseFrequency, float &sine, float &cosine) {
    const float angle = __fmul_rn((float)position, inverseFrequency);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    __sincosf(angle, &sine, &cosine);
#else
    double s, c;
    sincos((double)angle, &s, &c);
    sine = __double2float_rn(s);
    cosine = __double2float_rn(c);
#endif
}

template <typename T>
__global__ void Q4DFlashApplyRopeKernel(
        T *input, const float *positions, const float *inverseFrequency,
        size_t pairs, int heads, int headDim) {
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= pairs) return;
    const int halfDim = headDim / 2;
    const int channel = index % halfDim;
    const size_t row = index / halfDim;
    const int position = (int)positions[row / heads];
    float sine, cosine;
    Q4DFlashRopeSinCos(position, inverseFrequency[channel], sine, cosine);
    T *values = input + row * headDim;
    const float first = Q4CudaValueToFloat(values[channel]);
    const float second = Q4CudaValueToFloat(values[channel + halfDim]);
    values[channel] = Q4CudaFloatToValue<T>(first * cosine - second * sine);
    values[channel + halfDim] = Q4CudaFloatToValue<T>(first * sine + second * cosine);
}

bool Q4CudaDFlashApplyRope(
        q4core::Data &input, const q4core::Data &positionIds,
        const q4core::Data &ropeInvFreq) {
    if (input.dims.size() != 4 || input.dims[0] <= 0 || input.dims[1] <= 0 ||
        input.dims[2] <= 0 || input.dims[3] <= 0 || input.dims[3] % 2 ||
        positionIds.dims != std::vector<int>({input.dims[0], input.dims[1]}) ||
        positionIds.dataType != q4core::DataType::FLOAT32 ||
        ropeInvFreq.dataType != q4core::DataType::FLOAT32 ||
        ropeInvFreq.dims != std::vector<int>({input.dims[3] / 2}) ||
        !Q4CudaDataHasDenseStrides(input) ||
        !Q4CudaDataHasDenseStrides(positionIds) ||
        !Q4CudaDataHasDenseStrides(ropeInvFreq) ||
        !Q4CudaDataCanShareDevice(input, positionIds) ||
        !Q4CudaDataCanShareDevice(input, ropeInvFreq)) return false;
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(input, device) ||
        Q4CudaGetDevice() != device) return false;
    const size_t pairs = (size_t)input.dims[0] * input.dims[1] * input.dims[2] * (input.dims[3] / 2);
    const unsigned int blocks = (unsigned int)((pairs + 255) / 256);
#define DFLASH_APPLY_ROPE(TYPE) Q4DFlashApplyRopeKernel<TYPE><<<blocks, 256, 0, cudaStreamPerThread>>>( \
        (TYPE*)input.cudaData, (const float*)positionIds.cudaData, (const float*)ropeInvFreq.cudaData, \
        pairs, input.dims[2], input.dims[3])
    if (input.dataType == q4core::DataType::BFLOAT16) { DFLASH_APPLY_ROPE(__nv_bfloat16); }
    else if (input.dataType == q4core::DataType::FLOAT16) { DFLASH_APPLY_ROPE(half); }
    else if (input.dataType == q4core::DataType::FLOAT32) { DFLASH_APPLY_ROPE(float); }
    else return false;
#undef DFLASH_APPLY_ROPE
    cudaError_t state = cudaPeekAtLastError();
    if (state != cudaSuccess) { cudaGetLastError(); return false; }
    return true;
}

// Warp per head. Heads of the same token share the 64 RoPE angles; both
// halves keep the pairwise reduction and BF16 rounding of the 128-wide norm.
template <typename InT = __nv_bfloat16>
__global__ void Q4DFlashPrepareQkvBf16Kernel(
        const InT *__restrict__ qkv, const float *__restrict__ qNormWeight,
        const float *__restrict__ kNormWeight, const float *__restrict__ positionIds,
        const float *__restrict__ ropeInvFreq, half *__restrict__ query,
        half *__restrict__ key, half *__restrict__ value, int tokens, int projectionStride,
        int queryHeads, int kvHeads, float eps, const Q4DFlashKvView *__restrict__ kvCacheView, int requestWidth) {
    constexpr int headDim = 128, halfDim = headDim / 2;
    const int token = blockIdx.x;
    const int localToken = kvCacheView ? token % requestWidth : token;
    if (kvCacheView) kvCacheView += token / requestWidth;
    const int firstHead = blockIdx.y * (blockDim.x / 32);
    const int head = firstHead + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    __shared__ float sine[halfDim], cosine[halfDim];
    if (firstHead < queryHeads + kvHeads) {
        if (threadIdx.x < halfDim) {
            Q4DFlashRopeSinCos((int)positionIds[token], ropeInvFreq[threadIdx.x],
                                    sine[threadIdx.x], cosine[threadIdx.x]);
        }
        __syncthreads();
    }
    if (head >= queryHeads + 2 * kvHeads) return;
    const InT *source = qkv + size_t(token) * projectionStride + head * headDim;
    const int channel = lane * 2;
    if (head >= queryHeads + kvHeads) {
        const int vh = head - queryHeads - kvHeads;
        half *out = kvCacheView
            ? (static_cast<half *>(kvCacheView[0].value) + size_t(vh) * kvCacheView[0].valueStride +
               size_t(kvCacheView[0].tokens + localToken) * headDim)
            : (value + (size_t(vh) * tokens + token) * headDim);
        half2 *out2 = reinterpret_cast<half2 *>(out);
        if constexpr (std::is_same_v<InT, half>) {
            const half2 *src2 = reinterpret_cast<const half2 *>(source);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float2 f = __half22float2(src2[lane + p * 32]);
                out2[lane + p * 32] = make_half2(
                    __float2half_rz(DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(f.x))),
                    __float2half_rz(DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(f.y))));
            }
        } else {
            const uint32_t *src2 = reinterpret_cast<const uint32_t *>(source);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t raw = src2[lane + p * 32];
                out2[lane + p * 32] = make_half2(
                    __float2half_rz(__uint_as_float(raw << 16)),
                    __float2half_rz(__uint_as_float(raw & 0xffff0000u)));
            }
        }
        return;
    }
    float2 lo, hi;
    if constexpr (std::is_same_v<InT, half>) {
        const half2 *pairs = reinterpret_cast<const half2 *>(source);
        const float2 lof = __half22float2(pairs[lane]);
        const float2 hif = __half22float2(pairs[lane + 32]);
        lo = make_float2(DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(lof.x)),
                         DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(lof.y)));
        hi = make_float2(DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(hif.x)),
                         DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(hif.y)));
    } else {
        const uint32_t *pairs = reinterpret_cast<const uint32_t *>(source);
        const uint32_t p0 = pairs[lane], p1 = pairs[lane + 32];
        lo = make_float2(__uint_as_float(p0 << 16), __uint_as_float(p0 & 0xffff0000u));
        hi = make_float2(__uint_as_float(p1 << 16), __uint_as_float(p1 & 0xffff0000u));
    }
    float lowSum = lo.x * lo.x + lo.y * lo.y, highSum = hi.x * hi.x + hi.y * hi.y;
    for (int offset = 16; offset; offset >>= 1) {
        lowSum += __shfl_down_sync(0xffffffff, lowSum, offset);
        highSum += __shfl_down_sync(0xffffffff, highSum, offset);
    }
    float scale = rsqrtf(__shfl_sync(0xffffffff, lowSum + highSum, 0) / headDim + eps);
    const bool isQuery = head < queryHeads;
    const float *weight = isQuery ? qNormWeight : kNormWeight;
    half *out;
    if (isQuery) {
        out = query + (size_t(head) * tokens + token) * headDim;
    } else if (kvCacheView) {
        const int kh = head - queryHeads;
        out = static_cast<half *>(kvCacheView[0].key) + size_t(kh) * kvCacheView[0].keyStride +
              size_t(kvCacheView[0].tokens + localToken) * headDim;
    } else {
        out = key + (size_t(head - queryHeads) * tokens + token) * headDim;
    }
    const float2 wLo = __ldg(reinterpret_cast<const float2 *>(weight + channel));
    const float2 wHi = __ldg(reinterpret_cast<const float2 *>(weight + channel + halfDim));
    const float x0 = DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(lo.x * scale * wLo.x));
    const float y0 = DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(hi.x * scale * wHi.x));
    const float x1 = DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(lo.y * scale * wLo.y));
    const float y1 = DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(hi.y * scale * wHi.y));
    const float c0 = cosine[channel], s0 = sine[channel];
    const float c1 = cosine[channel + 1], s1 = sine[channel + 1];
    half2 *out2 = reinterpret_cast<half2 *>(out);
    out2[lane] = make_half2(
        __float2half_rz(DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(x0 * c0 - y0 * s0))),
        __float2half_rz(DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(x1 * c1 - y1 * s1))));
    out2[lane + 32] = make_half2(
        __float2half_rz(DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(x0 * s0 + y0 * c0))),
        __float2half_rz(DFlashFastBf16ToFloat(DFlashFastFloatToBf16Rn(x1 * s1 + y1 * c1))));
}

bool Q4CudaDFlashCanWriteProposalKv(int batch) {
    const int arch = Q4CudaRuntimeArch();
    return arch == 120 || (batch == 1 && (arch == 70 || arch == 75 || arch == 89));
}

bool Q4CudaDFlashPrepareQKVFused(
        const q4core::Data &qkv,
        const q4core::Data &qNormWeight,
        const q4core::Data &kNormWeight,
        const q4core::Data &positionIds,
        const q4core::Data &ropeInvFreq,
        q4core::Data &query,
        q4core::Data &key,
        q4core::Data &value,
        int tokens, int queryHeads, int kvHeads, int headDim, float eps,
        const Q4DFlashKvView *kvCacheView, int requestWidth) {
    if (requestWidth == 0) requestWidth = tokens;
    if (kvCacheView && (requestWidth <= 0 || tokens % requestWidth)) return false;
    if (tokens <= 0 || queryHeads <= 0 || kvHeads <= 0 || headDim != 128 ||
        (qkv.dataType != q4core::DataType::BFLOAT16 &&
         qkv.dataType != q4core::DataType::FLOAT16) ||
        qNormWeight.dataType != q4core::DataType::FLOAT32 ||
        kNormWeight.dataType != q4core::DataType::FLOAT32 ||
        positionIds.dataType != q4core::DataType::FLOAT32 ||
        ropeInvFreq.dataType != q4core::DataType::FLOAT32 ||
        query.dataType != q4core::DataType::FLOAT16 ||
        key.dataType != q4core::DataType::FLOAT16 ||
        value.dataType != q4core::DataType::FLOAT16 ||
        qkv.dims != std::vector<int>({1, tokens,
            (queryHeads + 2 * kvHeads) * headDim}) ||
        qNormWeight.dims != std::vector<int>({headDim}) ||
        kNormWeight.dims != std::vector<int>({headDim}) ||
        positionIds.dims != std::vector<int>({1, tokens}) ||
        ropeInvFreq.dims != std::vector<int>({headDim / 2}) ||
        query.dims != std::vector<int>({queryHeads, tokens, headDim}) ||
        key.dims != std::vector<int>({kvHeads, tokens, headDim}) ||
        value.dims != std::vector<int>({kvHeads, tokens, headDim}) ||
        !Q4CudaDataHasDenseStrides(qkv) ||
        !Q4CudaDataHasDenseStrides(qNormWeight) ||
        !Q4CudaDataHasDenseStrides(kNormWeight) ||
        !Q4CudaDataHasDenseStrides(positionIds) ||
        !Q4CudaDataHasDenseStrides(ropeInvFreq) ||
        !Q4CudaDataHasDenseStrides(query) ||
        !Q4CudaDataHasDenseStrides(key) ||
        !Q4CudaDataHasDenseStrides(value) ||
        !Q4CudaDataCanShareDevice(qkv, qNormWeight) ||
        !Q4CudaDataCanShareDevice(qkv, kNormWeight) ||
        !Q4CudaDataCanShareDevice(qkv, positionIds) ||
        !Q4CudaDataCanShareDevice(qkv, ropeInvFreq) ||
        !Q4CudaDataCanShareDevice(qkv, query) ||
        !Q4CudaDataCanShareDevice(qkv, key) ||
        !Q4CudaDataCanShareDevice(qkv, value)) {
        return false;
    }
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(qkv, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }

    constexpr int headsPerBlock = 4;
    const int heads = queryHeads + 2 * kvHeads;
    if (qkv.dataType == q4core::DataType::FLOAT16) {
        Q4DFlashPrepareQkvBf16Kernel<half><<<
            dim3(tokens, (heads + headsPerBlock - 1) / headsPerBlock), 32 * headsPerBlock, 0, cudaStreamPerThread>>>(
                (const half *)qkv.cudaData,
                (const float *)qNormWeight.cudaData,
                (const float *)kNormWeight.cudaData,
                (const float *)positionIds.cudaData,
                (const float *)ropeInvFreq.cudaData,
                (half *)query.cudaData, (half *)key.cudaData,
                (half *)value.cudaData,
                tokens, qkv.dims[2], queryHeads, kvHeads,
                eps, kvCacheView, requestWidth);
    } else {
        Q4DFlashPrepareQkvBf16Kernel<__nv_bfloat16><<<
            dim3(tokens, (heads + headsPerBlock - 1) / headsPerBlock), 32 * headsPerBlock, 0, cudaStreamPerThread>>>(
                (const __nv_bfloat16 *)qkv.cudaData,
                (const float *)qNormWeight.cudaData,
                (const float *)kNormWeight.cudaData,
                (const float *)positionIds.cudaData,
                (const float *)ropeInvFreq.cudaData,
                (half *)query.cudaData, (half *)key.cudaData,
                (half *)value.cudaData,
                tokens, qkv.dims[2], queryHeads, kvHeads,
                eps, kvCacheView, requestWidth);
    }
    cudaError_t state = cudaPeekAtLastError();
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

bool Q4CudaDFlashPrepareQKV(
        const q4core::Data &qkv,
        const q4core::Data &qNormWeight,
        const q4core::Data &kNormWeight,
        const q4core::Data &positionIds,
        const q4core::Data &ropeInvFreq,
        q4core::Data &query,
        q4core::Data &key,
        q4core::Data &value,
        int tokens, int queryHeads, int kvHeads, int headDim, float eps) {
    return Q4CudaDFlashPrepareQKVFused(
        qkv, qNormWeight, kNormWeight, positionIds, ropeInvFreq,
        query, key, value, tokens, queryHeads, kvHeads, headDim, eps, nullptr);
}

template <typename InT = __nv_bfloat16, typename OutT = __nv_bfloat16>
__global__ void Q4DFlashPrepareGateupBf16Kernel(
        const InT *__restrict__ gateup,
        OutT *__restrict__ output,
        int tokens, int intermediateSize) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = tokens * intermediateSize;
    if (index >= total) {
        return;
    }

    int token = index / intermediateSize;
    int channel = index - token * intermediateSize;
    const InT *row = gateup +
        (size_t)token * 2 * intermediateSize;
    half gate, up;
    if constexpr (std::is_same_v<InT, half>) {
        gate = __float2half_rz(__bfloat162float(__float2bfloat16_rn(__half2float(row[channel]))));
        up = __float2half_rz(__bfloat162float(__float2bfloat16_rn(__half2float(row[intermediateSize + channel]))));
    } else {
        gate = __float2half_rz(__bfloat162float(row[channel]));
        up = __float2half_rz(__bfloat162float(row[intermediateSize + channel]));
    }
#ifdef CUDA_NO_TENSOR_CORE
    float gateFloat = __half2float(gate);
    gate = __float2half(gateFloat / (1.0 + expf(-gateFloat)));
    gate = __float2half(
        __half2float(up) * 1.0f * __half2float(gate));
#else
    gate = __hdiv(gate, __hadd(__float2half(1.0), hexp(-gate)));
    gate *= (half)((float)up * 1.0f);
#endif
    const __nv_bfloat16 bfOut = __float2bfloat16_rn(__half2float(gate));
    if constexpr (std::is_same_v<OutT, half>) {
        output[index] = __float2half_rn(__bfloat162float(bfOut));
    } else {
        output[index] = bfOut;
    }
}

bool Q4CudaDFlashPrepareGateup(
        const q4core::Data &gateup,
        q4core::Data &output,
        int tokens, int intermediateSize) {
    if (tokens <= 0 || intermediateSize <= 0 ||
        (gateup.dataType != q4core::DataType::BFLOAT16 &&
         gateup.dataType != q4core::DataType::FLOAT16) ||
        (output.dataType != q4core::DataType::BFLOAT16 &&
         output.dataType != q4core::DataType::FLOAT16) ||
        gateup.dims !=
            std::vector<int>({1, tokens, 2 * intermediateSize}) ||
        output.dims !=
            std::vector<int>({1, tokens, intermediateSize}) ||
        !Q4CudaDataHasDenseStrides(gateup) ||
        !Q4CudaDataHasDenseStrides(output) ||
        !Q4CudaDataCanShareDevice(gateup, output)) {
        return false;
    }
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(gateup, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }

    int total = tokens * intermediateSize;
    const int blocks = (total + 255) / 256;
    if (gateup.dataType == q4core::DataType::FLOAT16 && output.dataType == q4core::DataType::FLOAT16) {
        Q4DFlashPrepareGateupBf16Kernel<half, half><<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const half *)gateup.cudaData, (half *)output.cudaData, tokens, intermediateSize);
    } else if (gateup.dataType == q4core::DataType::FLOAT16) {
        Q4DFlashPrepareGateupBf16Kernel<half, __nv_bfloat16><<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const half *)gateup.cudaData, (__nv_bfloat16 *)output.cudaData, tokens, intermediateSize);
    } else if (output.dataType == q4core::DataType::FLOAT16) {
        Q4DFlashPrepareGateupBf16Kernel<__nv_bfloat16, half><<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)gateup.cudaData, (half *)output.cudaData, tokens, intermediateSize);
    } else {
        Q4DFlashPrepareGateupBf16Kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)gateup.cudaData, (__nv_bfloat16 *)output.cudaData, tokens, intermediateSize);
    }
    cudaError_t state = cudaPeekAtLastError();
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}


struct Q4DFlashKvCacheOutput {
    half *pointers[10];
    size_t headStride;
    int tokenOffset;
};

__device__ __forceinline__ void Q4DFlashWriteKvHead(
        const __nv_bfloat16 *source, half *destination, const float *kNormWeights,
        const float *ropeInvFreq, int position, int layer, int kind, int headDim, float eps) {
    const int tid = threadIdx.x;

    if (kind != 0) {
        for (int channel = tid; channel < headDim; channel += blockDim.x) {
            destination[channel] = __float2half_rz(
                __bfloat162float(source[channel]));
        }
        return;
    }

    __shared__ float warpSums[2];
    __shared__ float scale;
    __shared__ __nv_bfloat16 normalized[128];
    const __nv_bfloat162 *source2 =
        reinterpret_cast<const __nv_bfloat162 *>(source);
    float sum2 = 0.0f;
    for (int channel = tid; channel < headDim / 2;
         channel += blockDim.x) {
        __nv_bfloat162 value = source2[channel];
        float low = __bfloat162float(value.x);
        float high = __bfloat162float(value.y);
        sum2 += low * low + high * high;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        warpSums[warp] = sum2;
    }
    __syncthreads();
    if (warp == 0) {
        float value = lane < 2 ? warpSums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }
        if (lane == 0) {
            scale = rsqrtf(value / headDim + eps);
        }
    }
    __syncthreads();

    const float *normWeight = kNormWeights + (size_t)layer * headDim;
    for (int channel = tid; channel < headDim / 2;
         channel += blockDim.x) {
        __nv_bfloat162 value = source2[channel];
        float low = __bfloat162float(value.x);
        float high = __bfloat162float(value.y);
        normalized[channel * 2] = __float2bfloat16_rn(
            low * scale * __ldg(normWeight + channel * 2));
        normalized[channel * 2 + 1] = __float2bfloat16_rn(
            high * scale * __ldg(normWeight + channel * 2 + 1));
    }
    __syncthreads();

    const int halfHeadDim = headDim / 2;
    if (tid < halfHeadDim) {
        float sine, cosine;
        Q4DFlashRopeSinCos(position, ropeInvFreq[tid], sine, cosine);
        const float first = __bfloat162float(normalized[tid]);
        const float second =
            __bfloat162float(normalized[tid + halfHeadDim]);
        const __nv_bfloat16 rotatedFirst = __float2bfloat16_rn(
            first * cosine - second * sine);
        const __nv_bfloat16 rotatedSecond = __float2bfloat16_rn(
            first * sine + second * cosine);
        destination[tid] = __float2half_rz(
            __bfloat162float(rotatedFirst));
        destination[tid + halfHeadDim] = __float2half_rz(
            __bfloat162float(rotatedSecond));
    }
}

__global__ void Q4DFlashMaterializeKvBf16Kernel(
        const __nv_bfloat16 *__restrict__ projectedKv,
        const float *__restrict__ kNormWeights,
        const float *__restrict__ positionIds,
        const float *__restrict__ ropeInvFreq,
        half *__restrict__ output,
        Q4DFlashKvCacheOutput cacheOutput,
        int tokens, int projectionStride, int kvHeads,
        int headDim, float eps) {
    int item = blockIdx.x;
    int kind = item & 1;
    item >>= 1;
    int head = item % kvHeads;
    item /= kvHeads;
    int token = item % tokens;
    int layer = item / tokens;

    const int sourceChannel =
        ((layer * 2 + kind) * kvHeads + head) * headDim;
    const __nv_bfloat16 *source =
        projectedKv + (size_t)token * projectionStride + sourceChannel;
    half *destination;
    if (output != nullptr) {
        destination = output +
            (size_t)(((layer * 2 + kind) * kvHeads + head) * tokens +
                     token) * headDim;
    } else {
        destination = cacheOutput.pointers[layer * 2 + kind] +
            (size_t)head * cacheOutput.headStride +
            (size_t)(cacheOutput.tokenOffset + token) * headDim;
    }
    Q4DFlashWriteKvHead(source, destination, kNormWeights, ropeInvFreq,
                           (int)positionIds[token], layer, kind, headDim, eps);
}

__global__ void Q4DFlashGatherAcceptedKernel(const Q4DFlashAcceptedRow *rows,
        uint16_t *output, int features, int tokens, int width, bool sourceHalf, bool outputHalf) {
    int row = blockIdx.x / features, feature = blockIdx.x % features;
    auto pointers = reinterpret_cast<const uint16_t *const *>(rows + tokens);
    auto src = pointers[feature] + size_t(rows[row].source) * width;
    auto dst = output + size_t(blockIdx.x) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        uint16_t v = src[i];
        if (sourceHalf != outputHalf) {
            v = sourceHalf ? __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(__ushort_as_half(v)))) :
                             __half_as_ushort(__float2half_rz(__bfloat162float(__ushort_as_bfloat16(v))));
        }
        dst[i] = v;
    }
}

void Q4CudaDFlashGatherAccepted(const Q4DFlashAcceptedRow *rows, void *output,
        int tokens, int features, int width, bool sourceHalf, bool outputHalf) {
    Q4DFlashGatherAcceptedKernel<<<tokens * features, 256, 0, cudaStreamPerThread>>>(
        rows, static_cast<uint16_t *>(output), features, tokens, width, sourceHalf, outputHalf);
    checkCudaErrors("DFlash accepted hidden gather", cudaGetLastError());
}

__global__ void Q4DFlashWriteAcceptedKvKernel(const __nv_bfloat16 *projected,
        const float *norm, const float *invFreq, const Q4DFlashAcceptedRow *rows,
        const Q4DFlashKvView *caches, int layers, int heads, int dim, float eps,
        bool useSourceRow) {
    int item = blockIdx.x;
    const int kind = item % 2, head = item / 2 % heads, layer = item / (2 * heads) % layers;
    const int token = item / (2 * heads * layers);
    const auto row = rows[token];
    const auto view = caches[size_t(row.request) * layers + layer];
    auto dst = static_cast<half *>(kind ? view.value : view.key) +
        size_t(head) * (kind ? view.valueStride : view.keyStride) + size_t(view.tokens + row.offset) * dim;
    const size_t srcToken = size_t(useSourceRow ? row.source : token);
    auto src = projected + ((srcToken * layers * 2 + layer * 2 + kind) * heads + head) * dim;
    Q4DFlashWriteKvHead(src, dst, norm, invFreq, row.position, layer, kind, dim, eps);
}

void Q4CudaDFlashWriteAcceptedKV(const q4core::Data &projected, const q4core::Data &norm,
        const q4core::Data &invFreq, const Q4DFlashAcceptedRow *rows,
        const Q4DFlashKvView *caches, int layers, int tokens, int heads, int dim, float eps,
        bool useSourceRow) {
    Q4DFlashWriteAcceptedKvKernel<<<layers * tokens * heads * 2, 64, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(projected.cudaData), static_cast<const float *>(norm.cudaData),
        static_cast<const float *>(invFreq.cudaData), rows, caches, layers, heads, dim, eps, useSourceRow);
    checkCudaErrors("DFlash accepted KV scatter", cudaGetLastError());
}

struct Q4DFlashWriteAcceptedInlineParams {
    Q4DFlashAcceptedRow rows[8];
    Q4DFlashKvView caches[8];
};

__global__ void Q4DFlashWriteAcceptedKvInlineKernel(const __nv_bfloat16 *projected,
        const float *norm, const float *invFreq, Q4DFlashWriteAcceptedInlineParams params,
        int layers, int heads, int dim, float eps, bool useSourceRow) {
    int item = blockIdx.x;
    const int kind = item % 2, head = item / 2 % heads, layer = item / (2 * heads) % layers;
    const int token = item / (2 * heads * layers);
    const auto row = params.rows[token];
    const auto view = params.caches[size_t(row.request) * layers + layer];
    auto dst = static_cast<half *>(kind ? view.value : view.key) +
        size_t(head) * (kind ? view.valueStride : view.keyStride) + size_t(view.tokens + row.offset) * dim;
    const size_t srcToken = size_t(useSourceRow ? row.source : token);
    auto src = projected + ((srcToken * layers * 2 + layer * 2 + kind) * heads + head) * dim;
    Q4DFlashWriteKvHead(src, dst, norm, invFreq, row.position, layer, kind, dim, eps);
}

bool Q4CudaDFlashWriteAcceptedKVInline(const q4core::Data &projected, const q4core::Data &norm,
        const q4core::Data &invFreq, const Q4DFlashAcceptedRow *rows, int tokens,
        const Q4DFlashKvView *caches, int cacheCount, int layers, int heads, int dim, float eps,
        bool useSourceRow) {
    if (!rows || !caches || tokens <= 0 || tokens > 8 || cacheCount <= 0 || cacheCount > 8) return false;
    Q4DFlashWriteAcceptedInlineParams params{};
    for (int i = 0; i < tokens; ++i) params.rows[i] = rows[i];
    for (int i = 0; i < cacheCount; ++i) params.caches[i] = caches[i];
    Q4DFlashWriteAcceptedKvInlineKernel<<<layers * tokens * heads * 2, 64, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(projected.cudaData), static_cast<const float *>(norm.cudaData),
        static_cast<const float *>(invFreq.cudaData), params, layers, heads, dim, eps, useSourceRow);
    checkCudaErrors("DFlash accepted KV inline scatter", cudaGetLastError());
    return true;
}

bool Q4CudaDFlashMaterializeKV(
        const q4core::Data &projectedKv,
        const q4core::Data &kNormWeights,
        const q4core::Data &positionIds,
        const q4core::Data &ropeInvFreq,
        q4core::Data &output,
        int layers, int tokens, int kvHeads, int headDim, float eps) {
    if (layers <= 0 || tokens <= 0 || kvHeads <= 0 || headDim != 128 ||
        projectedKv.dataType != q4core::DataType::BFLOAT16 ||
        kNormWeights.dataType != q4core::DataType::FLOAT32 ||
        positionIds.dataType != q4core::DataType::FLOAT32 ||
        ropeInvFreq.dataType != q4core::DataType::FLOAT32 ||
        output.dataType != q4core::DataType::FLOAT16 ||
        projectedKv.dims.size() != 3 || projectedKv.dims[0] != 1 ||
        projectedKv.dims[1] < tokens ||
        projectedKv.dims[2] != layers * 2 * kvHeads * headDim ||
        kNormWeights.dims != std::vector<int>({layers, headDim}) ||
        positionIds.dims.size() != 2 || positionIds.dims[0] != 1 ||
        positionIds.dims[1] < tokens ||
        ropeInvFreq.dims != std::vector<int>({headDim / 2}) ||
        output.dims !=
            std::vector<int>({layers, 2, kvHeads, tokens, headDim}) ||
        !Q4CudaDataHasDenseStrides(projectedKv) ||
        !Q4CudaDataHasDenseStrides(kNormWeights) ||
        !Q4CudaDataHasDenseStrides(positionIds) ||
        !Q4CudaDataHasDenseStrides(ropeInvFreq) ||
        !Q4CudaDataHasDenseStrides(output) ||
        !Q4CudaDataCanShareDevice(projectedKv, kNormWeights) ||
        !Q4CudaDataCanShareDevice(projectedKv, positionIds) ||
        !Q4CudaDataCanShareDevice(projectedKv, ropeInvFreq) ||
        !Q4CudaDataCanShareDevice(projectedKv, output)) {
        return false;
    }
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(projectedKv, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }

    const int blocks = layers * tokens * kvHeads * 2;
    Q4DFlashKvCacheOutput cacheOutput = {};
    Q4DFlashMaterializeKvBf16Kernel<<<
        blocks, 64, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)projectedKv.cudaData,
            (const float *)kNormWeights.cudaData,
            (const float *)positionIds.cudaData,
            (const float *)ropeInvFreq.cudaData,
            (half *)output.cudaData, cacheOutput,
            tokens, projectedKv.dims[2], kvHeads, headDim,
            eps);
    cudaError_t state = cudaPeekAtLastError();
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}


bool Q4CudaDFlashMaterializeKVToCache(
        const q4core::Data &projectedKv,
        const q4core::Data &kNormWeights,
        const q4core::Data &positionIds,
        const q4core::Data &ropeInvFreq,
        const std::vector<q4core::Data*> &caches,
        int layers, int tokens, int kvHeads, int headDim, float eps) {
    if (layers != 5 || tokens <= 0 || kvHeads <= 0 || headDim != 128 ||
        caches.size() != (size_t)layers * 2 ||
        projectedKv.dataType != q4core::DataType::BFLOAT16 ||
        kNormWeights.dataType != q4core::DataType::FLOAT32 ||
        positionIds.dataType != q4core::DataType::FLOAT32 ||
        ropeInvFreq.dataType != q4core::DataType::FLOAT32 ||
        projectedKv.dims.size() != 3 || projectedKv.dims[0] != 1 ||
        projectedKv.dims[1] < tokens ||
        projectedKv.dims[2] != layers * 2 * kvHeads * headDim ||
        kNormWeights.dims != std::vector<int>({layers, headDim}) ||
        positionIds.dims.size() != 2 || positionIds.dims[0] != 1 ||
        positionIds.dims[1] < tokens ||
        ropeInvFreq.dims != std::vector<int>({headDim / 2}) ||
        !Q4CudaDataHasDenseStrides(projectedKv) ||
        !Q4CudaDataHasDenseStrides(kNormWeights) ||
        !Q4CudaDataHasDenseStrides(positionIds) ||
        !Q4CudaDataHasDenseStrides(ropeInvFreq)) {
        return false;
    }
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(projectedKv, device) ||
        Q4CudaGetDevice() != device ||
        !Q4CudaDataCanShareDevice(projectedKv, kNormWeights) ||
        !Q4CudaDataCanShareDevice(projectedKv, positionIds) ||
        !Q4CudaDataCanShareDevice(projectedKv, ropeInvFreq)) {
        return false;
    }

    Q4DFlashKvCacheOutput cacheOutput = {};
    int cacheTokens = -1;
    for (size_t index = 0; index < caches.size(); index++) {
        const q4core::Data *cache = caches[index];
        const int currentTokens =
            cache != nullptr && cache->dims.size() == 3 ?
                cache->dims[1] : 0;
        if (cache == nullptr ||
            cache->dataType != q4core::DataType::FLOAT16 ||
            cache->dataDevice != q4core::DataDevice::CUDA ||
            cache->cudaData == nullptr ||
            (!cache->dims.empty() &&
             (cache->dims.size() != 3 ||
              cache->dims != std::vector<int>({kvHeads, currentTokens,
                                                headDim}))) ||
            cache->expansionDims.size() != 3 ||
            cache->expansionDims[0] != kvHeads ||
            cache->expansionDims[1] < currentTokens + tokens ||
            cache->expansionDims[2] != headDim ||
            cache->strides.size() != 3 || cache->strides[2] != 1 ||
            cache->strides[1] != (uint64_t)headDim ||
            cache->strides[0] !=
                (uint64_t)cache->expansionDims[1] * headDim ||
            !Q4CudaDataCanShareDevice(projectedKv, *cache) ||
            (cacheTokens >= 0 && currentTokens != cacheTokens) ||
            (index > 0 && cache->strides[0] != cacheOutput.headStride)) {
            return false;
        }
        cacheTokens = currentTokens;
        cacheOutput.pointers[index] = (half *)cache->cudaData;
        cacheOutput.headStride = cache->strides[0];
    }
    cacheOutput.tokenOffset = cacheTokens;

    const int blocks = layers * tokens * kvHeads * 2;
    Q4DFlashMaterializeKvBf16Kernel<<<
        blocks, 64, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)projectedKv.cudaData,
            (const float *)kNormWeights.cudaData,
            (const float *)positionIds.cudaData,
            (const float *)ropeInvFreq.cudaData,
            nullptr, cacheOutput,
            tokens, projectedKv.dims[2], kvHeads, headDim,
            eps);
    cudaError_t state = cudaPeekAtLastError();
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}


struct Q4DFlashKvCacheView {
    half *pointers[10];
    size_t headStrides[10];
};

__global__ void Q4DFlashGatherKvCacheTailKernel(
        Q4DFlashKvCacheView caches, uint4 *__restrict__ scratch,
        int heads, int oldTokens, int keepTokens) {
    constexpr int vectorsPerToken = 16;
    int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= keepTokens * vectorsPerToken) {
        return;
    }
    int vectorInToken = item & (vectorsPerToken - 1);
    int token = item >> 4;
    int head = blockIdx.y;
    int cache = blockIdx.z;
    size_t scratchIndex =
        ((size_t)(cache * heads + head) * keepTokens + token) *
            vectorsPerToken + vectorInToken;
    const half *source = caches.pointers[cache] +
        (size_t)head * caches.headStrides[cache] +
        (size_t)(oldTokens - keepTokens + token) *
            vectorsPerToken * 8;
    scratch[scratchIndex] =
        reinterpret_cast<const uint4 *>(source)[vectorInToken];
}

__global__ void Q4DFlashScatterKvCacheTailKernel(
        const uint4 *__restrict__ scratch, Q4DFlashKvCacheView caches,
        int heads, int keepTokens) {
    constexpr int vectorsPerToken = 16;
    int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= keepTokens * vectorsPerToken) {
        return;
    }
    int vectorInToken = item & (vectorsPerToken - 1);
    int token = item >> 4;
    int head = blockIdx.y;
    int cache = blockIdx.z;
    size_t scratchIndex =
        ((size_t)(cache * heads + head) * keepTokens + token) *
            vectorsPerToken + vectorInToken;
    half *destination = caches.pointers[cache] +
        (size_t)head * caches.headStrides[cache] +
        (size_t)token * vectorsPerToken * 8;
    reinterpret_cast<uint4 *>(destination)[vectorInToken] =
        scratch[scratchIndex];
}

bool Q4CudaDFlashCompactKVCache(
        const std::vector<q4core::Data*> &caches, int keepTokens) {
    if (caches.empty() || caches.size() > 10 || keepTokens <= 0) {
        return false;
    }
    const q4core::Data *reference = caches[0];
    int device = -1;
    if (reference == nullptr ||
        !Q4CudaResolveDataDeviceId(*reference, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }

    Q4DFlashKvCacheView cacheView = {};
    int oldTokens = -1;
    int heads = -1;
    int headDim = -1;
    for (size_t index = 0; index < caches.size(); index++) {
        const q4core::Data *cache = caches[index];
        if (cache == nullptr || cache->dataType != q4core::DataType::FLOAT16 ||
            cache->dataDevice != q4core::DataDevice::CUDA ||
            cache->cudaData == nullptr || cache->dims.size() != 3 ||
            cache->dims[1] <= keepTokens || cache->dims[2] != 128 ||
            cache->expansionDims.size() != 3 ||
            cache->expansionDims[0] != cache->dims[0] ||
            cache->expansionDims[1] < cache->dims[1] ||
            cache->expansionDims[2] != cache->dims[2] ||
            cache->strides.size() != 3 || cache->strides[2] != 1 ||
            cache->strides[1] != (uint64_t)cache->dims[2] ||
            cache->strides[0] !=
                (uint64_t)cache->expansionDims[1] * cache->dims[2] ||
            !Q4CudaDataCanShareDevice(*reference, *cache) ||
            (oldTokens >= 0 && cache->dims[1] != oldTokens) ||
            (heads >= 0 && cache->dims[0] != heads) ||
            (headDim >= 0 && cache->dims[2] != headDim)) {
            return false;
        }
        oldTokens = cache->dims[1];
        heads = cache->dims[0];
        headDim = cache->dims[2];
        cacheView.pointers[index] = (half *)cache->cudaData;
        cacheView.headStrides[index] = cache->strides[0];
    }

    constexpr int vectorsPerToken = 16;
    const size_t vectors = caches.size() * (size_t)heads * keepTokens *
        vectorsPerToken;
    const size_t scratchBytes = vectors * sizeof(uint4);
    size_t availableBytes = 0;
    bool scratchOwn = false;
    void *scratch = Q4BorrowCudaTempBuffer(
        scratchBytes, &availableBytes, &scratchOwn);
    if (scratch == nullptr || availableBytes < scratchBytes) {
        Q4ReleaseCudaTempBuffer(scratch, scratchOwn);
        return false;
    }

    const int threads = 256;
    dim3 blocks((keepTokens * vectorsPerToken + threads - 1) / threads,
                heads, caches.size());
    Q4DFlashGatherKvCacheTailKernel<<<
        blocks, threads, 0, cudaStreamPerThread>>>(
            cacheView, (uint4 *)scratch, heads, oldTokens, keepTokens);
    cudaError_t state = cudaPeekAtLastError();
    if (state == cudaSuccess) {
        Q4DFlashScatterKvCacheTailKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
                (const uint4 *)scratch, cacheView, heads, keepTokens);
        state = cudaPeekAtLastError();
    }
    Q4ReleaseCudaTempBuffer(scratch, scratchOwn);
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

size_t Q4CudaDFlashTopKScratchBytes(int rows) {
    if (rows <= 0) {
        return 0;
    }
    return (size_t)rows *
        (sizeof(flashinfer::sampling::RadixRowState) +
         sizeof(flashinfer::sampling::RadixDeterministicCollectScratch));
}

__global__ void Q4DFlashOffsetTopKIdsKernel(
        int *ids, int count, int globalIdOffset) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        ids[index] += globalIdOffset;
    }
}

// TopKDispatch writes scores in the input dtype. Widen only the selected
// entries, reading the original rows so the packed FP32 destination can
// share storage with the temporary FP16 scores without an in-place race.
static __global__ void Q4DFlashGatherHalfScores(const half *logits, int *ids,
        float *scores, int entries, int topk, int channels, int globalOffset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    const int id = ids[i];
    scores[i] = __half2float(logits[size_t(i / topk) * channels + id]);
    ids[i] = id + globalOffset;
}

bool Q4CudaDFlashTopK(
        const q4core::Data &logits,
        q4core::Data &packedCandidates,
        q4core::Data &scratch,
        int topk, int globalIdOffset) {
    if (logits.dims.empty() || topk <= 0 || topk > 50 ||
        globalIdOffset < 0 ||
        (logits.dataType != q4core::DataType::FLOAT32 && logits.dataType != q4core::DataType::FLOAT16) ||
        packedCandidates.dataType != q4core::DataType::INT32 ||
        scratch.dataType != q4core::DataType::INT8 ||
        !Q4CudaDataHasDenseStrides(logits) ||
        !Q4CudaDataHasDenseStrides(packedCandidates) ||
        !Q4CudaDataHasDenseStrides(scratch) ||
        !Q4CudaDataCanShareDevice(logits, packedCandidates) ||
        !Q4CudaDataCanShareDevice(logits, scratch)) {
        return false;
    }
    const int channels = logits.dims.back();
    const int rows = channels > 0 ?
        (int)(logits.Count(0) / (uint64_t)channels) : 0;
    const size_t scratchBytes = Q4CudaDFlashTopKScratchBytes(rows);
    if (rows <= 0 || topk > channels ||
        packedCandidates.Count(0) != (uint64_t)rows * topk * 2 ||
        scratch.Count(0) < scratchBytes) {
        return false;
    }
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(logits, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }

    int *candidateIds = (int*)packedCandidates.cudaData;
    float *candidateScores = (float*)(candidateIds + (size_t)rows * topk);
    auto *rowStates =
        (flashinfer::sampling::RadixRowState*)scratch.cudaData;
    cudaError_t state = cudaMemsetAsync(
        scratch.cudaData, 0, scratchBytes, cudaStreamPerThread);
    if (state == cudaSuccess && logits.dataType == q4core::DataType::FLOAT16) {
        if (q4core::qwen4::TrySm70DFlashTopK1(logits.cudaData, candidateIds, candidateScores,
                                              rows, channels, topk, globalIdOffset, scratch.cudaData, scratchBytes)) {
            return true;
        }
        auto *input = static_cast<half *>(logits.cudaData);
        using namespace flashinfer::sampling;
        if (ShouldUseFilteredTopK<float>(rows, topk, channels, true, TopKTieBreak::None)) return false;
        auto *scores = reinterpret_cast<half *>(candidateScores);
        state = RadixTopKMultiCTA<half, int, 1, float>(input, candidateIds, scores, nullptr,
            rows, topk, channels, rowStates, true, cudaStreamPerThread);
        if (state == cudaSuccess)
            state = StableSortTopKByValue<half, int, 128>(candidateIds, scores, rows, topk,
                                                         channels, cudaStreamPerThread);
        if (state == cudaSuccess) {
            const int entries = rows * topk;
            Q4DFlashGatherHalfScores<<<(entries + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                input, candidateIds, candidateScores, entries, topk, channels, globalIdOffset);
            state = cudaPeekAtLastError();
        }
    } else if (state == cudaSuccess) {
        // This entry accepts topk <= 50, deterministic results, and no tie-break mode.
        state = flashinfer::sampling::TopKDispatch<float, int, 1, true, 128>(
            (float*)logits.cudaData, candidateIds, candidateScores,
            (uint32_t)rows, (uint32_t)topk, (uint32_t)channels,
            rowStates, true, true,
            flashinfer::sampling::TopKTieBreak::None,
            cudaStreamPerThread);
    }
    if (state == cudaSuccess && logits.dataType == q4core::DataType::FLOAT32 && globalIdOffset != 0) {
        const int count = rows * topk;
        Q4DFlashOffsetTopKIdsKernel<<<
            (count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                candidateIds, count, globalIdOffset);
        state = cudaPeekAtLastError();
    }
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

// When a row fits in a warp, each lane owns a candidate throughout the
// sorting network. Preserve the scalar merge's score, ID and padding rules.
static __global__ void Q4DFlashWarpMergeTopK(const int *packed, float *output,
        int ranks, int rows, int first, int count, int k) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= count) return;
    int id = INT_MAX;
    float score = -1.e30f;
    if (lane < ranks * k) {
        const size_t plane = size_t(rows) * k;
        const size_t i = (lane / k) * 2 * plane + size_t(first + row) * k + lane % k;
        const float value = __int_as_float(packed[i + plane]);
        if (value >= score) {
            score = value;
            id = packed[i];
        }
    }
    #pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
        #pragma unroll
        for (int stride = width / 2; stride; stride /= 2) {
            const int otherId = __shfl_xor_sync(0xffffffff, id, stride);
            const float other = __shfl_xor_sync(0xffffffff, score, stride);
            const bool takeBest = ((lane & stride) == 0) == ((lane & width) == 0);
            const bool otherWins = other > score || (other == score && otherId < id);
            if (takeBest == otherWins) { score = other; id = otherId; }
        }
    }
    if (lane < k) {
        const size_t i = (size_t(row) * k + lane) * 2;
        output[i] = float(id);
        output[i + 1] = score;
    }
}

// Within each warp keep its best k, then merge the two sorted lists. Only
// those 2*k entries can participate in the global top-k (k <= warpSize).
__global__ void Q4DFlashMergeTwoWarps(const int *packed, float *output,
        int ranks, int rows, int first, int k) {
    const int tid = threadIdx.x, lane = tid % 32, row = blockIdx.x;
    int id = INT_MAX;
    float score = -1.e30f;
    if (tid < ranks * k) {
        const size_t plane = size_t(rows) * k;
        const size_t index = (tid / k) * 2 * plane + size_t(first + row) * k + tid % k;
        const float value = __int_as_float(packed[index + plane]);
        if (value >= score) { id = packed[index]; score = value; }
    }
    // Sort one warp descending, the other ascending, to form a bitonic row.
    #pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
        #pragma unroll
        for (int step = width / 2; step; step /= 2) {
            const int otherId = __shfl_xor_sync(0xffffffff, id, step);
            const float other = __shfl_xor_sync(0xffffffff, score, step);
            const bool best = ((tid & step) == 0) == ((tid & width) == 0);
            if (best == (other > score || (other == score && otherId < id))) { score = other; id = otherId; }
        }
    }
    __shared__ int ids[32];
    __shared__ float scores[32];
    if (tid >= 32) { ids[lane] = id; scores[lane] = score; }
    __syncthreads();
    if (tid >= 32) return;
    if (scores[lane] > score || (scores[lane] == score && ids[lane] < id)) {
        score = scores[lane]; id = ids[lane];
    }
    #pragma unroll
    for (int step = 16; step; step /= 2) {
        const int otherId = __shfl_xor_sync(0xffffffff, id, step);
        const float other = __shfl_xor_sync(0xffffffff, score, step);
        if (((lane & step) == 0) == (other > score || (other == score && otherId < id))) {
            score = other; id = otherId;
        }
    }
    if (lane < k) { size_t i = (size_t(row) * k + lane) * 2; output[i] = float(id); output[i+1] = score; }
}

__global__ void Q4DFlashMergeTopKKernel(
        const int *packedCandidates, float *output,
        int ranks, int localRows, int firstRow,
        int outputRows, int topk) {
    int outputRow = blockIdx.x;
    if (outputRow >= outputRows || threadIdx.x != 0) {
        return;
    }

    constexpr int MAX_TOPK = 50;
    float bestScores[MAX_TOPK];
    int bestIds[MAX_TOPK];
    for (int i = 0; i < topk; i++) {
        bestScores[i] = -1.0e30f;
        bestIds[i] = 0x7fffffff;
    }
    int sourceRow = firstRow + outputRow;
    size_t rankStride = (size_t)localRows * topk * 2;
    size_t planeSize = (size_t)localRows * topk;
    for (int rank = 0; rank < ranks; rank++) {
        const int *rankBase = packedCandidates + (size_t)rank * rankStride;
        const int *rankIds = rankBase;
        const float *rankScores = (const float*)(rankBase + planeSize);
        for (int candidate = 0; candidate < topk; candidate++) {
            size_t offset = (size_t)sourceRow * topk + candidate;
            int id = rankIds[offset];
            float score = rankScores[offset];
            for (int position = 0; position < topk; position++) {
                if (score > bestScores[position] ||
                    (score == bestScores[position] &&
                     id < bestIds[position])) {
                    for (int move = topk - 1; move > position; move--) {
                        bestScores[move] = bestScores[move - 1];
                        bestIds[move] = bestIds[move - 1];
                    }
                    bestScores[position] = score;
                    bestIds[position] = id;
                    break;
                }
            }
        }
    }
    float *rowOutput = output + (size_t)outputRow * topk * 2;
    for (int candidate = 0; candidate < topk; candidate++) {
        rowOutput[candidate * 2] = (float)bestIds[candidate];
        rowOutput[candidate * 2 + 1] = bestScores[candidate];
    }
}

bool Q4CudaDFlashMergeTopK(
        const q4core::Data &packedCandidates,
        q4core::Data &output,
        int ranks, int localRows,
        int firstRow, int outputRows,
        int topk) {
    if (ranks <= 0 || localRows <= 0 || firstRow < 0 ||
        outputRows <= 0 || firstRow + outputRows > localRows ||
        topk <= 0 || topk > 50 ||
        packedCandidates.dataType != q4core::DataType::INT32 ||
        output.dataType != q4core::DataType::FLOAT32 ||
        packedCandidates.Count(0) !=
            (uint64_t)ranks * localRows * topk * 2 ||
        output.Count(0) != (uint64_t)outputRows * topk * 2 ||
        !Q4CudaDataHasDenseStrides(packedCandidates) ||
        !Q4CudaDataHasDenseStrides(output) ||
        !Q4CudaDataCanShareDevice(packedCandidates, output)) {
        return false;
    }
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(packedCandidates, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }
    if (ranks <= 32 / topk) {
        Q4DFlashWarpMergeTopK<<<(outputRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                (const int *)packedCandidates.cudaData, (float *)output.cudaData,
                ranks, localRows, firstRow, outputRows, topk);
    } else if (topk <= 32 && ranks <= 64 / topk) {
        Q4DFlashMergeTwoWarps<<<outputRows, 64, 0, cudaStreamPerThread>>>(
            (const int *)packedCandidates.cudaData, (float *)output.cudaData,
            ranks, localRows, firstRow, topk);
    } else {
        Q4DFlashMergeTopKKernel<<<outputRows, 32, 0, cudaStreamPerThread>>>(
                (const int *)packedCandidates.cudaData, (float *)output.cudaData,
                ranks, localRows, firstRow, outputRows, topk);
    }
    cudaError_t state = cudaPeekAtLastError();
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}


namespace {
cudaError_t DFlashRenormTopP(float *probs, float *thresholds, int rows,
        int vocab, void *scratch, size_t bytes, cudaStream_t stream);
}

// The producer also promotes these FP16 values for its local FP32 logits.
// Reading the original bits across PCIe preserves that promotion exactly.
static __global__ void DFlashGatherHalfShard(const half *src, float *dst, int rows, int cols, int stride) {
    for (int row = blockIdx.y; row < rows; row += gridDim.y) {
        const size_t col = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
        if (col >= cols) return;
        const half *in = src + size_t(row) * cols + col;
        float *out = dst + size_t(row) * stride + col;
        if (col + 8 <= cols && !((uintptr_t(in) | uintptr_t(out)) & 15)) {
            union { uint4 packed; half2 pairs[4]; } values;
            values.packed = *reinterpret_cast<const uint4 *>(in);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                reinterpret_cast<float2 *>(out)[j] = __half22float2(values.pairs[j]);
        } else {
            for (int j = 0; j < 8 && col + j < cols; ++j) out[j] = __half2float(in[j]);
        }
    }
}

void Q4CudaDFlashGatherHalfShard(const void *source, float *destination,
                                     int rows, int columns, int vocab) {
    DFlashGatherHalfShard<<<dim3(1 + (columns - 1) / 1024, std::min(rows, 65535)), 128, 0, cudaStreamPerThread>>>(
        static_cast<const half *>(source), destination, rows, columns, vocab);
    checkCudaErrors("DFlash verification head gather", cudaGetLastError());
}

static bool DFlashSampleTile(
        float *logits, const float *temperatures, const int *topKArr, const float *topPArr,
        const int *draftTokenIds, const int *draftCandidateIds, const float *draftCandidateProbs,
        int *outputTokenIds, int *acceptedDraftTokens, int batch, int draftTokens,
        int selectorTopK, int vocabSize, bool deviceProposal, bool consumeLogits,
        bool needTopP, uint64_t seed, uint32_t requestBase) {
    const int targetRows = batch * (draftTokens + 1);
    const int draftRows = batch * draftTokens;
    const size_t targetProbBytes =
        (size_t)targetRows * vocabSize * sizeof(float);
    const size_t draftProbBytes =
        (size_t)draftRows * vocabSize * sizeof(float);
    const size_t rowStateBytes =
        (size_t)targetRows *
        sizeof(flashinfer::sampling::RadixRowState);
    const size_t temperaturesBytes =
        (size_t)targetRows * sizeof(float);
    const size_t topKBytes = (size_t)targetRows * sizeof(int);
    const size_t topPBytes = (size_t)targetRows * sizeof(float);
    const size_t draftTokenBytes =
        (size_t)draftRows * sizeof(int);
    const size_t candidateIdBytes =
        (size_t)draftRows * selectorTopK * sizeof(int);
    const size_t candidateProbBytes =
        (size_t)draftRows * selectorTopK * sizeof(float);
    const size_t outputBytes =
        (size_t)targetRows * sizeof(int);
    const size_t countBytes = (size_t)batch * sizeof(int);

    size_t scratchNeed = 0;
    auto reserveAligned = [&](size_t bytes) {
        size_t offset = scratchNeed;
        scratchNeed += Q4CudaAlignBytes(bytes, 256);
        return offset;
    };
    size_t targetAOffset = reserveAligned(consumeLogits ? 0 : targetProbBytes);
    size_t targetBOffset = reserveAligned(targetProbBytes);

    size_t rowStatesOffset = reserveAligned(rowStateBytes);
    size_t temperaturesOffset = reserveAligned(temperaturesBytes);
    size_t topKOffset = reserveAligned(topKBytes);
    size_t topPOffset = reserveAligned(topPBytes);
    size_t draftTokensOffset = reserveAligned(deviceProposal ? 0 : draftTokenBytes);
    size_t candidateIdsOffset = reserveAligned(deviceProposal ? 0 : candidateIdBytes);
    size_t candidateProbsOffset = reserveAligned(deviceProposal ? 0 : candidateProbBytes);
    size_t outputOffset = reserveAligned(outputBytes);
    size_t acceptedOffset = reserveAligned(countBytes);
    size_t emittedOffset = reserveAligned(countBytes);

    size_t scratchBytes = 0;
    bool scratchOwn = false;
    uint8_t *scratch = (uint8_t*)Q4BorrowDequantScratch(
        scratchNeed, &scratchBytes, &scratchOwn);
    if (scratch == nullptr || scratchBytes < scratchNeed) {
        Q4ReleaseDequantScratch(scratch, scratchOwn);
        printf("Q4CudaDFlashRejectionSampling: failed to borrow CUDA temp buffer.\n");
        fflush(stdout);
        return false;
    }

    // Normalize in place only for an exclusively owned gathered buffer.
    // Both softmax kernels finish their reductions before overwriting a score.
    float *targetA = consumeLogits ? logits : (float*)(scratch + targetAOffset);
    float *targetB = (float*)(scratch + targetBOffset);
    // Once top-k has written targetB, targetA is dead. Top-p scratch
    // and then the dense draft distribution can reuse its larger allocation.
    float *draftProbs = targetA;
    auto *rowStates =
        (flashinfer::sampling::RadixRowState*)(scratch + rowStatesOffset);
    float *cudaTemperatures = (float*)(scratch + temperaturesOffset);
    int *cudaTopKs = (int*)(scratch + topKOffset);
    float *cudaTopPs = (float*)(scratch + topPOffset);
    int *cudaDraftTokens = (int*)(scratch + draftTokensOffset);
    int *cudaCandidateIds = (int*)(scratch + candidateIdsOffset);
    float *cudaCandidateProbs =
        (float*)(scratch + candidateProbsOffset);
    int *cudaOutput = (int*)(scratch + outputOffset);
    int *cudaAccepted = (int*)(scratch + acceptedOffset);
    int *cudaEmitted = (int*)(scratch + emittedOffset);

    static thread_local std::vector<float> clampedTemperatures;
    static thread_local std::vector<int> clampedTopKs;
    static thread_local std::vector<float> clampedTopPs;
    clampedTemperatures.resize(targetRows);
    clampedTopKs.resize(targetRows);
    clampedTopPs.resize(targetRows);
    for (int row = 0; row < targetRows; row++) {
        clampedTemperatures[row] =
            std::max(temperatures[row], 1.0e-6f);
        clampedTopKs[row] =
            std::max(1, std::min(topKArr[row], vocabSize));
        clampedTopPs[row] =
            std::max(1.0e-6f, std::min(topPArr[row], 1.0f));
    }
    Q4CudaCopyFromHostToDevice(
        cudaTemperatures, clampedTemperatures.data(), temperaturesBytes);
    Q4CudaCopyFromHostToDevice(
        cudaTopKs, clampedTopKs.data(), topKBytes);
    Q4CudaCopyFromHostToDevice(
        cudaTopPs, clampedTopPs.data(), topPBytes);
    if (deviceProposal) {
        cudaDraftTokens = const_cast<int *>(draftTokenIds);
        cudaCandidateIds = const_cast<int *>(draftCandidateIds);
        cudaCandidateProbs = const_cast<float *>(draftCandidateProbs);
    } else {
        Q4CudaCopyFromHostToDevice(
            cudaDraftTokens, (void*)draftTokenIds, draftTokenBytes);
        Q4CudaCopyFromHostToDevice(
            cudaCandidateIds, (void*)draftCandidateIds, candidateIdBytes);
        Q4CudaCopyFromHostToDevice(
            cudaCandidateProbs, (void*)draftCandidateProbs,
            candidateProbBytes);
    }

    cudaStream_t stream = cudaStreamPerThread;
    cudaError_t state = cudaMemsetAsync(
        rowStates, 0, rowStateBytes, stream);
    if (state == cudaSuccess) {
        state = cudaMemsetAsync(
            cudaAccepted, 0, countBytes, stream);
    }
    if (state == cudaSuccess) {
        state = cudaMemsetAsync(
            cudaEmitted, 0, countBytes, stream);
    }
    if (state != cudaSuccess) {
        Q4ReleaseDequantScratch(scratch, scratchOwn);
        printf("Q4CudaDFlashRejectionSampling: memset failed: %s\n",
               cudaGetErrorString(state));
        fflush(stdout);
        return false;
    }

    if (targetRows > 1 && targetRows <= 65535 && vocabSize >= 65536) {
        const int chunks = (vocabSize + 4095) / 4096;
        const dim3 grid(chunks, targetRows);
        auto *partials = reinterpret_cast<float2 *>(targetB);
        Q4TemperatureSoftmaxPartialKernel<256, 4096><<<grid, 256, 0, stream>>>(
            logits, partials, cudaTemperatures, 1.0f, vocabSize, chunks);
        Q4TemperatureSoftmaxNormalizeKernel<256, 4096><<<grid, 256, 0, stream>>>(
            logits, targetA, partials, cudaTemperatures, 1.0f, vocabSize, chunks);
    } else {
        Q4TemperatureSoftmaxKernel<1024><<<targetRows, 1024, 0, stream>>>(
            logits, targetA, cudaTemperatures, vocabSize);
    }
    state = flashinfer::sampling::RadixTopKRenormProbMultiCTA<float, int>(
        targetA, targetB, cudaTopKs, (uint32_t)targetRows, 0,
        (uint32_t)vocabSize, rowStates, stream);
    float *targetProbs = targetB;
    if (state == cudaSuccess && needTopP) {
        state = DFlashRenormTopP(targetB, cudaTopPs, targetRows,
            vocabSize, draftProbs, draftProbBytes, stream);
    }
    if (state != cudaSuccess) {
        Q4ReleaseDequantScratch(scratch, scratchOwn);
        printf("Q4CudaDFlashRejectionSampling: target probability filtering failed: %s\n",
               cudaGetErrorString(state));
        fflush(stdout);
        return false;
    }

    state = cudaMemsetAsync(draftProbs, 0, draftProbBytes, stream);
    if (state == cudaSuccess) {
        int candidateEntries = draftRows * selectorTopK;
        Q4DFlashScatterDraftProbsKernel<<<(candidateEntries + 255) / 256, 256, 0, stream>>>(
            draftProbs, cudaCandidateIds, cudaCandidateProbs,
            draftRows, selectorTopK, vocabSize, draftTokens, deviceProposal ? cudaEmitted : nullptr);
        state = cudaGetLastError();
    }
    if (state == cudaSuccess) {
        state = flashinfer::sampling::ChainSpeculativeSampling<float, int, 1>(
            draftProbs, cudaDraftTokens, targetProbs, cudaOutput,
            cudaAccepted, cudaEmitted, (uint32_t)batch,
            (uint32_t)draftTokens, (uint32_t)vocabSize,
            true, nullptr, seed, nullptr, 0, stream, nullptr, nullptr, requestBase);
    }
    if (state != cudaSuccess) {
        Q4ReleaseDequantScratch(scratch, scratchOwn);
        printf("Q4CudaDFlashRejectionSampling: rejection sampling failed: %s\n",
               cudaGetErrorString(state));
        fflush(stdout);
        return false;
    }

    Q4CudaCopyFromDeviceToHost(
        outputTokenIds, cudaOutput, outputBytes);
    Q4CudaCopyFromDeviceToHost(
        acceptedDraftTokens, cudaEmitted, countBytes);
    DeviceSync();
    Q4ReleaseDequantScratch(scratch, scratchOwn);
    return true;
}

namespace {
    struct DFlashSparseCand {
        float score;
        int token;
    };
    static constexpr int kDFlashSparseMaxRows = 256;
    struct DFlashSparseInvTemps {
        float invTemp[kDFlashSparseMaxRows];
    };

    __device__ __forceinline__ bool DFlashCandBetter(float sa, int ia, float sb, int ib) {
        return (sa > sb) || (sa == sb && ia < ib);
    }

    __device__ __forceinline__ void DFlashBitonicSort256(float *sKey, int *sId) {
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        float k0 = sKey[tid];
        int i0 = sId[tid];
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool dirAsc = ((tid & k) != 0);
#pragma unroll
            for (int j = k >> 1; j >= 1; j >>= 1) {
                const float k1 = __shfl_xor_sync(0xffffffffu, k0, j);
                const int i1 = __shfl_xor_sync(0xffffffffu, i0, j);
                const bool isUpper = ((lane & j) != 0);
                const bool wantBetter = (isUpper == dirAsc);
                const bool otherIsBetter = DFlashCandBetter(k1, i1, k0, i0);
                if (otherIsBetter == wantBetter) {
                    k0 = k1;
                    i0 = i1;
                }
            }
        }
        sKey[tid] = k0;
        sId[tid] = i0;
        __syncthreads();

#pragma unroll
        for (int k = 64; k <= 256; k <<= 1) {
            const bool dirAsc = (k < 256) && ((tid & k) != 0);
            for (int j = k >> 1; j >= 32; j >>= 1) {
                const int partner = tid ^ j;
                const float ka = sKey[tid];
                const int ia = sId[tid];
                const float kb = sKey[partner];
                const int ib = sId[partner];
                const bool isUpper = ((tid & j) != 0);
                const bool wantBetter = (isUpper == dirAsc);
                const bool otherIsBetter = DFlashCandBetter(kb, ib, ka, ia);
                __syncthreads();
                if (otherIsBetter == wantBetter) {
                    sKey[tid] = kb;
                    sId[tid] = ib;
                }
                __syncthreads();
            }
            float kr = sKey[tid];
            int ir = sId[tid];
#pragma unroll
            for (int j = 16; j >= 1; j >>= 1) {
                const float kb = __shfl_xor_sync(0xffffffffu, kr, j);
                const int ib = __shfl_xor_sync(0xffffffffu, ir, j);
                const bool isUpper = ((lane & j) != 0);
                const bool wantBetter = (isUpper == dirAsc);
                const bool otherIsBetter = DFlashCandBetter(kb, ib, kr, ir);
                if (otherIsBetter == wantBetter) {
                    kr = kb;
                    ir = ib;
                }
            }
            sKey[tid] = kr;
            sId[tid] = ir;
            __syncthreads();
        }
    }

    constexpr int kDFlashSparseCap = 64;

    __global__ __launch_bounds__(256)
    void Q4DFlashSparseTopKStage1Kernel(
            const float * __restrict__ logits,
            int vocab, int blocksPerRow, int chunkSize,
            DFlashSparseInvTemps temps,
            DFlashSparseCand * __restrict__ stage1Out,
            int * __restrict__ statusFlag) {
        const int row = blockIdx.y;
        const int blk = blockIdx.x;
        const int tid = threadIdx.x;
        const int start = blk * chunkSize;
        const int end = min(start + chunkSize, vocab);
        const float *rowPtr = logits + size_t(row) * vocab;
        const float invT = temps.invTemp[row];

        __shared__ float sKey[256];
        __shared__ int sId[256];
        __shared__ int sGtCount;
        __shared__ int sCount;
        __shared__ int sNan;

        if (tid == 0) {
            sGtCount = 0;
            sCount = 0;
            sNan = 0;
        }

        float vals[16];
        int ids[16];
        int nLocal = 0;
        float myMax = -INFINITY;
        bool foundNan = false;
        const bool fitsRegs = (chunkSize <= 4096);

        if (fitsRegs) {
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int idx = start + t * 256 + tid;
                if (idx < end) {
                    float v = __fmul_rn(rowPtr[idx], invT);
                    if (isnan(v)) {
                        foundNan = true;
                        v = -INFINITY;
                    } else if (v == 0.0f) {
                        v = 0.0f;
                    }
                    vals[t] = v;
                    ids[t] = idx;
                    if (v > myMax) myMax = v;
                    nLocal = t + 1;
                } else {
                    vals[t] = -INFINITY;
                    ids[t] = INT_MAX;
                }
            }
        } else {
            for (int idx = start + tid; idx < end; idx += 256) {
                float v = __fmul_rn(rowPtr[idx], invT);
                if (isnan(v)) {
                    foundNan = true;
                    v = -INFINITY;
                } else if (v == 0.0f) {
                    v = 0.0f;
                }
                if (v > myMax) myMax = v;
            }
        }

        sKey[tid] = myMax;
        sId[tid] = tid;
        __syncthreads();
        if (foundNan) atomicOr(&sNan, 1);

        DFlashBitonicSort256(sKey, sId);
        const float thresh = sKey[kDFlashSparseCap - 1];
        __syncthreads();
        if (sNan) {
            if (tid == 0) atomicOr(statusFlag, 1);
            return;
        }

        // Pass A: collect all strictly > thresh (guaranteed <= 256 in normal distributions; overflow signals fallback)
        if (fitsRegs) {
            for (int t = 0; t < nLocal; ++t) {
                if (vals[t] > thresh) {
                    const int pos = atomicAdd(&sGtCount, 1);
                    if (pos < 256) {
                        sKey[pos] = vals[t];
                        sId[pos] = ids[t];
                    }
                }
            }
        } else {
            for (int idx = start + tid; idx < end; idx += 256) {
                float v = __fmul_rn(rowPtr[idx], invT);
                if (v == 0.0f) v = 0.0f;
                if (v > thresh) {
                    const int pos = atomicAdd(&sGtCount, 1);
                    if (pos < 256) {
                        sKey[pos] = v;
                        sId[pos] = idx;
                    }
                }
            }
        }
        __syncthreads();
        const int gtCount = sGtCount;
        if (gtCount > 256) {
            if (tid == 0) atomicOr(statusFlag, 2);
            return;
        }
        if (tid == 0) sCount = gtCount;
        __syncthreads();

        // Pass B: if fewer than kDFlashSparseCap strictly greater, fill with == thresh up to 256
        if (gtCount < kDFlashSparseCap) {
            if (fitsRegs) {
                for (int t = 0; t < nLocal; ++t) {
                    if (vals[t] == thresh && ids[t] != INT_MAX) {
                        const int pos = atomicAdd(&sCount, 1);
                        if (pos < 256) {
                            sKey[pos] = vals[t];
                            sId[pos] = ids[t];
                        }
                    }
                }
            } else {
                for (int idx = start + tid; idx < end; idx += 256) {
                    float v = __fmul_rn(rowPtr[idx], invT);
                    if (v == 0.0f) v = 0.0f;
                    if (v == thresh) {
                        const int pos = atomicAdd(&sCount, 1);
                        if (pos < 256) {
                            sKey[pos] = v;
                            sId[pos] = idx;
                        }
                    }
                }
            }
            __syncthreads();
        }

        const int total = min(sCount, 256);
        if (tid >= total) {
            sKey[tid] = -INFINITY;
            sId[tid] = INT_MAX;
        }
        __syncthreads();

        DFlashBitonicSort256(sKey, sId);
        if (tid < kDFlashSparseCap) {
            const int id = sId[tid] == INT_MAX ? -1 : sId[tid];
            stage1Out[(size_t(row) * blocksPerRow + blk) * kDFlashSparseCap + tid] = {sKey[tid], id};
        }
    }

    __global__ __launch_bounds__(256)
    void Q4DFlashSparseTopKStage2Kernel(
            const DFlashSparseCand * __restrict__ stage1Out,
            int totalCandsPerRow,
            DFlashSparseCand * __restrict__ finalOut,
            int * __restrict__ statusFlag) {
        const int row = blockIdx.y;
        const int tid = threadIdx.x;
        const DFlashSparseCand *inPtr = stage1Out + size_t(row) * totalCandsPerRow;

        __shared__ float sKey[256];
        __shared__ int sId[256];
        __shared__ int sGtCount;
        __shared__ int sCount;

        if (tid == 0) {
            sGtCount = 0;
            sCount = 0;
        }

        float vals[16];
        int ids[16];
        int nLocal = 0;
        float myMax = -INFINITY;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int idx = t * 256 + tid;
            if (idx < totalCandsPerRow) {
                const DFlashSparseCand c = inPtr[idx];
                vals[t] = c.score;
                ids[t] = (c.token < 0) ? INT_MAX : c.token;
                if (c.token >= 0 && c.score > myMax) myMax = c.score;
                nLocal = t + 1;
            } else {
                vals[t] = -INFINITY;
                ids[t] = INT_MAX;
            }
        }

        sKey[tid] = myMax;
        sId[tid] = tid;
        __syncthreads();
        DFlashBitonicSort256(sKey, sId);
        const float thresh = sKey[kDFlashSparseCap - 1];
        __syncthreads();

        for (int t = 0; t < nLocal; ++t) {
            if (ids[t] != INT_MAX && vals[t] > thresh) {
                const int pos = atomicAdd(&sGtCount, 1);
                if (pos < 256) {
                    sKey[pos] = vals[t];
                    sId[pos] = ids[t];
                }
            }
        }
        __syncthreads();
        const int gtCount = sGtCount;
        if (gtCount > 256) {
            if (tid == 0) atomicOr(statusFlag, 4);
            return;
        }
        if (tid == 0) sCount = gtCount;
        __syncthreads();

        if (gtCount < kDFlashSparseCap) {
            for (int t = 0; t < nLocal; ++t) {
                if (ids[t] != INT_MAX && vals[t] == thresh) {
                    const int pos = atomicAdd(&sCount, 1);
                    if (pos < 256) {
                        sKey[pos] = vals[t];
                        sId[pos] = ids[t];
                    }
                }
            }
            __syncthreads();
        }

        const int total = min(sCount, 256);
        if (tid >= total) {
            sKey[tid] = -INFINITY;
            sId[tid] = INT_MAX;
        }
        __syncthreads();

        DFlashBitonicSort256(sKey, sId);
        if (tid < kDFlashSparseCap) {
            const int id = sId[tid] == INT_MAX ? -1 : sId[tid];
            finalOut[size_t(row) * kDFlashSparseCap + tid] = {sKey[tid], id};
        }
    }

    struct DFlashSparseHostBuf {
        void *pinned = nullptr;
        size_t bytes = 0;
        ~DFlashSparseHostBuf() {
            if (pinned) Q4CudaHostFreeSafe(pinned);
        }
    };

    bool TryQ4CudaDFlashSparseReject(
            const float *logits, const float *temperatures, const int *topKArr, const float *topPArr,
            const int *draftTokenIds, const int *draftCandidateIds, const float *draftCandidateProbs,
            int *outputTokenIds, int *acceptedDraftTokens,
            int batch, int draftTokens, int selectorTopK, int vocabSize, bool deviceProposal) {
        const int targetRows = batch * (draftTokens + 1);
        if (deviceProposal || batch <= 0 || targetRows <= 0 || targetRows > kDFlashSparseMaxRows ||
            vocabSize < kDFlashSparseCap) {
            return false;
        }
        DFlashSparseInvTemps invTemps{};
        int clampedK[kDFlashSparseMaxRows];
        float clampedP[kDFlashSparseMaxRows];
        for (int r = 0; r < targetRows; ++r) {
            if (!std::isfinite(temperatures[r]) || !std::isfinite(topPArr[r])) return false;
            const float temp = std::max(temperatures[r], 1.0e-6f);
            const float invT = 1.0f / temp;
            if (!std::isfinite(invT) || invT <= 0.0f) return false;
            const int k = std::max(1, std::min(topKArr[r], vocabSize));
            if (k >= kDFlashSparseCap) return false;
            invTemps.invTemp[r] = invT;
            clampedK[r] = k;
            clampedP[r] = std::max(1.0e-6f, std::min(topPArr[r], 1.0f));
        }
        // Validate host proposal entries before skipping dense path (match dense error semantics)
        const int totalDraftRows = batch * draftTokens;
        for (int step = 0; step < totalDraftRows; ++step) {
            const int *qIds = draftCandidateIds + step * selectorTopK;
            const float *qProbs = draftCandidateProbs + step * selectorTopK;
            for (int j = 0; j < selectorTopK; ++j) {
                if (qIds[j] < -1 || qIds[j] >= vocabSize || !std::isfinite(qProbs[j]) || qProbs[j] < 0.0f) {
                    return false;
                }
            }
        }

        const int maxBlocks = targetRows <= 16 ? 64 : (targetRows <= 32 ? 32 : 16);
        const int blocksPerRow = vocabSize >= 65536 ? maxBlocks : std::min(maxBlocks, std::max(1, (vocabSize + 255) / 256));
        const int chunkSize = (vocabSize + blocksPerRow - 1) / blocksPerRow;
        const size_t stage1Bytes = size_t(targetRows) * blocksPerRow * kDFlashSparseCap * sizeof(DFlashSparseCand);
        const size_t finalBytes = size_t(targetRows) * kDFlashSparseCap * sizeof(DFlashSparseCand);
        const size_t flagOffset = ((stage1Bytes + finalBytes + 255) / 256) * 256;
        const size_t scratchNeed = flagOffset + 256;

        size_t scratchBytes = 0;
        bool scratchOwn = false;
        uint8_t *scratch = static_cast<uint8_t *>(Q4BorrowDequantScratch(
            scratchNeed, &scratchBytes, &scratchOwn));
        if (!scratch || scratchBytes < scratchNeed) {
            Q4ReleaseDequantScratch(scratch, scratchOwn);
            return false;
        }

        auto *stage1Out = reinterpret_cast<DFlashSparseCand *>(scratch);
        auto *finalOut = reinterpret_cast<DFlashSparseCand *>(scratch + stage1Bytes);
        auto *statusFlag = reinterpret_cast<int *>(scratch + flagOffset);
        cudaStream_t stream = cudaStreamPerThread;
        cudaError_t err = cudaMemsetAsync(statusFlag, 0, sizeof(int), stream);
        if (err != cudaSuccess) {
            Q4ReleaseDequantScratch(scratch, scratchOwn);
            return false;
        }

        if (blocksPerRow == 1) {
            Q4DFlashSparseTopKStage1Kernel<<<dim3(1, targetRows), 256, 0, stream>>>(
                logits, vocabSize, 1, chunkSize, invTemps, finalOut, statusFlag);
        } else {
            Q4DFlashSparseTopKStage1Kernel<<<dim3(blocksPerRow, targetRows), 256, 0, stream>>>(
                logits, vocabSize, blocksPerRow, chunkSize, invTemps, stage1Out, statusFlag);
            Q4DFlashSparseTopKStage2Kernel<<<dim3(1, targetRows), 256, 0, stream>>>(
                stage1Out, blocksPerRow * kDFlashSparseCap, finalOut, statusFlag);
        }

        // Pack finalOut + statusFlag in one contiguous D2H transfer? Keep flag adjacent right after finalOut!
        // Copy finalOut + statusFlag asynchronously into pinned host buffer, then sync once.
        static thread_local DFlashSparseHostBuf hostBuf;
        const size_t copyBytes = finalBytes + sizeof(int);
        if (hostBuf.bytes < copyBytes) {
            if (hostBuf.pinned) Q4CudaHostFreeSafe(hostBuf.pinned);
            hostBuf.pinned = nullptr;
            hostBuf.bytes = 0;
            if ((hostBuf.pinned = Q4CudaTryHostMalloc(std::max<size_t>(copyBytes, 16384))) != nullptr) {
                hostBuf.bytes = std::max<size_t>(copyBytes, 16384);
            }
        }
        if (!hostBuf.pinned) {
            Q4ReleaseDequantScratch(scratch, scratchOwn);
            return false;
        }
        err = cudaMemcpyAsync(hostBuf.pinned, finalOut, finalBytes, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(static_cast<uint8_t *>(hostBuf.pinned) + finalBytes,
                                  statusFlag, sizeof(int), cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(stream);
        }
        Q4ReleaseDequantScratch(scratch, scratchOwn);
        if (err != cudaSuccess) return false;

        int flagVal = 0;
        std::memcpy(&flagVal, static_cast<const uint8_t *>(hostBuf.pinned) + finalBytes, sizeof(int));
        if (flagVal != 0) return false;

        const auto *allCands = static_cast<const DFlashSparseCand *>(hostBuf.pinned);
        int keptCount[kDFlashSparseMaxRows];
        int keptTok[kDFlashSparseMaxRows][kDFlashSparseCap];
        float keptProb[kDFlashSparseMaxRows][kDFlashSparseCap];

        for (int r = 0; r < targetRows; ++r) {
            const auto *row = allCands + r * kDFlashSparseCap;
            const int k = clampedK[r];
            if (row[0].token < 0 || !std::isfinite(row[0].score)) return false;
            if (row[k - 1].token < 0 || !std::isfinite(row[k - 1].score)) return false;
            // Exactness condition: strictly separated from kDFlashSparseCap-th score guarantees
            // ALL tokens >= pivot (including all ties at rank k-1) are present in row[0..kDFlashSparseCap-1].
            if (row[kDFlashSparseCap - 1].token >= 0 &&
                !(row[k - 1].score > row[kDFlashSparseCap - 1].score)) {
                return false;
            }
            const float maxS = row[0].score;
            const float cutS = row[k - 1].score;
            // Match dense path: if exp(cutS - maxS) underflows to 0.0f, pivot would be 0.0f over whole vocab.
            if (std::exp(cutS - maxS) <= 0.0f) return false;

            int validK = k;
            while (validK < kDFlashSparseCap && row[validK].token >= 0 && row[validK].score == cutS) {
                ++validK;
            }
            for (int i = 0; i < validK; ++i) keptTok[r][i] = row[i].token;
            keptCount[r] = q4core::dflash::FilterTopP(validK, clampedP[r],
                [&](int i) { return row[i].score; }, keptProb[r]);
            if (!keptCount[r]) return false;
        }

        static thread_local std::mt19937_64 rng([] {
            std::random_device rd;
            return (uint64_t(rd()) << 32) ^ uint64_t(rd());
        }());
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        std::fill_n(outputTokenIds, targetRows, -1);
        for (int b = 0; b < batch; ++b) {
            const int row = b * (draftTokens + 1), first = b * draftTokens;
            acceptedDraftTokens[b] = q4core::dflash::RejectProposals(draftTokens, selectorTopK,
                draftTokenIds + first, draftCandidateIds + first * selectorTopK,
                draftCandidateProbs + first * selectorTopK, keptCount + row,
                keptTok + row, keptProb + row, outputTokenIds + row, [&]() { return uniform(rng); });
        }
        return true;
    }
} // namespace

bool Q4CudaDFlashSampleProposal(
        float *logits, const float *temperatures, const int *topKArr, const float *topPArr,
        const int *draftTokenIds, const int *draftCandidateIds, const float *draftCandidateProbs,
        int *outputTokenIds, int *acceptedDraftTokens, int batch, int draftTokens,
        int selectorTopK, int vocabSize, bool deviceProposal, bool consumeLogits) {
    if (logits == nullptr || temperatures == nullptr ||
        topKArr == nullptr || topPArr == nullptr ||
        draftTokenIds == nullptr || draftCandidateIds == nullptr ||
        draftCandidateProbs == nullptr || outputTokenIds == nullptr ||
        acceptedDraftTokens == nullptr || batch <= 0 ||
        draftTokens <= 0 || selectorTopK <= 0 || vocabSize <= 0) {
        return false;
    }
    if (TryQ4CudaDFlashSparseReject(logits, temperatures, topKArr, topPArr,
            draftTokenIds, draftCandidateIds, draftCandidateProbs,
            outputTokenIds, acceptedDraftTokens, batch, draftTokens,
            selectorTopK, vocabSize, deviceProposal)) {
        return true;
    }

    // Only the dense probability intermediates are tiled. Draft/verify remain
    // full-batch, and each request keeps its global Philox subsequence.
    constexpr size_t denseWorkspaceBudget = 256ULL << 20;
    const size_t targetRowsPerRequest = size_t(draftTokens) + 1;
    const size_t denseBytesPerRequest = targetRowsPerRequest * vocabSize * sizeof(float);
    const size_t requestsPerTile = std::max<size_t>(
        1, denseWorkspaceBudget / denseBytesPerRequest / (consumeLogits ? 1 : 2));
    const bool needTopP = std::any_of(topPArr, topPArr + size_t(batch) * targetRowsPerRequest,
        [](float p) { return !(p >= 1.0f); });
    static thread_local std::mt19937 rng(std::random_device{}());
    const uint64_t seedHigh = rng();
    const uint64_t seed = (seedHigh << 32) | rng();
    for (size_t first = 0; first < size_t(batch); first += requestsPerTile) {
        const int count = int(std::min(requestsPerTile, size_t(batch) - first));
        const size_t targetRow = first * targetRowsPerRequest;
        const size_t draftRow = first * draftTokens;
        if (!DFlashSampleTile(logits + targetRow * vocabSize, temperatures + targetRow,
                topKArr + targetRow, topPArr + targetRow, draftTokenIds + draftRow,
                draftCandidateIds + draftRow * selectorTopK, draftCandidateProbs + draftRow * selectorTopK,
                outputTokenIds + targetRow, acceptedDraftTokens + first, count, draftTokens,
                selectorTopK, vocabSize, deviceProposal, consumeLogits, needTopP, seed, uint32_t(first))) {
            return false;
        }
    }
    return true;
}

bool Q4CudaDFlashRejectionSamplingWithProposal(
                                  float *logits,
                                  const float *temperatures,
                                  const int *topKArr,
                                  const float *topPArr,
                                  const int *draftTokenIds,
                                  const int *draftCandidateIds,
                                  const float *draftCandidateProbs,
                                  int *outputTokenIds,
                                  int *acceptedDraftTokens,
                                  int batch, int draftTokens,
                                  int selectorTopK, int vocabSize, bool deviceProposal) {
    return Q4CudaDFlashSampleProposal(logits, temperatures, topKArr, topPArr, draftTokenIds,
        draftCandidateIds, draftCandidateProbs, outputTokenIds, acceptedDraftTokens,
        batch, draftTokens, selectorTopK, vocabSize, deviceProposal, false);
}

bool Q4CudaDFlashRejectionSampling(
                                  float *logits,
                                  const float *temperatures,
                                  const int *topKArr,
                                  const float *topPArr,
                                  const int *draftTokenIds,
                                  const int *draftCandidateIds,
                                  const float *draftCandidateProbs,
                                  int *outputTokenIds,
                                  int *acceptedDraftTokens,
                                  int batch, int draftTokens,
                                  int selectorTopK, int vocabSize) {
    return Q4CudaDFlashRejectionSamplingWithProposal(logits, temperatures, topKArr, topPArr,
        draftTokenIds, draftCandidateIds, draftCandidateProbs, outputTokenIds,
        acceptedDraftTokens, batch, draftTokens, selectorTopK, vocabSize, false);
}

template <int BLOCK_THREADS>
__global__ void Q4RepeatPenaltyFactorsKernel(
        float *logits, const int *penaltyIds,
        const float *penaltyFactors, int penaltyTokens,
        int vocabSize) {
    int row = blockIdx.x;
    float *rowLogits = logits + (long long)row * vocabSize;
    const int *rowIds = penaltyIds + (long long)row * penaltyTokens;
    const float *rowFactors =
        penaltyFactors + (long long)row * penaltyTokens;
    for (int i = threadIdx.x; i < penaltyTokens; i += BLOCK_THREADS) {
        int token = rowIds[i];
        if (token >= 0 && token < vocabSize) {
            float factor = rowFactors[i];
            float value = rowLogits[token];
            rowLogits[token] = value < 0.0f ? value * factor : value / factor;
        }
    }
}

__global__ void Q4SamplingIdsToFloatKernel(
        const int *input, float *output, int batch) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < batch) {
        output[index] = (float)input[index];
    }
}

__global__ void Q4AdvanceDecodeInputKernel(float *input, float *positions,
        int *lengths, const float *tokens, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && lengths[row] > 0) {
        if (tokens) input[row] = tokens[row];
        positions[row] += 1.0f;
        ++lengths[row];
    }
}
bool Q4CudaAdvanceDecodeInput(void *storage, int stride, int rows, const float *tokens) {
    if (!storage || rows <= 0 || stride < rows) return false;
    Q4AdvanceDecodeInputKernel<<<(rows + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        (float *)storage, (float *)storage + stride, (int *)storage + 2 * stride, tokens, rows);
    return cudaGetLastError() == cudaSuccess;
}

__global__ void Q4AdvanceMappedDecodeInputKernel(float *storage, int stride, int rows,
        const float *const *tokenRows, float *localPositions, int *localLengths, int localRows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    auto *lengths = (int *)(storage + 2 * stride);
    if (row < rows && lengths[row] > 0) {
        storage[row] = *tokenRows[row];
        storage[stride + row] += 1.0f;
        ++lengths[row];
    }
    if (row < localRows && localLengths[row] > 0) {
        localPositions[row] += 1.0f;
        ++localLengths[row];
    }
}
bool Q4CudaAdvanceMappedDecodeInput(void *storage, int stride, int rows,
        const float *const *tokenRows, float *localPositions, int *localLengths, int localRows) {
    if (!storage || !tokenRows || !localPositions || !localLengths ||
        rows <= 0 || stride < rows || localRows <= 0 || localRows > rows) return false;
    Q4AdvanceMappedDecodeInputKernel<<<(rows + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        (float *)storage, stride, rows, tokenRows, localPositions, localLengths, localRows);
    return cudaGetLastError() == cudaSuccess;
}

// Reserve a disjoint Philox interval for each token; rejection sampling may
// consume several draws. Request counters live on device and advance on replay.
__global__ void Q4SamplingCommitKernel(const int *input, float *output,
                                           uint64_t *offsets, int batch) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < batch) {
        output[row] = (float)input[row];
        offsets[row] += uint64_t(1) << 32;
    }
}

size_t Q4CudaSamplingSoftmaxWorkspaceSize(int batch, int vocabSize) {
    // Extra launches lose on short rows; multi-CTA tiling wins up to 256 rows on Hopper.
    if (batch <= 0 || batch > 256 || vocabSize < 65536) return 0;
    return (size_t)batch * (1 + (vocabSize - 1) / 4096) * sizeof(float2);
}

static void SamplingSoftmaxWithWorkspace(float *logits, float *probs, float *temperatures,
        int batch, int vocabSize, void *softmaxWorkspace, size_t softmaxWorkspaceBytes) {
    const size_t required = Q4CudaSamplingSoftmaxWorkspaceSize(batch, vocabSize);
    if (required && softmaxWorkspace && softmaxWorkspaceBytes >= required &&
        (uintptr_t)softmaxWorkspace % alignof(float2) == 0) {
        const int tiles = 1 + (vocabSize - 1) / 4096;
        auto *partials = (float2 *)softmaxWorkspace;
        Q4MtpSoftmaxPartialKernel<<<dim3(tiles, batch), 256>>>(
            logits, temperatures, partials, vocabSize, tiles);
        Q4MtpSoftmaxNormalizeKernel<<<dim3(tiles, batch), 256>>>(
            logits, temperatures, partials, probs, vocabSize, tiles);
    } else {
        Q4TemperatureSoftmaxKernel<1024><<<batch, 1024>>>(
            logits, probs, temperatures, vocabSize);
    }
}

static bool SampleTopKTopPProbsToDevice(float *probs, int *topKArr, float *topPArr,
        int *output, float *floatOutput, int batch, int vocabSize,
        uint64_t *requestSeeds, uint64_t *requestOffsets) {
    cudaError_t samplingState;
    if (requestSeeds) {
        samplingState = flashinfer::sampling::TopKTopPSamplingFromProb<float, int, 0, true>(
            probs, topKArr, topPArr, output, (bool *)floatOutput, (int *)nullptr,
            (uint32_t)batch, 0, 0.0f, (uint32_t)vocabSize, false,
            requestSeeds, 0, requestOffsets, 0, 0);
    } else {
        static thread_local std::mt19937 rng(std::random_device{}());
        samplingState = flashinfer::sampling::TopKTopPSamplingFromProb<float, int, 0>(
            probs, topKArr, topPArr, output, (bool *)floatOutput, (int *)nullptr,
            (uint32_t)batch, 0, 0.0f, (uint32_t)vocabSize, false,
            (uint64_t *)nullptr, rng(), (uint64_t *)nullptr, 0, 0);
    }
    if (samplingState != cudaSuccess) {
        printf("Q4CudaTopKTopPSamplingToDevice: launch failed: %s\n",
               cudaGetErrorString(samplingState));
        fflush(stdout);
        return false;
    }

    int threads = 256;
    if (requestOffsets)
        Q4SamplingCommitKernel<<<(batch + threads - 1) / threads, threads>>>(
            output, floatOutput, requestOffsets, batch);
    else Q4SamplingIdsToFloatKernel<<<(batch + threads - 1) / threads, threads>>>(
            output, floatOutput, batch);
    cudaError_t state = cudaGetLastError();
    if (state != cudaSuccess) {
        printf("Q4CudaTopKTopPSamplingToDevice: launch failed: %s\n",
               cudaGetErrorString(state));
        fflush(stdout);
        return false;
    }
    return true;
}

bool Q4CudaTopKTopPSamplingWithWorkspace(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr,
                                  float *topPArr,
                                  int *penaltyIds, float *penaltyFactors,
                                  int penaltyTokens,
                                  int *output, float *floatOutput,
                                  int batch, int vocabSize,
                                  uint64_t *requestSeeds, uint64_t *requestOffsets,
                                  void *softmaxWorkspace, size_t softmaxWorkspaceBytes) {
    if (logits == nullptr || probs == nullptr || temperatures == nullptr ||
        topKArr == nullptr || topPArr == nullptr || output == nullptr ||
        floatOutput == nullptr || batch <= 0 || vocabSize <= 0 ||
        penaltyTokens < 0 || (bool(requestSeeds) != bool(requestOffsets)) ||
        (penaltyTokens > 0 &&
         (penaltyIds == nullptr || penaltyFactors == nullptr))) {
        return false;
    }

    if (penaltyTokens > 0) {
        Q4RepeatPenaltyFactorsKernel<64><<<batch, 64>>>(
            logits, penaltyIds, penaltyFactors,
            penaltyTokens, vocabSize);
    }
    SamplingSoftmaxWithWorkspace(logits, probs, temperatures, batch, vocabSize, softmaxWorkspace, softmaxWorkspaceBytes);
    return SampleTopKTopPProbsToDevice(probs, topKArr, topPArr, output, floatOutput,
                                       batch, vocabSize, requestSeeds, requestOffsets);
}

bool Q4CudaTopKTopPSamplingToDeviceWithRng(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr,
                                  float *topPArr,
                                  int *penaltyIds, float *penaltyFactors,
                                  int penaltyTokens,
                                  int *output, float *floatOutput,
                                  int batch, int vocabSize,
                                  uint64_t *requestSeeds, uint64_t *requestOffsets) {
    return Q4CudaTopKTopPSamplingWithWorkspace(logits, probs, temperatures,
        topKArr, topPArr, penaltyIds, penaltyFactors, penaltyTokens,
        output, floatOutput, batch, vocabSize, requestSeeds, requestOffsets, nullptr, 0);
}

bool Q4CudaTopKFirstSamplingToDeviceWithRng(
        float *logits, float *probs, float *temperatures, int *topKs, float *topPs,
        int *penaltyIds, float *penaltyFactors, int penaltyTokens,
        int *output, float *floatOutput, int batch, int vocab,
        uint64_t *requestSeeds, uint64_t *requestOffsets, void *workspace, size_t workspaceBytes) {
    if (!logits || !probs || !temperatures || !topKs || !topPs || !output || !floatOutput ||
        batch <= 0 || vocab <= 0 || penaltyTokens < 0 || bool(requestSeeds) != bool(requestOffsets) ||
        (penaltyTokens && (!penaltyIds || !penaltyFactors)) || !workspace ||
        workspaceBytes < Q4CudaTopKFirstSamplingWorkspaceBytes(batch)) return false;
    if (penaltyTokens)
        Q4RepeatPenaltyFactorsKernel<64><<<batch, 64>>>(
            logits, penaltyIds, penaltyFactors, penaltyTokens, vocab);
    auto *states = static_cast<flashinfer::sampling::RadixRowState *>(workspace);
    if (!MaskTopKFirstLogits(logits, probs, temperatures, topKs, batch, vocab, states)) return false;
    SamplingSoftmaxWithWorkspace(probs, probs, nullptr, batch, vocab, workspace, workspaceBytes);
    return SampleTopKTopPProbsToDevice(probs, topKs, topPs, output, floatOutput,
                                       batch, vocab, requestSeeds, requestOffsets);
}

bool Q4CudaTopKTopPSamplingToDevice(float *logits, float *probs,
        float *temperatures, int *topKArr, float *topPArr,
        int *penaltyIds, float *penaltyFactors, int penaltyTokens,
        int *output, float *floatOutput, int batch, int vocabSize) {
    return Q4CudaTopKTopPSamplingToDeviceWithRng(logits, probs, temperatures,
        topKArr, topPArr, penaltyIds, penaltyFactors, penaltyTokens,
        output, floatOutput, batch, vocabSize, nullptr, nullptr);
}

bool Q4CudaTopKTopPSampling(float *logits, float *temperatures,
                                  int *topKArr, float *topPArr,
                                  int *output,
                                  int batch, int vocabSize) {
    return Q4CudaTopKTopPSamplingWithTypicalAcceptance(
        logits, temperatures, topKArr, topPArr, output, batch, vocabSize,
        nullptr, nullptr, nullptr, nullptr, 0, 0.09f, 0.3f);
}

namespace {
__global__ void Q4MtpTopPInit(Q4MtpTopPState *states, float2 *cuts, const int *done = nullptr) {
    states[blockIdx.x].count = 0;
    cuts[blockIdx.x] = make_float2(done && done[blockIdx.x] ? INFINITY : 0.f, 0.f);
}
__global__ void Q4MtpTopPCompact(const float *probs, Q4MtpTopPState *states, int vocab, const int *done = nullptr, int *ids = nullptr) {
    if (done && done[blockIdx.y]) return;
    const int row = blockIdx.y, begin = blockIdx.x * 4096;
    int count = 0;
    float values[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int i = begin + threadIdx.x + j * 256;
        values[j] = i < vocab ? probs[(size_t)row * vocab + i] : 0;
        count += ids ? values[j] > 0 : values[j] >= kMtpTopPMinProbability;
    }
    if (!__syncthreads_or(count)) return;
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ int start;
    int offset, total;
    Scan(temp).ExclusiveSum(count, offset, total);
    if (threadIdx.x == 0 && total > 0) start = atomicAdd(&states[row].count, total);
    __syncthreads();
    if (total > 0) {
        int position = start + offset;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ids ? values[j] > 0 : values[j] >= kMtpTopPMinProbability) {
                if (position < kMtpTopPCapacity) {
                    states[row].values[position] = values[j];
                    if (ids) ids[size_t(row) * kMtpTopPCapacity + position] = begin + threadIdx.x + j * 256;
                }
                ++position;
            }
        }
    }
}
template <int Items, bool ExactMargin, typename TempUnion>
__device__ __forceinline__ void Q4MtpTopPCutBody(
        const Q4MtpTopPState &state, int count, float p, double baseMass, float2 &cutOut,
        TempUnion &temp, float &threshold) {
    using Sort = cub::BlockRadixSort<float, 256, Items>;
    using Scan = cub::BlockScan<double, 256>;
    using Reduce = cub::BlockReduce<double, 256>;
    using Max = cub::BlockReduce<float, 256>;
    float values[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        int index = threadIdx.x * Items + i;
        values[i] = index < count ? state.values[index] : 0.f;
    }
    Sort(temp.sort).SortDescending(values);
    __syncthreads();
    double subtotal = 0;
#pragma unroll
    for (int i = 0; i < Items; ++i) subtotal += values[i];
    double prefix, total;
    Scan(temp.scan).ExclusiveSum(subtotal, prefix, total);
    __syncthreads();
    constexpr double margin = 2e-6;
    if constexpr (ExactMargin) {
        if (baseMass + total < double(p) + margin) return;
    } else {
        if (baseMass + total < double(p) - 1e-6) return;
    }
    prefix += baseMass;
    float cutoff = 0;
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        double next = prefix + values[i];
        if (prefix < double(p) && next >= double(p)) cutoff = values[i];
        prefix = next;
    }
    float limit = Max(temp.max).Reduce(cutoff, MaxReduceOp{});
    if (threadIdx.x == 0) threshold = limit;
    __syncthreads();
    if (threshold <= 0.f) return;
    double above = 0, included = 0;
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        if constexpr (ExactMargin) {
            if (values[i] > threshold) above += values[i];
        }
        if (values[i] >= threshold) included += values[i];
    }
    double higherMass = 0.0;
    if constexpr (ExactMargin) {
        higherMass = baseMass + Reduce(temp.reduce).Sum(above);
        __syncthreads();
    }
    double keptMass = baseMass + Reduce(temp.reduce).Sum(included);
    if (threadIdx.x == 0 && keptMass > 0.0 &&
        (!ExactMargin || (fabs(higherMass - p) > margin && fabs(keptMass - p) > margin)))
        // A zero scale marks a singleton nucleus, whose probability is exactly one.
        cutOut = make_float2(threshold, keptMass == threshold ? 0.0f : float(1.0 / keptMass));
}
__global__ void Q4MtpTopPCut(Q4MtpTopPState *states, const float *topPs, float topP, float2 *cuts) {
    const int row = blockIdx.x, count = states[row].count;
    const float p = topPs ? topPs[row] : topP;
    if (cuts[row].x != 0.f || p >= 1.f) {
        if (threadIdx.x == 0) states[row].histBin = -1;
        return;
    }
    __shared__ float threshold;
    __shared__ union {
        struct {
            union {
                typename cub::BlockRadixSort<float, 256, 4>::TempStorage sort;
                typename cub::BlockScan<double, 256>::TempStorage scan;
                typename cub::BlockReduce<double, 256>::TempStorage reduce;
                typename cub::BlockReduce<float, 256>::TempStorage max;
            };
        } fast;
        struct {
            union {
                typename cub::BlockRadixSort<float, 256, 16>::TempStorage sort;
                typename cub::BlockScan<double, 256>::TempStorage scan;
                typename cub::BlockReduce<double, 256>::TempStorage reduce;
                typename cub::BlockReduce<float, 256>::TempStorage max;
            };
        } wide;
    } temp;
    if (count > 0 && count <= kMtpTopPCapacity) {
        if (count <= kMtpTopPFastCapacity) {
            Q4MtpTopPCutBody<4, true>(states[row], count, p, 0.0, cuts[row], temp.fast, threshold);
        } else {
            Q4MtpTopPCutBody<16, true>(states[row], count, p, 0.0, cuts[row], temp.wide, threshold);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        states[row].histBin = -1;
        states[row].higherMass = 0.0;
    }
    if (cuts[row].x == 0.f) {
        for (int i = threadIdx.x; i < kMtpTopPHistBins; i += 256) {
            states[row].histCount[i] = 0u;
            states[row].histMass[i] = 0ull;
            states[row].histMaxBits[i] = 0u;
        }
    }
}
__global__ void Q4MtpTopPHistAccum(const float *probs, Q4MtpTopPState *states, const float2 *cuts,
                                        const float *topPs, float topP, int vocab) {
    const int row = blockIdx.y;
    if (cuts[row].x != 0.f) return;
    const float p = topPs ? topPs[row] : topP;
    if (p >= 1.f) return;
    __shared__ uint32_t sCount[kMtpTopPHistBins];
    __shared__ uint32_t sMass[kMtpTopPHistBins];
    __shared__ uint32_t sMaxBits[kMtpTopPHistBins];
    for (int i = threadIdx.x; i < kMtpTopPHistBins; i += 256) {
        sCount[i] = 0u;
        sMass[i] = 0u;
        sMaxBits[i] = 0u;
    }
    __syncthreads();
    const int begin = blockIdx.x * 4096;
    const float *rowPtr = probs + (size_t)row * vocab;
    const bool aligned = ((reinterpret_cast<uintptr_t>(rowPtr + begin) & 15) == 0);
    if (aligned) {
        const int nVec = min(1024, max(0, (vocab - begin) >> 2));
        const float4 *rowPtr4 = reinterpret_cast<const float4 *>(rowPtr + begin);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vi = threadIdx.x + j * 256;
            if (vi < nVec) {
                const float4 fv = rowPtr4[vi];
                const float arr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float v = arr[u];
                    if (v > 0.f) {
                        const int b = Q4MtpTopPHistBin(v);
                        atomicAdd(&sCount[b], 1u);
                        atomicAdd(&sMass[b], (uint32_t)__float2uint_rn(v * float(kMtpTopPFixedScale)));
                        atomicMax(&sMaxBits[b], __float_as_uint(v));
                    }
                }
            }
        }
        const int tail = begin + (nVec << 2) + threadIdx.x;
        if (tail < min(vocab, begin + 4096)) {
            const float v = rowPtr[tail];
            if (v > 0.f) {
                const int b = Q4MtpTopPHistBin(v);
                atomicAdd(&sCount[b], 1u);
                atomicAdd(&sMass[b], (uint32_t)__float2uint_rn(v * float(kMtpTopPFixedScale)));
                atomicMax(&sMaxBits[b], __float_as_uint(v));
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = begin + threadIdx.x + j * 256;
            if (idx < vocab) {
                const float v = rowPtr[idx];
                if (v > 0.f) {
                    const int b = Q4MtpTopPHistBin(v);
                    atomicAdd(&sCount[b], 1u);
                    atomicAdd(&sMass[b], (uint32_t)__float2uint_rn(v * float(kMtpTopPFixedScale)));
                    atomicMax(&sMaxBits[b], __float_as_uint(v));
                }
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kMtpTopPHistBins; i += 256) {
        if (sCount[i]) {
            atomicAdd(&states[row].histCount[i], sCount[i]);
            atomicAdd(&states[row].histMass[i], (unsigned long long)sMass[i]);
            atomicMax(&states[row].histMaxBits[i], sMaxBits[i]);
        }
    }
}
__global__ void Q4MtpTopPHistCut(Q4MtpTopPState *states, float2 *cuts,
                                      const float *topPs, float topP) {
    const int row = blockIdx.x;
    if (cuts[row].x != 0.f) return;
    const float p = topPs ? topPs[row] : topP;
    if (p >= 1.f) return;
    const uint32_t *gCount = states[row].histCount;
    const unsigned long long *gMass = states[row].histMass;
    const uint32_t *gMaxBits = states[row].histMaxBits;
    const int b0 = kMtpTopPHistBins - 1 - 2 * threadIdx.x;
    const int b1 = b0 - 1;
    const unsigned long long m0 = gMass[b0], m1 = gMass[b1];
    using Scan = cub::BlockScan<unsigned long long, 256>;
    __shared__ typename Scan::TempStorage temp;
    unsigned long long prefix, total;
    Scan(temp).ExclusiveSum(m0 + m1, prefix, total);
    const double pTarget = double(p);
    const double pre0 = double(prefix) * kMtpTopPInvFixedScale;
    const double pre1 = double(prefix + m0) * kMtpTopPInvFixedScale;
    const double pre2 = double(prefix + m0 + m1) * kMtpTopPInvFixedScale;
    int hitBin = -1;
    double hitHigher = 0.0;
    if (pre0 < pTarget && pre1 >= pTarget) { hitBin = b0; hitHigher = pre0; }
    else if (pre1 < pTarget && pre2 >= pTarget) { hitBin = b1; hitHigher = pre1; }
    if (hitBin >= 0) {
        const uint32_t cnt = gCount[hitBin];
        if (cnt == 1u) {
            const float thr = __uint_as_float(gMaxBits[hitBin]);
            const double keptMass = hitHigher + double(thr);
            if (thr > 0.f && keptMass >= pTarget - 1e-6 && keptMass > 0.0) {
                cuts[row] = make_float2(thr, keptMass == double(thr) ? 0.0f : float(1.0 / keptMass));
                states[row].histBin = -1;
                return;
            }
        }
        if (cnt > 0u && cnt <= (uint32_t)kMtpTopPCapacity) {
            states[row].histBin = hitBin;
            states[row].higherMass = hitHigher;
            states[row].count = 0;
        }
    }
}
__global__ void Q4MtpTopPBucketCompact(const float *probs, Q4MtpTopPState *states,
                                            const float2 *cuts, int vocab) {
    const int row = blockIdx.y;
    if (cuts[row].x != 0.f) return;
    const int target = states[row].histBin;
    if (target < 0) return;
    const int begin = blockIdx.x * 4096;
    const float *rowPtr = probs + (size_t)row * vocab;
    int count = 0;
    float values[16];
    uint8_t match[16];
    const bool aligned = ((reinterpret_cast<uintptr_t>(rowPtr + begin) & 15) == 0) && (begin + 4096 <= vocab);
    if (aligned) {
        const float4 *rowPtr4 = reinterpret_cast<const float4 *>(rowPtr + begin);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 fv = rowPtr4[threadIdx.x + j * 256];
            const float arr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float v = arr[u];
                values[j * 4 + u] = v;
                const uint8_t ok = (v > 0.f && Q4MtpTopPHistBin(v) == target) ? 1 : 0;
                match[j * 4 + u] = ok;
                count += ok;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = begin + threadIdx.x + j * 256;
            const float v = i < vocab ? rowPtr[i] : 0.f;
            values[j] = v;
            const uint8_t ok = (v > 0.f && Q4MtpTopPHistBin(v) == target) ? 1 : 0;
            match[j] = ok;
            count += ok;
        }
    }
    if (!__syncthreads_or(count)) return;
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ int start;
    int offset, total;
    Scan(temp).ExclusiveSum(count, offset, total);
    if (threadIdx.x == 0 && total > 0) start = atomicAdd(&states[row].count, total);
    __syncthreads();
    if (total > 0) {
        int pos = start + offset;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (match[j]) {
                if (pos < kMtpTopPCapacity) states[row].values[pos] = values[j];
                ++pos;
            }
        }
    }
}
__global__ void Q4MtpTopPBucketCut(Q4MtpTopPState *states, const float *topPs,
                                        float topP, float2 *cuts) {
    const int row = blockIdx.x;
    if (cuts[row].x != 0.f || states[row].histBin < 0) return;
    const int count = states[row].count;
    const float p = topPs ? topPs[row] : topP;
    if (count <= 0 || count > kMtpTopPCapacity || p >= 1.f) return;
    __shared__ float threshold;
    __shared__ union {
        struct {
            union {
                typename cub::BlockRadixSort<float, 256, 4>::TempStorage sort;
                typename cub::BlockScan<double, 256>::TempStorage scan;
                typename cub::BlockReduce<double, 256>::TempStorage reduce;
                typename cub::BlockReduce<float, 256>::TempStorage max;
            };
        } fast;
        struct {
            union {
                typename cub::BlockRadixSort<float, 256, 16>::TempStorage sort;
                typename cub::BlockScan<double, 256>::TempStorage scan;
                typename cub::BlockReduce<double, 256>::TempStorage reduce;
                typename cub::BlockReduce<float, 256>::TempStorage max;
            };
        } wide;
    } temp;
    if (count <= kMtpTopPFastCapacity) {
        Q4MtpTopPCutBody<4, false>(states[row], count, p, states[row].higherMass, cuts[row], temp.fast, threshold);
    } else {
        Q4MtpTopPCutBody<16, false>(states[row], count, p, states[row].higherMass, cuts[row], temp.wide, threshold);
    }
}
__global__ void Q4MtpTopPApply(const float *probs, float *output, const float2 *cuts, int vocab) {
    const int row = blockIdx.y;
    const float2 cut = cuts[row];
    // A finite singleton still needs writing. +infinity marks a completed row.
    if (cut.x <= 0 || cut.x == CUDART_INF_F) return;
    const int begin = blockIdx.x * 4096;
    const float *inRow = probs + (size_t)row * vocab;
    float *outRow = output + (size_t)row * vocab;
    if (((reinterpret_cast<uintptr_t>(inRow + begin) | reinterpret_cast<uintptr_t>(outRow + begin)) & 15) == 0) {
        const int nVec = min(1024, max(0, (vocab - begin) >> 2));
        const float4 *in4 = reinterpret_cast<const float4 *>(inRow + begin);
        float4 *out4 = reinterpret_cast<float4 *>(outRow + begin);
        const float thr = cut.x, sc = cut.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vi = threadIdx.x + j * 256;
            if (vi < nVec) {
                float4 v = in4[vi];
                v.x = v.x >= thr ? (sc == 0.f ? 1.f : v.x * sc) : 0.f;
                v.y = v.y >= thr ? (sc == 0.f ? 1.f : v.y * sc) : 0.f;
                v.z = v.z >= thr ? (sc == 0.f ? 1.f : v.z * sc) : 0.f;
                v.w = v.w >= thr ? (sc == 0.f ? 1.f : v.w * sc) : 0.f;
                out4[vi] = v;
            }
        }
        const int tail = begin + (nVec << 2) + threadIdx.x;
        if (tail < min(vocab, begin + 4096)) {
            const float value = inRow[tail];
            outRow[tail] = value >= thr ? (sc == 0.f ? 1.0f : value * sc) : 0.f;
        }
    } else {
        for (int i = begin + threadIdx.x; i < min(vocab, begin + 4096); i += 256) {
            const float value = inRow[i];
            outRow[i] = value >= cut.x ? (cut.y == 0.f ? 1.0f : value * cut.y) : 0.f;
        }
    }
}

// Top-k already wrote zeros outside the support. Update just the positive
// entries if every one of them was recorded and the nucleus boundary is clear.
__global__ void DFlashApplySparseNucleus(float *probs, const Q4MtpTopPState *states,
                                         const int *ids, const float2 *cuts, int vocab) {
    const int row = blockIdx.x;
    const float2 cut = cuts[row];
    if (!(cut.x > 0)) return;
    for (int j = threadIdx.x; j < states[row].count; j += blockDim.x) {
        const float p = states[row].values[j];
        probs[size_t(row) * vocab + ids[size_t(row) * kMtpTopPCapacity + j]] =
            p >= cut.x ? (cut.y == 0 ? 1.f : p * cut.y) : 0.f;
    }
}

cudaError_t DFlashRenormTopP(float *probs, float *thresholds, int rows,
        int vocab, void *scratch, size_t bytes, cudaStream_t stream) {
    // The dense proposal buffer is still unused here. Compact *all* nonzeros:
    // ties at the k-th value can produce more than k survivors.
    const size_t cutOffset = Q4CudaAlignBytes(size_t(rows) * sizeof(Q4MtpTopPState), alignof(float2));
    const size_t idsOffset = cutOffset + size_t(rows) * sizeof(float2);
    float2 *cuts = nullptr;
    if (vocab >= 65536 && rows <= 65535 && idsOffset + size_t(rows) * kMtpTopPCapacity * sizeof(int) <= bytes) {
        auto *states = static_cast<Q4MtpTopPState *>(scratch);
        cuts = reinterpret_cast<float2 *>(static_cast<uint8_t *>(scratch) + cutOffset);
        auto *ids = reinterpret_cast<int *>(static_cast<uint8_t *>(scratch) + idsOffset);
        Q4MtpTopPInit<<<rows, 1, 0, stream>>>(states, cuts);
        Q4MtpTopPCompact<<<dim3((vocab + 4095) / 4096, rows), 256, 0, stream>>>(
            probs, states, vocab, nullptr, ids);
        Q4MtpTopPCut<<<rows, 256, 0, stream>>>(states, thresholds, 1.f, cuts);
        DFlashApplySparseNucleus<<<rows, 256, 0, stream>>>(probs, states, ids, cuts, vocab);
    }
    // One CTA owns each fallback row. It determines the cutoff and mass
    // before overwriting that row, so its input and output can alias.
    return flashinfer::sampling::TopPRenormProb<float>(probs, probs, thresholds, rows, 1.f, vocab, stream, cuts);
}

// The legacy sampler intersects top-k and top-p on the original softmax.
// Naive verification applies top-k before normalizing the target distribution.
struct Q4MtpSamplingWorkspace {
    float *proposalBase = nullptr;
    int *proposalSupport = nullptr;
    int proposalSteps = 0;
    const int vocab, capacity;
    int rows;
    uint8_t *scratch = nullptr;
    bool own = false, dedicated = false, resident = false, needTopP = false, needTopK = false;
    bool topKFirst = false;
    bool lazyTopP = false, usedLazyTopP = false;
    bool uniformTemperature = true, uniformTopP = true, uniformTopK = true;
    float scalarTemperature = 1.0f, scalarTopP = 1.0f;
    int scalarTopK = 0;
    std::shared_ptr<uint8_t> graphStorage;
    size_t graphBytes = 0;
    uint32_t *pinnedParameters = nullptr;
    std::vector<uint32_t> savedParameters;
    uint64_t parameterVersion = 0;
    float *a, *bufferA, *bufferB, *lazyFallback = nullptr, *temperatures, *topPs;
    uint64_t *seed;
    int *topKs, *output, *draftIds, *accepted, *emitted;
    bool *valid;
    flashinfer::sampling::RadixRowState *rowStates;
    float2 *softmaxPartials;
    int softmaxTiles;
    bool cooperativeProposal = false;
    Q4MtpTopPState *topPState = nullptr;
    float2 *topPCuts = nullptr;
    explicit Q4MtpSamplingWorkspace(int rows, int vocab, bool dedicated = false, bool resident = false,
                                        const Q4MtpSamplingWorkspace *reuse = nullptr, int maxRows = 0)
        : vocab(vocab), capacity(rows), rows(rows), dedicated(dedicated), resident(resident) {
        size_t need = 0;
        auto reserve = [&](size_t bytes) {
            size_t offset = need;
            need += Q4CudaAlignBytes(bytes, 256);
            return offset;
        };
        const size_t ao = reserve((size_t)rows * vocab * sizeof(float));
        const size_t bo = reserve((size_t)rows * vocab * sizeof(float));
        // Serialized graph shapes may reuse the two full-vocabulary planes.
        // Their parameter uploads are cached independently across replays.
        const size_t planeBytes = maxRows > rows
            ? 2 * Q4CudaAlignBytes(size_t(maxRows) * vocab * sizeof(float), 256) : need;
        if (resident) need = 0;
        // Keep scalar sampling parameters contiguous for a single host upload.
        size_t to = reserve(rows * (2 * sizeof(float) + sizeof(int)));
        size_t ko = to + rows * sizeof(float), po = ko + rows * sizeof(int);
        size_t oo = reserve((size_t)rows * 2 * sizeof(int));
        size_t doff = reserve(rows * sizeof(int)), ac = reserve(rows * sizeof(int));
        size_t va = reserve(rows * sizeof(bool));
        size_t rs = reserve(rows * sizeof(flashinfer::sampling::RadixRowState));
        softmaxTiles = vocab >= 65536 ? (vocab + 4095) / 4096 : 0;
        if (dedicated && rows == 1 && softmaxTiles &&
            (Q4CudaRuntimeArch() == 120 || Q4CudaRuntimeArch() == 90)) {
            cudaDeviceProp prop{};
            int resident = 0;
            cooperativeProposal = cudaGetDeviceProperties(&prop, Q4CudaGetDevice()) == cudaSuccess &&
                prop.cooperativeLaunch && cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &resident, DraftProposalSoftmax, 256, 0) == cudaSuccess &&
                softmaxTiles <= prop.multiProcessorCount * resident;
        }
        size_t sm = reserve((size_t)rows * softmaxTiles * sizeof(float2));
        size_t so = dedicated ? reserve(sizeof(uint64_t)) : 0;
        // The exact sparse shortcut is independent of workspace ownership and
        // softmax tiling. Every row retains the full-vocabulary fallback.
        const bool compactTopP = vocab >= 65536 && rows <= 65535;
        size_t tp = compactTopP ? reserve(rows * sizeof(Q4MtpTopPState)) : 0;
        size_t tc = compactTopP ? reserve(rows * sizeof(float2)) : 0;
        size_t bytes = 0;
        if (resident) {
            if (reuse && reuse->graphBytes >= planeBytes) {
                graphStorage = reuse->graphStorage;
                graphBytes = reuse->graphBytes;
            } else {
                uint8_t *planes = nullptr;
                if (Q4CudaCheckedMalloc((void **)&planes, planeBytes, __FILE__, __LINE__) != cudaSuccess) return;
                graphStorage.reset(planes, [](uint8_t *p) { Q4CudaCheckedFree(p); });
                graphBytes = planeBytes;
            }
        }
        if (dedicated || resident) {
            if (Q4CudaCheckedMalloc((void **)&scratch, need, __FILE__, __LINE__) == cudaSuccess) bytes = need;
        } else {
            scratch = (uint8_t*)Q4BorrowDequantScratch(need, &bytes, &own);
        }
        if (!scratch || bytes < need) {
            Q4ReleaseDequantScratch(scratch, own);
            scratch = nullptr;
            return;
        }
        auto *planes = resident ? graphStorage.get() : scratch;
        a = bufferA = (float*)(planes + ao); bufferB = (float*)(planes + bo);
        seed = dedicated ? (uint64_t*)(scratch + so) : nullptr;
        temperatures = (float*)(scratch + to); topKs = (int*)(scratch + ko);
        topPs = (float*)(scratch + po); output = (int*)(scratch + oo);
        draftIds = (int*)(scratch + doff); accepted = (int*)(scratch + ac);
        emitted = output + rows; valid = (bool*)(scratch + va);
        rowStates = (flashinfer::sampling::RadixRowState*)(scratch + rs);
        softmaxPartials = (float2*)(scratch + sm);
        if (compactTopP) {
            topPState = (Q4MtpTopPState*)(scratch + tp);
            topPCuts = (float2*)(scratch + tc);
        }
    }
    ~Q4MtpSamplingWorkspace() {
        if (dedicated || resident) Q4CudaCheckedFree(scratch);
        else Q4ReleaseDequantScratch(scratch, own);
        if (pinnedParameters) Q4CudaHostFreeSafe(pinnedParameters);
    }
    bool ReserveParameterUpload() {
        if (!pinnedParameters) pinnedParameters = static_cast<uint32_t *>(
            Q4CudaTryHostMalloc(size_t(capacity) * 3 * sizeof(uint32_t)));
        return pinnedParameters != nullptr;
    }
    bool UploadParameters(const float *hostTemperatures,
                 const int *hostTopKs, const float *hostTopPs, int rows, int vocab) {
        if (!scratch) return false;
        static_assert(sizeof(float) == sizeof(uint32_t) && sizeof(int) == sizeof(uint32_t),
                      "MTP sampling parameter layout requires 32-bit scalars.");
        if (rows <= 0 || rows > capacity || vocab != this->vocab) return false;
        needTopP = needTopK = false;
        uniformTemperature = uniformTopP = uniformTopK = true;
        scalarTemperature = hostTemperatures[0];
        scalarTopP = hostTopPs[0];
        scalarTopK = hostTopKs[0] <= 0 ? vocab : std::min(hostTopKs[0], vocab);
        for (int i = 0; i < rows; ++i) {
            if (!std::isfinite(hostTemperatures[i]) || hostTemperatures[i] <= 0 ||
                !std::isfinite(hostTopPs[i]) || hostTopPs[i] <= 0 || hostTopPs[i] > 1)
                return false;
            uniformTemperature &= hostTemperatures[i] == scalarTemperature;
            int topK = hostTopKs[i] <= 0 ? vocab : std::min(hostTopKs[i], vocab);
            uniformTopP &= hostTopPs[i] == scalarTopP;
            uniformTopK &= topK == scalarTopK;
            needTopP |= hostTopPs[i] < 1;
            needTopK |= topK < vocab;
        }
        if (!resident && !dedicated) {
            // Preserve the ordinary sampler's uniform-temperature fast path without heap allocation.
            const bool tiled = rows <= 65535 && vocab >= 16384;
            const bool needTempCopy = !tiled || !uniformTemperature || (needTopK && topKFirst);
            const bool needTopKCopy = needTopK && (!uniformTopK || topKFirst);
            const bool needTopPCopy = needTopP && !uniformTopP;
            if (!needTempCopy && !needTopKCopy && !needTopPCopy) return true;
        }
        std::vector<uint32_t> params((size_t)capacity * 3);
        for (int i = 0; i < rows; ++i) {
            int topK = hostTopKs[i] <= 0 ? vocab : std::min(hostTopKs[i], vocab);
            memcpy(&params[i], &hostTemperatures[i], sizeof(float));
            memcpy(&params[capacity + i], &topK, sizeof(int));
            memcpy(&params[2 * capacity + i], &hostTopPs[i], sizeof(float));
        }
        if (resident) {
            if (params == savedParameters) return true;
            if (!ReserveParameterUpload()) return false;
            // The owning verifier resolves its previous event before reusing
            // this request's pinned parameters, even on another host worker.
            std::copy(params.begin(), params.end(), pinnedParameters);
            if (cudaMemcpyAsync(temperatures, pinnedParameters, params.size() * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess) return false;
            savedParameters = std::move(params);
            ++parameterVersion;
        } else if (dedicated) {
            Q4CudaCopyFromHostToDevice(temperatures, params.data(), params.size() * sizeof(uint32_t));
        } else {
            // Preserve the ordinary sampler's uniform-temperature fast path.
            const bool tiled = rows <= 65535 && vocab >= 16384;
            if (!tiled || !uniformTemperature || (needTopK && topKFirst)) {
                Q4CudaCopyMtpHostInput(temperatures, params.data(), rows * sizeof(float));
            }
            if (needTopK && (!uniformTopK || topKFirst)) {
                Q4CudaCopyMtpHostInput(topKs, params.data() + capacity, rows * sizeof(int));
            }
            if (needTopP && !uniformTopP) {
                Q4CudaCopyMtpHostInput(topPs, params.data() + 2 * capacity, rows * sizeof(float));
            }
        }
        return true;
    }
    cudaError_t RenormTopP(float *input, float *output, float *thresholds, int rows, const int *done = nullptr, float scalar = 1.f,
                           cudaStream_t stream = cudaStreamPerThread, bool precompacted = false, bool skipApply = false) {
        if (topPState) {
            dim3 grid((vocab + 4095) / 4096, rows);
            if (!precompacted) {
                Q4MtpTopPInit<<<rows, 1, 0, stream>>>(topPState, topPCuts, done);
                Q4MtpTopPCompact<<<grid, 256, 0, stream>>>(input, topPState, vocab, done);
                Q4MtpTopPCut<<<rows, 256, 0, stream>>>(topPState, thresholds, scalar, topPCuts);
                Q4MtpTopPHistAccum<<<grid, 256, 0, stream>>>(input, topPState, topPCuts, thresholds, scalar, vocab);
            }
            Q4MtpTopPHistCut<<<rows, 256, 0, stream>>>(topPState, topPCuts, thresholds, scalar);
            Q4MtpTopPBucketCompact<<<grid, 256, 0, stream>>>(input, topPState, topPCuts, vocab);
            Q4MtpTopPBucketCut<<<rows, 256, 0, stream>>>(topPState, thresholds, scalar, topPCuts);
            if (!skipApply)
                Q4MtpTopPApply<<<grid, 256, 0, stream>>>(input, output, topPCuts, vocab);
        }
        return flashinfer::sampling::TopPRenormProb<float>(input, output, thresholds, rows, scalar, vocab, stream,
                                                           topPCuts);
    }
    bool Normalize(float *logits, int rows, int vocab, float *output = nullptr, bool bf16Logits = false, const int *targetSlots = nullptr, int slotWidth = 0, bool compactBf16Stride = false) {
        a = output ? output : bufferA;
        float *b = bufferB;
        usedLazyTopP = false;
        lazyFallback = nullptr;
        cudaStream_t stream = cudaStreamPerThread;
        bool precompactedTopP = false;
        if (topKFirst && needTopK) {
            if (bf16Logits && !Q4CudaExpandStridedBf16RowsToFp32(logits, rows, vocab))
                return false;
            // Match ordinary Naive sampling, including deterministic ties at the k-th logit.
            if (!MaskTopKFirstLogits(logits, b, temperatures, topKs, rows, vocab, rowStates))
                return false;
            Q4TemperatureSoftmaxKernel<1024><<<rows, 1024, 0, stream>>>(b, a, nullptr, vocab);
        } else if (!dedicated && rows <= 65535 && vocab >= 16384) {
            const int chunks = (vocab + 4095) / 4096;
            const float *tsDevice = uniformTemperature ? nullptr : temperatures;
            precompactedTopP = needTopP && topPState != nullptr;
            Q4SoftmaxSlotMap slotMap{};
            slotMap.compactStride = compactBf16Stride;
            if (targetSlots && slotWidth > 0 && rows % slotWidth == 0) {
                const int batchN = rows / slotWidth;
                if (batchN > kQ4MtpMaxTargetSlotMap) return false;
                slotMap.width = slotWidth;
                slotMap.active = true;
                for (int i = 0; i < batchN; ++i) slotMap.slots[i] = targetSlots[i];
            }
            if (bf16Logits) {
                Q4TemperatureSoftmaxPartialKernel<256, 4096, true><<<dim3(chunks, rows), 256, 0, stream>>>(
                    logits, (float2*)b, tsDevice, scalarTemperature, vocab, chunks, nullptr,
                    precompactedTopP ? topPState : nullptr, precompactedTopP ? topPCuts : nullptr, slotMap);
                Q4TemperatureSoftmaxNormalizeKernel<256, 4096, true><<<dim3(chunks, rows), 256, 0, stream>>>(
                    logits, a, (const float2*)b, tsDevice, scalarTemperature, vocab, chunks, nullptr,
                    precompactedTopP ? topPState : nullptr, slotMap);
            } else {
                Q4TemperatureSoftmaxPartialKernel<256, 4096, false><<<dim3(chunks, rows), 256, 0, stream>>>(
                    logits, (float2*)b, tsDevice, scalarTemperature, vocab, chunks, nullptr,
                    precompactedTopP ? topPState : nullptr, precompactedTopP ? topPCuts : nullptr, slotMap);
                Q4TemperatureSoftmaxNormalizeKernel<256, 4096, false><<<dim3(chunks, rows), 256, 0, stream>>>(
                    logits, a, (const float2*)b, tsDevice, scalarTemperature, vocab, chunks, nullptr,
                    precompactedTopP ? topPState : nullptr, slotMap);
            }
        } else {
            if (targetSlots) return false;
            if (bf16Logits && !Q4CudaExpandStridedBf16RowsToFp32(logits, rows, vocab))
                return false;
            if (softmaxTiles && rows <= 32) {
                dim3 grid(softmaxTiles, rows);
                Q4MtpSoftmaxPartialKernel<<<grid, 256, 0, stream>>>(
                    logits, temperatures, softmaxPartials, vocab, softmaxTiles);
                Q4MtpSoftmaxNormalizeKernel<<<grid, 256, 0, stream>>>(
                    logits, temperatures, softmaxPartials, a, vocab, softmaxTiles);
            } else {
                Q4TemperatureSoftmaxKernel<1024><<<rows, 1024, 0, stream>>>(
                    logits, a, temperatures, vocab);
            }
        }
        cudaError_t state = cudaGetLastError();
        if (state == cudaSuccess && needTopP) {
            // Dedicated samplers retain device parameters across graph replays.
            float *ps = !dedicated && !resident && uniformTopP ? nullptr : topPs;
            const bool skipApply = lazyTopP && topPState != nullptr && (!needTopK || topKFirst);
            state = RenormTopP(a, b, ps, rows, nullptr, scalarTopP, stream, precompactedTopP, skipApply);
            if (skipApply) {
                usedLazyTopP = true;
                lazyFallback = b;
            } else {
                std::swap(a, b);
            }
        }
        if (state == cudaSuccess && needTopK && !topKFirst) {
            state = cudaMemsetAsync(rowStates, 0,
                rows * sizeof(flashinfer::sampling::RadixRowState), stream);
            if (state == cudaSuccess) {
                state = flashinfer::sampling::RadixTopKRenormProbMultiCTA<float, int>(
                    a, b, !dedicated && !resident && uniformTopK ? nullptr : topKs, rows,
                    scalarTopK, vocab, rowStates, stream);
                std::swap(a, b);
            }
        }
        return state == cudaSuccess;
    }
    bool Prepare(float *logits, const float *temperatures,
                 const int *topKs, const float *topPs, int rows, int vocab, bool bf16Logits = false,
                 const int *targetSlots = nullptr, int slotWidth = 0, bool compactBf16Stride = false) {
        return UploadParameters(temperatures, topKs, topPs, rows, vocab) &&
               Normalize(logits, rows, vocab, nullptr, bf16Logits, targetSlots, slotWidth, compactBf16Stride);
    }
};
__global__ void Q4MtpSampleIdToFloat(const int *token, float *output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = (float)token[i];
}
struct Q4DraftReplayRows {
    static constexpr int capacity = 128;
    float anchors[capacity], temperatures[capacity];
};
__global__ void Q4MtpWriteDraftReplay(Q4DraftReplayRows values, int first, int count,
        float *anchors, float *temperatures, int *topKs, float *topPs, int vocab,
        uint64_t *deviceSeed, uint64_t seed, const float *continuedAnchors) {
    const int i = threadIdx.x;
    if (i >= count) return;
    const int row = first + i;
    anchors[row] = continuedAnchors ? continuedAnchors[row] : values.anchors[i];
    temperatures[row] = values.temperatures[i];
    topKs[row] = vocab;
    topPs[row] = 1.0f;
    if (row == 0) *deviceSeed = seed;
}
std::mt19937_64 &Q4MtpSamplingRng() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng;
}
uint64_t Q4MtpSamplingSeed() {
    return Q4MtpSamplingRng()();
}
}

uint64_t Q4CudaPeekDraftSamplingSeed() {
    auto copy = Q4MtpSamplingRng();
    return copy();
}

uint64_t Q4CudaNextDraftSamplingSeed() { return Q4MtpSamplingSeed(); }

// These buffers are owned by the request, never borrowed from transient dequant
// scratch. Update the device seed before each replay; the graph must not capture
// a fixed host RNG seed.
void *Q4CudaMtpCreateDraftSampler(int vocab, float temperature, int topK, float topP) {
    return Q4CudaMtpCreateDraftSamplerBatch(1, vocab, &temperature, &topK, &topP);
}
void *Q4CudaMtpCreateDraftSamplerBatch(int rows, int vocab,
        const float *temperatures, const int *topKs, const float *topPs) {
    if (rows <= 0 || vocab <= 0 || !temperatures || !topKs || !topPs) return nullptr;
    auto *state = new Q4MtpSamplingWorkspace(rows, vocab, true);
    if (!state->UploadParameters(temperatures, topKs, topPs, rows, vocab)) {
        delete state;
        return nullptr;
    }
    return state;
}
bool Q4CudaMtpDraftSamplerSetParameters(void *sampler, int rows,
        const float *temperatures, const int *topKs, const float *topPs) {
    if (!sampler || !temperatures || !topKs || !topPs) return false;
    auto &ws = *static_cast<Q4MtpSamplingWorkspace *>(sampler);
    if (!ws.UploadParameters(temperatures, topKs, topPs, rows, ws.vocab)) return false;
    ws.rows = rows;
    return true;
}
void Q4CudaMtpDestroyDraftSampler(void *sampler) {
    delete static_cast<Q4MtpSamplingWorkspace *>(sampler);
}
static bool PrepareMtpDraftReplay(void *sampler, float *deviceAnchors, int rows,
        const float *anchors, const float *temperatures, const uint64_t *previewSeed,
        const float *continuedAnchors = nullptr) {
    if (!sampler || !deviceAnchors || (!anchors && !continuedAnchors) || !temperatures) return false;
    auto &ws = *static_cast<Q4MtpSamplingWorkspace *>(sampler);
    if (!ws.dedicated || rows < 1 || rows > ws.capacity) return false;
    for (int i = 0; i < rows; ++i)
        if (!std::isfinite(temperatures[i]) || temperatures[i] <= 0) return false;
    ws.rows = rows;
    ws.needTopK = ws.needTopP = false;
    const uint64_t seed = previewSeed ? *previewSeed : Q4MtpSamplingSeed();
    // Kernel arguments snapshot the host rows. Their lifetime is independent
    // of the caller, even when a peer GEMM is still ahead of us on the stream.
    for (int first = 0; first < rows;) {
        Q4DraftReplayRows values{};
        const int count = std::min(rows - first, Q4DraftReplayRows::capacity);
        if (anchors) std::copy_n(anchors + first, count, values.anchors);
        std::copy_n(temperatures + first, count, values.temperatures);
        Q4MtpWriteDraftReplay<<<1, Q4DraftReplayRows::capacity, 0, cudaStreamPerThread>>>(
            values, first, count, deviceAnchors, ws.temperatures, ws.topKs, ws.topPs, ws.vocab, ws.seed, seed,
            continuedAnchors);
        if (cudaGetLastError() != cudaSuccess) return false;
        first += count;
    }
    return true;
}
bool Q4CudaMtpPrepareDraftReplay(void *sampler, float *deviceAnchors, int rows,
        const float *anchors, const float *temperatures) {
    return PrepareMtpDraftReplay(sampler, deviceAnchors, rows, anchors, temperatures, nullptr);
}
bool Q4CudaMtpPreviewDraftReplay(void *sampler, float *deviceAnchors, int rows,
        const float *anchors, const float *temperatures, uint64_t seed, const float *continuedAnchors) {
    return PrepareMtpDraftReplay(sampler, deviceAnchors, rows, anchors, temperatures, &seed, continuedAnchors);
}
bool Q4CudaMtpDraftSamplerSetSeed(void *sampler) {
    if (!sampler) return false;
    auto &ws = *static_cast<Q4MtpSamplingWorkspace *>(sampler);
    // FlashInfer uses seed[0], with the row index as the Philox subsequence.
    const uint64_t seed = Q4MtpSamplingSeed();
    return cudaMemcpy(ws.seed, &seed, sizeof(seed), cudaMemcpyHostToDevice) == cudaSuccess;
}
bool Q4CudaMtpDraftSamplerRun(void *sampler, float *logits, float *proposalProbs,
                                  float *deviceToken) {
    return Q4CudaMtpDraftSamplerRunBatch(sampler, logits, proposalProbs, deviceToken, 0);
}
bool Q4CudaMtpDraftSamplerRunBatch(void *sampler, float *logits, float *proposalProbs,
                                      float *deviceToken, uint64_t offset) {
    return Q4CudaMtpDraftSamplerRunBatchStrided(sampler, logits, proposalProbs, deviceToken, offset, 0);
}
static bool Q4MtpSampleProposal(Q4MtpSamplingWorkspace &ws, float *probs,
        int *sampleRows, float *deviceToken, uint64_t offset) {
    const cudaStream_t stream = cudaStreamPerThread;
    if (!sampleRows) {
        return flashinfer::sampling::SamplingFromProb<float, float, 1>(probs, deviceToken, ws.valid,
            nullptr, ws.rows, ws.vocab, true, ws.seed, 0, nullptr, offset, stream) == cudaSuccess;
    }
    if (flashinfer::sampling::SamplingFromProb<float, int, 1>(probs, ws.output, ws.valid,
            sampleRows, ws.rows, ws.vocab, true, ws.seed, 0, nullptr, offset, stream) != cudaSuccess) return false;
    Q4MtpSampleIdToFloat<<<(ws.rows + 127) / 128, 128, 0, stream>>>(ws.output, deviceToken, ws.rows);
    return cudaGetLastError() == cudaSuccess;
}
static bool Q4MtpRetainAndSample(Q4MtpSamplingWorkspace &ws, float *proposalProbs,
        float *deviceToken, uint64_t offset, int probabilityStride) {
    if (cudaMemcpy2DAsync(proposalProbs, size_t(probabilityStride) * sizeof(float),
            ws.a, size_t(ws.vocab) * sizeof(float), size_t(ws.vocab) * sizeof(float),
            ws.rows, cudaMemcpyDeviceToDevice, cudaStreamPerThread) != cudaSuccess) return false;
    return Q4MtpSampleProposal(ws, ws.a, nullptr, deviceToken, offset);
}
bool Q4CudaMtpDraftSamplerRunBatchStrided(void *sampler, float *logits, float *proposalProbs,
                                      float *deviceToken, uint64_t offset, int probabilityStride) {
    if (!sampler || !logits || !proposalProbs || !deviceToken) return false;
    auto &ws = *static_cast<Q4MtpSamplingWorkspace *>(sampler);
    if (!probabilityStride) probabilityStride = ws.vocab;
    if (probabilityStride < ws.vocab) return false;
    // An unfiltered contiguous proposal can be normalized directly into the
    // rejection sampler's retained q. Preserve staging for overlapping views.
    const uintptr_t x = reinterpret_cast<uintptr_t>(logits), q = reinterpret_cast<uintptr_t>(proposalProbs);
    const bool direct = !ws.needTopK && !ws.needTopP && (ws.rows == 1 || probabilityStride == ws.vocab) &&
        (x < q ? q - x : x - q) >= size_t(ws.rows) * ws.vocab * sizeof(float);
    if (!ws.Normalize(logits, ws.rows, ws.vocab, direct ? proposalProbs : nullptr)) return false;
    if (direct) return Q4MtpSampleProposal(ws, proposalProbs, nullptr, deviceToken, offset);
    return Q4MtpRetainAndSample(ws, proposalProbs, deviceToken, offset, probabilityStride);
}
bool Q4CudaMtpDraftSamplerRunBF16BiasBatch(void *sampler, const void *base, const void *bias,
        const uint32_t *mask, int step, int steps, float *proposalProbs,
        float *deviceToken, uint64_t offset, int probabilityStride) {
    if (!sampler || !base || !bias || !mask || !proposalProbs || !deviceToken ||
        steps <= 0 || step < 0 || step >= steps) return false;
    auto &ws = *static_cast<Q4MtpSamplingWorkspace *>(sampler);
    if (ws.needTopK || ws.needTopP) return false;
    if (!probabilityStride) probabilityStride = ws.vocab;
    if (probabilityStride < ws.vocab) return false;
    const Q4BF16BiasSoftmaxInput input{
        (const __nv_bfloat16 *)base, (const __nv_bfloat16 *)bias, mask, step, steps};
    if (ws.rows <= 1) {
        if (ws.rows == 1 && ws.cooperativeProposal) {
            auto params = input;
            int vocab = ws.vocab;
            void *args[] = {&params, &ws.temperatures, &ws.softmaxPartials, &proposalProbs, &vocab, &ws.softmaxTiles};
            return cudaLaunchCooperativeKernel((void *)DraftProposalSoftmax, ws.softmaxTiles, 256,
                    args, 0, cudaStreamPerThread) == cudaSuccess &&
                Q4MtpSampleProposal(ws, proposalProbs, nullptr, deviceToken, offset);
        }
        if (ws.rows >= 1 && ws.softmaxTiles > 0 && probabilityStride % ws.vocab == 0 &&
            size_t(ws.rows - 1) * probabilityStride + ws.vocab <= UINT32_MAX) {
            int *sampleRows = ws.rows > 1 ? reinterpret_cast<int *>(ws.bufferB) : nullptr;
            const cudaStream_t stream = cudaStreamPerThread;
            dim3 grid(ws.softmaxTiles, ws.rows);
            Q4BF16BiasSoftmaxPartialKernel<<<grid, 256, 0, stream>>>(
                input, ws.temperatures, ws.softmaxPartials, ws.vocab, ws.softmaxTiles);
            Q4BF16BiasSoftmaxNormalizeStridedKernel<<<grid, 256, 0, stream>>>(
                input, ws.temperatures, ws.softmaxPartials, proposalProbs, sampleRows,
                ws.vocab, ws.softmaxTiles, probabilityStride);
            return cudaGetLastError() == cudaSuccess &&
                Q4MtpSampleProposal(ws, proposalProbs, sampleRows, deviceToken, offset);
        }
        return false;
    }
    if (ws.vocab >= 65536 && ws.rows <= 65535 && probabilityStride % ws.vocab == 0 &&
        size_t(ws.rows - 1) * probabilityStride + ws.vocab <= UINT32_MAX) {
        auto *partials = reinterpret_cast<float2 *>(ws.bufferB);
        const cudaStream_t stream = cudaStreamPerThread;
        const int tiles = (ws.vocab - 1) / kProposalTile + 1;
        Q4ProposalPartialKernel<256, kProposalTile><<<dim3(tiles, ws.rows), 256, 0, stream>>>(
            input, ws.temperatures, partials, ws.vocab, tiles);
        const bool canFusedSample = tiles <= 256 && ws.seed != nullptr && (ws.vocab & 7) == 0 &&
            (probabilityStride & 7) == 0 &&
            ((uintptr_t(base) | uintptr_t(bias) | uintptr_t(proposalProbs)) & 15) == 0;
        if (canFusedSample) {
            Q4ProposalNormalizeSampleKernel<256, kProposalTile><<<dim3(tiles, ws.rows), 256, 0, stream>>>(
                input, ws.temperatures, partials, proposalProbs, ws.seed, offset, deviceToken,
                ws.vocab, tiles, probabilityStride);
            return cudaGetLastError() == cudaSuccess;
        }
        int *sampleRows = reinterpret_cast<int *>(partials + size_t(ws.rows) * tiles);
        Q4ProposalNormalizeKernel<256, kProposalTile><<<dim3(tiles, ws.rows), 256, 0, stream>>>(
            input, ws.temperatures, partials, proposalProbs, sampleRows, ws.vocab, tiles, probabilityStride);
        return cudaGetLastError() == cudaSuccess &&
            Q4MtpSampleProposal(ws, proposalProbs, sampleRows, deviceToken, offset);
    }
    ws.a = ws.bufferA;
    Q4BF16BiasTemperatureSoftmaxKernel<<<ws.rows, 1024, 0, cudaStreamPerThread>>>(
        input, ws.a, ws.temperatures, ws.vocab);
    if (cudaGetLastError() != cudaSuccess) return false;
    return Q4MtpRetainAndSample(ws, proposalProbs, deviceToken, offset, probabilityStride);
}

bool Q4CudaMtpSampleDraft(float *logits, float *proposalProbs,
                              const float *temperatures, const int *topKs,
                              const float *topPs, int *output, int batch, int vocabSize) {
    if (!logits || !proposalProbs || !temperatures || !topKs || !topPs ||
        !output || batch <= 0 || vocabSize <= 0) return false;
    Q4MtpSamplingWorkspace ws(batch, vocabSize);
    if (!ws.Prepare(logits, temperatures, topKs, topPs, batch, vocabSize)) return false;
    cudaStream_t stream = cudaStreamPerThread;
    // Persist exactly the probabilities used for sampling, before scratch reuse.
    cudaError_t state = cudaMemcpyAsync(proposalProbs, ws.a,
        (size_t)batch * vocabSize * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (state == cudaSuccess) {
        state = flashinfer::sampling::SamplingFromProb<float, int, 1>(
            proposalProbs, ws.output, ws.valid, nullptr, batch, vocabSize, true,
            nullptr, Q4MtpSamplingSeed(), nullptr, 0, stream);
    }
    if (state != cudaSuccess) return false;
    Q4CudaCopyFromDeviceToHost(output, ws.output, batch * sizeof(int));
    DeviceSync();
    return std::all_of(output, output + batch,
                       [vocabSize](int id) { return id >= 0 && id < vocabSize; });
}

namespace {
__global__ void PrepareMtpDeviceSampling(float *temperature, int *topK, float *topP,
        float t, int k, float p, int batch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch) { temperature[i] = t; topK[i] = k; topP[i] = p; }
}
__global__ void FinishMtpDeviceSampling(uint64_t *offset, const int *sample,
        int *output, int stride, int batch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) ++*offset;
    if (i < batch) output[size_t(i) * stride] = sample[i];
}

// The radix mask has already resolved the k-th tie by token ID. Carry
// only its surviving logits into nucleus sampling and clear the dense q.
__global__ void PackMtpCandidates(const float *masked, float *proposal, float *scores, int *ids,
        int *counts, int batch, int vocab, int stride, int k) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= vocab) return;
    for (int row = blockIdx.y; row < batch; row += gridDim.y) {
        float score = masked[size_t(row) * vocab + id];
        if (proposal) proposal[size_t(row) * stride + id] = 0.f;
        if (score != -INFINITY) {
            int slot = atomicAdd(counts + row, 1);
            if (slot < k) {
                ids[row * k + slot] = id;
                scores[row * k + slot] = score;
            }
        }
    }
}
__global__ void NormalizeMtpCandidates(float *scores, int *ids, const int *counts, float *prob, int k) {
    int i = threadIdx.x, row = blockIdx.x, off = row * k;
    bool valid = i < min(counts[row], k);
    int id[1] = {valid ? ids[off + i] : INT_MAX};
    float value[1] = {valid ? scores[off + i] : -INFINITY};
    using Sort = cub::BlockRadixSort<int, 64, 1, float>;
    using Reduce = cub::BlockReduce<float, 64>;
    __shared__ union { Sort::TempStorage sort; Reduce::TempStorage reduce; } temp;
    __shared__ float scalar;
    Sort(temp.sort).Sort(id, value);
    __syncthreads();
    float maximum = Reduce(temp.reduce).Reduce(value[0], MaxReduceOp{});
    if (!i) scalar = maximum;
    __syncthreads();
    float mass = valid ? expf(value[0] - scalar) : 0.f;
    __syncthreads();
    float sum = Reduce(temp.reduce).Sum(mass);
    if (!i) scalar = sum > 0.f ? 1.f / sum : 0.f;
    __syncthreads();
    if (i < k) {
        ids[off + i] = id[0];
        prob[off + i] = mass * scalar;
    }
}

// Retain the very same compact probabilities used by the draw for p/q verification.
__global__ void FinishCompactMtpSample(const int *ids, const float *probs, const int *samples, const bool *valid,
        float *proposal, int probabilityStride, int *tokens, int tokenStride, int k, uint64_t *offset) {
    const int row = blockIdx.x, i = threadIdx.x;
    ids += size_t(row) * k;
    if (i < k && ids[i] != INT_MAX) proposal[size_t(row) * probabilityStride + ids[i]] = probs[size_t(row) * k + i];
    if (!i) {
        tokens[size_t(row) * tokenStride] = valid[row] ? ids[samples[row]] : 0;
        if (!row) ++*offset;
    }
}

}

namespace fastq4 {
namespace {
__global__ void filterVerifyRows(const float *logits, const uint8_t *blocked, VerifyFilter filter,
        int vocab, float *out, float *temp, int *k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (i >= vocab) return;
    if (!i) {
        temp[row] = filter.temperature;
        k[row] = filter.k;
    }
    const int j = row * vocab + i;
    const float v = logits[j];
    out[j] = (blocked[i] & filter.mask[row]) || !isfinite(v) ? -INFINITY : v;
}
}

bool collectCandidates(const float *logits, const uint8_t *blocked, VerifyFilter filter,
        int rows, int vocab, float *scratch, void *radix, VerifyCandidates *device,
        VerifyCandidates *host) {
    if (rows < 1 || rows > VerifyCandidates::rows || vocab <= 0 || vocab > INT_MAX / rows ||
        filter.k < 1 || filter.k > VerifyCandidates::width || filter.k > vocab ||
        !std::isfinite(filter.temperature) || filter.temperature <= 0) return false;
    cudaStream_t stream = cudaStreamPerThread;
    dim3 grid((vocab - 1) / 256 + 1, rows);
    // Reuse the compact output arrays for parameters up to the pack step.
    filterVerifyRows<<<grid, 256, 0, stream>>>(logits, blocked, filter, vocab, scratch,
        device->scores[0], device->ids[0]);
    if (cudaGetLastError() != cudaSuccess ||
        !MaskTopKFirstLogits(scratch, scratch, device->scores[0], device->ids[0], rows, vocab,
            static_cast<flashinfer::sampling::RadixRowState *>(radix)) ||
        cudaMemsetAsync(device->count, 0, rows * sizeof(int), stream) != cudaSuccess) return false;
    PackMtpCandidates<<<grid, 256, 0, stream>>>(scratch, nullptr, device->scores[0], device->ids[0],
        device->count, rows, vocab, 0, VerifyCandidates::width);
    return cudaGetLastError() == cudaSuccess &&
        cudaMemcpyAsync(host, device, sizeof(*host), cudaMemcpyDeviceToHost, stream) == cudaSuccess;
}
}

static bool Q4CudaMtpSampleDraftBatchImpl(float *logits, float *proposalProbs,
        float temperature, int topK, float topP, int *output, int batch, int vocabSize,
        int probabilityStride, int tokenStride, q4core::Data &workspace, bool topKFirst) {
    if (!logits || !proposalProbs || !output || batch <= 0 || vocabSize <= 0 ||
        probabilityStride < vocabSize || tokenStride <= 0 ||
        uint64_t(batch) * vocabSize > INT_MAX ||
        !std::isfinite(temperature) || temperature <= 0 ||
        !std::isfinite(topP) || topP <= 0 || topP > 1) return false;
    const size_t row = Q4CudaAlignBytes(size_t(batch) * vocabSize * sizeof(float), 256);
    const size_t parameter = Q4CudaAlignBytes(size_t(batch) * sizeof(float), 256);
    const size_t random = 256; // One advancing counter; FlashInfer uses each row as a Philox subsequence.
    const size_t stateOffset = 2 * row + 5 * parameter + random;
    const size_t bytes = stateOffset + Q4CudaAlignBytes(size_t(batch) * sizeof(flashinfer::sampling::RadixRowState), 256);
    if (bytes > INT_MAX) return false;
    const int device = Q4CudaGetDevice();
    if (workspace.dataType != q4core::INT8 || workspace.dims != std::vector<int>{int(bytes)} ||
        workspace.dataDevice != q4core::CUDA || workspace.dataDeviceIds != std::vector<int>{device} || !workspace.cudaData) {
        if (Q4CudaGraphIsCapturing()) return false;
        workspace.dataType = q4core::INT8; workspace.UpdateUnitSize(); workspace.Resize({int(bytes)});
        workspace.ToDevice(q4core::CUDA, {device}, false); workspace.Allocate(false);
        uint64_t state[2] = {Q4MtpSamplingSeed(), 0};
        if (cudaMemcpy(static_cast<uint8_t *>(workspace.cudaData) + 2 * row + 5 * parameter,
                state, sizeof(state), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    auto *base = static_cast<uint8_t *>(workspace.cudaData);
    float *a = reinterpret_cast<float *>(base), *b = reinterpret_cast<float *>(base + row);
    auto *t = reinterpret_cast<float *>(base + 2 * row);
    auto *k = reinterpret_cast<int *>(base + 2 * row + parameter);
    auto *p = reinterpret_cast<float *>(base + 2 * row + 2 * parameter);
    auto *valid = reinterpret_cast<bool *>(base + 2 * row + 3 * parameter);
    auto *samples = reinterpret_cast<int *>(base + 2 * row + 4 * parameter);
    auto *seed = reinterpret_cast<uint64_t *>(base + 2 * row + 5 * parameter);
    auto *offset = seed + 1;
    auto *states = reinterpret_cast<flashinfer::sampling::RadixRowState *>(base + stateOffset);
    topK = topK <= 0 ? vocabSize : std::min(topK, vocabSize);
    cudaStream_t stream = cudaStreamPerThread;
    PrepareMtpDeviceSampling<<<(batch + 255) / 256, 256, 0, stream>>>(t, k, p, temperature, topK, topP, batch);
    // Select in scaled-logit space with the same lower-token-ID tie rule as
    // MaskTopKFirstLogits. The two dense scratch rows also hold the compact list.
    if (topKFirst && topK <= 64 && vocabSize >= 2 * topK) {
        if (!MaskTopKFirstLogits(logits, b, t, k, batch, vocabSize, states)) return false;
        auto *ids = reinterpret_cast<int *>(a + size_t(batch) * topK);
        auto status = cudaMemsetAsync(samples, 0, size_t(batch) * sizeof(int), stream);
        if (status != cudaSuccess) return false;
        PackMtpCandidates<<<dim3((vocabSize + 255) / 256, std::min(batch, 65535)), 256, 0, stream>>>(
            b, proposalProbs, a, ids, samples, batch, vocabSize, probabilityStride, topK);
        NormalizeMtpCandidates<<<batch, 64, 0, stream>>>(a, ids, samples, b, topK);
        if (topP < 1) {
            status = flashinfer::sampling::TopPRenormProb<float>(b, a, p, batch, 1.f, topK, stream);
            if (status != cudaSuccess) return false;
        }
        const auto compact = topP < 1 ? a : b;
        status = flashinfer::sampling::SamplingFromProb<float, int, 1>(
            compact, samples, valid, nullptr, batch, topK, true, seed, 0, offset, 0, stream);
        if (status != cudaSuccess) return false;
        FinishCompactMtpSample<<<batch, 64, 0, stream>>>(ids, compact, samples, valid, proposalProbs,
            probabilityStride, output, tokenStride, topK, offset);
        return cudaGetLastError() == cudaSuccess;
    }
    if (topKFirst && topK < vocabSize) {
        if (!MaskTopKFirstLogits(logits, b, t, k, batch, vocabSize, states)) return false;
        Q4TemperatureSoftmaxKernel<1024><<<batch, 1024, 0, stream>>>(b, a, nullptr, vocabSize);
    } else {
        Q4TemperatureSoftmaxKernel<1024><<<batch, 1024, 0, stream>>>(logits, a, t, vocabSize);
    }
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess && topP < 1) {
        status = flashinfer::sampling::TopPRenormProb<float>(a, b, p, batch, 1.0f, vocabSize, stream);
        std::swap(a, b);
    }
    if (status == cudaSuccess && !topKFirst && topK < vocabSize) {
        status = cudaMemsetAsync(states, 0, size_t(batch) * sizeof(*states), stream);
        if (status == cudaSuccess) {
            status = flashinfer::sampling::RadixTopKRenormProbMultiCTA<float, int>(
                a, b, k, batch, 0, vocabSize, states, stream);
            std::swap(a, b);
        }
    }
    // Save the exact filtered q in each request's row-major chain storage.
    // Sampling consumes the same contiguous values before scratch is reused.
    if (status == cudaSuccess) status = cudaMemcpy2DAsync(proposalProbs,
        size_t(probabilityStride) * sizeof(float), a, size_t(vocabSize) * sizeof(float),
        size_t(vocabSize) * sizeof(float), batch, cudaMemcpyDeviceToDevice, stream);
    if (status == cudaSuccess) status = flashinfer::sampling::SamplingFromProb<float, int, 1>(
        a, samples, valid, nullptr, batch, vocabSize, true, seed, 0, offset, 0, stream);
    if (status != cudaSuccess) return false;
    FinishMtpDeviceSampling<<<(batch + 255) / 256, 256, 0, stream>>>(offset, samples, output, tokenStride, batch);
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaMtpSampleDraftBatchDevice(float *logits, float *proposalProbs,
        float temperature, int topK, float topP, int *output, int batch, int vocabSize,
        int probabilityStride, int tokenStride, q4core::Data &workspace) {
    return Q4CudaMtpSampleDraftBatchImpl(logits, proposalProbs, temperature, topK, topP, output,
        batch, vocabSize, probabilityStride, tokenStride, workspace, false);
}

bool Q4CudaMtpSampleDraftDeviceTopKFirst(float *logits, float *proposalProbs, float temperature,
        int topK, float topP, int *output, int vocabSize, q4core::Data &workspace) {
    return Q4CudaMtpSampleDraftBatchImpl(logits, proposalProbs, temperature, topK, topP, output,
        1, vocabSize, vocabSize, 1, workspace, true);
}

bool Q4CudaMtpSampleDraftDevice(float *logits, float *proposalProbs,
        float temperature, int topK, float topP, int *output, int vocabSize,
        q4core::Data &workspace) {
    return Q4CudaMtpSampleDraftBatchDevice(logits, proposalProbs, temperature, topK, topP,
                                              output, 1, vocabSize, vocabSize, 1, workspace);
}

namespace {
struct MtpRelayReadback {
    int *tokens = nullptr;
    size_t capacity = 0;
    bool Reserve(size_t count) {
        if (count <= capacity) return true;
        auto *next = static_cast<int *>(Q4CudaTryHostMalloc(count * sizeof(int)));
        if (!next) return false;
        if (tokens) Q4CudaHostFreeSafe(tokens);
        tokens = next;
        capacity = count;
        return true;
    }
    ~MtpRelayReadback() { if (tokens) Q4CudaHostFreeSafe(tokens); }
};

struct MtpRelayTicket {
    std::unique_ptr<Q4MtpSamplingWorkspace> workspace;
    MtpRelayReadback hostIds, result;
    cudaEvent_t released = nullptr;
    int batch = 0, drafts = 0, vocab = 0;
    bool pending = false, issued = false;

    ~MtpRelayTicket() {
        if (issued) cudaEventSynchronize(released);
        if (released) cudaEventDestroy(released);
    }
    bool Prepare(int rows, int vocabulary) {
        if (pending) return false;
        if (!released && cudaEventCreateWithFlags(&released, cudaEventDisableTiming) != cudaSuccess) return false;
        if (!workspace || workspace->capacity < rows || workspace->vocab != vocabulary) {
            if (issued && cudaEventSynchronize(released) != cudaSuccess) return false;
            workspace.reset();
            workspace.reset(new Q4MtpSamplingWorkspace(rows, vocabulary, false, true));
            if (!workspace->scratch) { workspace.reset(); return false; }
        } else if (issued && cudaStreamWaitEvent(cudaStreamPerThread, released, 0) != cudaSuccess) return false;
        workspace->rows = rows;
        // The compact host snapshot and the residual repair kernel expect
        // the prefix counts immediately after this round's live output.
        workspace->emitted = workspace->output + rows;
        return workspace->ReserveParameterUpload() && hostIds.Reserve(rows) && result.Reserve(size_t(rows) * 2);
    }
};
}
namespace {
__device__ __forceinline__ float Q4ChainBlockInclusiveSum256(float val, float *warpTotals, float &blockTotal) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    if (lane == 31) warpTotals[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? warpTotals[lane] : 0.f;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const float n = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += n;
        }
        if (lane < 8) warpTotals[lane] = w;
    }
    __syncthreads();
    blockTotal = warpTotals[7];
    const float prefix = val + (warp > 0 ? warpTotals[warp - 1] : 0.f);
    // All warps must finish reading before the next chunk reuses this scratch.
    __syncthreads();
    return prefix;
}

__device__ __forceinline__ float Q4ChainBlockSum256(float val, float *warpTotals) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
    if (lane == 0) warpTotals[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? warpTotals[lane] : 0.f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w += __shfl_down_sync(0xffffffffu, w, off);
        if (lane == 0) warpTotals[0] = w;
    }
    __syncthreads();
    return warpTotals[0];
}

__device__ __forceinline__ int Q4ChainBlockMaxInt256(int val, int *warpMax) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val = max(val, __shfl_down_sync(0xffffffffu, val, off));
    if (lane == 0) warpMax[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < 8) ? warpMax[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = max(w, __shfl_down_sync(0xffffffffu, w, off));
        if (lane == 0) warpMax[0] = w;
    }
    __syncthreads();
    return warpMax[0];
}

// Multi-CTA tiled speculative rejection sampling (Pass 1):
// Grid = (tiles, batch), Block = 256, Tile = 4096 floats.
// Exact Philox curand sequence and top_p_cuts/lazy_fallback semantics matching
// flashinfer::sampling::ChainSpeculativeSampling.
__global__ void Q4ChainSpecPartialKernel(
        const float * __restrict__ draft_probs,
        const int * __restrict__ draft_token_ids,
        const float * __restrict__ target_probs,
        int * __restrict__ output_token_ids,
        int * __restrict__ output_accepted,
        int * __restrict__ output_emitted,
        float2 * __restrict__ partials,
        int batch, uint32_t num_spec, int vocab, int tiles,
        uint64_t seed,
        const float * __restrict__ lazy_fallback,
        const float2 * __restrict__ top_p_cuts) {
    const int row_idx = blockIdx.y;
    const int tile = blockIdx.x;
    const int tx = threadIdx.x;
    __shared__ uint32_t s_pos;
    __shared__ float s_warp[8];
    __shared__ int s_iwarp[8];

    if (tx == 0) {
        curandStatePhilox4_32_10_t rng;
        curand_init(seed, row_idx, 0, &rng);
        auto accept_draft = [&](uint32_t i, int draft_id) {
            const size_t target_row = size_t(row_idx) * (num_spec + 1) + i;
            float target;
            if (top_p_cuts) {
                const float2 cut = top_p_cuts[target_row];
                if (cut.x > 0.f && isfinite(cut.x)) {
                    const float raw = target_probs[target_row * vocab + draft_id];
                    target = raw >= cut.x ? (cut.y == 0.f ? 1.f : raw * cut.y) : 0.f;
                } else {
                    const float *src = lazy_fallback ? lazy_fallback : target_probs;
                    target = src[target_row * vocab + draft_id];
                }
            } else {
                target = target_probs[target_row * vocab + draft_id];
            }
            const float proposal = draft_probs[(size_t(row_idx) * num_spec + i) * vocab + draft_id];
            const float u = curand_uniform(&rng);
            return target > 0.f && (target >= proposal || (target == 1.f && isfinite(proposal)) ||
                                    u * proposal < target);
        };
        uint32_t pos = num_spec;
        for (uint32_t i = 0; i < num_spec; ++i) {
            const int draft_id = draft_token_ids[row_idx * num_spec + i];
            if (accept_draft(i, draft_id)) {
                if (tile == 0) output_token_ids[row_idx * (num_spec + 1) + i] = draft_id;
            } else {
                pos = i;
                break;
            }
        }
        uint32_t accepted = pos;
        for (uint32_t i = pos; i < num_spec; ++i) {
            const int draft_id = draft_token_ids[row_idx * num_spec + i];
            if (accept_draft(i, draft_id)) ++accepted;
        }
        const float u_rand = curand_uniform(&rng);
        s_pos = pos;
        if (tile == 0) {
            output_accepted[row_idx] = int(accepted);
            output_emitted[row_idx] = int(pos);
            for (uint32_t i = pos + 1; i <= num_spec; ++i)
                output_token_ids[row_idx * (num_spec + 1) + i] = -1;
            partials[size_t(batch) * tiles + row_idx] = make_float2(u_rand, __uint_as_float(pos));
        }
    }
    __syncthreads();

    const uint32_t pos = s_pos;
    const size_t pos_row = size_t(row_idx) * (num_spec + 1) + pos;
    const float2 pos_cut = top_p_cuts ? top_p_cuts[pos_row] : make_float2(0.f, 0.f);
    const bool apply_cut = top_p_cuts && pos_cut.x > 0.f && isfinite(pos_cut.x);
    const float *q_row = (!apply_cut && top_p_cuts && lazy_fallback)
        ? (lazy_fallback + pos_row * vocab) : (target_probs + pos_row * vocab);
    const float *p_row = draft_probs + (size_t(row_idx) * num_spec + pos) * vocab;
    const int base = tile * 4096;

    float tsum = 0.f;
    int tlast = -1;
    if (((uintptr_t(q_row) | uintptr_t(p_row)) & 15) == 0 && (vocab & 3) == 0) {
        const float4 *qv4 = reinterpret_cast<const float4 *>(q_row);
        const float4 *pv4 = reinterpret_cast<const float4 *>(p_row);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = base + (it * 256 + tx) * 4;
            if (idx < vocab) {
                const float4 qf = qv4[idx >> 2];
                const float4 pf = (pos != num_spec) ? pv4[idx >> 2] : make_float4(0.f, 0.f, 0.f, 0.f);
                const float qa[4] = {qf.x, qf.y, qf.z, qf.w};
                const float pa[4] = {pf.x, pf.y, pf.z, pf.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float qv = qa[j];
                    if (apply_cut) qv = qv >= pos_cut.x ? (pos_cut.y == 0.f ? 1.f : qv * pos_cut.y) : 0.f;
                    const float r = fmaxf(qv - pa[j], 0.f);
                    tsum += r;
                    if (r > 0.f) tlast = idx + j;
                }
            }
        }
    } else {
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int idx = base + it * 256 + tx;
            if (idx < vocab) {
                float qv = q_row[idx];
                if (apply_cut) qv = qv >= pos_cut.x ? (pos_cut.y == 0.f ? 1.f : qv * pos_cut.y) : 0.f;
                const float pv = (pos != num_spec) ? p_row[idx] : 0.f;
                const float r = fmaxf(qv - pv, 0.f);
                tsum += r;
                if (r > 0.f) tlast = idx;
            }
        }
    }
    const float blockSum = Q4ChainBlockSum256(tsum, s_warp);
    const int blockLast = Q4ChainBlockMaxInt256(tlast, s_iwarp);
    if (tx == 0) {
        partials[size_t(row_idx) * tiles + tile] = make_float2(blockSum, __int_as_float(blockLast));
    }
}

// Multi-CTA tiled speculative rejection sampling (Pass 2):
// Grid = batch, Block = 256. Scans only the single winning 4096-element tile.
__global__ void Q4ChainSpecSampleKernel(
        const float * __restrict__ draft_probs,
        const float * __restrict__ target_probs,
        int * __restrict__ output_token_ids,
        const float2 * __restrict__ partials,
        int batch, uint32_t num_spec, int vocab, int tiles,
        const float * __restrict__ lazy_fallback,
        const float2 * __restrict__ top_p_cuts) {
    const int row_idx = blockIdx.x;
    const int tx = threadIdx.x;
    __shared__ float s_warp[8];
    __shared__ int s_iwarp[8];
    __shared__ int s_winTile;
    __shared__ float s_prefixBefore;
    __shared__ int s_winLast;
    __shared__ int s_sampled;

    const float2 meta = partials[size_t(batch) * tiles + row_idx];
    const float u_rand = meta.x;
    const uint32_t pos = __float_as_uint(meta.y);

    const float2 st = (tx < tiles) ? partials[size_t(row_idx) * tiles + tx] : make_float2(0.f, __int_as_float(-1));
    const float tsum = st.x;
    const int tlast = __float_as_int(st.y);

    float totalSum = 0.f;
    const float tilePrefEnd = Q4ChainBlockInclusiveSum256(tsum, s_warp, totalSum);
    const int gLast = Q4ChainBlockMaxInt256(tlast, s_iwarp);
    const float u = u_rand * totalSum;

    if (tx == 0) {
        s_winTile = tiles;
        s_prefixBefore = 0.f;
        s_winLast = gLast;
        s_sampled = vocab;
    }
    __syncthreads();

    if (tx < tiles && tsum > 0.f && tilePrefEnd > u) {
        atomicMin(&s_winTile, tx);
    }
    __syncthreads();

    const int winTile = s_winTile;
    if (winTile >= tiles) {
        if (tx == 0) output_token_ids[row_idx * (num_spec + 1) + pos] = gLast;
        return;
    }
    if (tx == winTile) {
        s_prefixBefore = tilePrefEnd - tsum;
        s_winLast = tlast;
    }
    __syncthreads();

    const size_t pos_row = size_t(row_idx) * (num_spec + 1) + pos;
    const float2 pos_cut = top_p_cuts ? top_p_cuts[pos_row] : make_float2(0.f, 0.f);
    const bool apply_cut = top_p_cuts && pos_cut.x > 0.f && isfinite(pos_cut.x);
    const float *q_row = (!apply_cut && top_p_cuts && lazy_fallback)
        ? (lazy_fallback + pos_row * vocab) : (target_probs + pos_row * vocab);
    const float *p_row = draft_probs + (size_t(row_idx) * num_spec + pos) * vocab;
    const bool vecAligned = ((uintptr_t(q_row) | uintptr_t(p_row)) & 15) == 0 && (vocab & 3) == 0;
    const int base = winTile * 4096;

    float running = s_prefixBefore;
    for (int c = 0; c < 4; ++c) {
        const int idx = base + c * 1024 + tx * 4;
        float r[4] = {0.f, 0.f, 0.f, 0.f};
        if (idx < vocab) {
            if (vecAligned) {
                const float4 qf = reinterpret_cast<const float4 *>(q_row)[idx >> 2];
                const float4 pf = (pos != num_spec) ? reinterpret_cast<const float4 *>(p_row)[idx >> 2] : make_float4(0.f, 0.f, 0.f, 0.f);
                const float qa[4] = {qf.x, qf.y, qf.z, qf.w};
                const float pa[4] = {pf.x, pf.y, pf.z, pf.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float qv = qa[j];
                    if (apply_cut) qv = qv >= pos_cut.x ? (pos_cut.y == 0.f ? 1.f : qv * pos_cut.y) : 0.f;
                    r[j] = fmaxf(qv - pa[j], 0.f);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (idx + j < vocab) {
                        float qv = q_row[idx + j];
                        if (apply_cut) qv = qv >= pos_cut.x ? (pos_cut.y == 0.f ? 1.f : qv * pos_cut.y) : 0.f;
                        const float pv = (pos != num_spec) ? p_row[idx + j] : 0.f;
                        r[j] = fmaxf(qv - pv, 0.f);
                    }
                }
            }
        }
        const float s4 = r[0] + r[1] + r[2] + r[3];
        float chunkTotal = 0.f;
        const float prefEnd = Q4ChainBlockInclusiveSum256(s4, s_warp, chunkTotal);
        if (running + chunkTotal > u) {
            if (s4 > 0.f && running + prefEnd > u) {
                float acc = running + (prefEnd - s4);
                int pick = vocab;
                int lastPos = vocab;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc += r[j];
                    if (r[j] > 0.f) {
                        lastPos = idx + j;
                        if (acc > u && pick == vocab) pick = idx + j;
                    }
                }
                if (pick == vocab) pick = lastPos;
                if (pick < vocab) atomicMin(&s_sampled, pick);
            }
            __syncthreads();
            if (s_sampled < vocab) break;
        }
        running += chunkTotal;
    }
    __syncthreads();
    if (tx == 0) {
        output_token_ids[row_idx * (num_spec + 1) + pos] = (s_sampled < vocab) ? s_sampled : s_winLast;
    }
}
} // namespace

// The small sampler has a different completion contract. SM103 can run the
// full chain even for one request when a consumer needs its device result.
static bool UseSmallMtpRejection(int batch, int drafts, int vocab, bool needsDeviceResult) {
    return Q4MtpUsesSmallRejection(batch, drafts, vocab) &&
           (!needsDeviceResult || Q4CudaRuntimeArch() != 103);
}

static bool Q4CudaMtpRejectionSamplingImpl(float *logits, float *proposalProbs,
                                    const float *temperatures, const int *topKs,
                                    const float *topPs, const int *draftTokenIds,
                                    int *output, int *acceptedDraftTokens,
                                    int batch, int draftTokens, int vocabSize, bool topKFirst,
                                    Q4MtpAcceptedCallback callback = nullptr, void *context = nullptr,
                                    void (*smallConsumer)(const int *, void *) = nullptr, bool deviceIds = false,
                                    Q4MtpRelayCallback relay = nullptr, unsigned char *recovered = nullptr,
                                    MtpRelayTicket *deferred = nullptr, const int *caps = nullptr,
                                    bool bf16Logits = false, const int *targetSlots = nullptr,
                                    bool compactBf16Stride = false) {
    auto failed = [&](const char *stage, int row = -1, int value = -1) {
        if (relay) fprintf(stderr, "[DSpark] verification failed at %s: batch=%d drafts=%d row=%d value=%d cuda=%s\n",
            stage, batch, draftTokens, row, value, cudaGetErrorString(cudaPeekAtLastError()));
        return false;
    };
    if (!logits || !proposalProbs || !temperatures || !topKs || !topPs ||
        !draftTokenIds || (!deferred && (!output || !acceptedDraftTokens)) || batch <= 0 ||
        draftTokens <= 0 || vocabSize <= 0) return failed("arguments");
    const int rows = batch * (draftTokens + 1);
    if (!deviceIds) {
        for (int i = 0; i < batch * draftTokens; ++i)
            if (draftTokenIds[i] < 0 || draftTokenIds[i] >= vocabSize) return failed("proposal id", i / draftTokens, draftTokenIds[i]);
    }
    std::optional<Q4MtpSamplingWorkspace> temporary;
    if (!deferred) temporary.emplace(rows, vocabSize);
    auto &ws = deferred ? *deferred->workspace : *temporary;
    ws.topKFirst = topKFirst;
    const bool useSingletonRelay = relay && !deviceIds && batch == 1 &&
        Q4MtpUsesSmallRejection(batch, draftTokens, vocabSize);
    ws.lazyTopP = !deviceIds;
    if (!ws.Prepare(logits, temperatures, topKs, topPs, rows, vocabSize, bf16Logits, targetSlots, draftTokens + 1, compactBf16Stride)) return failed("normalize");
    if (!relay && UseSmallMtpRejection(batch, draftTokens, vocabSize, relay || callback)) {
        if (deviceIds)
            return Q4CudaMtpRejectionFromProbabilities(ws.a, proposalProbs,
                draftTokenIds, output, acceptedDraftTokens, batch, draftTokens, vocabSize);
        return Q4CudaMtpRejectionFromHostProbabilities(ws.a, proposalProbs,
            draftTokenIds, output, acceptedDraftTokens, batch, draftTokens, vocabSize, smallConsumer, context,
            ws.usedLazyTopP ? ws.lazyFallback : nullptr, ws.usedLazyTopP ? ws.topPCuts : nullptr);
    }
    cudaStream_t stream = cudaStreamPerThread;
    int *ids = deviceIds ? const_cast<int *>(draftTokenIds) : ws.draftIds;
    uint64_t seed = 0;
    if (!useSingletonRelay) {
        if (deferred) {
            std::copy_n(draftTokenIds, size_t(batch) * draftTokens, deferred->hostIds.tokens);
            if (cudaMemcpyAsync(ws.draftIds, deferred->hostIds.tokens, size_t(batch) * draftTokens * sizeof(int),
                    cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess) return false;
        } else if (!deviceIds) {
            const size_t idBytes = size_t(batch) * draftTokens * sizeof(int);
            Q4CudaCopyMtpHostInput(ws.draftIds, draftTokenIds, idBytes);
        }
        seed = Q4MtpSamplingSeed();
        cudaError_t state = cudaSuccess;
        const float *lazyFallbackPtr = ws.usedLazyTopP ? ws.lazyFallback : nullptr;
        const float2 *topPCutsPtr = ws.usedLazyTopP ? ws.topPCuts : nullptr;
        const int chainTiles = (vocabSize + 4095) / 4096;
        if (ws.softmaxTiles >= chainTiles && chainTiles > 0 && chainTiles <= 256 && ws.softmaxPartials &&
            batch > 0 && draftTokens > 0 && vocabSize >= 4096 && Q4CudaRuntimeArch() == 103) {
            Q4ChainSpecPartialKernel<<<dim3(chainTiles, batch), 256, 0, stream>>>(
                proposalProbs, ids, ws.a, ws.output, ws.accepted, ws.emitted,
                ws.softmaxPartials, batch, (uint32_t)draftTokens, vocabSize, chainTiles,
                seed, lazyFallbackPtr, topPCutsPtr);
            Q4ChainSpecSampleKernel<<<dim3(batch), 256, 0, stream>>>(
                proposalProbs, ws.a, ws.output, ws.softmaxPartials,
                batch, (uint32_t)draftTokens, vocabSize, chainTiles,
                lazyFallbackPtr, topPCutsPtr);
            state = cudaGetLastError();
        } else {
            state = cudaMemsetAsync(ws.accepted, 0, batch * sizeof(int), stream);
            if (state == cudaSuccess)
                state = cudaMemsetAsync(ws.emitted, 0, batch * sizeof(int), stream);
            if (state == cudaSuccess) {
                state = flashinfer::sampling::ChainSpeculativeSampling<float, int, 1>(
                    proposalProbs, ids, ws.a, ws.output, ws.accepted, ws.emitted,
                    batch, draftTokens, vocabSize, true, nullptr, seed,
                    nullptr, 0, stream, lazyFallbackPtr, topPCutsPtr);
            }
        }
        if (state != cudaSuccess) return failed("chain sampling", -1, state);
    }
    // emitted counts the accepted prefix; accepted also counts later positions
    // after the first rejection and must never be used as the commit length.
    if (relay) {
        static thread_local MtpRelayReadback inbox;
        const size_t count = size_t(rows) + batch;
        auto &host = deferred ? deferred->result : inbox;
        if (caps) {
            if (std::any_of(caps, caps + batch, [=](int n) { return n < 0 || n > draftTokens; }) ||
                !Q4CudaUploadHostSnapshot(ws.accepted, caps, size_t(batch) * sizeof(int)))
                return failed("publish output budgets");
        }
        if (!host.Reserve(count)) return failed("reserve relay output");
        if (useSingletonRelay) {
            if (!Q4CudaMtpSingletonRelay(ws.a, proposalProbs, draftTokenIds,
                    ws.output, draftTokens, vocabSize, ws.usedLazyTopP ? ws.lazyFallback : nullptr,
                    ws.usedLazyTopP ? ws.topPCuts : nullptr, caps ? ws.accepted : nullptr))
                return failed("singleton relay");
        } else if (!Q4CudaMtpFinalizeRelayRows(ws.a, proposalProbs, ids, ws.output, batch,
                       draftTokens, vocabSize, seed, caps ? ws.accepted : nullptr,
                       ws.usedLazyTopP ? ws.lazyFallback : nullptr, ws.usedLazyTopP ? ws.topPCuts : nullptr)) {
            return failed("finalize output");
        }
        // Snapshot accepted output before the next backbone borrows graph scratch.
        // The producer stream's last read also fences reuse of the sampler workspace.
        if (cudaMemcpyAsync(host.tokens, ws.output, count * sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            return failed("submit result copy");
        relay(context, ws.emitted, ws.output);
        if (deferred) {
            if (cudaEventRecord(deferred->released, stream) != cudaSuccess) return false;
            deferred->pending = deferred->issued = true;
            return true;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return failed("collect output");
        std::copy_n(inbox.tokens, rows, output);
        std::copy_n(inbox.tokens + rows, batch, acceptedDraftTokens);
    } else {
        if (callback) callback(context, ws.emitted);
        std::vector<int> result(rows + batch);
        Q4CudaCopyFromDeviceToHost(result.data(), ws.output, result.size() * sizeof(int));
        DeviceSync();
        std::copy_n(result.data(), rows, output);
        std::copy_n(result.data() + rows, batch, acceptedDraftTokens);
    }
    for (int b = 0; b < batch; ++b) {
        int n = acceptedDraftTokens[b];
        if (n < 0 || n > draftTokens) return failed("accepted prefix", b, n);
        int &next = output[b * (draftTokens + 1) + n];
        if (recovered) recovered[b] = next == -1;
        if (!relay && next == -1 && n < draftTokens &&
            !Q4CudaMtpRecoverRoundedResidual(ws.a, proposalProbs, ids, ws.output, next,
                b, n, draftTokens, vocabSize, seed, nullptr,
                ws.usedLazyTopP ? ws.lazyFallback : nullptr, ws.usedLazyTopP ? ws.topPCuts : nullptr)) return failed("rounded residual", b, n);
        for (int i = 0; i <= n; ++i)
            if (output[b * (draftTokens + 1) + i] < 0 ||
                output[b * (draftTokens + 1) + i] >= vocabSize) return failed("output token", b, output[b * (draftTokens + 1) + i]);
    }
    return true;
}

bool Q4CudaMtpRejectionSamplingTopKFirstDeviceIds(float *logits, float *proposalProbs,
        const float *temperatures, const int *topKs, const float *topPs, const int *deviceTokens,
        int *output, int *accepted, int batch, int drafts, int vocab) {
    return Q4CudaMtpRejectionSamplingImpl(logits, proposalProbs, temperatures, topKs, topPs,
        deviceTokens, output, accepted, batch, drafts, vocab, true, nullptr, nullptr, nullptr, true);
}

bool Q4CudaMtpRejectionWithRelay(float *logits, float *proposalProbs,
        const float *temperatures, const int *topKs, const float *topPs, const int *draftTokenIds,
        int *output, int *accepted, int batch, int drafts, int vocab, Q4MtpRelayCallback enqueue,
        void *context, unsigned char *recovered, const int *caps, bool bf16Logits, const int *targetSlots,
        bool compactBf16Stride) {
    if (!enqueue) return false;
    return Q4CudaMtpRejectionSamplingImpl(logits, proposalProbs, temperatures, topKs, topPs,
        draftTokenIds, output, accepted, batch, drafts, vocab, true, nullptr, context, nullptr, false, enqueue, recovered, nullptr, caps, bf16Logits, targetSlots, compactBf16Stride);
}

bool Q4CudaMtpReserveRelay(void *&ticket, int batch, int drafts, int vocab) {
    if (batch <= 0 || drafts < 1 || drafts >= INT_MAX || batch > INT_MAX / (drafts + 1) || vocab < 1)
        return false;
    if (!ticket) ticket = new MtpRelayTicket;
    auto &state = *static_cast<MtpRelayTicket *>(ticket);
    const int width = drafts + 1;
    if (state.workspace && state.workspace->capacity >= batch * width && state.workspace->vocab == vocab)
        return !state.pending;
    // Avoid reallocating the two full-vocabulary arrays at every admission.
    const int aligned = batch <= (INT_MAX / width) - 7 ? (batch + 7) / 8 * 8 : batch;
    if (state.Prepare(aligned * width, vocab)) return true;
    return aligned != batch && state.Prepare(batch * width, vocab);
}

bool Q4CudaMtpSubmitRelay(void *&ticket, float *logits, float *proposal,
        const float *temperatures, const int *topKs, const float *topPs, const int *ids,
        int batch, int drafts, int vocab, Q4MtpRelayCallback enqueue, void *context, const int *caps,
        bool bf16Logits, const int *targetSlots, bool compactBf16Stride) {
    if (!enqueue || batch <= 0 || drafts < 1 || drafts >= INT_MAX || batch > INT_MAX / (drafts + 1) ||
        vocab < 1) return false;
    if (!ticket) ticket = new MtpRelayTicket;
    auto &state = *static_cast<MtpRelayTicket *>(ticket);
    if (!state.Prepare(batch * (drafts + 1), vocab)) return false;
    state.batch = batch; state.drafts = drafts; state.vocab = vocab;
    try {
        if (Q4CudaMtpRejectionSamplingImpl(logits, proposal, temperatures, topKs, topPs, ids,
            nullptr, nullptr, batch, drafts, vocab, true, nullptr, context, nullptr, false, enqueue, nullptr, &state, caps, bf16Logits, targetSlots, compactBf16Stride))
            return true;
    } catch (...) {
        cudaStreamSynchronize(cudaStreamPerThread);
        throw;
    }
    cudaStreamSynchronize(cudaStreamPerThread);
    return false;
}

bool Q4CudaMtpResolveRelay(void *ticket, int *output, int *accepted) {
    auto *state = static_cast<MtpRelayTicket *>(ticket);
    if (!state || !state->pending || !output || !accepted) {
        fprintf(stderr, "[DSpark] Missing pending owner acceptance result.\n");
        return false;
    }
    const auto status = cudaEventSynchronize(state->released);
    if (status != cudaSuccess) {
        fprintf(stderr, "[DSpark] Owner result event failed: %s\n", cudaGetErrorString(status));
        return false;
    }
    state->pending = false;
    const int width = state->drafts + 1, rows = state->batch * width;
    const int *tokens = state->result.tokens;
    for (int b = 0; b < state->batch; ++b) {
        const int prefix = tokens[rows + b];
        if (prefix < 0 || prefix >= width) {
            fprintf(stderr, "[DSpark] Invalid owner prefix: batch=%d row=%d prefix=%d width=%d\n",
                    state->batch, b, prefix, width);
            return false;
        }
        for (int i = 0; i <= prefix; ++i) {
            const int token = tokens[b * width + i];
            if (token >= 0 && token < state->vocab) continue;
            fprintf(stderr, "[DSpark] Invalid owner result: batch=%d row=%d step=%d prefix=%d token=%d vocab=%d\n",
                    state->batch, b, i, prefix, token, state->vocab);
            return false;
        }
    }
    std::copy_n(tokens, rows, output);
    std::copy_n(tokens + rows, state->batch, accepted);
    return true;
}
void Q4CudaMtpDestroyRelay(void *ticket) { delete static_cast<MtpRelayTicket *>(ticket); }
void Q4CudaMtpDiscardRelay(void *ticket) {
    auto *state = static_cast<MtpRelayTicket *>(ticket);
    if (state && state->pending) {
        cudaEventSynchronize(state->released);
        state->pending = false;
    }
}

bool Q4CudaMtpRejectionWithAccepted(float *logits, float *proposalProbs,
        const float *temperatures, const int *topKs, const float *topPs, const int *draftTokenIds,
        int *output, int *acceptedDraftTokens, int batch, int draftTokens, int vocabSize,
        Q4MtpAcceptedCallback callback, void *context) {
    if (!callback || UseSmallMtpRejection(batch, draftTokens, vocabSize, true)) return false;
    return Q4CudaMtpRejectionSamplingImpl(logits, proposalProbs, temperatures, topKs, topPs,
        draftTokenIds, output, acceptedDraftTokens, batch, draftTokens, vocabSize, true, callback, context);
}

bool Q4CudaMtpRejectionSamplingWithConsumer(float *logits, float *proposalProbs,
        const float *temperatures, const int *topKs, const float *topPs, const int *draftTokenIds,
        int *output, int *acceptedDraftTokens, int batch, int draftTokens, int vocabSize,
        void (*enqueue)(const int *, void *), void *context) {
    return Q4CudaMtpRejectionSamplingImpl(logits, proposalProbs, temperatures, topKs, topPs,
        draftTokenIds, output, acceptedDraftTokens, batch, draftTokens, vocabSize, false, nullptr, context, enqueue);
}

bool Q4CudaMtpRejectionSampling(float *logits, float *proposalProbs,
                                    const float *temperatures, const int *topKs,
                                    const float *topPs, const int *draftTokenIds,
                                    int *output, int *acceptedDraftTokens,
                                    int batch, int draftTokens, int vocabSize) {
    return Q4CudaMtpRejectionSamplingImpl(logits, proposalProbs, temperatures, topKs, topPs,
        draftTokenIds, output, acceptedDraftTokens, batch, draftTokens, vocabSize, false);
}

bool Q4CudaMtpRejectionSamplingTopKFirst(float *logits, float *proposalProbs,
                                    const float *temperatures, const int *topKs,
                                    const float *topPs, const int *draftTokenIds,
                                    int *output, int *acceptedDraftTokens,
                                    int batch, int draftTokens, int vocabSize) {
    return Q4CudaMtpRejectionSamplingImpl(logits, proposalProbs, temperatures, topKs, topPs,
        draftTokenIds, output, acceptedDraftTokens, batch, draftTokens, vocabSize, true);
}

void *Q4CudaMtpCreateTargetDistribution(int rows, int vocab) {
    return Q4CudaMtpCreateGraphDistribution(rows, vocab, nullptr);
}
void *Q4CudaMtpCreateGraphDistribution(int rows, int vocab, void *reuse, int maxRows) {
    if (rows <= 0 || vocab <= 0) return nullptr;
    auto *ws = new Q4MtpSamplingWorkspace(rows, vocab, false, true,
                                               static_cast<Q4MtpSamplingWorkspace *>(reuse), maxRows);
    if (!ws->scratch) { delete ws; return nullptr; }
    return ws;
}
void Q4CudaMtpDestroyTargetDistribution(void *distribution) {
    delete static_cast<Q4MtpSamplingWorkspace *>(distribution);
}
bool Q4CudaMtpPrepareTargetDistribution(void *distribution,
        const float *temperatures, const int *topKs, const float *topPs, bool *changed) {
    if (!distribution || !temperatures || !topKs || !topPs || !changed) return false;
    auto &ws = *static_cast<Q4MtpSamplingWorkspace *>(distribution);
    const auto previous = ws.parameterVersion;
    if (!ws.UploadParameters(temperatures, topKs, topPs, ws.rows, ws.vocab)) return false;
    *changed = previous != ws.parameterVersion;
    return true;
}
bool Q4CudaMtpNormalizeTargetDistribution(void *distribution,
        float *logits, float **probabilities) {
    if (!distribution || !logits || !probabilities) return false;
    auto &ws = *static_cast<Q4MtpSamplingWorkspace *>(distribution);
    if (!ws.Normalize(logits, ws.rows, ws.vocab)) return false;
    *probabilities = ws.a;
    return true;
}

bool Q4CudaMtpRejectionSamplingLogits(float *logits,
        const float *proposalLogits, const float *proposalLogsumexp,
        const int *deviceDraftTokens, const float *temperatures,
        const int *topKs, const float *topPs, int *output, int *accepted,
        int batch, int drafts, int vocab) {
    if (!logits || !proposalLogits || !proposalLogsumexp || !deviceDraftTokens ||
        !temperatures || !topKs || !topPs || !output || !accepted ||
        batch <= 0 || drafts <= 0 || drafts > 8 || vocab <= 0) return false;
    const int rows = batch * (drafts + 1);
    Q4MtpSamplingWorkspace ws(rows, vocab);
    if (!ws.Prepare(logits, temperatures, topKs, topPs, rows, vocab)) return false;
    return Q4CudaMtpRejectionFromProbs(ws.a, proposalLogits, proposalLogsumexp,
        deviceDraftTokens, output, accepted, batch, drafts, vocab);
}

bool Q4CudaMtpRejectionSamplingLogitsBatch(float *logits,
        const Q4MtpProposalView *proposals, const float *temperatures,
        const int *topKs, const float *topPs, int *output, int *accepted,
        int batch, int drafts, int vocab) {
    if (!logits || !proposals || !temperatures || !topKs || !topPs ||
        !output || !accepted || batch <= 0 || drafts <= 0 || drafts > 8 || vocab <= 0) return false;
    const int rows = batch * (drafts + 1);
    Q4MtpSamplingWorkspace ws(rows, vocab);
    if (!ws.Prepare(logits, temperatures, topKs, topPs, rows, vocab)) return false;
    return Q4CudaMtpRejectionFromProbsBatch(ws.a, proposals,
        output, accepted, batch, drafts, vocab);
}

struct Q4GreedyPartial {
    float value;
    int id;
};

__device__ __forceinline__ bool Q4GreedyIsBetter(
        float value, int id, float bestValue, int bestId) {
    return value > bestValue ||
           (value == bestValue && id < bestId);
}

template <int THREAD_PER_BLOCK, typename T = float>
__global__ void Q4GreedySamplingKernel(const T *logits, int *output,
                                            float *floatOutput, int vocabSize,
                                            const int *tokenMap = nullptr,
                                            float *scores = nullptr) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const T *row = logits + (long long)b * vocabSize;

    __shared__ float maxData[THREAD_PER_BLOCK];
    __shared__ int idData[THREAD_PER_BLOCK];
    float localMax = -INFINITY;
    int localId = 0;
    for (int64_t i = tid; i < vocabSize; i += THREAD_PER_BLOCK) {
        float v = row[i];
        // Token IDs increase monotonically in this loop, so strict greater
        // already preserves the smallest ID for equal values in one lane.
        if (v > localMax) {
            localMax = v;
            localId = i;
        }
    }
    maxData[tid] = localMax;
    idData[tid] = localId;
    __syncthreads();

    for (int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s && Q4GreedyIsBetter(
                maxData[tid + s], idData[tid + s],
                maxData[tid], idData[tid])) {
            maxData[tid] = maxData[tid + s];
            idData[tid] = idData[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int token = tokenMap ? tokenMap[idData[0]] : idData[0];
        output[b] = token;
        if (scores != nullptr) scores[b] = maxData[0];
        if (floatOutput != nullptr) {
            floatOutput[b] = (float)token;
        }
    }
}

__device__ __forceinline__ void Q4GreedyWarpReduce(
        float &value, int &id) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float otherValue = __shfl_down_sync(0xffffffff, value, offset);
        int otherId = __shfl_down_sync(0xffffffff, id, offset);
        if (Q4GreedyIsBetter(otherValue, otherId, value, id)) {
            value = otherValue;
            id = otherId;
        }
    }
}

template <int THREAD_PER_BLOCK, typename T = float>
__global__ void Q4GreedySamplingPartialKernel(
        const T *logits, Q4GreedyPartial *partials,
        int vocabSize, int partCount) {
    int part = blockIdx.x;
    int batch = blockIdx.y;
    int chunk = (vocabSize - 1) / partCount + 1;
    int start = part * chunk;
    int end = start + min(chunk, vocabSize - start);
    const T *row = logits + (int64_t)batch * vocabSize;

    float localMax = -INFINITY;
    int localId = 0;
    for (int64_t i = (int64_t)start + threadIdx.x; i < end;
         i += THREAD_PER_BLOCK) {
        float value = row[i];
        if (value > localMax) {
            localMax = value;
            localId = i;
        }
    }
    Q4GreedyWarpReduce(localMax, localId);

    constexpr int WARP_COUNT = THREAD_PER_BLOCK / 32;
    __shared__ float warpMax[WARP_COUNT];
    __shared__ int warpId[WARP_COUNT];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warpMax[warp] = localMax;
        warpId[warp] = localId;
    }
    __syncthreads();
    if (warp == 0) {
        localMax = lane < WARP_COUNT ? warpMax[lane] : -INFINITY;
        localId = lane < WARP_COUNT ? warpId[lane] : vocabSize;
        Q4GreedyWarpReduce(localMax, localId);
        if (lane == 0) {
            partials[(int64_t)batch * partCount + part] =
                {localMax, localId};
        }
    }
}

__global__ void Q4GreedySamplingFinalizeKernel(
        const Q4GreedyPartial *partials, int *output,
        float *floatOutput, int partCount, const int *tokenMap = nullptr,
        float *scores = nullptr) {
    int batch = blockIdx.x;
    int lane = threadIdx.x;
    float localMax = -INFINITY;
    int localId = 0;
    for (int part = lane; part < partCount; part += 32) {
        Q4GreedyPartial partial =
            partials[(int64_t)batch * partCount + part];
        if (Q4GreedyIsBetter(partial.value, partial.id, localMax, localId)) {
            localMax = partial.value;
            localId = partial.id;
        }
    }
    Q4GreedyWarpReduce(localMax, localId);
    if (lane == 0) {
        int token = tokenMap ? tokenMap[localId] : localId;
        output[batch] = token;
        if (scores != nullptr) scores[batch] = localMax;
        if (floatOutput != nullptr) {
            floatOutput[batch] = (float)token;
        }
    }
}

static bool Q4LaunchGreedySampling(
        float *logits, int *output, float *floatOutput,
        int batch, int vocabSize) {
    if (vocabSize >= 32768 && batch <= 8) {
        int partCount = std::max(4, 32 / batch);
        size_t scratchBytes = (size_t)batch * partCount *
                              sizeof(Q4GreedyPartial);
        size_t scratchCapacity = 0;
        bool scratchOwn = false;
        void *scratch = Q4BorrowCudaTempBuffer(
            scratchBytes, &scratchCapacity, &scratchOwn);
        if (scratch != nullptr && scratchCapacity >= scratchBytes) {
            dim3 partialGrid((unsigned int)partCount,
                             (unsigned int)batch);
            Q4GreedySamplingPartialKernel<256>
                <<<partialGrid, 256>>>(
                    logits, (Q4GreedyPartial*)scratch,
                    vocabSize, partCount);
            Q4GreedySamplingFinalizeKernel<<<batch, 32>>>(
                (const Q4GreedyPartial*)scratch, output,
                floatOutput, partCount);
            Q4ReleaseCudaTempBuffer(scratch, scratchOwn);
            return true;
        }
        Q4ReleaseCudaTempBuffer(scratch, scratchOwn);
    }
    Q4GreedySamplingKernel<256><<<batch, 256>>>(
        logits, output, floatOutput, vocabSize);
    return true;
}

bool Q4CudaGreedySampling(float *logits, int *output,
                               int batch, int vocabSize) {
    if (batch <= 0) {
        return true;
    }
    if (logits == nullptr || output == nullptr || vocabSize <= 0) {
        q4core::Q4Error("Q4CudaGreedySampling: invalid input.\n");
        return false;
    }
    // Keep the public host-output path independent from the shared temporary
    // workspace.  The multi-CTA reduction below is reserved for the serialized
    // GPU token-handoff path, where the next decode step consumes floatOutput.
    Q4GreedySamplingKernel<256><<<batch, 256>>>(
        logits, output, nullptr, vocabSize);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        printf("Q4CudaGreedySampling: kernel launch failed: %s\n",
               cudaGetErrorString(status));
        return false;
    }
    return true;
}

bool Q4CudaGreedySamplingWithFloatOutput(float *logits, int *output,
                                              float *floatOutput,
                                              int batch, int vocabSize) {
    if (batch <= 0) {
        return true;
    }
    if (logits == nullptr || output == nullptr || floatOutput == nullptr ||
        vocabSize <= 0) {
        q4core::Q4Error(
            "Q4CudaGreedySamplingWithFloatOutput: invalid input.\n");
        return false;
    }
    Q4LaunchGreedySampling(logits, output, floatOutput,
                                batch, vocabSize);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        printf("Q4CudaGreedySamplingWithFloatOutput: kernel launch failed: %s\n",
               cudaGetErrorString(status));
        return false;
    }
    return true;
}

// Shape-based dispatch; no vocabulary/model-specific assumptions. Small
// vocabularies and larger batches keep a single CTA per row to avoid the
// extra launch when row parallelism is already sufficient.
static int Q4GreedyTypedPartCount(int batch, int vocabSize) {
    if (batch <= 0 || batch > 8 || vocabSize < 16384) return 1;
    return vocabSize >= 196608 ? 128 : (vocabSize >= 65536 ? 64 : 32);
}

size_t Q4CudaGreedySamplingWorkspaceBytes(int batch, int vocabSize) {
    if (batch <= 0 || vocabSize <= 0) return 0;
    int parts = Q4GreedyTypedPartCount(batch, vocabSize);
    return parts == 1 ? 0 : (size_t)batch * parts * sizeof(Q4GreedyPartial);
}

template <typename T>
static bool Q4LaunchTypedGreedy(
        const T *logits, int *output, float *floatOutput,
        const int *tokenMap, int batch, int vocabSize,
        void *scratch, size_t scratchBytes, float *scores = nullptr) {
    int parts = Q4GreedyTypedPartCount(batch, vocabSize);
    size_t required = Q4CudaGreedySamplingWorkspaceBytes(batch, vocabSize);
    // Insufficient scratch is rejected before any work is submitted.
    if (required && (!scratch || scratchBytes < required ||
                     reinterpret_cast<uintptr_t>(scratch) % alignof(Q4GreedyPartial))) {
        return false;
    }
    if (parts == 1) {
        Q4GreedySamplingKernel<256><<<batch, 256>>>(
            logits, output, floatOutput, vocabSize, tokenMap, scores);
    } else {
        Q4GreedySamplingPartialKernel<256><<<dim3(parts, batch), 256>>>(
            logits, (Q4GreedyPartial*)scratch, vocabSize, parts);
        if (cudaGetLastError() != cudaSuccess) return false;
        Q4GreedySamplingFinalizeKernel<<<batch, 32>>>(
            (const Q4GreedyPartial*)scratch, output, floatOutput, parts, tokenMap, scores);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaGreedySamplingTyped(
        const void *logits, q4core::DataType type, int *output,
        float *floatOutput, const int *tokenMap, int batch, int vocabSize,
        void *scratch, size_t scratchBytes) {
    if (batch == 0) return true;
    if (batch < 0 || vocabSize <= 0 || !logits || !output) return false;
    switch (type) {
        case q4core::DataType::FLOAT32:
            return Q4LaunchTypedGreedy((const float*)logits, output,
                floatOutput, tokenMap, batch, vocabSize, scratch, scratchBytes);
        case q4core::DataType::FLOAT16:
            return Q4LaunchTypedGreedy((const half*)logits, output,
                floatOutput, tokenMap, batch, vocabSize, scratch, scratchBytes);
        case q4core::DataType::BFLOAT16:
            return Q4LaunchTypedGreedy((const __nv_bfloat16*)logits, output,
                floatOutput, tokenMap, batch, vocabSize, scratch, scratchBytes);
        default:
            return false;
    }
}

bool Q4CudaGreedySamplingTypedWithScores(
        const void *logits, q4core::DataType type, int *output, float *scores,
        int batch, int vocabSize, void *scratch, size_t scratchBytes) {
    if (batch == 0) return true;
    if (batch < 0 || vocabSize <= 0 || !logits || !output || !scores) return false;
    switch (type) {
        case q4core::DataType::FLOAT32:
            return Q4LaunchTypedGreedy((const float*)logits, output,
                nullptr, nullptr, batch, vocabSize, scratch, scratchBytes, scores);
        case q4core::DataType::FLOAT16:
            return Q4LaunchTypedGreedy((const half*)logits, output,
                nullptr, nullptr, batch, vocabSize, scratch, scratchBytes, scores);
        case q4core::DataType::BFLOAT16:
            return Q4LaunchTypedGreedy((const __nv_bfloat16*)logits, output,
                nullptr, nullptr, batch, vocabSize, scratch, scratchBytes, scores);
        default: return false;
    }
}

struct Q4GreedyCandidate {
    int id;
    float score;
};

static_assert(sizeof(Q4GreedyCandidate) == 2 * sizeof(int),
              "greedy candidate must stay compact for peer copies");

template <int THREAD_PER_BLOCK>
__global__ void Q4GreedySamplingWithScoresKernel(float *logits, int *output,
                                                      float *scores,
                                                      Q4GreedyCandidate *packed,
                                                      int vocabSize, int idOffset) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float *row = logits + (long long)b * vocabSize;

    __shared__ float maxData[THREAD_PER_BLOCK];
    __shared__ int idData[THREAD_PER_BLOCK];
    float localMax = -INFINITY;
    int localId = 0;
    for (int i = tid; i < vocabSize; i += THREAD_PER_BLOCK) {
        float v = row[i];
        if (v > localMax) {
            localMax = v;
            localId = i;
        }
    }
    maxData[tid] = localMax;
    idData[tid] = localId;
    __syncthreads();

    for (int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float other = maxData[tid + s];
            int otherId = idData[tid + s];
            if (Q4GreedyIsBetter(other, otherId,
                                      maxData[tid], idData[tid])) {
                maxData[tid] = other;
                idData[tid] = otherId;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int id = idData[0] + idOffset;
        if (packed != nullptr) {
            packed[b] = {id, maxData[0]};
        } else {
            output[b] = id;
            scores[b] = maxData[0];
        }
    }
}

bool Q4CudaGreedySamplingWithScores(float *logits, int *output,
                                         float *scores, int batch,
                                         int vocabSize) {
    if (batch <= 0) {
        return true;
    }
    if (logits == nullptr || output == nullptr || scores == nullptr ||
        vocabSize <= 0) {
        q4core::Q4Error("Q4CudaGreedySamplingWithScores: invalid input.\n");
        return false;
    }
    Q4GreedySamplingWithScoresKernel<256><<<batch, 256>>>(
        logits, output, scores, nullptr, vocabSize, 0);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        printf("Q4CudaGreedySamplingWithScores: kernel launch failed: %s\n",
               cudaGetErrorString(status));
        return false;
    }
    return true;
}

bool Q4CudaGreedySamplingPackedCandidateWithIdOffset(
        float *logits, void *packedCandidates, int batch,
        int vocabSize, int idOffset) {
    if (batch <= 0) {
        return true;
    }
    if (logits == nullptr || packedCandidates == nullptr ||
        vocabSize <= 0 || idOffset < 0) {
        q4core::Q4Error(
            "Q4CudaGreedySamplingPackedCandidateWithIdOffset: invalid input.\n");
        return false;
    }
    Q4GreedySamplingWithScoresKernel<256><<<batch, 256>>>(
        logits, nullptr, nullptr,
        (Q4GreedyCandidate*)packedCandidates,
        vocabSize, idOffset);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        printf("Q4CudaGreedySamplingPackedCandidateWithIdOffset: "
               "kernel launch failed: %s\n", cudaGetErrorString(status));
        return false;
    }
    return true;
}

__global__ void Q4MergeShardedGreedyCandidatesKernel(
        const Q4GreedyCandidate *candidates,
        int *output, float *floatOutput, int ranks, int batch) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) {
        return;
    }
    int bestId = 0;
    float bestScore = -INFINITY;
    for (int r = 0; r < ranks; r++) {
        int index = r * batch + b;
        int id = candidates[index].id;
        float score = candidates[index].score;
        if (r == 0 || score > bestScore ||
            (score == bestScore && id < bestId)) {
            bestId = id;
            bestScore = score;
        }
    }
    output[b] = bestId;
    floatOutput[b] = (float)bestId;
}

bool Q4CudaMergeShardedGreedyCandidates(
        const void *packedCandidates,
        int *output, float *floatOutput, int ranks, int batch) {
    if (batch <= 0) {
        return true;
    }
    if (packedCandidates == nullptr ||
        output == nullptr || floatOutput == nullptr || ranks <= 0) {
        q4core::Q4Error(
            "Q4CudaMergeShardedGreedyCandidates: invalid input.\n");
        return false;
    }
    int threads = 128;
    int blocks = (batch + threads - 1) / threads;
    Q4MergeShardedGreedyCandidatesKernel<<<blocks, threads>>>(
        (const Q4GreedyCandidate*)packedCandidates,
        output, floatOutput, ranks, batch);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        printf("Q4CudaMergeShardedGreedyCandidates: "
               "kernel launch failed: %s\n", cudaGetErrorString(status));
        return false;
    }
    return true;
}

__global__ void Q4SampleTopKKernel(float *topk, float *temperatures,
                                        int *topKArr, float *topPArr,
                                        float *randoms, int *output,
                                        int maxTopK) {
    int b = blockIdx.x;
    float *base = topk + (long long)b * maxTopK * 2;
    int curTopK = topKArr[b];
    if (curTopK <= 1 || maxTopK <= 1 || temperatures[b] <= 1.0e-6f) {
        output[b] = (int)(base[0] + 1.0e-3f);
        return;
    }
    curTopK = min(curTopK, maxTopK);

    float topP = topPArr[b];
    float invTemp = 1.0f / temperatures[b];
    float maxValue = base[1] * invTemp;
    for (int i = 1; i < curTopK; i++) {
        maxValue = max(maxValue, base[i * 2 + 1] * invTemp);
    }

    float sum = 0.0f;
    for (int i = 0; i < curTopK; i++) {
        sum += expf(base[i * 2 + 1] * invTemp - maxValue);
    }
    if (sum <= 0.0f || !isfinite(sum)) {
        output[b] = (int)(base[0] + 1.0e-3f);
        return;
    }

    float cutoffSum = 0.0f;
    int cutoff = curTopK;
    for (int i = 0; i < curTopK; i++) {
        cutoffSum += expf(base[i * 2 + 1] * invTemp - maxValue) / sum;
        if (cutoffSum > topP) {
            cutoff = i + 1;
            break;
        }
    }
    cutoffSum = max(cutoffSum, 1.0e-20f);

    float rnd = randoms[b];
    rnd = min(max(rnd, 0.0f), 0.99999994f) * cutoffSum;
    float curSum = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        curSum += expf(base[i * 2 + 1] * invTemp - maxValue) / sum;
        if (curSum > rnd || i == cutoff - 1) {
            output[b] = (int)(base[i * 2] + 1.0e-3f);
            return;
        }
    }
    output[b] = (int)(base[0] + 1.0e-3f);
}

bool Q4CudaSampleTopK(float *topk, float *temperatures,
                           int *topKArr, float *topPArr, float *randoms,
                           int *output,
                           int batch, int maxTopK) {
    Q4SampleTopKKernel<<<batch, 1>>>(topk, temperatures, topKArr, topPArr,
                                          randoms, output, maxTopK);
    return true;
}

bool Q4CudaMtpRebindTargetDistribution(void *graph, void *exec, float *logits) {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    size_t count = 0;
    if (cudaGraphGetNodes(static_cast<cudaGraph_t>(graph), nullptr, &count) != cudaSuccess) return false;
    std::vector<cudaGraphNode_t> nodes(count);
    if (cudaGraphGetNodes(static_cast<cudaGraph_t>(graph), nodes.data(), &count) != cudaSuccess) return false;
    int updated = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess) return false;
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams params{};
        if (!Q4CudaGraphInspectKernel(node, params)) return false;
        // These are the only normalization kernels that read target logits.
        // Their first argument is the input pointer. GetParams owns the
        // argument storage; change its value without replacing that storage.
        if (params.func != (void *)Q4TemperatureSoftmaxPartialKernel<256, 4096> &&
            params.func != (void *)Q4TemperatureSoftmaxNormalizeKernel<256, 4096> &&
            params.func != (void *)Q4MtpSoftmaxPartialKernel &&
            params.func != (void *)Q4MtpSoftmaxNormalizeKernel &&
            params.func != (void *)Q4TemperatureSoftmaxKernel<1024>) continue;
        if (!params.kernelParams || !params.kernelParams[0]) return false;
        std::memcpy(params.kernelParams[0], &logits, sizeof(logits));
        if (cudaGraphExecKernelNodeSetParams(static_cast<cudaGraphExec_t>(exec), node, &params) != cudaSuccess)
            return false;
        ++updated;
    }
    return updated != 0;
}
