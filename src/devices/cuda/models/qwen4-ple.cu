// PLE transfer, gather and dequantization have a separate build unit so
// changes here do not recompile the attention and GDN kernels.
#include "devices/cuda/qwen4-fusion-backend.h"
#include "fastllm-cuda.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {
static constexpr __device__ int8_t kPleIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct FastllmQwen4PinnedPleContext {
    int device = -1;
    int shardCount = 0;
    int rowsPerShard = 0;
    int ngramHeads = 0;
    int headsPerNgram = 0;
    int ngramHeadDim = 0;
    int eosToken = 0;
    int pleFormat = FASTLLM_QWEN4_PLE_FP8_E4M3;
    size_t rowBytes = 0;
    bool shardsAligned16 = true;
    bool shardsAligned8 = true;
    std::vector<void *> registeredHostPtrs;
    uint8_t **dShardPtrs = nullptr;
    uint64_t *dMultipliers = nullptr;
    int64_t *dHeadVocabSizes = nullptr;
    int64_t *dHeadOffsets = nullptr;
    float *dFp8Lut = nullptr;
    // Host copies of table metadata for zero-SM-contention CPU gather + Copy Engine DMA prefetch.
    std::vector<const uint8_t *> hShardPtrs;
    uint64_t hMultipliers[3] = {0, 0, 0};
    std::vector<int64_t> hHeadVocabSizes;
    std::vector<int64_t> hHeadOffsets;

    cudaStream_t asyncStream = nullptr;
    cudaEvent_t asyncDoneEvent = nullptr;
    cudaEvent_t dRawConsumedEvent = nullptr;
    bool hasConsumedEvent = false;
    bool hasDmaEvent = false;
    uint8_t *hRawPinned = nullptr;
    size_t hRawCap = 0;
    uint8_t *dRaw = nullptr;
    size_t dRawCap = 0;
    int32_t *hAsyncTokPinned = nullptr;
    int32_t *dAsyncTok = nullptr;
    size_t asyncTokCap = 0;

    std::vector<int32_t> asyncHostTokens;
    int32_t asyncP1 = 0, asyncP2 = 0;
    void *pendingOutHalf = nullptr;
    int pendingRows = 0;
    bool asyncInFlight = false;
    bool asyncDirectHalf = false;

    std::mutex poolMu;
    std::condition_variable poolCv;
    std::condition_variable doneCv;
    std::vector<std::thread> workers;
    uint64_t jobGen = 0;
    int workersRemaining = 0;
    bool dmaReady = true;
    bool dmaOk = false;
    bool stopPool = false;

    // Persistent staging for GatherPinnedPleFromHost (zero per-replay alloc/sync).
    static constexpr int kDirectRingSlots = 16;
    static constexpr int kDirectRingMaxInts = 64;
    std::mutex directMu;
    int32_t *hDirectRing = nullptr;
    int32_t *dDirectRing = nullptr;
    cudaEvent_t directRingEvents[kDirectRingSlots] = {};
    bool directRingArmed[kDirectRingSlots] = {};
    int directRingCursor = 0;
    int32_t *hDirectLarge = nullptr;
    int32_t *dDirectLarge = nullptr;
    size_t directLargeCap = 0;
    cudaEvent_t directLargeEvent = nullptr;
    bool directLargeArmed = false;
};

static __device__ __forceinline__ void decode_pinned_ple_row_generic(
        const uint8_t * __restrict__ srcRow,
        const float * __restrict__ fp8Lut,
        float * __restrict__ dstRow,
        int pleFormat, size_t rowBytes, int headDim, int tid) {
    if (pleFormat == FASTLLM_QWEN4_PLE_BF16) {
        for (int c = tid; c < headDim; c += blockDim.x) {
            const uint32_t bits = uint32_t(srcRow[2 * c]) | (uint32_t(srcRow[2 * c + 1]) << 8);
            dstRow[c] = __uint_as_float(bits << 16);
        }
        return;
    }
    if (pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL) {
        if (headDim <= 512 && (reinterpret_cast<uintptr_t>(srcRow) & 1u) == 0u) {
            __shared__ uint16_t sRow[144]; // up to 288 bytes (headDim <= 512 -> 16 * 18 = 288B)
            const int nHalf = static_cast<int>(rowBytes >> 1);
            const uint16_t * __restrict__ src16 = reinterpret_cast<const uint16_t *>(srcRow);
            for (int i = tid; i < nHalf; i += blockDim.x) {
                sRow[i] = src16[i];
            }
            __syncthreads();
            const uint8_t *sBytes = reinterpret_cast<const uint8_t *>(sRow);
            for (int c = tid; c < headDim; c += blockDim.x) {
                const int blk = c >> 5;
                const int lane = c & 31;
                const float scale = __half2float(__ushort_as_half(sRow[blk * 9]));
                const uint8_t qb = sBytes[blk * 18 + 2 + (lane & 15)];
                const int nib = (lane < 16) ? (qb & 0x0Fu) : (qb >> 4);
                dstRow[c] = scale * static_cast<float>(kPleIq4NlValues[nib]);
            }
        } else {
            for (int c = tid; c < headDim; c += blockDim.x) {
                const int blk = c >> 5;
                const int lane = c & 31;
                const uint8_t *blkPtr = srcRow + static_cast<size_t>(blk) * 18u;
                float scale = 0.0f;
                if (lane == 0) {
                    const uint16_t raw = static_cast<uint16_t>(blkPtr[0]) | (static_cast<uint16_t>(blkPtr[1]) << 8);
                    scale = __half2float(__ushort_as_half(raw));
                }
                scale = __shfl_sync(0xffffffffu, scale, 0);
                const uint8_t qb = blkPtr[2 + (lane & 15)];
                const int nib = (lane < 16) ? (qb & 0x0Fu) : (qb >> 4);
                dstRow[c] = scale * static_cast<float>(kPleIq4NlValues[nib]);
            }
        }
        return;
    }
    if (pleFormat == FASTLLM_QWEN4_PLE_Q8_0) {
        if (headDim <= 256 && (reinterpret_cast<uintptr_t>(srcRow) & 1u) == 0u) {
            __shared__ uint16_t sRow[136]; // up to 272 bytes (headDim <= 256 -> 8 * 34 = 272B)
            const int nHalf = static_cast<int>(rowBytes >> 1);
            const uint16_t * __restrict__ src16 = reinterpret_cast<const uint16_t *>(srcRow);
            for (int i = tid; i < nHalf; i += blockDim.x) {
                sRow[i] = src16[i];
            }
            __syncthreads();
            const uint8_t *sBytes = reinterpret_cast<const uint8_t *>(sRow);
            for (int c = tid; c < headDim; c += blockDim.x) {
                const int blk = c >> 5;
                const int lane = c & 31;
                const uint16_t raw = sRow[blk * 17];
                const float scale = __half2float(__ushort_as_half(raw));
                const int8_t q = static_cast<int8_t>(sBytes[blk * 34 + 2 + lane]);
                dstRow[c] = scale * static_cast<float>(q);
            }
        } else {
            for (int c = tid; c < headDim; c += blockDim.x) {
                const int blk = c >> 5;
                const int lane = c & 31;
                const uint8_t *blkPtr = srcRow + static_cast<size_t>(blk) * 34u;
                float scale = 0.0f;
                if (lane == 0) {
                    const uint16_t raw = static_cast<uint16_t>(blkPtr[0]) | (static_cast<uint16_t>(blkPtr[1]) << 8);
                    scale = __half2float(__ushort_as_half(raw));
                }
                scale = __shfl_sync(0xffffffffu, scale, 0);
                const int8_t q = static_cast<int8_t>(blkPtr[2 + lane]);
                dstRow[c] = scale * static_cast<float>(q);
            }
        }
        return;
    }
    if (headDim == 256 && blockDim.x == 128 &&
        ((reinterpret_cast<uintptr_t>(srcRow) & 1u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dstRow) & 7u) == 0u)) {
        const uint16_t pair = reinterpret_cast<const uint16_t *>(srcRow)[tid];
        reinterpret_cast<float2 *>(dstRow)[tid] = make_float2(fp8Lut[pair & 0xffu], fp8Lut[pair >> 8]);
    } else {
        for (int c = tid; c < headDim; c += blockDim.x) {
            dstRow[c] = fp8Lut[srcRow[c]];
        }
    }
}

__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPleKernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        const float * __restrict__ fp8Lut,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int ngramHeads, int headsPerNgram, int headDim, int eosToken,
        int pleFormat, size_t rowBytes) {
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    if (head >= ngramHeads || row >= rows) return;

    const int tok = tokenIds[row];
    const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
    const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
        ? eosToken
        : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
    const int shifted[3] = {tok, p1, p2};
    const int ngram = head / headsPerNgram + 2;
    uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(shifted[0])) * multipliers[0];
    for (int pos = 1; pos < ngram; ++pos) {
        mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(shifted[pos])) * multipliers[pos];
    }
    const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
    const int64_t vocab = headVocabSizes[head];
    int64_t rem = mixedSigned % vocab;
    if (rem < 0) rem += vocab;
    const int64_t hashRow = headOffsets[head] + rem;

    const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
    const int localRow = static_cast<int>(hashRow % rowsPerShard);
    if (shardIdx < 0 || shardIdx >= shardCount || localRow < 0 || localRow >= rowsPerShard) return;

    const uint8_t * __restrict__ srcRow = shardPtrs[shardIdx] + static_cast<size_t>(localRow) * rowBytes;
    float * __restrict__ dstRow = output + (static_cast<size_t>(row) * ngramHeads + head) * headDim;
    decode_pinned_ple_row_generic(srcRow, fp8Lut, dstRow, pleFormat, rowBytes, headDim, tid);
}

// High-throughput coalesced PCIe pinned PLE gather for headDim==256, ngramHeads==8:
// 1 CTA (128 threads) handles all 8 heads of 1 token (8 subwarps x 16 lanes).
// Each 16-lane subwarp issues a single coalesced 256-byte (16 x uint4) PCIe read
// and decodes via __shared__ sLut[256] into 4 coalesced float4 HBM stores.
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle256Kernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        const float * __restrict__ fp8Lut,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    __shared__ float sLut[256];
    __shared__ int sTok[3];
    const int tid = threadIdx.x;
    sLut[tid] = fp8Lut[tid];
    sLut[tid + 128] = fp8Lut[tid + 128];
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok;
        sTok[1] = p1;
        sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 4;     // 0..7
    const int lane16 = tid & 15;   // 0..15
    const int leader = (tid & 31) & ~15;
    const unsigned submask = 0xffffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane16 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 256u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uint4 *src4 = reinterpret_cast<const uint4 *>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
    if (!src4) return;

    const uint4 packed = src4[lane16];
    float4 *dst4 = reinterpret_cast<float4 *>(output + (static_cast<size_t>(row) * 8 + head) * 256) + lane16 * 4;
    auto decode4 = [&](unsigned w) -> float4 {
        return make_float4(sLut[w & 0xffu], sLut[(w >> 8) & 0xffu], sLut[(w >> 16) & 0xffu], sLut[w >> 24]);
    };
    dst4[0] = decode4(packed.x);
    dst4[1] = decode4(packed.y);
    dst4[2] = decode4(packed.z);
    dst4[3] = decode4(packed.w);
}

// High-throughput coalesced PCIe pinned PLE gather for headDim==128, ngramHeads==16 (FP8_E4M3):
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle128Kernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        const float * __restrict__ fp8Lut,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    // Each request owns a separate bigram/trigram history.
    tokenIds += size_t(blockIdx.y) * rows;
    history += size_t(blockIdx.y) * 2;
    output += size_t(blockIdx.y) * rows * 16 * 128;
    __shared__ float sLut[256];
    __shared__ int sTok[3];
    const int tid = threadIdx.x;
    sLut[tid] = fp8Lut[tid];
    sLut[tid + 128] = fp8Lut[tid + 128];
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok;
        sTok[1] = p1;
        sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 3;     // 0..15
    const int lane8 = tid & 7;     // 0..7
    const int leader = (tid & 31) & ~7;
    const unsigned submask = 0xffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane8 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 128u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uint4 *src4 = reinterpret_cast<const uint4 *>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
    if (!src4) return;

    const uint4 packed = src4[lane8];
    float4 *dst4 = reinterpret_cast<float4 *>(output + (static_cast<size_t>(row) * 16 + head) * 128) + lane8 * 4;
    auto decode4 = [&](unsigned w) -> float4 {
        return make_float4(sLut[w & 0xffu], sLut[(w >> 8) & 0xffu], sLut[(w >> 16) & 0xffu], sLut[w >> 24]);
    };
    dst4[0] = decode4(packed.x);
    dst4[1] = decode4(packed.y);
    dst4[2] = decode4(packed.z);
    dst4[3] = decode4(packed.w);
}

// Fast HBM-to-HBM FP8 E4M3 -> FP16 LUT decode (16 bytes -> 32 bytes per thread).
__global__ __launch_bounds__(256)
void Qwen4DecodeRawFp8ToHalfKernel(
        const uint8_t * __restrict__ srcFp8,
        const float * __restrict__ fp8Lut,
        half * __restrict__ dstHalf,
        size_t totalVec16) {
    __shared__ half sLutH[256];
    const int tid = threadIdx.x;
    sLutH[tid] = __float2half_rn(fp8Lut[tid]);
    __syncthreads();

    const size_t idx = size_t(blockIdx.x) * blockDim.x + tid;
    if (idx >= totalVec16) return;
    const uint4 packed = reinterpret_cast<const uint4 *>(srcFp8)[idx];
    auto pack4 = [&](unsigned w) -> uint2 {
        half2 h0 = make_half2(sLutH[w & 0xffu], sLutH[(w >> 8) & 0xffu]);
        half2 h1 = make_half2(sLutH[(w >> 16) & 0xffu], sLutH[w >> 24]);
        return make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
    };
    const uint2 p0 = pack4(packed.x), p1 = pack4(packed.y);
    const uint2 p2 = pack4(packed.z), p3 = pack4(packed.w);
    uint4 *dst = reinterpret_cast<uint4 *>(dstHalf) + idx * 2;
    dst[0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    dst[1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

// Fast HBM-to-HBM Q8_0 -> FP16 decode (34 bytes -> 32 halves per 8-lane group).
__global__ __launch_bounds__(256)
void Qwen4DecodeRawQ8ToHalfKernel(
        const uint8_t * __restrict__ srcQ8,
        half * __restrict__ dstHalf,
        size_t totalBlocks) {
    const size_t blk = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    if (blk >= totalBlocks) return;
    const int lane8 = threadIdx.x & 7;
    const uint8_t *bp = srcQ8 + blk * 34u;
    const uint16_t raw = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float scale = __half2float(__ushort_as_half(raw));
    const int8_t *q = reinterpret_cast<const int8_t *>(bp + 2 + lane8 * 4);
    const half2 h0 = __halves2half2(__float2half_rn(scale * static_cast<float>(q[0])),
                                    __float2half_rn(scale * static_cast<float>(q[1])));
    const half2 h1 = __halves2half2(__float2half_rn(scale * static_cast<float>(q[2])),
                                    __float2half_rn(scale * static_cast<float>(q[3])));
    reinterpret_cast<uint2 *>(dstHalf + blk * 32u)[lane8] =
        make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
}

// Fast HBM-to-HBM IQ4_NL -> FP16 decode (18 bytes -> 32 halves per 8-lane group).
__global__ __launch_bounds__(256)
void Qwen4DecodeRawIQ4NLToHalfKernel(
        const uint8_t * __restrict__ srcIq4,
        half * __restrict__ dstHalf,
        size_t totalBlocks) {
    const size_t blk = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    if (blk >= totalBlocks) return;
    const int lane8 = threadIdx.x & 7;
    const uint8_t *bp = srcIq4 + blk * 18u;
    const uint16_t raw = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float scale = __half2float(__ushort_as_half(raw));
    const uint8_t *q = bp + 2 + (lane8 & 3) * 4;
    half2 h0, h1;
    if (lane8 < 4) {
        h0 = __halves2half2(__float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[0] & 0x0Fu])),
                            __float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[1] & 0x0Fu])));
        h1 = __halves2half2(__float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[2] & 0x0Fu])),
                            __float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[3] & 0x0Fu])));
    } else {
        h0 = __halves2half2(__float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[0] >> 4])),
                            __float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[1] >> 4])));
        h1 = __halves2half2(__float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[2] >> 4])),
                            __float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[3] >> 4])));
    }
    reinterpret_cast<uint2 *>(dstHalf + blk * 32u)[lane8] =
        make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
}

// High-throughput coalesced PCIe pinned Q8_0 PLE gather for headDim==128, ngramHeads==16:
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle128Q8Kernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    __shared__ int sTok[3];
    __shared__ uint64_t sRow[16][18];
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok;
        sTok[1] = p1;
        sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 3;     // 0..15
    const int lane8 = tid & 7;     // 0..7
    const int leader = (tid & 31) & ~7;
    const unsigned submask = 0xffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane8 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 136u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uintptr_t ptr = (static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo);
    if (!ptr) return;

    const int off8 = static_cast<int>((ptr >> 3) & 1u);
    const uint4 v128 = reinterpret_cast<const uint4 *>(ptr + static_cast<size_t>(off8) * 8u)[lane8];
    const uint64_t v8 = (lane8 == 0)
        ? *reinterpret_cast<const uint64_t *>(ptr + (off8 ? 0u : 128u))
        : 0ull;

    uint64_t *row64 = sRow[head];
    row64[off8 + lane8 * 2] = static_cast<uint64_t>(v128.x) | (static_cast<uint64_t>(v128.y) << 32);
    row64[off8 + lane8 * 2 + 1] = static_cast<uint64_t>(v128.z) | (static_cast<uint64_t>(v128.w) << 32);
    if (lane8 == 0) row64[off8 ? 0 : 16] = v8;
    __syncwarp(submask);

    const uint16_t *s16 = reinterpret_cast<const uint16_t *>(row64);
    const int8_t *s8 = reinterpret_cast<const int8_t *>(row64);
    float4 *dst4 = reinterpret_cast<float4 *>(output + (static_cast<size_t>(row) * 16 + head) * 128);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const float scale = __half2float(__ushort_as_half(s16[blk * 17]));
        const int8_t *q = s8 + blk * 34 + 2 + lane8 * 4;
        dst4[blk * 8 + lane8] = make_float4(
            scale * static_cast<float>(q[0]),
            scale * static_cast<float>(q[1]),
            scale * static_cast<float>(q[2]),
            scale * static_cast<float>(q[3]));
    }
}

// Coalesced PCIe pinned BF16 PLE gather for headDim==128, ngramHeads==16:
// 1 CTA (128 threads) handles all 16 heads of 1 token (16 subwarps x 8 lanes).
// Each 8-lane subwarp issues two coalesced 128-byte (8 x uint4) PCIe reads for
// the 256-byte BF16 row and writes 4 coalesced float4 HBM stores.
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle128Bf16Kernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    __shared__ int sTok[3];
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok; sTok[1] = p1; sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 3;     // 0..15
    const int lane8 = tid & 7;     // 0..7
    const int leader = (tid & 31) & ~7;
    const unsigned submask = 0xffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane8 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 256u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uintptr_t ptr = (static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo);
    if (!ptr) return;

    const uint4 *src4 = reinterpret_cast<const uint4 *>(ptr);
    const uint4 v0 = src4[lane8];
    const uint4 v1 = src4[lane8 + 8];
    float4 *dst4 = reinterpret_cast<float4 *>(output + (static_cast<size_t>(row) * 16 + head) * 128);
    auto store8 = [&](const uint4 &v, int outPairIdx) {
        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&v);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        dst4[outPairIdx]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        dst4[outPairIdx + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    };
    store8(v0, lane8 * 2);
    store8(v1, (lane8 + 8) * 2);
}

// High-throughput coalesced PCIe pinned IQ4_NL PLE gather for headDim==128, ngramHeads==16:
// 1 CTA (128 threads) handles all 16 heads of 1 token (16 subwarps x 8 lanes).
// Each 72-byte IQ4_NL row (4 blocks x 18 bytes, 8-byte aligned) is fetched strictly within [0..71]
// via one 16B-aligned coalesced 64B PCIe read (lanes 0..3 uint4) + one 8B read (lane 4 uint64),
// then unpacked into 4 coalesced 128B float4 HBM stores per head.
template <typename Output>
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle128IQ4NLKernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        Output * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    __shared__ int sTok[3];
    __shared__ uint64_t sRow[16][10];
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok;
        sTok[1] = p1;
        sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 3;
    const int lane8 = tid & 7;
    const int leader = (tid & 31) & ~7;
    const unsigned submask = 0xffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane8 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 72u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uintptr_t ptr = (static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo);
    if (!ptr) return;

    const int off8 = static_cast<int>((ptr >> 3) & 1u);
    uint64_t *row64 = sRow[head];
    if (lane8 < 4) {
        const uint4 v = reinterpret_cast<const uint4 *>(ptr + static_cast<size_t>(off8) * 8u)[lane8];
        row64[off8 + lane8 * 2] = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
        row64[off8 + lane8 * 2 + 1] = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32);
    } else if (lane8 == 4) {
        row64[off8 ? 0 : 8] = *reinterpret_cast<const uint64_t *>(ptr + (off8 ? 0u : 64u));
    }
    __syncwarp(submask);

    const uint16_t *s16 = reinterpret_cast<const uint16_t *>(row64);
    const uint8_t *s8 = reinterpret_cast<const uint8_t *>(row64);
    Output *dst = output + (static_cast<size_t>(row) * 16 + head) * 128;
    const int qOff = (lane8 & 3) * 4;
    const bool hiNib = (lane8 >= 4);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const float scale = __half2float(__ushort_as_half(s16[blk * 9]));
        const uint8_t *q = s8 + blk * 18 + 2 + qOff;
        const int i0 = hiNib ? (q[0] >> 4) : (q[0] & 0x0Fu);
        const int i1 = hiNib ? (q[1] >> 4) : (q[1] & 0x0Fu);
        const int i2 = hiNib ? (q[2] >> 4) : (q[2] & 0x0Fu);
        const int i3 = hiNib ? (q[3] >> 4) : (q[3] & 0x0Fu);
        const float4 v = make_float4(scale * kPleIq4NlValues[i0], scale * kPleIq4NlValues[i1],
                                     scale * kPleIq4NlValues[i2], scale * kPleIq4NlValues[i3]);
        if constexpr (std::is_same<Output, float>::value) {
            reinterpret_cast<float4 *>(dst)[blk * 8 + lane8] = v;
        } else {
            const half2 lo = __floats2half2_rn(v.x, v.y);
            const half2 hi = __floats2half2_rn(v.z, v.w);
            half2 *pairs = reinterpret_cast<half2 *>(dst) + 2 * (blk * 8 + lane8);
            pairs[0] = lo;
            pairs[1] = hi;
        }
    }
}

static std::mutex g_fastllmPinnedPleRegMutex;
} // namespace

void FastllmCudaQwen4DestroyPinnedPle(void *opaque) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx) return;
    int prevDev = -1;
    cudaGetDevice(&prevDev);
    if (ctx->device >= 0) cudaSetDevice(ctx->device);
    if (ctx->dShardPtrs) cudaFree(ctx->dShardPtrs);
    if (ctx->dMultipliers) cudaFree(ctx->dMultipliers);
    if (ctx->dHeadVocabSizes) cudaFree(ctx->dHeadVocabSizes);
    if (ctx->dHeadOffsets) cudaFree(ctx->dHeadOffsets);
    if (ctx->dFp8Lut) cudaFree(ctx->dFp8Lut);
    {
        std::unique_lock<std::mutex> lk(ctx->poolMu);
        ctx->doneCv.wait(lk, [&]() { return ctx->dmaReady; });
        ctx->stopPool = true;
        ctx->poolCv.notify_all();
    }
    for (auto &th : ctx->workers) {
        if (th.joinable()) th.join();
    }
    ctx->workers.clear();
    if (ctx->asyncStream) cudaStreamSynchronize(ctx->asyncStream);
    if (ctx->asyncDoneEvent) cudaEventDestroy(ctx->asyncDoneEvent);
    if (ctx->dRawConsumedEvent) cudaEventDestroy(ctx->dRawConsumedEvent);
    if (ctx->asyncStream) cudaStreamDestroy(ctx->asyncStream);
    if (ctx->dRaw) cudaFree(ctx->dRaw);
    if (ctx->hRawPinned) cudaFreeHost(ctx->hRawPinned);
    if (ctx->dAsyncTok) cudaFree(ctx->dAsyncTok);
    if (ctx->hAsyncTokPinned) cudaFreeHost(ctx->hAsyncTokPinned);
    for (int i = 0; i < FastllmQwen4PinnedPleContext::kDirectRingSlots; ++i) {
        if (ctx->directRingEvents[i]) {
            if (ctx->directRingArmed[i]) cudaEventSynchronize(ctx->directRingEvents[i]);
            cudaEventDestroy(ctx->directRingEvents[i]);
        }
    }
    if (ctx->directLargeEvent) {
        if (ctx->directLargeArmed) cudaEventSynchronize(ctx->directLargeEvent);
        cudaEventDestroy(ctx->directLargeEvent);
    }
    if (ctx->dDirectRing) cudaFree(ctx->dDirectRing);
    if (ctx->hDirectRing) cudaFreeHost(ctx->hDirectRing);
    if (ctx->dDirectLarge) cudaFree(ctx->dDirectLarge);
    if (ctx->hDirectLarge) cudaFreeHost(ctx->hDirectLarge);
    {
        std::lock_guard<std::mutex> regLock(g_fastllmPinnedPleRegMutex);
        for (void *p : ctx->registeredHostPtrs) {
            cudaHostUnregister(p);
        }
    }
    if (prevDev >= 0) cudaSetDevice(prevDev);
    delete ctx;
}

void *FastllmCudaQwen4CreatePinnedPle(
        int device,
        const void *const *hostShards, const size_t *shardBytes, int shardCount,
        int rowsPerShard, int ngramHeads, int headsPerNgram, int ngramHeadDim, int eosToken,
        const uint64_t *multipliers, int multCount,
        const int64_t *headVocabSizes, const int64_t *headOffsets,
        int pleFormat, size_t rowBytes, const float *fp8Lut256) {
    if (!hostShards || !shardBytes || shardCount <= 0 || rowsPerShard <= 0 ||
        ngramHeads <= 0 || headsPerNgram <= 0 || ngramHeadDim <= 0 ||
        !multipliers || multCount < 3 || !headVocabSizes || !headOffsets) {
        return nullptr;
    }
    size_t expectedRowBytes = 0;
    if (pleFormat == FASTLLM_QWEN4_PLE_BF16) {
        expectedRowBytes = size_t(ngramHeadDim) * sizeof(uint16_t);
    } else if (pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3) {
        if (!fp8Lut256) return nullptr;
        expectedRowBytes = static_cast<size_t>(ngramHeadDim);
    } else if (pleFormat == FASTLLM_QWEN4_PLE_Q8_0) {
        if ((ngramHeadDim % 32) != 0) return nullptr;
        expectedRowBytes = (static_cast<size_t>(ngramHeadDim) / 32u) * 34u;
    } else if (pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL) {
        if ((ngramHeadDim % 32) != 0) return nullptr;
        expectedRowBytes = (static_cast<size_t>(ngramHeadDim) / 32u) * 18u;
    } else {
        return nullptr;
    }
    if (rowBytes != expectedRowBytes) return nullptr;
    const size_t minShardBytes = static_cast<size_t>(rowsPerShard) * rowBytes;
    for (int i = 0; i < shardCount; ++i) {
        if (!hostShards[i] || shardBytes[i] < minShardBytes) return nullptr;
    }

    int prevDev = -1;
    cudaGetDevice(&prevDev);
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    int canMapHostMemory = 0, readOnlySupported = 0;
    if (cudaDeviceGetAttribute(&canMapHostMemory, cudaDevAttrCanMapHostMemory, device) != cudaSuccess ||
        !canMapHostMemory ||
        cudaDeviceGetAttribute(&readOnlySupported, cudaDevAttrHostRegisterReadOnlySupported, device) != cudaSuccess) {
        cudaGetLastError();
        if (prevDev >= 0) cudaSetDevice(prevDev);
        return nullptr;
    }
    // Mapped host memory and read-only registration are separate capabilities.
    const unsigned registerFlags = cudaHostRegisterMapped | (readOnlySupported ? cudaHostRegisterReadOnly : 0u);
    auto *ctx = new FastllmQwen4PinnedPleContext();
    ctx->device = device;
    ctx->shardCount = shardCount;
    ctx->rowsPerShard = rowsPerShard;
    ctx->ngramHeads = ngramHeads;
    ctx->headsPerNgram = headsPerNgram;
    ctx->ngramHeadDim = ngramHeadDim;
    ctx->eosToken = eosToken;
    ctx->pleFormat = pleFormat;
    ctx->rowBytes = rowBytes;
    ctx->hShardPtrs.resize(shardCount);
    for (int i = 0; i < shardCount; ++i) ctx->hShardPtrs[i] = static_cast<const uint8_t *>(hostShards[i]);
    ctx->hMultipliers[0] = multipliers[0];
    ctx->hMultipliers[1] = multipliers[1];
    ctx->hMultipliers[2] = multipliers[2];
    ctx->hHeadVocabSizes.assign(headVocabSizes, headVocabSizes + ngramHeads);
    ctx->hHeadOffsets.assign(headOffsets, headOffsets + ngramHeads);

    std::vector<uint8_t *> devPtrs(shardCount, nullptr);
    bool ok = true;
    {
    std::lock_guard<std::mutex> regLock(g_fastllmPinnedPleRegMutex);
    for (int i = 0; i < shardCount; ++i) {
        void *hPtr = const_cast<void *>(hostShards[i]);
        cudaError_t rc = cudaHostRegister(hPtr, shardBytes[i], registerFlags);
        if (rc == cudaSuccess) {
            ctx->registeredHostPtrs.push_back(hPtr);
        } else if (rc == cudaErrorHostMemoryAlreadyRegistered) {
            cudaGetLastError();
        } else {
            cudaGetLastError();
            ok = false;
            break;
        }
        void *dPtr = nullptr;
        if (cudaHostGetDevicePointer(&dPtr, hPtr, 0) != cudaSuccess || !dPtr) {
            cudaGetLastError();
            ok = false;
            break;
        }
        if ((reinterpret_cast<uintptr_t>(dPtr) & 15u) != 0u) {
            ctx->shardsAligned16 = false;
        }
        if ((reinterpret_cast<uintptr_t>(dPtr) & 7u) != 0u) {
            ctx->shardsAligned8 = false;
        }
        devPtrs[i] = static_cast<uint8_t *>(dPtr);
    }
    }
    const bool needLut = (pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3);
    if (ok) {
        if (cudaMalloc(&ctx->dShardPtrs, size_t(shardCount) * sizeof(uint8_t *)) != cudaSuccess ||
            cudaMalloc(&ctx->dMultipliers, size_t(multCount) * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&ctx->dHeadVocabSizes, size_t(ngramHeads) * sizeof(int64_t)) != cudaSuccess ||
            cudaMalloc(&ctx->dHeadOffsets, size_t(ngramHeads) * sizeof(int64_t)) != cudaSuccess ||
            (needLut && cudaMalloc(&ctx->dFp8Lut, 256 * sizeof(float)) != cudaSuccess) ||
            cudaMemcpy(ctx->dShardPtrs, devPtrs.data(), size_t(shardCount) * sizeof(uint8_t *), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->dMultipliers, multipliers, size_t(multCount) * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->dHeadVocabSizes, headVocabSizes, size_t(ngramHeads) * sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->dHeadOffsets, headOffsets, size_t(ngramHeads) * sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            (needLut && cudaMemcpy(ctx->dFp8Lut, fp8Lut256, 256 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)) {
            cudaGetLastError();
            ok = false;
        }
    }
    if (prevDev >= 0) cudaSetDevice(prevDev);
    if (!ok) {
        FastllmCudaQwen4DestroyPinnedPle(ctx);
        return nullptr;
    }
    return ctx;
}

bool FastllmCudaQwen4GatherPinnedPle(void *opaque, const void *tokenIdsDevice, const void *historyDevice,
                                     void *outputDevice, int rows, int requests) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !tokenIdsDevice || !historyDevice || !outputDevice || rows <= 0 || rows > 65535) return false;
    const bool outAligned16 = (reinterpret_cast<uintptr_t>(outputDevice) & 15u) == 0u;
    const bool allowSmallGridPle = (rows >= 32 || ((FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120) && rows <= 16));
    if (requests < 1) return false;
    if (requests > 1 && !(ctx->pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3 &&
            ctx->shardsAligned16 && allowSmallGridPle && outAligned16 &&
            ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16 && requests <= 65535)) {
        for (int i = 0; i < requests; ++i) {
            if (!FastllmCudaQwen4GatherPinnedPle(opaque,
                    static_cast<const int32_t *>(tokenIdsDevice) + size_t(i) * rows,
                    static_cast<const int32_t *>(historyDevice) + size_t(i) * 2,
                    static_cast<float *>(outputDevice) + size_t(i) * rows * ctx->ngramHeads * ctx->ngramHeadDim,
                    rows, 1)) return false;
        }
        return true;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_BF16 && ctx->shardsAligned16 &&
        ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16 && outAligned16) {
        Qwen4GatherPinnedPle128Bf16Kernel<<<rows, 128, 0, cudaStreamPerThread>>>(
            static_cast<const int32_t *>(tokenIdsDevice),
            static_cast<const int32_t *>(historyDevice),
            ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets,
            static_cast<float *>(outputDevice),
            rows, ctx->rowsPerShard, ctx->shardCount,
            ctx->headsPerNgram, ctx->eosToken);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL && ctx->shardsAligned8 && rows >= 8 &&
        ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16 && outAligned16) {
        Qwen4GatherPinnedPle128IQ4NLKernel<<<rows, 128, 0, cudaStreamPerThread>>>(
            static_cast<const int32_t *>(tokenIdsDevice),
            static_cast<const int32_t *>(historyDevice),
            ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets,
            static_cast<float *>(outputDevice),
            rows, ctx->rowsPerShard, ctx->shardCount,
            ctx->headsPerNgram, ctx->eosToken);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_Q8_0 && ctx->shardsAligned16 && allowSmallGridPle &&
        ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16 && outAligned16) {
        Qwen4GatherPinnedPle128Q8Kernel<<<rows, 128, 0, cudaStreamPerThread>>>(
            static_cast<const int32_t *>(tokenIdsDevice),
            static_cast<const int32_t *>(historyDevice),
            ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets,
            static_cast<float *>(outputDevice),
            rows, ctx->rowsPerShard, ctx->shardCount,
            ctx->headsPerNgram, ctx->eosToken);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3 && ctx->shardsAligned16 && allowSmallGridPle && outAligned16) {
        if (ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16) {
            Qwen4GatherPinnedPle128Kernel<<<dim3(rows, requests), 128, 0, cudaStreamPerThread>>>(
                static_cast<const int32_t *>(tokenIdsDevice),
                static_cast<const int32_t *>(historyDevice),
                ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets, ctx->dFp8Lut,
                static_cast<float *>(outputDevice),
                rows, ctx->rowsPerShard, ctx->shardCount,
                ctx->headsPerNgram, ctx->eosToken);
            return cudaGetLastError() == cudaSuccess;
        }
        if (ctx->ngramHeadDim == 256 && ctx->ngramHeads == 8) {
            Qwen4GatherPinnedPle256Kernel<<<rows, 128, 0, cudaStreamPerThread>>>(
                static_cast<const int32_t *>(tokenIdsDevice),
                static_cast<const int32_t *>(historyDevice),
                ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets, ctx->dFp8Lut,
                static_cast<float *>(outputDevice),
                rows, ctx->rowsPerShard, ctx->shardCount,
                ctx->headsPerNgram, ctx->eosToken);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    Qwen4GatherPinnedPleKernel<<<dim3(ctx->ngramHeads, rows), 128, 0, cudaStreamPerThread>>>(
        static_cast<const int32_t *>(tokenIdsDevice),
        static_cast<const int32_t *>(historyDevice),
        ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets, ctx->dFp8Lut,
        static_cast<float *>(outputDevice),
        rows, ctx->rowsPerShard, ctx->shardCount,
        ctx->ngramHeads, ctx->headsPerNgram, ctx->ngramHeadDim, ctx->eosToken,
        ctx->pleFormat, ctx->rowBytes);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GatherPinnedPleFromHost(void *opaque, const int32_t *hostTokens, int32_t p1, int32_t p2,
                                             void *outputDevice, int rows) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !hostTokens || !outputDevice || rows <= 0 || rows > 65535) return false;
    const size_t totalInts = static_cast<size_t>(rows) + 2u;
    const size_t copyBytes = totalInts * sizeof(int32_t);
    std::lock_guard<std::mutex> lk(ctx->directMu);
    auto gather = [&](int32_t *host, int32_t *device, cudaEvent_t event, bool &armed) {
        host[0] = p1;
        host[1] = p2;
        std::memcpy(host + 2, hostTokens, size_t(rows) * sizeof(int32_t));
        if (cudaMemcpyAsync(device, host, copyBytes, cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const bool ok = FastllmCudaQwen4GatherPinnedPle(opaque, device + 2, device, outputDevice, rows);
        if (cudaEventRecord(event, cudaStreamPerThread) != cudaSuccess) {
            cudaGetLastError();
            cudaStreamSynchronize(cudaStreamPerThread);
            return false;
        }
        armed = true;
        return ok;
    };
    if (totalInts <= FastllmQwen4PinnedPleContext::kDirectRingMaxInts) {
        if (!ctx->hDirectRing) {
            const size_t ringBytes = static_cast<size_t>(FastllmQwen4PinnedPleContext::kDirectRingSlots) *
                FastllmQwen4PinnedPleContext::kDirectRingMaxInts * sizeof(int32_t);
            if (cudaHostAlloc(&ctx->hDirectRing, ringBytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&ctx->dDirectRing, ringBytes) != cudaSuccess) {
                cudaGetLastError();
                if (ctx->dDirectRing) { cudaFree(ctx->dDirectRing); ctx->dDirectRing = nullptr; }
                if (ctx->hDirectRing) { cudaFreeHost(ctx->hDirectRing); ctx->hDirectRing = nullptr; }
                return false;
            }
            for (auto &event : ctx->directRingEvents) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess) continue;
                cudaGetLastError();
                for (auto &created : ctx->directRingEvents) {
                    if (created) cudaEventDestroy(created);
                    created = nullptr;
                }
                cudaFree(ctx->dDirectRing);
                cudaFreeHost(ctx->hDirectRing);
                ctx->dDirectRing = nullptr;
                ctx->hDirectRing = nullptr;
                return false;
            }
        }
        const int slot = ctx->directRingCursor;
        ctx->directRingCursor = (slot + 1) % FastllmQwen4PinnedPleContext::kDirectRingSlots;
        auto &event = ctx->directRingEvents[slot];
        if (ctx->directRingArmed[slot]) {
            if (cudaEventSynchronize(event) != cudaSuccess) return false;
            ctx->directRingArmed[slot] = false;
        }
        const size_t slotOff = static_cast<size_t>(slot) * FastllmQwen4PinnedPleContext::kDirectRingMaxInts;
        int32_t *hSlot = ctx->hDirectRing + slotOff;
        int32_t *dSlot = ctx->dDirectRing + slotOff;
        return gather(hSlot, dSlot, event, ctx->directRingArmed[slot]);
    }
    if (ctx->directLargeArmed) {
        if (cudaEventSynchronize(ctx->directLargeEvent) != cudaSuccess) return false;
        ctx->directLargeArmed = false;
    }
    if (totalInts > ctx->directLargeCap) {
        const size_t newCap = std::max<size_t>(totalInts, 1024u);
        if (ctx->dDirectLarge) { cudaFree(ctx->dDirectLarge); ctx->dDirectLarge = nullptr; }
        if (ctx->hDirectLarge) { cudaFreeHost(ctx->hDirectLarge); ctx->hDirectLarge = nullptr; }
        ctx->directLargeCap = 0;
        if (cudaHostAlloc(&ctx->hDirectLarge, newCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&ctx->dDirectLarge, newCap * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            if (ctx->dDirectLarge) { cudaFree(ctx->dDirectLarge); ctx->dDirectLarge = nullptr; }
            if (ctx->hDirectLarge) { cudaFreeHost(ctx->hDirectLarge); ctx->hDirectLarge = nullptr; }
            return false;
        }
        if (!ctx->directLargeEvent &&
            cudaEventCreateWithFlags(&ctx->directLargeEvent, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        ctx->directLargeCap = newCap;
    }
    return gather(ctx->hDirectLarge, ctx->dDirectLarge, ctx->directLargeEvent, ctx->directLargeArmed);
}

namespace {
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPleIndependentKernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        const float * __restrict__ fp8Lut,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int ngramHeads, int headsPerNgram, int headDim,
        int pleFormat, size_t rowBytes) {
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    if (head >= ngramHeads || row >= rows) return;

    const int shifted[3] = {tokenIds[row], history[2 * row], history[2 * row + 1]};
    const int ngram = head / headsPerNgram + 2;
    uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(shifted[0])) * multipliers[0];
    for (int pos = 1; pos < ngram; ++pos) {
        mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(shifted[pos])) * multipliers[pos];
    }
    const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
    const int64_t vocab = headVocabSizes[head];
    int64_t rem = mixedSigned % vocab;
    if (rem < 0) rem += vocab;
    const int64_t hashRow = headOffsets[head] + rem;

    const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
    const int localRow = static_cast<int>(hashRow % rowsPerShard);
    if (shardIdx < 0 || shardIdx >= shardCount || localRow < 0 || localRow >= rowsPerShard) return;

    const uint8_t * __restrict__ srcRow = shardPtrs[shardIdx] + static_cast<size_t>(localRow) * rowBytes;
    float * __restrict__ dstRow = output + (static_cast<size_t>(row) * ngramHeads + head) * headDim;
    decode_pinned_ple_row_generic(srcRow, fp8Lut, dstRow, pleFormat, rowBytes, headDim, tid);
}
} // namespace

bool FastllmCudaQwen4GatherPinnedPleIndependent(void *opaque, const void *tokenIdsDevice, const void *historyDevice,
                                                void *outputDevice, int rows) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !tokenIdsDevice || !historyDevice || !outputDevice || rows <= 0 || rows > 65535) return false;
    Qwen4GatherPinnedPleIndependentKernel<<<dim3(ctx->ngramHeads, rows), 128, 0, cudaStreamPerThread>>>(
        static_cast<const int32_t *>(tokenIdsDevice),
        static_cast<const int32_t *>(historyDevice),
        ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets, ctx->dFp8Lut,
        static_cast<float *>(outputDevice),
        rows, ctx->rowsPerShard, ctx->shardCount,
        ctx->ngramHeads, ctx->headsPerNgram, ctx->ngramHeadDim,
        ctx->pleFormat, ctx->rowBytes);
    return cudaGetLastError() == cudaSuccess;
}

namespace {
void PleGatherWorkerLoop(FastllmQwen4PinnedPleContext *ctx, int workerId, int numWorkers) {
    cudaSetDevice(ctx->device);
    uint64_t seenGen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(ctx->poolMu);
            ctx->poolCv.wait(lk, [&]() { return ctx->stopPool || ctx->jobGen != seenGen; });
            if (ctx->stopPool) return;
            seenGen = ctx->jobGen;
        }
        const int rows = ctx->pendingRows;
        const int rBeg = (rows * workerId) / numWorkers;
        const int rEnd = (rows * (workerId + 1)) / numWorkers;
        const int32_t *tokIds = ctx->asyncHostTokens.data();
        const int h0 = ctx->asyncP1;
        const int h1 = ctx->asyncP2;
        const int eos = ctx->eosToken;
        const int ngramHeads = ctx->ngramHeads;
        const int headsPerNgram = ctx->headsPerNgram;
        const int rowsPerShard = ctx->rowsPerShard;
        const int shardCount = ctx->shardCount;
        const size_t rowBytes = ctx->rowBytes;
        const size_t tokenBytes = static_cast<size_t>(ngramHeads) * rowBytes;
        const uint64_t m0 = ctx->hMultipliers[0], m1 = ctx->hMultipliers[1], m2 = ctx->hMultipliers[2];
        const int64_t *vocabs = ctx->hHeadVocabSizes.data();
        const int64_t *offs = ctx->hHeadOffsets.data();
        const uint8_t *const *shards = ctx->hShardPtrs.data();
        uint8_t *dstBase = ctx->hRawPinned;

        for (int row = rBeg; row < rEnd; ++row) {
            const int tok = tokIds[row];
            const int p1 = (row >= 1) ? tokIds[row - 1] : h0;
            const int p2 = (row >= 1 && tokIds[row - 1] == eos)
                ? eos
                : ((row >= 2) ? tokIds[row - 2] : ((row == 1) ? h0 : h1));
            const uint64_t b0 = static_cast<uint64_t>(static_cast<int64_t>(tok)) * m0;
            const uint64_t b1 = b0 ^ (static_cast<uint64_t>(static_cast<int64_t>(p1)) * m1);
            const uint64_t b2 = b1 ^ (static_cast<uint64_t>(static_cast<int64_t>(p2)) * m2);
            uint8_t *rowDst = dstBase + static_cast<size_t>(row) * tokenBytes;
            for (int head = 0; head < ngramHeads; ++head) {
                const uint64_t mixedBits = (head < headsPerNgram) ? b1 : b2;
                const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
                const int64_t vocab = vocabs[head];
                int64_t rem = mixedSigned % vocab;
                if (rem < 0) rem += vocab;
                const int64_t hashRow = offs[head] + rem;
                const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
                const int localRow = static_cast<int>(hashRow % rowsPerShard);
                uint8_t *dst = rowDst + static_cast<size_t>(head) * rowBytes;
                if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
                    std::memcpy(dst, shards[shardIdx] + static_cast<size_t>(localRow) * rowBytes, rowBytes);
                } else {
                    std::memset(dst, 0, rowBytes);
                }
            }
        }

        bool isLast = false;
        {
            std::lock_guard<std::mutex> lk(ctx->poolMu);
            if (--ctx->workersRemaining == 0) isLast = true;
        }
        if (isLast) {
            bool ok = true;
            if (ctx->hasConsumedEvent) {
                if (cudaStreamWaitEvent(ctx->asyncStream, ctx->dRawConsumedEvent, 0) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                }
            }
            if (ok) {
                if (cudaMemcpyAsync(ctx->dRaw, ctx->hRawPinned, static_cast<size_t>(rows) * tokenBytes,
                                    cudaMemcpyHostToDevice, ctx->asyncStream) != cudaSuccess ||
                    cudaEventRecord(ctx->asyncDoneEvent, ctx->asyncStream) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                }
            }
            {
                std::lock_guard<std::mutex> lk(ctx->poolMu);
                ctx->dmaOk = ok;
                if (ok) ctx->hasDmaEvent = true;
                ctx->dmaReady = true;
            }
            ctx->doneCv.notify_all();
        }
    }
}
} // namespace

bool FastllmCudaQwen4PrefetchPinnedPleHalfAsync(
        void *opaque, const int32_t *hostTokenIds, int32_t p1, int32_t p2,
        void *outputHalfDevice, int rows) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !hostTokenIds || !outputHalfDevice || rows < 32 || rows > 65535) return false;
    if (ctx->ngramHeadDim != 128 || ctx->ngramHeads != 16 ||
        ctx->ngramHeads != 2 * ctx->headsPerNgram ||
        (reinterpret_cast<uintptr_t>(outputHalfDevice) & 15u) != 0u) {
        return false;
    }
    if (ctx->pleFormat != FASTLLM_QWEN4_PLE_FP8_E4M3 &&
        ctx->pleFormat != FASTLLM_QWEN4_PLE_Q8_0 &&
        ctx->pleFormat != FASTLLM_QWEN4_PLE_IQ4_NL) {
        return false;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3 && !ctx->shardsAligned16) {
        return false;
    }

    if (!ctx->asyncStream) {
        if (cudaStreamCreateWithFlags(&ctx->asyncStream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx->asyncDoneEvent, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx->dRawConsumedEvent, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    // Wait for any previous background gather/DMA to complete before touching hRawPinned.
    {
        std::unique_lock<std::mutex> lk(ctx->poolMu);
        ctx->doneCv.wait(lk, [&]() { return ctx->dmaReady; });
    }
    if (ctx->hasDmaEvent) {
        cudaEventSynchronize(ctx->asyncDoneEvent);
        ctx->hasDmaEvent = false;
    }

    // For short/medium prefills (<= 2048 tokens) on aligned IQ4_NL, direct mapped-host
    // GPU gather on asyncStream (~0.30 ms at 1K) avoids host thread-pool wakeup (~1.5 ms)
    // and completes well inside Layer 0 (~2.0 ms). Larger chunks (e.g. 8K) use multi-thread
    // CPU compressed gather + Copy Engine DMA (~47 GB/s) overlapped behind Layer 0 (~11 ms)
    // with zero SM contention.
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL && ctx->shardsAligned8 && rows <= 2048) {
        const size_t totalInts = static_cast<size_t>(rows) + 2u;
        if (totalInts > ctx->asyncTokCap) {
            const size_t newCap = std::max<size_t>(totalInts, 2050u);
            if (ctx->dAsyncTok) { cudaFree(ctx->dAsyncTok); ctx->dAsyncTok = nullptr; }
            if (ctx->hAsyncTokPinned) { cudaFreeHost(ctx->hAsyncTokPinned); ctx->hAsyncTokPinned = nullptr; }
            ctx->asyncTokCap = 0;
            if (cudaHostAlloc(&ctx->hAsyncTokPinned, newCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&ctx->dAsyncTok, newCap * sizeof(int32_t)) != cudaSuccess) {
                cudaGetLastError();
                if (ctx->dAsyncTok) { cudaFree(ctx->dAsyncTok); ctx->dAsyncTok = nullptr; }
                if (ctx->hAsyncTokPinned) { cudaFreeHost(ctx->hAsyncTokPinned); ctx->hAsyncTokPinned = nullptr; }
                return false;
            }
            ctx->asyncTokCap = newCap;
        }
        ctx->hAsyncTokPinned[0] = p1;
        ctx->hAsyncTokPinned[1] = p2;
        std::memcpy(ctx->hAsyncTokPinned + 2, hostTokenIds, static_cast<size_t>(rows) * sizeof(int32_t));
        if (cudaMemcpyAsync(ctx->dAsyncTok, ctx->hAsyncTokPinned, totalInts * sizeof(int32_t),
                            cudaMemcpyHostToDevice, ctx->asyncStream) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        Qwen4GatherPinnedPle128IQ4NLKernel<<<rows, 128, 0, ctx->asyncStream>>>(
            ctx->dAsyncTok + 2, ctx->dAsyncTok,
            ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets,
            static_cast<half *>(outputHalfDevice),
            rows, ctx->rowsPerShard, ctx->shardCount, ctx->headsPerNgram, ctx->eosToken);
        if (cudaGetLastError() != cudaSuccess ||
            cudaEventRecord(ctx->asyncDoneEvent, ctx->asyncStream) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        ctx->pendingOutHalf = outputHalfDevice;
        ctx->pendingRows = rows;
        ctx->asyncDirectHalf = true;
        ctx->hasDmaEvent = true;
        ctx->asyncInFlight = true;
        return true;
    }

    const size_t tokenBytes = static_cast<size_t>(ctx->ngramHeads) * ctx->rowBytes;
    const size_t needBytes = static_cast<size_t>(rows) * tokenBytes;
    if (needBytes > ctx->hRawCap) {
        if (ctx->hRawPinned) { cudaFreeHost(ctx->hRawPinned); ctx->hRawPinned = nullptr; }
        const size_t newCap = std::max<size_t>(needBytes, size_t(16384) * tokenBytes);
        if (cudaHostAlloc(&ctx->hRawPinned, newCap, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            ctx->hRawCap = 0;
            return false;
        }
        ctx->hRawCap = newCap;
    }
    if (needBytes > ctx->dRawCap) {
        if (ctx->dRaw) { cudaFree(ctx->dRaw); ctx->dRaw = nullptr; }
        const size_t newCap = std::max<size_t>(needBytes, size_t(16384) * tokenBytes);
        if (cudaMalloc(&ctx->dRaw, newCap) != cudaSuccess) {
            cudaGetLastError();
            ctx->dRawCap = 0;
            return false;
        }
        ctx->dRawCap = newCap;
    }

    if (ctx->workers.empty()) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        const int nThreads = std::min(16, std::max(1, hw / 4));
        ctx->workers.reserve(nThreads);
        for (int w = 0; w < nThreads; ++w) {
            ctx->workers.emplace_back(PleGatherWorkerLoop, ctx, w, nThreads);
        }
    }

    ctx->asyncHostTokens.assign(hostTokenIds, hostTokenIds + rows);
    ctx->asyncP1 = p1;
    ctx->asyncP2 = p2;
    ctx->pendingOutHalf = outputHalfDevice;
    ctx->pendingRows = rows;
    ctx->asyncDirectHalf = false;
    ctx->asyncInFlight = true;

    {
        std::lock_guard<std::mutex> lk(ctx->poolMu);
        ctx->workersRemaining = static_cast<int>(ctx->workers.size());
        ctx->dmaReady = false;
        ctx->dmaOk = false;
        ++ctx->jobGen;
    }
    ctx->poolCv.notify_all();
    return true;
}

bool FastllmCudaQwen4WaitPinnedPleAsync(void *opaque) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !ctx->asyncDoneEvent) return false;
    if (!ctx->asyncInFlight) return true;
    if (ctx->asyncDirectHalf) {
        ctx->asyncInFlight = false;
        ctx->asyncDirectHalf = false;
        if (cudaStreamWaitEvent(cudaStreamPerThread, ctx->asyncDoneEvent, 0) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    {
        std::unique_lock<std::mutex> lk(ctx->poolMu);
        ctx->doneCv.wait(lk, [&]() { return ctx->dmaReady; });
    }
    ctx->asyncInFlight = false;
    if (!ctx->dmaOk) return false;
    if (cudaStreamWaitEvent(cudaStreamPerThread, ctx->asyncDoneEvent, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3) {
        const size_t totalVec16 = (size_t(ctx->pendingRows) * size_t(ctx->ngramHeads) * size_t(ctx->ngramHeadDim)) >> 4;
        Qwen4DecodeRawFp8ToHalfKernel<<<(totalVec16 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            ctx->dRaw, ctx->dFp8Lut, static_cast<half *>(ctx->pendingOutHalf), totalVec16);
    } else if (ctx->pleFormat == FASTLLM_QWEN4_PLE_Q8_0) {
        const size_t totalBlocks = (size_t(ctx->pendingRows) * size_t(ctx->ngramHeads) * size_t(ctx->ngramHeadDim)) >> 5;
        Qwen4DecodeRawQ8ToHalfKernel<<<(totalBlocks * 8u + 255u) / 256u, 256, 0, cudaStreamPerThread>>>(
            ctx->dRaw, static_cast<half *>(ctx->pendingOutHalf), totalBlocks);
    } else if (ctx->pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL) {
        const size_t totalBlocks = (size_t(ctx->pendingRows) * size_t(ctx->ngramHeads) * size_t(ctx->ngramHeadDim)) >> 5;
        Qwen4DecodeRawIQ4NLToHalfKernel<<<(totalBlocks * 8u + 255u) / 256u, 256, 0, cudaStreamPerThread>>>(
            ctx->dRaw, static_cast<half *>(ctx->pendingOutHalf), totalBlocks);
    } else {
        return false;
    }
    if (cudaEventRecord(ctx->dRawConsumedEvent, cudaStreamPerThread) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess) {
        return false;
    }
    ctx->hasConsumedEvent = true;
    return true;
}

void FastllmCudaQwen4SyncPinnedPleAsync(void *opaque) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx) return;
    if (ctx->asyncInFlight) {
        std::unique_lock<std::mutex> lk(ctx->poolMu);
        ctx->doneCv.wait(lk, [&]() { return ctx->dmaReady; });
        ctx->asyncInFlight = false;
    }
    if (ctx->hasDmaEvent && ctx->asyncDoneEvent) {
        cudaEventSynchronize(ctx->asyncDoneEvent);
        ctx->hasDmaEvent = false;
    }
}
