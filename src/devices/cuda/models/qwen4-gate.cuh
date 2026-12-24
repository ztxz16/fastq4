#pragma once
#include "qwen4-route.cuh"
#include "devices/cuda/fp8-sm70.cuh"
#include "../linear/nvfp4-gate-s884.cuh"
#include "devices/cuda/mma16816.cuh"

// Keep the device passes in sync with DecodeFusion::hasLocalKernels.
// The host pass needs the declarations for all supported images.
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
#define QWEN4_LOCAL_FUSION_IMAGE 1
#else
#define QWEN4_LOCAL_FUSION_IMAGE 0
#endif

// Ada and Blackwell use the same m16n8k16 half MMA register layout.
// Packed FP32 arithmetic is still restricted to Blackwell.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
#define QWEN4_VERIFY_MMA 1
#else
#define QWEN4_VERIFY_MMA 0
#endif

#if CUDART_VERSION >= 12000 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define FASTQ4_GRID_CONSTANT __grid_constant__
#else
#define FASTQ4_GRID_CONSTANT
#endif

namespace q4core::mma16816 {
// The dense checkpoint supplies independent, row-major [N,K] expert matrices.
// Load a quad's 32 K elements directly, with the same K permutation for W and X.
template<int K, int Splits>
__device__ __forceinline__ void halfExpert(float *acc, const uint8_t *weights, int tile,
                                           const half *x, int split) {
    static_assert(K % (32 * Splits) == 0);
    const int lane = threadIdx.x & 31;
    const half *w = reinterpret_cast<const half *>(weights) + (tile * 32 + (lane >> 2)) * K;
#pragma unroll 2
    for (int k = split * 32 + (lane & 3) * 8; k < K; k += Splits * 32) {
        const uint4 a = x ? __ldg(reinterpret_cast<const uint4 *>(x + k)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const half *p = w + j * 16 * K + k;
            const uint4 lo = __ldg(reinterpret_cast<const uint4 *>(p));
            const uint4 hi = __ldg(reinterpret_cast<const uint4 *>(p + 8 * K));
            mma(acc + 4 * j, lo.x, hi.x, lo.y, hi.y, a.x, a.y);
            mma(acc + 4 * j, lo.z, hi.z, lo.w, hi.w, a.z, a.w);
        }
    }
}

template<int K, int Splits>
__device__ __forceinline__ void fp8Expert(float *, const uint8_t *, const float *, int, const half *, int);
} // namespace q4core::mma16816

namespace q4core::qwen4 {
namespace {
template <int Pair>
__device__ __forceinline__ unsigned DecodePairFast(unsigned word, half2 sc14) {
    const unsigned pair = word >> (4 * Pair);
    const unsigned bits = ((pair << 12) & 0x80008000u) | ((pair << 9) & 0x0e000e00u);
    half2 weights;
    memcpy(&weights, &bits, sizeof(weights));
    weights = __hmul2(weights, sc14);
    unsigned packed;
    memcpy(&packed, &weights, sizeof(packed));
    return packed;
}

__device__ __forceinline__ void Decode2E4M3Scale14(
        uint16_t u01, half2 gPow8, half2 kPow14, half2 &sc0, half2 &sc1) {
    const uint32_t packed = ((uint32_t(u01) & 0xffu) << 7) | ((uint32_t(u01) & 0xff00u) << 15);
    half2 h;
    memcpy(&h, &packed, 4);
    h = __hmul2(__hmul2(h, gPow8), kPow14);
    sc0 = __low2half2(h);
    sc1 = __high2half2(h);
}

__device__ __forceinline__ uint4 LoadGlobalCsU4(const uint4 *p) {
    uint4 v{0u, 0u, 0u, 0u};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ uint16_t LoadGlobalCsU16(const uint16_t *p) {
    uint16_t v = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
#else
    v = *p;
#endif
    return v;
}

// Capture expert addresses by value. Each node owns its 2 KiB table, so eager
// and graph execution need neither a device-side mirror nor a host route read.
struct HalfExpertTable {
    const uint8_t *ptrs[256];
    __device__ const uint8_t *operator[](int id) const { return ptrs[id]; }
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// Each Volta quad pair owns eight output columns. One warp reads a 32x32
// row-major tile once for all active routes of this expert. Fold the E4M3
// exponent correction into the per-block scale after the FP32 MMA sum.
template<int K>
__device__ __forceinline__ void Sm70Fp8ExpertTile(
        const uint8_t *weight, const float *scales, const half *input,
        int tile, int col, int split, float (&acc)[8]) {
    constexpr int blocks = K / 128;
    const auto *w = weight + size_t(tile * 32 + col) * K + split * 32;
    const auto *s = scales + (tile / 4) * blocks;
#pragma unroll 2
    for (int block = 0; block < blocks; ++block) {
        const auto *p = reinterpret_cast<const uint4 *>(w + block * 128);
        uint4 a, b;
        if constexpr (K == 2048) {
            // Adjacent lanes own adjacent rows. Read both halves of the
            // same 32-byte sector together, then exchange the inner halves.
            const int odd = threadIdx.x & 1;
            const auto *pair = p - odd * (K / 16 - 1);
            const uint4 lo = __ldcs(pair), hi = __ldcs(pair + K / 16);
            uint4 other = odd ? lo : hi;
            other.x = __shfl_xor_sync(0xffffffffu, other.x, 1);
            other.y = __shfl_xor_sync(0xffffffffu, other.y, 1);
            other.z = __shfl_xor_sync(0xffffffffu, other.z, 1);
            other.w = __shfl_xor_sync(0xffffffffu, other.w, 1);
            a = odd ? other : lo;
            b = odd ? hi : other;
        } else {
            a = __ldcs(p);
            b = __ldcs(p + 1);
        }
        const uint32_t bytes[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const auto *x = reinterpret_cast<const uint4 *>(input + block * 128 + split * 32);
        const uint4 values[4] = {__ldg(x), __ldg(x + 1), __ldg(x + 2), __ldg(x + 3)};
        float part[8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            half2 lo, hi;
            fp8sm70::fp8_decode_quad(bytes[j], lo, hi);
            unsigned l, h;
            memcpy(&l, &lo, sizeof(l));
            memcpy(&h, &hi, sizeof(h));
            const uint4 v = values[j / 2];
            s884gate::Accumulate((j & 1) ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y), l, h, part);
        }
        const float scale = __ldg(s + block) * 256.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(part[j], scale, acc[j]);
    }
}
#endif

template <int kInter = 128, int kSplitWarps = 8, bool Fp8 = false, typename Table = uint8_t **,
          int Span = 4, bool SharedFp8 = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
// Leave room for three resident CTAs when verifying NVFP4 experts on Ada.
__global__ __launch_bounds__(64 * kSplitWarps, (kInter == 512 && kSplitWarps == 4 && !Fp8) ? 3 : 2)
#else
__global__ __launch_bounds__(64 * kSplitWarps, 2)
#endif
void Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel(
        const FASTQ4_GRID_CONSTANT Table gateTable,
        const half * __restrict__ xHalfBase,
        const half * __restrict__ zeroRow,
        Sm70MoeRouteMeta * __restrict__ meta,
        half * __restrict__ routedAct, float *const *blockScales = nullptr) {
#if QWEN4_LOCAL_FUSION_IMAGE

    constexpr int kHidden = 2048;
    constexpr int kN = 2 * kInter;
    constexpr int kTilesPerSide = kInter / 32;
    const int u = blockIdx.z;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    // Volta accepts one tile of up to eight rows. Its routes are contiguous.
    const auto &local = *meta;
#else
    const int group = blockIdx.y;
    const auto &local = meta[group];
#endif
    if (u >= local.numUnique) return;
    const int expertId = local.uniqueExperts[u];
    const int start = local.uniqueOffsets[u];
    int cnt = local.uniqueOffsets[u + 1] - start;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    auto indexFor = [=](int i) { return start + i; };
#else
    // Assign disjoint octets of one expert to the tiles containing
    // their first token. Scatter directly back into the original route order.
    const int base = group & ~(Span - 1);
    int spans[Span] = {};
    int skip = 0;
    if (gridDim.y > 1) {
#pragma unroll
        for (int t = 0; t < Span; ++t) {
            if (base + t < gridDim.y) spans[t] = meta[base+t].spans[expertId];
            if (base + t < group) skip -= spans[t] & 15;
        }
        skip &= 7;
        if (skip >= cnt) return;
        cnt = -skip;
#pragma unroll
        for (int t = 0; t < Span; ++t) if (base + t >= group) cnt += spans[t] & 15;
        cnt = min(cnt, 8);
    }
    auto indexFor = [&](int i) {
        int at = i + skip;
        int dst = start + i;
#pragma unroll
        for (int t = 0; t < Span; ++t) {
            if (base + t < group || at < 0) continue;
            const int n = spans[t] & 15;
            if (at < n) dst = (base + t) * 64 + (spans[t] >> 4) + at;
            at -= n;
        }
        return dst;
    };
#endif

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int side = warp / kSplitWarps;
    const int split = warp % kSplitWarps;

    const uint8_t * __restrict__ basePtr = gateTable[expertId];
    const int tile = blockIdx.x + side * kTilesPerSide;
#if QWEN4_VERIFY_MMA
    const int token=lane>>2;
    int src = 0;
    if (token < cnt) {
        const int pos = indexFor(token);
        src = (pos >> 6) * 8 + meta[pos >> 6].routeTokens[pos & 63];
    }
    if (SharedFp8 && blockIdx.x == 0 && tid < 8) {
        auto *head = meta + base;
        int jobId = tid == 0 ? atomicAdd(&head->downCount, 1) : 0;
        jobId = __shfl_sync(0xff, jobId, 0);
        Fp8DownJob &job = DownJobs(head)[jobId];
        if (tid == 0) {
            job.expert = expertId;
            job.count = cnt;
        }
        if (tid < cnt) job.slots[tid] = indexFor(tid);
    }
    const half *x = nullptr;
    if (token < cnt) {
        if constexpr (SharedFp8) x = meta[src / 8].inputHalf[src % 8];
        else x = xHalfBase + size_t(src) * kHidden;
    }
    float acc[8]={};
    if constexpr (std::is_same_v<Table, HalfExpertTable>) {
        mma16816::halfExpert<kHidden, kSplitWarps>(acc, basePtr, tile, x, split);
    } else if constexpr (Fp8) {
        mma16816::fp8Expert<kHidden, kSplitWarps>(acc, basePtr, blockScales[expertId], tile, x, split);
    } else {
        mma16816::expert<kHidden,kN,kSplitWarps>(acc,basePtr,tile,x,split);
    }
    __shared__ float partial[2][kSplitWarps][8][SharedFp8 ? 36 : 32];
#pragma unroll
    for(int i=0;i<8;++i)
        partial[side][split][2*(lane&3)+(i&1)][token+8*(i>>1)]=acc[i];
#else
    constexpr int kPairGroups = 64;
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    float acc[8] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    if constexpr (Fp8) {
        static_assert(kSplitWarps == 4);
        const int token = meta->routeTokens[start + (owner < cnt ? owner : 0)];
        Sm70Fp8ExpertTile<kHidden>(basePtr, blockScales[expertId], xHalfBase + size_t(token) * kHidden,
                                  tile, col, split, acc);
    } else
#endif
    {
        const uint4 * __restrict__ words128 =
            reinterpret_cast<const uint4 *>(basePtr) + size_t(tile) * kPairGroups * 32 + col;
        const uint16_t * __restrict__ scales16 =
            reinterpret_cast<const uint16_t *>(basePtr + size_t(kN) * kHidden / 2) + size_t(tile) * kPairGroups * 32 + col;
        const float * __restrict__ globalPerTile =
            reinterpret_cast<const float *>(basePtr + size_t(kN) * kHidden / 2 + size_t(kN) * (kHidden / 16));
        const half2 gPow8 = __float2half2_rn(__ldg(globalPerTile + tile) * 256.0f);
        const half2 kPow14 = __float2half2_rn(16384.0f);

        const half * __restrict__ xHalfRow =
            (owner < cnt) ? (xHalfBase + size_t(meta->routeTokens[start + owner]) * kHidden) : zeroRow;

        uint4 w0 = LoadGlobalCsU4(words128 + split * 32);
        uint16_t s0 = LoadGlobalCsU16(scales16 + split * 32);
        const int kOff0 = split * 32;
        uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff0));
        uint4 b0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff0 + 8));
        uint4 c0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff0 + 16));
        uint4 d0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff0 + 24));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#pragma unroll 1
#else
#pragma unroll 2
#endif
        for (int it = 0; it < (kPairGroups / kSplitWarps) - 1; ++it) {
            const int pg = split + (it + 1) * kSplitWarps;
            const uint4 w1 = LoadGlobalCsU4(words128 + pg * 32);
            const uint16_t s1 = LoadGlobalCsU16(scales16 + pg * 32);
            const int kOff1 = pg * 32;
            const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff1));
            const uint4 b1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff1 + 8));
            const uint4 c1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff1 + 16));
            const uint4 d1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff1 + 24));
            half2 scA, scB;
            Decode2E4M3Scale14(s0, gPow8, kPow14, scA, scB);
            s884gate::Accumulate(make_uint2(a0.x, a0.y), DecodePairFast<0>(w0.x, scA), DecodePairFast<1>(w0.x, scA), acc);
            s884gate::Accumulate(make_uint2(a0.z, a0.w), DecodePairFast<2>(w0.x, scA), DecodePairFast<3>(w0.x, scA), acc);
            s884gate::Accumulate(make_uint2(b0.x, b0.y), DecodePairFast<0>(w0.y, scA), DecodePairFast<1>(w0.y, scA), acc);
            s884gate::Accumulate(make_uint2(b0.z, b0.w), DecodePairFast<2>(w0.y, scA), DecodePairFast<3>(w0.y, scA), acc);
            s884gate::Accumulate(make_uint2(c0.x, c0.y), DecodePairFast<0>(w0.z, scB), DecodePairFast<1>(w0.z, scB), acc);
            s884gate::Accumulate(make_uint2(c0.z, c0.w), DecodePairFast<2>(w0.z, scB), DecodePairFast<3>(w0.z, scB), acc);
            s884gate::Accumulate(make_uint2(d0.x, d0.y), DecodePairFast<0>(w0.w, scB), DecodePairFast<1>(w0.w, scB), acc);
            s884gate::Accumulate(make_uint2(d0.z, d0.w), DecodePairFast<2>(w0.w, scB), DecodePairFast<3>(w0.w, scB), acc);
            w0 = w1; s0 = s1; a0 = a1; b0 = b1; c0 = c1; d0 = d1;
        }
        {
            half2 scA, scB;
            Decode2E4M3Scale14(s0, gPow8, kPow14, scA, scB);
            s884gate::Accumulate(make_uint2(a0.x, a0.y), DecodePairFast<0>(w0.x, scA), DecodePairFast<1>(w0.x, scA), acc);
            s884gate::Accumulate(make_uint2(a0.z, a0.w), DecodePairFast<2>(w0.x, scA), DecodePairFast<3>(w0.x, scA), acc);
            s884gate::Accumulate(make_uint2(b0.x, b0.y), DecodePairFast<0>(w0.y, scA), DecodePairFast<1>(w0.y, scA), acc);
            s884gate::Accumulate(make_uint2(b0.z, b0.w), DecodePairFast<2>(w0.y, scA), DecodePairFast<3>(w0.y, scA), acc);
            s884gate::Accumulate(make_uint2(c0.x, c0.y), DecodePairFast<0>(w0.z, scB), DecodePairFast<1>(w0.z, scB), acc);
            s884gate::Accumulate(make_uint2(c0.z, c0.w), DecodePairFast<2>(w0.z, scB), DecodePairFast<3>(w0.z, scB), acc);
            s884gate::Accumulate(make_uint2(d0.x, d0.y), DecodePairFast<0>(w0.w, scB), DecodePairFast<1>(w0.w, scB), acc);
            s884gate::Accumulate(make_uint2(d0.z, d0.w), DecodePairFast<2>(w0.w, scB), DecodePairFast<3>(w0.w, scB), acc);
        }
    }

    __shared__ float partial[2][kSplitWarps][8][32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (lane & 1) + ((lane & 16) >> 2) + (i & 2);
        const int c = (lane & 12) * 2 + (lane & 2) + (i & 5);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        // Rows beyond cnt are zero padded and ignored after the barrier.
        partial[side][split][r][c] = acc[i];
#else
        if (r < cnt) partial[side][split][r][c] = acc[i];
#endif
    }
#endif
    __syncthreads();

    const int totalOut = cnt * 32;
    if (tid < totalOut) {
        const int r = tid >> 5;
        const int c = tid & 31;
        auto reduce = [&](int j) {
            if constexpr (kSplitWarps == 4) {
                return (partial[j][0][r][c] + partial[j][2][r][c]) +
                       (partial[j][1][r][c] + partial[j][3][r][c]);
            } else {
                return ((partial[j][0][r][c] + partial[j][4][r][c]) + (partial[j][2][r][c] + partial[j][6][r][c])) +
                       ((partial[j][1][r][c] + partial[j][5][r][c]) + (partial[j][3][r][c] + partial[j][7][r][c]));
            }
        };
        float gate = reduce(0), up = reduce(1);
        gate = float(__float2half_rn(gate));
        up = float(__float2half_rn(up));
        const float act = (gate / (1.0f + __expf(-gate))) * up;
        routedAct[size_t(indexFor(r)) * kInter + blockIdx.x * 32 + c] = __float2half_rn(act);
    }
#endif
}


template<int Span>
inline void launchSharedFp8Gate(uint8_t **weights, Sm70MoeRouteMeta *meta, half *out, int tiles, cudaStream_t stream) {
    Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel<512, 4, false, uint8_t **, Span, true>
        <<<dim3(16, tiles, 64), 256, 0, stream>>>(weights, nullptr, nullptr, meta, out);
}
} // namespace
} // namespace q4core::qwen4
