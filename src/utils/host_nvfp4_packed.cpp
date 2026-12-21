#include "core/runtime.h"
#include "devices/cpu/alivethreadpool.h"
#include "utils/host_nvfp4.h"
#include "utils/utils.h"
#include "host_nvfp4_prefill.h"

namespace q4core {
// Packed gate/up pairs and down rows share the checkpoint's expert layout.
// Single-shard workers compute both projections with local scratch. Multiple
// shards exchange gate results once before computing disjoint down rows.
namespace {

static inline void SpinBarrier(PaddedAtomicInt &counter, int target) {
    counter.value.fetch_add(1, std::memory_order_acq_rel);
    while (counter.value.load(std::memory_order_acquire) < target) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
}

static inline uint16_t FloatToBf16Rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline void ConvertFp32ToBf16Range(const float *src, uint16_t *dst, size_t count) {
    size_t i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    for (; i + 32 <= count; i += 32) {
        const __m512 a = _mm512_loadu_ps(src + i);
        const __m512 b = _mm512_loadu_ps(src + i + 16);
        _mm512_storeu_si512(dst + i, (__m512i)_mm512_cvtne2ps_pbh(b, a));
    }
#endif
    for (; i < count; ++i) dst[i] = FloatToBf16Rne(src[i]);
}

#if defined(__AVX512BF16__) && defined(__AVX512F__)
static inline __m512bh DecodeTwoPackedBlocksToBf16(const uint8_t *blk0, const float *halfTable,
                                                   __m128i lut, __m128i mask0f) {
    uint64_t q0, q1;
    std::memcpy(&q0, blk0, sizeof(uint64_t));
    std::memcpy(&q1, blk0 + 9, sizeof(uint64_t));
    const __m128i raw = _mm_set_epi64x(static_cast<long long>(q1), static_cast<long long>(q0));
    const __m128i lo = _mm_and_si128(raw, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i i0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
    const __m128i i1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
    const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i0)),
                                    _mm512_set1_ps(halfTable[blk0[8]]));
    const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i1)),
                                    _mm512_set1_ps(halfTable[blk0[17]]));
    return _mm512_cvtne2ps_pbh(w1, w0);
}

template <int NR>
static void PackedGateUpShardAVX512BF16(const uint8_t *gateShard, int pairCount, int interOffset,
                                        const uint16_t *bf16Input, int bf16Stride, const int *order, int topk,
                                        uint16_t *midBfDst, int midStride, int hidden) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    const __m128i lut = NVFP4LutI8();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int hBlocks = hidden / 16;
    const size_t rowStride = sizeof(float) + size_t(hBlocks) * 9;

    const uint16_t *xp[NR];
    for (int r = 0; r < NR; ++r) {
        const int tok = order[r] / topk;
        xp[r] = bf16Input + size_t(tok) * bf16Stride;
    }

    float gGlobal = 1.0f, uGlobal = 1.0f;
    if (pairCount > 0) {
        std::memcpy(&gGlobal, gateShard, sizeof(float));
        std::memcpy(&uGlobal, gateShard + rowStride, sizeof(float));
    }
    alignas(64) float gTable[256], uTable[256];
    const __m512 gv = _mm512_set1_ps(0.5f * gGlobal), uv = _mm512_set1_ps(0.5f * uGlobal);
    for (int j = 0; j < 256; j += 16) {
        const __m512 v = _mm512_loadu_ps(e4m3.dict + j);
        _mm512_store_ps(gTable + j, _mm512_mul_ps(v, gv));
        _mm512_store_ps(uTable + j, _mm512_mul_ps(v, uv));
    }

    int i = 0;
    if constexpr (NR <= 6) {
        for (; i + 2 <= pairCount; i += 2) {
            const uint8_t *pG0 = gateShard + size_t(2 * i + 0) * rowStride + sizeof(float);
            const uint8_t *pU0 = gateShard + size_t(2 * i + 1) * rowStride + sizeof(float);
            const uint8_t *pG1 = gateShard + size_t(2 * i + 2) * rowStride + sizeof(float);
            const uint8_t *pU1 = gateShard + size_t(2 * i + 3) * rowStride + sizeof(float);
            __m512 aG0[NR], aU0[NR], aG1[NR], aU1[NR];
            for (int r = 0; r < NR; ++r) aG0[r] = aU0[r] = aG1[r] = aU1[r] = _mm512_setzero_ps();
            for (int b = 0; b < hBlocks; b += 2) {
                if (i + 3 < pairCount && (b & 7) == 0) {
                    _mm_prefetch(reinterpret_cast<const char *>(pG0 + 4 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pU0 + 4 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pG1 + 4 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pU1 + 4 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                }
                const __m512bh wG0 = DecodeTwoPackedBlocksToBf16(pG0 + size_t(b) * 9, gTable, lut, mask0f);
                const __m512bh wU0 = DecodeTwoPackedBlocksToBf16(pU0 + size_t(b) * 9, uTable, lut, mask0f);
                const __m512bh wG1 = DecodeTwoPackedBlocksToBf16(pG1 + size_t(b) * 9, gTable, lut, mask0f);
                const __m512bh wU1 = DecodeTwoPackedBlocksToBf16(pU1 + size_t(b) * 9, uTable, lut, mask0f);
                for (int r = 0; r < NR; ++r) {
                    const __m512bh xv = (__m512bh)_mm512_loadu_si512(xp[r] + b * 16);
                    aG0[r] = _mm512_dpbf16_ps(aG0[r], xv, wG0);
                    aU0[r] = _mm512_dpbf16_ps(aU0[r], xv, wU0);
                    aG1[r] = _mm512_dpbf16_ps(aG1[r], xv, wG1);
                    aU1[r] = _mm512_dpbf16_ps(aU1[r], xv, wU1);
                }
            }
            float g0v[NR], u0v[NR], g1v[NR], u1v[NR];
            for (int r = 0; r < NR; ++r) {
                g0v[r] = _mm512_reduce_add_ps(aG0[r]);
                u0v[r] = _mm512_reduce_add_ps(aU0[r]);
                g1v[r] = _mm512_reduce_add_ps(aG1[r]);
                u1v[r] = _mm512_reduce_add_ps(aU1[r]);
            }
            for (int r = 0; r < NR; ++r) {
                midBfDst[size_t(r) * midStride + interOffset + i + 0] = FloatToBf16Rne((g0v[r] / (1.0f + std::exp(-g0v[r]))) * u0v[r]);
                midBfDst[size_t(r) * midStride + interOffset + i + 1] = FloatToBf16Rne((g1v[r] / (1.0f + std::exp(-g1v[r]))) * u1v[r]);
            }
        }
    }
    for (; i < pairCount; ++i) {
        const uint8_t *pG0 = gateShard + size_t(2 * i + 0) * rowStride + sizeof(float);
        const uint8_t *pU0 = gateShard + size_t(2 * i + 1) * rowStride + sizeof(float);
        __m512 aG0[NR], aU0[NR];
        for (int r = 0; r < NR; ++r) aG0[r] = aU0[r] = _mm512_setzero_ps();
        for (int b = 0; b < hBlocks; b += 2) {
            if (i + 1 < pairCount && (b & 7) == 0) {
                _mm_prefetch(reinterpret_cast<const char *>(pG0 + 2 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(pU0 + 2 * rowStride + size_t(b) * 9), _MM_HINT_T0);
            }
            const __m512bh wG0 = DecodeTwoPackedBlocksToBf16(pG0 + size_t(b) * 9, gTable, lut, mask0f);
            const __m512bh wU0 = DecodeTwoPackedBlocksToBf16(pU0 + size_t(b) * 9, uTable, lut, mask0f);
            for (int r = 0; r < NR; ++r) {
                const __m512bh xv = (__m512bh)_mm512_loadu_si512(xp[r] + b * 16);
                aG0[r] = _mm512_dpbf16_ps(aG0[r], xv, wG0);
                aU0[r] = _mm512_dpbf16_ps(aU0[r], xv, wU0);
            }
        }
        float g0v[NR], u0v[NR];
        for (int r = 0; r < NR; ++r) {
            g0v[r] = _mm512_reduce_add_ps(aG0[r]);
            u0v[r] = _mm512_reduce_add_ps(aU0[r]);
        }
        for (int r = 0; r < NR; ++r) {
            midBfDst[size_t(r) * midStride + interOffset + i] = FloatToBf16Rne((g0v[r] / (1.0f + std::exp(-g0v[r]))) * u0v[r]);
        }
    }
}

template <int NR>
static void PackedDownShardAVX512BF16(const uint8_t *downShard, int outCount, int outOffset,
                                      const uint16_t *midBfSrc, int midStride,
                                      const int *order, const float *scores, float *output,
                                      PaddedSpinLock *locks, int shardLockIdx, int numShards,
                                      int topk, int hidden, int inter) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    const __m128i lut = NVFP4LutI8();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int iBlocks = inter / 16;
    const size_t rowStride = sizeof(float) + size_t(iBlocks) * 9;

    float dGlobal = 1.0f;
    if (outCount > 0) std::memcpy(&dGlobal, downShard, sizeof(float));
    alignas(64) float dTable[256];
    const __m512 dv = _mm512_set1_ps(0.5f * dGlobal);
    for (int j = 0; j < 256; j += 16)
        _mm512_store_ps(dTable + j, _mm512_mul_ps(_mm512_loadu_ps(e4m3.dict + j), dv));

    int tok[NR];
    float sc[NR];
    for (int r = 0; r < NR; ++r) {
        tok[r] = order[r] / topk;
        sc[r] = scores[order[r]];
    }

    constexpr int kColTile = 512;
    alignas(64) float tileOut[NR * kColTile];
    for (int colBase = 0; colBase < outCount; colBase += kColTile) {
        const int width = std::min(kColTile, outCount - colBase);
        const int colEnd = colBase + width;
        int j = colBase;
        if constexpr (NR <= 6) {
            for (; j + 4 <= colEnd; j += 4) {
                const uint8_t *p0 = downShard + size_t(j + 0) * rowStride + sizeof(float);
                const uint8_t *p1 = downShard + size_t(j + 1) * rowStride + sizeof(float);
                const uint8_t *p2 = downShard + size_t(j + 2) * rowStride + sizeof(float);
                const uint8_t *p3 = downShard + size_t(j + 3) * rowStride + sizeof(float);
                if (j + 8 <= colEnd) {
                    _mm_prefetch(reinterpret_cast<const char *>(p0 + 4 * rowStride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p1 + 4 * rowStride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p2 + 4 * rowStride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p3 + 4 * rowStride), _MM_HINT_T0);
                }
                __m512 a0[NR], a1[NR], a2[NR], a3[NR];
                for (int r = 0; r < NR; ++r) a0[r] = a1[r] = a2[r] = a3[r] = _mm512_setzero_ps();
                for (int b = 0; b < iBlocks; b += 2) {
                    const __m512bh w0 = DecodeTwoPackedBlocksToBf16(p0 + size_t(b) * 9, dTable, lut, mask0f);
                    const __m512bh w1 = DecodeTwoPackedBlocksToBf16(p1 + size_t(b) * 9, dTable, lut, mask0f);
                    const __m512bh w2 = DecodeTwoPackedBlocksToBf16(p2 + size_t(b) * 9, dTable, lut, mask0f);
                    const __m512bh w3 = DecodeTwoPackedBlocksToBf16(p3 + size_t(b) * 9, dTable, lut, mask0f);
                    for (int r = 0; r < NR; ++r) {
                        const __m512bh mv = (__m512bh)_mm512_loadu_si512(midBfSrc + size_t(r) * midStride + b * 16);
                        a0[r] = _mm512_dpbf16_ps(a0[r], mv, w0);
                        a1[r] = _mm512_dpbf16_ps(a1[r], mv, w1);
                        a2[r] = _mm512_dpbf16_ps(a2[r], mv, w2);
                        a3[r] = _mm512_dpbf16_ps(a3[r], mv, w3);
                    }
                }
                const int c = j - colBase;
                for (int r = 0; r < NR; ++r) {
                    tileOut[r * kColTile + c + 0] = _mm512_reduce_add_ps(a0[r]);
                    tileOut[r * kColTile + c + 1] = _mm512_reduce_add_ps(a1[r]);
                    tileOut[r * kColTile + c + 2] = _mm512_reduce_add_ps(a2[r]);
                    tileOut[r * kColTile + c + 3] = _mm512_reduce_add_ps(a3[r]);
                }
            }
        } else {
            for (; j + 2 <= colEnd; j += 2) {
                const uint8_t *p0 = downShard + size_t(j + 0) * rowStride + sizeof(float);
                const uint8_t *p1 = downShard + size_t(j + 1) * rowStride + sizeof(float);
                if (j + 6 <= colEnd) {
                    _mm_prefetch(reinterpret_cast<const char *>(p0 + 4 * rowStride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p1 + 4 * rowStride), _MM_HINT_T0);
                }
                __m512 a0[NR], a1[NR];
                for (int r = 0; r < NR; ++r) a0[r] = a1[r] = _mm512_setzero_ps();
                for (int b = 0; b < iBlocks; b += 2) {
                    const __m512bh w0 = DecodeTwoPackedBlocksToBf16(p0 + size_t(b) * 9, dTable, lut, mask0f);
                    const __m512bh w1 = DecodeTwoPackedBlocksToBf16(p1 + size_t(b) * 9, dTable, lut, mask0f);
                    for (int r = 0; r < NR; ++r) {
                        const __m512bh mv = (__m512bh)_mm512_loadu_si512(midBfSrc + size_t(r) * midStride + b * 16);
                        a0[r] = _mm512_dpbf16_ps(a0[r], mv, w0);
                        a1[r] = _mm512_dpbf16_ps(a1[r], mv, w1);
                    }
                }
                const int c = j - colBase;
                for (int r = 0; r < NR; ++r) {
                    tileOut[r * kColTile + c + 0] = _mm512_reduce_add_ps(a0[r]);
                    tileOut[r * kColTile + c + 1] = _mm512_reduce_add_ps(a1[r]);
                }
            }
        }
        for (; j < colEnd; ++j) {
            const uint8_t *p0 = downShard + size_t(j) * rowStride + sizeof(float);
            __m512 a0[NR];
            for (int r = 0; r < NR; ++r) a0[r] = _mm512_setzero_ps();
            for (int b = 0; b < iBlocks; b += 2) {
                const __m512bh w0 = DecodeTwoPackedBlocksToBf16(p0 + size_t(b) * 9, dTable, lut, mask0f);
                for (int r = 0; r < NR; ++r) {
                    const __m512bh mv = (__m512bh)_mm512_loadu_si512(midBfSrc + size_t(r) * midStride + b * 16);
                    a0[r] = _mm512_dpbf16_ps(a0[r], mv, w0);
                }
            }
            const int c = j - colBase;
            for (int r = 0; r < NR; ++r) tileOut[r * kColTile + c] = _mm512_reduce_add_ps(a0[r]);
        }
        for (int r = 0; r < NR; ++r) {
            AccumulateRowLocked(locks, tok[r] * numShards + shardLockIdx,
                                output + size_t(tok[r]) * hidden + outOffset + colBase,
                                tileOut + size_t(r) * kColTile, width, sc[r]);
        }
    }
}
#endif

static void PackedGateUpFallback(const uint8_t *gateShard, int pairCount, int interOffset,
                                 const uint16_t *bf16Input, int bf16Stride, const int *order, int count, int topk,
                                 uint16_t *midBfDst, int midStride, int hidden) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    static constexpr float e2m1[16] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
    const int hBlocks = hidden / 16;
    const size_t rowStride = sizeof(float) + size_t(hBlocks) * 9;
    auto dotRow = [&](const uint8_t *rowPtr, const uint16_t *xBf) -> float {
        float gs; std::memcpy(&gs, rowPtr, sizeof(float));
        const uint8_t *p = rowPtr + sizeof(float);
        float sum = 0.0f;
        for (int b = 0; b < hBlocks; ++b) {
            const float sc = e4m3.dict[p[8]] * gs;
            for (int k = 0; k < 8; ++k) {
                uint32_t u0 = uint32_t(xBf[b * 16 + k * 2 + 0]) << 16;
                uint32_t u1 = uint32_t(xBf[b * 16 + k * 2 + 1]) << 16;
                float x0, x1; std::memcpy(&x0, &u0, 4); std::memcpy(&x1, &u1, 4);
                sum += x0 * (e2m1[p[k] & 15] * sc) + x1 * (e2m1[p[k] >> 4] * sc);
            }
            p += 9;
        }
        return sum;
    };
    for (int r = 0; r < count; ++r) {
        const uint16_t *xBf = bf16Input + size_t(order[r] / topk) * bf16Stride;
        for (int i = 0; i < pairCount; ++i) {
            const float g = dotRow(gateShard + size_t(2 * i + 0) * rowStride, xBf);
            const float u = dotRow(gateShard + size_t(2 * i + 1) * rowStride, xBf);
            midBfDst[size_t(r) * midStride + interOffset + i] = FloatToBf16Rne((g / (1.0f + std::exp(-g))) * u);
        }
    }
}

static void PackedDownFallback(const uint8_t *downShard, int outCount, int outOffset,
                               const uint16_t *midBfSrc, int midStride,
                               const int *order, int count, const float *scores, float *output,
                               PaddedSpinLock *locks, int shardLockIdx, int numShards,
                               int topk, int hidden, int inter) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    static constexpr float e2m1[16] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
    const int iBlocks = inter / 16;
    const size_t rowStride = sizeof(float) + size_t(iBlocks) * 9;
    std::vector<float> tmp(outCount);
    for (int r = 0; r < count; ++r) {
        const uint16_t *mBf = midBfSrc + size_t(r) * midStride;
        for (int j = 0; j < outCount; ++j) {
            const uint8_t *rowPtr = downShard + size_t(j) * rowStride;
            float gs; std::memcpy(&gs, rowPtr, sizeof(float));
            const uint8_t *p = rowPtr + sizeof(float);
            float sum = 0.0f;
            for (int b = 0; b < iBlocks; ++b) {
                const float sc = e4m3.dict[p[8]] * gs;
                for (int k = 0; k < 8; ++k) {
                    uint32_t u0 = uint32_t(mBf[b * 16 + k * 2 + 0]) << 16;
                    uint32_t u1 = uint32_t(mBf[b * 16 + k * 2 + 1]) << 16;
                    float x0, x1; std::memcpy(&x0, &u0, 4); std::memcpy(&x1, &u1, 4);
                    sum += x0 * (e2m1[p[k] & 15] * sc) + x1 * (e2m1[p[k] >> 4] * sc);
                }
                p += 9;
            }
            tmp[j] = sum;
        }
        const int tok = order[r] / topk;
        AccumulateRowLocked(locks, tok * numShards + shardLockIdx,
                            output + size_t(tok) * hidden + outOffset,
                            tmp.data(), outCount, scores[order[r]]);
    }
}

static void DispatchPackedGateUp(const uint8_t *gateShard, int pairCount, int interOffset,
                                 const uint16_t *bf16Input, int bf16Stride, const int *order, int count, int topk,
                                 uint16_t *midBfDst, int midStride, int hidden, bool useBf16Avx512) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    if (useBf16Avx512 && (hidden & 31) == 0 && count >= 1 && count <= 12) {
        switch (count) {
            case  1: PackedGateUpShardAVX512BF16< 1>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  2: PackedGateUpShardAVX512BF16< 2>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  3: PackedGateUpShardAVX512BF16< 3>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  4: PackedGateUpShardAVX512BF16< 4>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  5: PackedGateUpShardAVX512BF16< 5>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  6: PackedGateUpShardAVX512BF16< 6>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  7: PackedGateUpShardAVX512BF16< 7>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  8: PackedGateUpShardAVX512BF16< 8>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  9: PackedGateUpShardAVX512BF16< 9>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case 10: PackedGateUpShardAVX512BF16<10>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case 11: PackedGateUpShardAVX512BF16<11>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case 12: PackedGateUpShardAVX512BF16<12>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
        }
    }
#endif
    PackedGateUpFallback(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, count, topk, midBfDst, midStride, hidden);
}

static void DispatchPackedDown(const uint8_t *downShard, int outCount, int outOffset,
                               const uint16_t *midBfSrc, int midStride,
                               const int *order, int count, const float *scores, float *output,
                               PaddedSpinLock *locks, int shardLockIdx, int numShards,
                               int topk, int hidden, int inter, bool useBf16Avx512) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    if (useBf16Avx512 && (inter & 31) == 0 && count >= 1 && count <= 12) {
        switch (count) {
            case  1: PackedDownShardAVX512BF16< 1>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  2: PackedDownShardAVX512BF16< 2>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  3: PackedDownShardAVX512BF16< 3>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  4: PackedDownShardAVX512BF16< 4>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  5: PackedDownShardAVX512BF16< 5>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  6: PackedDownShardAVX512BF16< 6>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  7: PackedDownShardAVX512BF16< 7>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  8: PackedDownShardAVX512BF16< 8>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  9: PackedDownShardAVX512BF16< 9>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case 10: PackedDownShardAVX512BF16<10>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case 11: PackedDownShardAVX512BF16<11>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case 12: PackedDownShardAVX512BF16<12>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
        }
    }
#endif
    PackedDownFallback(downShard, outCount, outOffset, midBfSrc, midStride, order, count, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter);
}

struct PackedPrefillWorkerOp : MultiThreadBaseOp {
    const std::vector<HostNVFP4PackedPrefillTask> *tasks;
    const std::vector<int> *taskOrder;
    PaddedAtomicInt *gateCursors;
    PaddedAtomicInt *downCursors;
    PaddedAtomicInt *bar0;
    PaddedAtomicInt *bar1;
    int workerIdx;
    int totalWorkers;
    int numShards;
    int myShard;
    const float *input;
    uint16_t *bf16Input;
    int bf16Stride;
    uint16_t *midBf;
    const float *scores;
    float *output;
    PaddedSpinLock *locks;
    int rows, topk, hidden, inter;
    bool useBf16Avx512;

    void Run() override {
        const int rBegin = (rows * workerIdx) / totalWorkers;
        const int rEnd = (rows * (workerIdx + 1)) / totalWorkers;
        if (rEnd > rBegin) {
            const size_t off = size_t(rBegin) * hidden;
            const size_t cnt = size_t(rEnd - rBegin) * hidden;
            if (bf16Stride == hidden) {
                ConvertFp32ToBf16Range(input + off, bf16Input + off, cnt);
            } else {
                for (int r = rBegin; r < rEnd; ++r)
                    ConvertFp32ToBf16Range(input + size_t(r) * hidden, bf16Input + size_t(r) * bf16Stride, size_t(hidden));
            }
            std::memset(output + off, 0, cnt * sizeof(float));
        }
        SpinBarrier(*bar0, totalWorkers);

        const int totalTasks = int(tasks->size());
        if (numShards == 1) {
            alignas(64) uint16_t stackMid[12 * 512];
            std::vector<uint16_t> heapMid;
            while (true) {
                const int idx = gateCursors[0].value.fetch_add(1, std::memory_order_relaxed);
                if (idx >= totalTasks) break;
                const auto &t = (*tasks)[(*taskOrder)[idx]];
                uint16_t *mPtr = stackMid;
                if (t.count * inter > 12 * 512) {
                    heapMid.resize(size_t(t.count) * inter);
                    mPtr = heapMid.data();
                }
                DispatchPackedGateUp(t.gateShards[0], inter, 0, bf16Input, bf16Stride, t.order, t.count, topk,
                                     mPtr, inter, hidden, useBf16Avx512);
                DispatchPackedDown(t.downShards[0], hidden, 0, mPtr, inter, t.order, t.count,
                                   scores, output, locks, 0, 1, topk, hidden, inter, useBf16Avx512);
            }
            return;
        }

        const int pairPerShard = inter / numShards;
        const int outPerShard = hidden / numShards;
        const int prefShard = myShard >= 0 ? myShard : (workerIdx % numShards);

        for (int off = 0; off < numShards; ++off) {
            const int s = (prefShard + off) % numShards;
            while (true) {
                const int idx = gateCursors[s].value.fetch_add(1, std::memory_order_relaxed);
                if (idx >= totalTasks) break;
                const auto &t = (*tasks)[(*taskOrder)[idx]];
                DispatchPackedGateUp(t.gateShards[s], pairPerShard, s * pairPerShard,
                                     bf16Input, bf16Stride, t.order, t.count, topk,
                                     midBf + size_t(t.routeOffset) * inter, inter, hidden, useBf16Avx512);
            }
        }
        SpinBarrier(*bar1, totalWorkers);

        for (int off = 0; off < numShards; ++off) {
            const int s = (prefShard + off) % numShards;
            while (true) {
                const int idx = downCursors[s].value.fetch_add(1, std::memory_order_relaxed);
                if (idx >= totalTasks) break;
                const auto &t = (*tasks)[(*taskOrder)[idx]];
                DispatchPackedDown(t.downShards[s], outPerShard, s * outPerShard,
                                   midBf + size_t(t.routeOffset) * inter, inter,
                                   t.order, t.count, scores, output, locks, s, numShards,
                                   topk, hidden, inter, useBf16Avx512);
            }
        }
    }
};
} // namespace

void HostNVFP4PackedPrefillGrouped(const std::vector<HostNVFP4PackedPrefillTask> &tasks,
                                   int totalCpuRoutes,
                                   const float *input, const float *scores, float *output,
                                   int rows, int topk, int hidden, int inter,
                                   const std::vector<std::vector<int>> &numaWorkers,
                                   const std::function<void()> &whileRunning) {
    if (tasks.empty() || rows <= 0 || hidden <= 0 || inter <= 0) {
        if (whileRunning) whileRunning();
        return;
    }
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    extern CPUInstructInfo cpuInstructInfo;
    const bool useBf16Avx512 = cpuInstructInfo.hasAVX512BF16 && cpuInstructInfo.hasAVX512F;
#else
    const bool useBf16Avx512 = false;
#endif
    const int numShards = tasks[0].numShards;

    static thread_local std::vector<uint16_t> bf16Input;
    static thread_local std::vector<uint16_t> midBf;
    static thread_local std::unique_ptr<PaddedSpinLock[]> lockBuf;
    static thread_local int lockCap = 0;
    const int bf16Stride = (((hidden * int(sizeof(uint16_t))) & 4095) == 0) ? (hidden + 32) : hidden;
    if (bf16Input.size() < size_t(rows) * bf16Stride) bf16Input.resize(size_t(rows) * bf16Stride);
    if (numShards > 1 && midBf.size() < size_t(totalCpuRoutes) * inter)
        midBf.resize(size_t(totalCpuRoutes) * inter);
    if (lockCap < rows * numShards) {
        lockBuf.reset(new PaddedSpinLock[rows * numShards]);
        lockCap = rows * numShards;
    }

    auto *pool = GetAlivePool();
    std::vector<std::pair<int, int>> activeWorkers;
    if (pool) {
        if (numShards > 1 && int(numaWorkers.size()) == numShards) {
            for (int n = 0; n < numShards; ++n)
                for (int tid : numaWorkers[n])
                    activeWorkers.push_back({tid, n});
        }
        if (activeWorkers.empty()) {
            const auto interval = pool->curActivateThreadInterval;
            const int count = interval.second - interval.first;
            for (int i = 0; i < count; ++i)
                activeWorkers.push_back({interval.first + i, -1});
        }
    }
    // Reuse the worker's local intermediate for one unbound shard. The
    // shared midBf matrix only exists for cross-shard gate/down exchange.
    const bool serial = activeWorkers.size() <= 1;
    if (activeWorkers.empty()) activeWorkers.emplace_back(-1, -1);
    const int nWorkers = int(activeWorkers.size());

    std::vector<int> taskOrder(tasks.size());
    for (int i = 0; i < int(tasks.size()); ++i) taskOrder[i] = i;
    std::stable_sort(taskOrder.begin(), taskOrder.end(), [&](int a, int b) {
        return tasks[a].count > tasks[b].count;
    });
    std::unique_ptr<PaddedAtomicInt[]> gateCursors(new PaddedAtomicInt[numShards]);
    std::unique_ptr<PaddedAtomicInt[]> downCursors(new PaddedAtomicInt[numShards]);
    PaddedAtomicInt bar0, bar1;
    std::vector<PackedPrefillWorkerOp> ops(nWorkers);
    for (int i = 0; i < nWorkers; ++i) {
        auto &op = ops[i];
        op.tasks = &tasks;
        op.taskOrder = &taskOrder;
        op.gateCursors = gateCursors.get();
        op.downCursors = downCursors.get();
        op.bar0 = &bar0;
        op.bar1 = &bar1;
        op.workerIdx = i;
        op.totalWorkers = nWorkers;
        op.numShards = numShards;
        op.myShard = activeWorkers[i].second;
        op.input = input;
        op.bf16Input = bf16Input.data();
        op.bf16Stride = bf16Stride;
        op.midBf = numShards > 1 ? midBf.data() : nullptr;
        op.scores = scores;
        op.output = output;
        op.locks = lockBuf.get();
        op.rows = rows;
        op.topk = topk;
        op.hidden = hidden;
        op.inter = inter;
        op.useBf16Avx512 = useBf16Avx512;
        if (serial) {
            if (whileRunning) whileRunning();
            op.Run();
            return;
        }
        pool->PushOp(activeWorkers[i].first, &op);
    }
    if (whileRunning) {
        try {
            whileRunning();
        } catch (...) {
            for (int i = 0; i < nWorkers; ++i) pool->Wait(activeWorkers[i].first);
            throw;
        }
    }
    for (int i = 0; i < nWorkers; ++i) {
        pool->Wait(activeWorkers[i].first);
    }
}
}
