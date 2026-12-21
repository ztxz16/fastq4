#pragma once
#include <cstdint>
#include <cstring>
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace fastq4 {
// Convert a finite normalized block value to E4M3FN, ties to even.
// Adding 2^14 gives a float spacing of 2^-9 for subnormal rounding.
inline uint8_t e4m3(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    uint32_t mag = bits & 0x7fffffff;
    uint32_t result;
    if (mag < 0x3c800000) {
        float value;
        std::memcpy(&value, &mag, sizeof(value));
        value += 16384.f;
        std::memcpy(&result, &value, sizeof(result));
        result -= 0x46800000;
    } else if (mag >= 0x43e00000) {
        result = mag > 0x7f800000 ? 127 : 126;
    } else {
        result = (mag - 0x3c000000 + 0x7ffff + ((mag >> 20) & 1)) >> 20;
    }
    return uint8_t(result | ((bits >> 24) & 0x80));
}

// The checkpoint is BF16 and scale is the positive FP32 block scale.
// Divide before rounding, just like the scalar path (including signed zero).
inline void packBfloatE4M3(uint8_t *dst, const uint16_t *src, int count, float scale) {
    if (!scale) {
        std::memset(dst, 0, count);
        return;
    }
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const auto divisor = _mm512_set1_ps(scale);
    const auto one = _mm512_set1_epi32(1);
    for (; i + 16 <= count; i += 16) {
        auto input = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        auto values = _mm512_slli_epi32(_mm512_cvtepu16_epi32(input), 16);
        auto bits = _mm512_castps_si512(_mm512_div_ps(_mm512_castsi512_ps(values), divisor));
        auto sign = _mm512_and_si512(_mm512_srli_epi32(bits, 24), _mm512_set1_epi32(0x80));
        auto mag = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff));
        auto odd = _mm512_and_si512(_mm512_srli_epi32(mag, 20), one);
        auto rounded = _mm512_add_epi32(mag, _mm512_set1_epi32(0x7ffff - 0x3c000000));
        auto code = _mm512_srli_epi32(_mm512_add_epi32(rounded, odd), 20);
        const auto small = _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(0x3c800000));
        if (small) {
            auto shifted = _mm512_add_ps(_mm512_castsi512_ps(mag), _mm512_set1_ps(16384.f));
            code = _mm512_mask_sub_epi32(code, small, _mm512_castps_si512(shifted),
                                         _mm512_set1_epi32(0x46800000));
        }
        code = _mm512_min_epu32(code, _mm512_set1_epi32(126));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                         _mm512_cvtepi32_epi8(_mm512_or_si512(code, sign)));
    }
#endif
    for (; i < count; ++i) {
        const uint32_t word = uint32_t(src[i]) << 16;
        float x;
        std::memcpy(&x, &word, sizeof(x));
        dst[i] = e4m3(x / scale);
    }
}
}
