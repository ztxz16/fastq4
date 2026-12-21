#pragma once
#include <atomic>
#include <cstdint>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace q4core {
namespace {
struct alignas(64) PaddedSpinLock {
    std::atomic<uint8_t> flag{0};
};

struct alignas(64) PaddedAtomicInt {
    std::atomic<int> value{0};
};

static inline void AccumulateRowLocked(PaddedSpinLock *locks, int lockIdx,
                                       float *dst, const float *src, int width, float score) {
    auto &flag = locks[lockIdx].flag;
    while (flag.exchange(1, std::memory_order_acquire)) {
        while (flag.load(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
    }
    int c = 0;
#if defined(__AVX512F__)
    const __m512 sv = _mm512_set1_ps(score);
    for (; c + 16 <= width; c += 16) {
        _mm512_storeu_ps(dst + c, _mm512_fmadd_ps(_mm512_loadu_ps(src + c), sv, _mm512_loadu_ps(dst + c)));
    }
#elif defined(__AVX2__) && (defined(_MSC_VER) || defined(__FMA__))
    const __m256 sv = _mm256_set1_ps(score);
    for (; c + 8 <= width; c += 8) {
        _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(_mm256_loadu_ps(src + c), sv, _mm256_loadu_ps(dst + c)));
    }
#endif
    for (; c < width; ++c) dst[c] += score * src[c];
    flag.store(0, std::memory_order_release);
}

#if defined(__AVX512F__)
static inline __m128i NVFP4LutI8() {
    // 2x E2M1 values fit exactly in int8_t; scale table incorporates 0.5f factor (bit-exact FP32!)
    return _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                         0, -1, -2, -3, -4, -6, -8, -12);
}
#endif
}
}
