#pragma once
#include <cstddef>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace fastq4::memory::detail {
struct alignas(16) Header {
    Header *next;
    unsigned index;
    unsigned extra;
};

// The loader's estimate and sealed host allocator must round identically.
// The caller bounds the payload by the maximum pool capacity before sizing.
// Account for the header separately on large bins so a power-of-two
// buffer requested during graph creation fits without doubling the block.
constexpr size_t payloadBin = 1u << 14;
inline size_t binBytes(unsigned index) noexcept {
    const size_t bytes = size_t(1) << index;
    return bytes >= payloadBin ? bytes + sizeof(Header) : bytes;
}
inline unsigned binIndex(size_t payload) noexcept {
    size_t need = payload + sizeof(Header);
    if (need > payloadBin) need = payload > payloadBin ? payload : payloadBin;
#ifdef _MSC_VER
    const size_t last = need <= 32 ? 31 : need - 1;
    unsigned long bit;
    _BitScanReverse64(&bit, last);
    return bit + 1;
#else
    return 64 - __builtin_clzll(need <= 32 ? 31 : need - 1);
#endif
}
inline size_t blockBytes(size_t payload) noexcept {
    return binBytes(binIndex(payload));
}
}
