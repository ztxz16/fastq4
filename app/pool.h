#pragma once
#include <cstddef>

namespace fastq4::memory::detail {
struct alignas(16) Header {
    Header *next;
    unsigned index;
    unsigned extra;
};

// The loader's estimate and sealed host allocator must round identically.
// The caller bounds the payload by the maximum pool capacity before sizing.
inline unsigned binIndex(size_t payload) noexcept {
    const size_t need = payload + sizeof(Header);
    return 64 - __builtin_clzll(need <= 32 ? 31 : need - 1);
}
inline size_t blockBytes(size_t payload) noexcept {
    return size_t(1) << binIndex(payload);
}
}
