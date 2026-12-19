#pragma once
#include <cstdint>
#include <cstring>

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
}
