#pragma once

// Only the shared Volta MTP head uses these formats. Leave the original
// weights untouched for "off" and formats belonging to other draft engines.
inline int VoltaDraftBits(const char *format) {
    if (!format || !*format || !std::strcmp(format, "auto") || !std::strcmp(format, "fp4")) return 4;
    return !std::strcmp(format, "fp8") ? 8 : 0;
}

// A Volta vocabulary tile occupies the same 32 KiB as eight FP16 rows.
// The draft reads the floating-point codes only. The remaining bits encode
// corrections for the verifier, not a second matrix. Each lane owns 16 K's.
constexpr int kHeadTile = 8 * kHeadWidth;
constexpr int kHeadGroups = kHeadTile / 16;

__device__ __forceinline__ int HeadGroup(int row, int k) {
    return (k / 64) * 32 + ((row & 4) << 2) + ((k % 64) / 16) * 4 + (row & 3);
}

__device__ __forceinline__ unsigned HeadE2M1(float x) {
    // Nearest with even ties. Keep the sign of zero separately.
    return (x > .25f) + (x >= .75f) + (x > 1.25f) + (x >= 1.75f) +
           (x > 2.5f) + (x >= 3.5f) + (x > 5.f);
}

// Scale 2^-8 makes the E4M3 exponent field coincide with FP16. The
// correction is the signed distance in half bit patterns, biased by 64.
__device__ __forceinline__ uint4 RestoreHeadFp8(uint2 codes, uint2 delta) {
    uint4 result;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        half2 a, b;
        fp8sm70::fp8_decode_quad(i ? codes.y : codes.x, a, b);
        const unsigned d = i ? delta.y : delta.x;
        unsigned u, v;
        memcpy(&u, &a, 4);
        memcpy(&v, &b, 4);
        reinterpret_cast<uint32_t *>(&result)[2*i] = u + __byte_perm(d, 0, 0x4140) - 0x00400040u;
        reinterpret_cast<uint32_t *>(&result)[2*i+1] = v + __byte_perm(d, 0, 0x4342) - 0x00400040u;
    }
    return result;
}

// In the zero bin a signed 12-bit correction would be too narrow. Compact
// the BF16 grid above the FP16 subnormal interval. Validate it before packing.
__device__ __forceinline__ int HeadSmallMagnitude(int d) {
    return d < 1024 ? d : (d - 896) * 8;
}

__device__ __forceinline__ uint4 RestoreHeadFp4(unsigned codes, half scale, unsigned high, uint2 low) {
    uint4 result = q4_fp4::ExpandWord(codes, __half2half2(scale));
    auto *bits = reinterpret_cast<unsigned short *>(&result);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int((high >> (4*i)) & 15) * 256 + reinterpret_cast<unsigned char *>(&low)[i];
        const int m = bits[i] & 32767;
        bits[i] = (bits[i] & 32768) | (m ? m + d - 2048 : HeadSmallMagnitude(d));
    }
    return result;
}

template<int Bits, bool Draft>
__device__ __forceinline__ uint4 ReadHeadTile(const uint8_t *tile, const half *scales, int g, int part) {
    const int i = 2*g + part;
    if constexpr (Bits == 4) {
        const unsigned packed = __ldg(reinterpret_cast<const unsigned *>(tile) + i);
        const half scale = __ldg(scales + g);
        if constexpr (Draft) return q4_fp4::ExpandWord(packed, __half2half2(scale));
        const unsigned high = __ldg(reinterpret_cast<const unsigned *>(tile + kHeadTile / 2) + i);
        const uint2 low = __ldg(reinterpret_cast<const uint2 *>(tile + kHeadTile) + i);
        return RestoreHeadFp4(packed, scale, high, low);
    } else {
        const uint2 codes = __ldg(reinterpret_cast<const uint2 *>(tile) + i);
        if constexpr (Draft) {
            half2 w[4];
            fp8sm70::fp8_decode_quad(codes.x, w[0], w[1]);
            fp8sm70::fp8_decode_quad(codes.y, w[2], w[3]);
            uint4 result;
            memcpy(&result, w, sizeof(w));
            return result;
        }
        return RestoreHeadFp8(codes, __ldg(reinterpret_cast<const uint2 *>(tile + kHeadTile) + i));
    }
}

template<int Bits, bool Write>
__global__ void PackVoltaHeadKernel(half *weights, half *scales, float *errors, unsigned *invalid) {
    // Preflight and installation use identical arithmetic. Stage one complete
    // tile before overwriting any of its source bytes.
    __shared__ uint4 data[kHeadTile / 8];
    auto *base = weights + size_t(blockIdx.x) * kHeadTile;
    auto *tile = reinterpret_cast<uint8_t *>(base);
    const int t = threadIdx.x, row = t / 32, lane = t % 32;
    for (int i = t; i < kHeadTile / 8; i += blockDim.x)
        data[i] = reinterpret_cast<uint4 *>(base)[i];
    __syncthreads();
    float norm = 0;
    bool bad = false;
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        const int k = lane * 64 + 16*s, g = HeadGroup(row, k);
        auto *v = reinterpret_cast<const half *>(data) + row * kHeadWidth + k;
        float peak = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float x = __half2float(v[j]);
            norm = fmaf(x, x, norm);
            peak = fmaxf(peak, fabsf(x));
            bad |= !isfinite(x);
        }
        const half scale = __float2half_rn(fmaxf(peak / 6.f, 0x1p-24f));
        if (Write && Bits == 4) scales[blockIdx.x*kHeadGroups + g] = scale;
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            uint2 codes{}, low{};
            unsigned high = 0;
            if constexpr (Bits == 4) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const half h = v[8*part+i];
                    const unsigned q = HeadE2M1(fabsf(__half2float(h)) / __half2float(scale));
                    codes.x |= (q | ((__half_as_ushort(h) >> 12) & 8)) << (4*i);
                }
            }
            const uint4 pred = q4_fp4::ExpandWord(codes.x, __half2half2(scale));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int raw = __half_as_ushort(v[8*part+i]);
                const int m = raw & 32767;
                int d;
                if constexpr (Bits == 4) {
                    const int a = reinterpret_cast<const unsigned short *>(&pred)[i] & 32767;
                    d = a ? m - a + 2048 : (m < 1024 ? m : (m >> 3) + 896);
                    // A rounded scale times six can overflow even for finite inputs.
                    bad |= a >= 0x7c00 || unsigned(d) >= 4096 || (!a && HeadSmallMagnitude(d) != m);
                    high |= unsigned(d >> 8) << (4*i);
                } else {
                    const int q = (m + 63 + ((m >> 7) & 1)) >> 7;
                    bad |= q > 126;
                    reinterpret_cast<unsigned char *>(&codes)[i] = (raw >> 8 & 128) | q;
                    d = m - (q << 7) + 64;
                }
                reinterpret_cast<unsigned char *>(&low)[i] = d & 255;
            }
            if constexpr (Write) {
                const int i = 2*g + part;
                if constexpr (Bits == 4) {
                    reinterpret_cast<unsigned *>(tile)[i] = codes.x;
                    reinterpret_cast<unsigned *>(tile + kHeadTile/2)[i] = high;
                } else {
                    reinterpret_cast<uint2 *>(tile)[i] = codes;
                }
                reinterpret_cast<uint2 *>(tile + kHeadTile)[i] = low;
            }
        }
    }
    if constexpr (!Write) {
        if (bad) atomicExch(invalid, 1u);
        for (int d = 16; d; d >>= 1) norm += __shfl_xor_sync(0xffffffffu, norm, d);
        // The verifier reads exact weights. Bound activation conversion and
        // MMA summation error only, independently of the draft format.
        if (lane == 0) errors[blockIdx.x*8+row] = sqrtf(norm) * 0.00065f;
    }
}
