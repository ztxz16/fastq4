#pragma once

// Resident SM75 SoA prefill. A CTA produces 64 or 128 channels for one compact
// route tile. Long tiles reuse the same input loads across twice as many channels.
// The input is the same D4 Q8 tile used by the general MMQ path.
namespace soa_prefill {

template<ggml_type Type>
constexpr bool splitScale = Type == GGML_TYPE_IQ2_XS || Type == GGML_TYPE_IQ2_S || Type == GGML_TYPE_IQ1_M ||
                            Type == GGML_TYPE_Q3_K || Type == GGML_TYPE_Q2_K;

template<ggml_type Type>
__device__ __forceinline__ SoaSubblock ReadWeight(
        const char *base, int row, int part, int k, int group) {
    using namespace q4_moe_soa_sm75;
    if constexpr (Type == GGML_TYPE_IQ1_M) {
        // Each group of four scale words also carries one nibble of the FP16 base per word.
        const auto *tiles = reinterpret_cast<const GuTileIQ1M *>(base);
        const auto &tile = tiles[(row % kDFf / 64)*8 + (row / kDFf)*4 + (row / 16)%4];
        const int block = (row % 16)*kNbGU + k/2;
        const int pair = 4*block + group/2;
        const auto *sc = tile.sc + 4*block;
        const uint16_t bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) |
                              ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
        SoaSubblock b{};
        b.d = __half2float(__ushort_as_half(bits)) * 0.125f;
        b.qs.x = tile.qs[2*pair + group%2];
        b.high = tile.qh[pair] >> (16*(group%2));
        b.scale = tile.sc[pair] >> (6*(group%2));
        return b;
    } else {
        const int stride = (part ? kNbDown : kNbGU)*int(SoaMoeBlockBytes(Type));
        return ReadSoaExpert<Type>(base, stride, row, k/2, group);
    }
}

template<ggml_type Type>
__device__ __forceinline__ void Expand(const SoaSubblock &b, const uint64_t *grid,
                                      uint32_t (&q)[8], float *s) {
    if constexpr (Type == GGML_TYPE_IQ1_M) {
        s[0] = b.d * (2*(b.scale & 7)+1);
        s[1] = b.d * (2*((b.scale >> 3) & 7)+1);
    } else if constexpr (splitScale<Type>) {
        s[0] = ((b.scale & 15)*b.d + b.d*0.5f)*0.25f;
        s[1] = ((b.scale >> 4)*b.d + b.d*0.5f)*0.25f;
    } else if constexpr (Type == GGML_TYPE_IQ3_S) {
        s[0] = b.d * (1 + 2*b.scale);
    } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        s[0] = b.d * (0.5f + (b.signs >> 28)) * 0.5f;
    } else {
        s[0] = ((b.qs.y >> 28)*b.d + b.d*0.5f)*0.25f;
    }
    const auto *grid32 = reinterpret_cast<const uint32_t *>(grid);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned word = l < 2 ? b.qs.x : b.qs.y;
        const unsigned pair = (word >> (16*(l%2))) & 65535;
        const unsigned byte = (b.qs.x >> (8*l)) & 255;
        if constexpr (Type == GGML_TYPE_IQ1_M) {
            const unsigned h = b.high >> (4*l);
            const uint64_t v = iq1s_grid[byte | ((h & 7) << 8)];
            // The IQ1 grid is {-1,0,1}. Fold +/-1/8 into an exact signed byte.
            const unsigned delta = h & 8 ? 0xffffffffu : 0x01010101u;
            q[2*l]   = __vadd4((uint32_t(v) << 3) & 0xf8f8f8f8u, delta);
            q[2*l+1] = __vadd4((uint32_t(v >> 32) << 3) & 0xf8f8f8f8u, delta);
        } else {
            unsigned signs, lo, hi;
            if constexpr (Type == GGML_TYPE_IQ3_S) {
                signs = b.signs >> (8*l);
                lo = grid32[(pair & 255) | (((b.high >> (2*l)) & 1) << 8)];
                hi = grid32[(pair >> 8) | (((b.high >> (2*l+1)) & 1) << 8)];
            } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
                signs = ksigns_iq2xs[(b.signs >> (7*l)) & 127];
                lo = grid32[pair & 255];
                hi = grid32[pair >> 8];
            } else {
                uint64_t v;
                if constexpr (Type == GGML_TYPE_IQ2_S) {
                    signs = b.signs >> (8*l);
                    v = grid[byte | (((b.high >> (2*l)) & 3) << 8)];
                } else if constexpr (Type == GGML_TYPE_IQ2_XS) {
                    signs = ksigns_iq2xs[pair >> 9];
                    v = grid[pair & 511];
                } else {
                    signs = ksigns_iq2xs[(b.qs.y >> (7*l)) & 127];
                    v = grid[byte];
                }
                lo = uint32_t(v);
                hi = uint32_t(v >> 32);
            }
            const auto m0 = gguf_cache_q8::SignMask4(signs);
            const auto m1 = gguf_cache_q8::SignMask4(signs >> 4);
            q[2*l]   = (lo ^ m0) + (m0 & 0x01010101u);
            q[2*l+1] = (hi ^ m1) + (m1 & 0x01010101u);
        }
    }
}

__device__ __forceinline__ void Dot16(int &x, int &y, unsigned a, unsigned b) {
#ifdef INT8_MMA_AVAILABLE
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
        : "+r"(x), "+r"(y) : "r"(a), "r"(b));
#endif
}

template<ggml_type Type, int Rows, class Out = half>
__global__ void __launch_bounds__(Rows == 128 ? 512 : 256, Rows == 128 ? 1 : Rows == 32 ? 3 : 2)
SoaMma128(const uint8_t *const *weights, const block_q8_1_mmq *input, Out *output,
          const int *counts, const int *offsets, const int *list, const int *tileMeta,
          int part, int capacity, const int *routes, int inter, bool streamOrder, bool packedQ4, uint8_t *valid = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    using namespace q4_moe_soa_sm75;
    constexpr int bucket = Rows == 128 ? 0 : Rows == 64 ? 1 : 2;
    // Streamed batches supply compact task lists and write FP32 results.
    constexpr bool streamed = std::is_same_v<Out, float>;
    if constexpr (!streamed) {
        if (int(blockIdx.y) >= tileMeta[bucket]) return;
    }
    const unsigned task = list[Rows == 32 && !streamed ? -int(blockIdx.y) : int(blockIdx.y)];
    const int e = task >> 16;
    const int start = int(task & 65535u) * kTile;
    const int first = offsets[e] + start;
    const int live = min(Rows, counts[e] - start);
    const char *base = reinterpret_cast<const char *>(weights[2*e+part]);
    constexpr int channels = Rows == 128 ? 128 : 64;
    constexpr int inputRows = channels / 2;
    constexpr int loads = Rows / inputRows;
    const int column = int(blockIdx.x)*channels;
    const int width = part ? kDModel : 2*inter;
    const int steps = part ? inter/128 : 2*kNbGU;
    constexpr int slices = Rows / 32;
    constexpr int scales = splitScale<Type> ? 2 : 1;
    constexpr bool affine = Type == GGML_TYPE_Q4_K;
    constexpr bool q2 = Type == GGML_TYPE_Q2_K;
    constexpr int pitch = scales == 2 ? 9 : 4;
    constexpr int gridSize = gguf_cache_q8::Format<Type>::gridSize;
    constexpr bool stageGrid = gridSize > 0 && gridSize <= 1024;
    __shared__ uint64_t codebook[stageGrid ? gridSize : 1];
    __shared__ uint4 wTile[channels][8], xTile[Rows][8];
    __shared__ float weightScale[channels][pitch];
    __shared__ float weightBias[(affine || q2) ? channels : 1][q2 ? pitch : 4];
    __shared__ __align__(8) float xScale[4][Rows+4];
    const uint64_t *grid = codebook;
    if constexpr (stageGrid) gguf_cache_q8::StageGrid<Type>(codebook);
    const int tid = threadIdx.x;
    const int wr = tid / 4, wg = tid % 4;
    const int xr = tid / 8, xg = tid % 8;
    const int lane = tid % 32, warp = tid / 32;
    const int channel = (warp % (channels / 32))*32;
    const int token = (warp / (channels / 32))*8;
    float sum[slices][4][2] = {};
    SoaSubblock b;
    uint2 digits[2];
    uint4 nibbles;
    float bias;
    uint4 x[loads];
    // Each token participates in eight experts. Reuse one Q8 input tile
    // for all of them instead of materializing a copy per route.
    int activation[loads];
#pragma unroll
    for (int t = 0; t < loads; ++t) {
        const int r = first + (xr + inputRows*t < live ? xr + inputRows*t : 0);
        activation[t] = routes && !part ? routes[r] / 8 : r;
    }
    float dx[loads];
    auto fetch = [&](int k) {
        const int sub = 4*(k%2) + wg;
        if constexpr (Type == GGML_TYPE_IQ4_XS) {
            // TP shards stay in canonical GGUF order. The 136-byte block
            // guarantees eight-byte alignment, including for odd blocks.
            const auto *w = reinterpret_cast<const block_iq4_xs *>(base)
                + (column + wr) * (steps/2) + k/2;
            const int lo = (w->scales_l[sub/2] >> (4*(sub%2))) & 15;
            const int hi = (w->scales_h >> (2*sub)) & 3;
            b.d = __half2float(w->d) * ((lo | (hi << 4)) - 32);
            const auto *src = reinterpret_cast<const uint2 *>(w->qs + sub*16);
            digits[0] = src[0];
            digits[1] = src[1];
        } else if constexpr (Type == GGML_TYPE_Q4_K) {
            const int row = column + wr;
            int scale, zero;
            half2 dmBase;
            uint4 v;
            if (packedQ4) {
                // Reuse the decode layout in place. Each pair of 32-value
                // groups shares a byte plane and two 12-bit scale/min codes.
                const int pair = sub / 2;
                uint32_t meta;
                if (!part) {
                    const auto *tiles = reinterpret_cast<const GuTileQ4K *>(base);
                    const auto &w = tiles[(row % kDFf / 64)*8 + (row / kDFf)*4 + (row / 16)%4];
                    const int block = (row % 16)*kNbGU + k/2;
                    const int i = 4*block + pair;
                    meta = w.sc_lo[i] | (uint32_t(w.sc_hi[i]) << 16);
                    dmBase = reinterpret_cast<const half2 *>(w.dm)[block];
                    nibbles = w.qs0[i];
                    v = w.qs1[i];
                } else {
                    const auto *tiles = reinterpret_cast<const DnTileQ4K *>(base);
                    const auto &w = tiles[(4*(k/2) + pair)*(kDModel/64) + row/64];
                    const int i = row % 64;
                    meta = w.sc_lo[i] | (uint32_t(w.sc_hi[i]) << 16);
                    const auto *tail = reinterpret_cast<const half2 *>(tiles + 4*kNbDown*(kDModel/64));
                    dmBase = tail[(k/2)*kDModel + row];
                    nibbles = w.qs0[i];
                    v = w.qs1[i];
                }
                meta >>= 12*(sub%2);
                scale = meta & 63;
                zero = (meta >> 6) & 63;
            } else {
                const auto *w = reinterpret_cast<const block_q4_K *>(base) + row*(steps/2) + k/2;
                const int a = w->scales[wg], m = w->scales[wg + 4], high = w->scales[wg + 8];
                scale = sub < 4 ? a & 63 : (high & 15) | ((a >> 6) << 4);
                zero = sub < 4 ? m & 63 : (high >> 4) | ((m >> 6) << 4);
                dmBase = w->dm;
                const auto *src = reinterpret_cast<const uint4 *>(w->qs + (sub / 2) * 32);
                nibbles = src[0];
                v = src[1];
            }
            // DS4 stores a scale and the original activation sum per 32
            // elements. Match the half scale rounding of the MMQ loader.
            if constexpr (streamed) {
                b.d = __low2float(dmBase) * scale;
                bias = __high2float(dmBase) * zero;
            } else {
                const half2 dm = __hmul2(dmBase, __floats2half2_rn(float(scale), -float(zero)));
                b.d = __low2float(dm);
                bias = __high2float(dm);
            }
            digits[0] = make_uint2(v.x, v.y);
            digits[1] = make_uint2(v.z, v.w);
        } else if constexpr (q2) {
            const auto *w = reinterpret_cast<const block_q2_K *>(base)
                + (column + wr) * (steps / 2) + k / 2;
            const float2 dm = __half22float2(w->dm);
            b.d = dm.x;
            bias = dm.y;
            b.scale = w->scales[2 * sub] | (w->scales[2 * sub + 1] << 8);
            const auto *q = reinterpret_cast<const uint32_t *>(w->qs + sub / 4 * 32);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t x = (q[i] >> (2 * wg)) & 0x03030303u;
                if (i < 4) reinterpret_cast<uint32_t *>(&nibbles)[i] = x;
                else reinterpret_cast<uint32_t *>(digits)[i - 4] = x;
            }
        } else if constexpr (Type == GGML_TYPE_Q3_K) {
            // The 110-byte Q3 block guarantees only two-byte alignment.
            const auto *w = reinterpret_cast<const block_q3_K *>(base)
                + (column + wr) * (steps / 2) + k / 2;
            const int shift = (sub / 4) * 4;
            b.d = __half2float(w->d);
            b.scale = ((w->scales[2 * wg] >> shift) & 15) | ((w->scales[2 * wg + 1] >> shift) << 8);
            b.high = ((w->scales[8 + 2 * (wg % 2)] >> (wg / 2 * 2 + shift)) & 3) |
                     ((w->scales[9 + 2 * (wg % 2)] >> (wg / 2 * 2 + shift)) << 8);
            const auto *lo = w->qs + sub / 4 * 32;
            const auto *hi = w->hmask;
            // Four lanes read the same bit planes with different shifts.
            // Distribute their loads without assuming four-byte alignment.
            uint32_t qlo[2], qhi[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                qlo[j] = gguf_cache_q8::get_int_b2(lo, wg + 4*j);
                qhi[j] = gguf_cache_q8::get_int_b2(hi, wg + 4*j);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = (__shfl_sync(0xffffffff, qlo[i/4], i%4, 4) >> (2*wg)) & 0x03030303;
                const uint32_t top = (__shfl_sync(0xffffffff, qhi[i/4], i%4, 4) >> sub) & 0x01010101;
                const uint32_t x = q | ((0x01010101 - top) * 252);
                if (i < 4) reinterpret_cast<uint32_t *>(&nibbles)[i] = x;
                else reinterpret_cast<uint32_t *>(digits)[i - 4] = x;
            }
        } else {
            b = ReadWeight<Type>(base, column + wr, part, k, sub);
        }
        const auto *src = input + size_t(k)*capacity;
#pragma unroll
        for (int t = 0; t < loads; ++t) {
            x[t] = reinterpret_cast<const uint4 *>(src[activation[t]].qs)[xg];
            dx[t] = src[activation[t]].d4[wg];
        }
    };
    fetch(0);
    if constexpr (stageGrid) __syncthreads();
#pragma unroll 1
    for (int k = 0; k < steps; ++k) {
        uint32_t q[8];
        if constexpr (Type == GGML_TYPE_IQ4_XS) {
            weightScale[wr][wg] = b.d;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int2 lut = get_int_from_table_16(i%2 ? digits[i/2].y : digits[i/2].x);
                q[i] = lut.x;
                q[i+4] = lut.y;
            }
        } else if constexpr (affine || q2 || Type == GGML_TYPE_Q3_K) {
            if constexpr (affine) {
                weightScale[wr][wg] = b.d;
                weightBias[wr][wg] = bias;
            } else if constexpr (q2) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int sc = (b.scale >> (8*i)) & 255;
                    weightScale[wr][2*wg+i] = b.d * (sc & 15);
                    weightBias[wr][2*wg+i] = bias * (sc >> 4);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int sc = ((b.scale >> (8*i)) & 15) | (((b.high >> (8*i)) & 3) << 4);
                    weightScale[wr][2*wg + i] = b.d * (sc - 32);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t x = i < 4 ? reinterpret_cast<const uint32_t *>(&nibbles)[i]
                                         : reinterpret_cast<const uint32_t *>(digits)[i - 4];
                q[i] = affine ? ((x >> (4 * (wg % 2))) & 0x0f0f0f0f) : x;
            }
        } else {
            Expand<Type>(b, grid, q, weightScale[wr] + scales*wg);
        }
        wTile[wr][(2*wg) ^ (wr%8)] = make_uint4(q[0],q[1],q[2],q[3]);
        wTile[wr][(2*wg+1) ^ (wr%8)] = make_uint4(q[4],q[5],q[6],q[7]);
#pragma unroll
        for (int t = 0; t < loads; ++t) xTile[xr+inputRows*t][xg ^ (xr%8)] = x[t];
#pragma unroll
        for (int t = 0; t < loads; ++t)
            if (xg < 4) xScale[wg][xr + inputRows*t] = dx[t];
        __syncthreads();

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g == 3 && k+1 < steps) fetch(k+1);
            // In a short tail, whole warps can have no live rows. They
            // still prefetch the next K slice and join both CTA barriers.
            if constexpr (Rows == 32) {
                if (token >= live) continue;
            }
            // Two 16-channel panels per warp. XOR the 16-byte columns by
            // row to keep ldmatrix accesses in distinct banks.
            unsigned a[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto *p = &wTile[channel + 16*j + lane%16][(2*g + lane/16) ^ (lane%8)];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[j][0]), "=r"(a[j][1]), "=r"(a[j][2]), "=r"(a[j][3])
                    : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
            }
#pragma unroll
            for (int t = 0; t < slices; ++t) {
                const int r = token + t*32;
                // BuildStreamKTiles guarantees more than half a tile for
                // 64/128-row buckets. Only the last slices can be partial.
                if (t * 32 >= Rows / 2 && r >= live) break;
                unsigned v[2];
                const auto *p = &xTile[r + lane%8][(2*g + (lane/8)%2) ^ (lane%8)];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(v[0]), "=r"(v[1]) : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
                const float2 d = *reinterpret_cast<const float2 *>(&xScale[g][r + 2*wg]);
                if constexpr (affine && streamed) {
                    // Hybrid D4 uses the sum of quantized activations, not the DS4 input sum.
                    int sm0 = 0, sm1 = 0;
                    Dot16(sm0, sm1, 0x01010101u, v[0]);
                    Dot16(sm0, sm1, 0x01010101u, v[1]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int u0 = 0, u1 = 0;
                        Dot16(u0, u1, a[j/2][j%2], v[0]);
                        Dot16(u0, u1, a[j/2][j%2+2], v[1]);
                        const float sw = weightScale[channel + 8*j + lane/4][g];
                        const float sm = weightBias[channel + 8*j + lane/4][g];
                        sum[t][j][0] += (u0*sw - sm0*sm) * d.x;
                        sum[t][j][1] += (u1*sw - sm1*sm) * d.y;
                    }
                } else if constexpr (q2) {
                    // Each Q2_K group has a separate affine zero for each
                    // 16-value half. Retain both integer sums and the D4
                    // activation scale used by the V41 matrix path.
                    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    Dot16(s0, s1, 0x01010101u, v[0]);
                    Dot16(s2, s3, 0x01010101u, v[1]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                        Dot16(u0, u1, a[j/2][j%2], v[0]);
                        Dot16(u2, u3, a[j/2][j%2+2], v[1]);
                        const auto *sw = weightScale[channel + 8*j + lane/4] + 2*g;
                        const auto *sm = weightBias[channel + 8*j + lane/4] + 2*g;
                        sum[t][j][0] += ((u0*sw[0]+u2*sw[1]) - (s0*sm[0]+s2*sm[1])) * d.x;
                        sum[t][j][1] += ((u1*sw[0]+u3*sw[1]) - (s1*sm[0]+s3*sm[1])) * d.y;
                    }
                } else {
#pragma unroll
                    for (int h = 0; h < scales; ++h) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int u0 = 0, u1 = 0;
                            Dot16(u0, u1, a[j/2][j%2 + 2*h], v[h]);
                            if constexpr (scales == 1) Dot16(u0, u1, a[j/2][j%2 + 2], v[1]);
                            const float sw = weightScale[channel + 8*j + lane/4][g*scales+h];
                            if constexpr (affine) {
                                const float sm = weightBias[channel + 8*j + lane/4][g];
                                const float2 x0 = __half22float2(reinterpret_cast<const half2 *>(&d)[0]);
                                const float2 x1 = __half22float2(reinterpret_cast<const half2 *>(&d)[1]);
                                if (streamOrder) {
                                    // Same two FMAs and rounding order as StreamQ81Mma.
                                    sum[t][j][0] = fmaf(sm, x0.y, fmaf(sw*x0.x, float(u0), sum[t][j][0]));
                                    sum[t][j][1] = fmaf(sm, x1.y, fmaf(sw*x1.x, float(u1), sum[t][j][1]));
                                } else {
                                    sum[t][j][0] += fmaf(float(u0), sw*x0.x, sm*x0.y);
                                    sum[t][j][1] += fmaf(float(u1), sw*x1.x, sm*x1.y);
                                }
                            } else {
                                sum[t][j][0] = fmaf(float(u0), sw*d.x, sum[t][j][0]);
                                sum[t][j][1] = fmaf(float(u1), sw*d.y, sum[t][j][1]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < slices; ++t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = token + t*32 + 2*wg + i;
            if (r < live) {
                int dest = first+r;
                if constexpr (streamed) {
                    if (part) {
                        dest = routes[dest];
                        if (valid && column + channel + lane/4 == 0) valid[dest] = 1;
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    output[size_t(dest)*width + column + channel + 8*j + lane/4] = mmq_io<Out>::from_float(sum[t][j][i]);
            }
        }
    }
#endif
}

static void StreamMatrix(int type, const StreamedMoeBatch &b, int part,
                         const block_q8_1_mmq *input, float *out, int capacity, int inter,
                         uint8_t *valid, cudaStream_t stream) {
    const int width = part ? q4_moe_soa_sm75::kDModel : 2*inter;
    auto launch = [&](auto tag) {
        auto bucket = [&](auto size, int index, int start) {
            constexpr int rows = decltype(size)::value;
            constexpr int channels = rows == 128 ? 128 : 64;
            if (b.tiles[index])
                SoaMma128<decltype(tag)::value, rows><<<dim3(width / channels, b.tiles[index]), 4 * channels, 0, stream>>>(
                    b.weights, input, out, b.counts, b.offsets, b.tileExperts + start, nullptr, part,
                    capacity, b.routes, inter, false, false, valid);
        };
        bucket(std::integral_constant<int,128>{}, 0, 0);
        bucket(std::integral_constant<int,64>{}, 1, b.tiles[0]);
        bucket(std::integral_constant<int,32>{}, 2, b.tiles[0] + b.tiles[1]);
    };
    switch (type) {
        case GGML_TYPE_Q2_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
        case GGML_TYPE_Q3_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
        case GGML_TYPE_Q4_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        case GGML_TYPE_IQ4_XS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});
        default: GGML_ABORT("Unsupported streamed expert type");
    }
}

static void Matrix(int type, const uint8_t *const *weights, int part, Workspace &w,
                   half *out, int routes, cudaStream_t stream, int inter, int experts, bool streamOrder, bool packedQ4) {
    // BuildStreamKTiles puts 128-row tasks first and 32-row tasks at
    // the back. Each 128-row task owns at least 65 live routes.
    const int tiles = w.capacity / kTile;
    const int width = part ? q4_moe_soa_sm75::kDModel : 2*inter;
    auto launch = [&](auto tag) {
        auto bucket = [&](auto size, const int *tasks, int blocks) {
            constexpr int rows = decltype(size)::value;
            constexpr int channels = rows == 128 ? 128 : 64;
            SoaMma128<decltype(tag)::value, rows><<<dim3(width / channels, blocks), 4 * channels, 0, stream>>>(
                weights, w.quantized, out, w.counts, w.offsets, tasks, w.tileMeta, part,
                part ? w.capacity : w.inputRows, part ? nullptr : w.groupRoutes, inter, streamOrder, packedQ4);
        };
        bucket(std::integral_constant<int,128>{}, w.tileExperts, (routes+64)/65);
        bucket(std::integral_constant<int,64>{}, w.cursors, experts);
        bucket(std::integral_constant<int,32>{}, w.tileExperts+tiles-1, experts);
    };
    switch (type) {
        case GGML_TYPE_Q2_K:    return launch(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
        case GGML_TYPE_Q4_K:    return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        case GGML_TYPE_Q3_K:    return launch(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
        case GGML_TYPE_IQ4_XS:  return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});
        case GGML_TYPE_IQ3_S:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
        case GGML_TYPE_IQ3_XXS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
        case GGML_TYPE_IQ2_XXS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
        case GGML_TYPE_IQ2_XS:  return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
        case GGML_TYPE_IQ2_S:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
        case GGML_TYPE_IQ1_M:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});
        default: GGML_ABORT("Unsupported SM75 packed expert type");
    }
}

static bool CanonicalPair(int gate, int down) {
    return (gate == GGML_TYPE_IQ4_XS || gate == GGML_TYPE_Q3_K || gate == GGML_TYPE_Q2_K || gate == GGML_TYPE_Q4_K) &&
           (down == GGML_TYPE_IQ4_XS || down == GGML_TYPE_Q4_K);
}

// Called only for resident top-8 layouts. Keep the shared D4 and
// product buffers disjoint until the gate projection has consumed the input.
static void Run(const half *input, half *output, const uint8_t *const *weights, const float *scores,
                Workspace &w, int gateType, int downType, cudaStream_t stream,
                int inter, int experts, bool packed, const half *shared = nullptr, const half *gate = nullptr) {
    using namespace q4_moe_soa_sm75;
    const int rows = w.inputRows;
    auto *products = reinterpret_cast<half *>(w.products);
    BuildStreamKTiles<<<1, 256, 0, stream>>>(
        w.counts, w.tileExperts, w.cursors, w.tileMeta, experts, w.capacity / kTile);
    if (NeedsDs4(gateType))
        Quantize<RouteInput<half>, true><<<dim3(kDModel/256, rows), 256, 0, stream>>>(
            RouteInput<half>{input}, w.quantized, nullptr, nullptr, kDModel, rows);
    else
        Quantize<RouteInput<half>><<<dim3(kDModel/256, rows), 256, 0, stream>>>(
            RouteInput<half>{input}, w.quantized, nullptr, nullptr, kDModel, rows);
    const bool streamOrder = gateType == GGML_TYPE_Q2_K || gateType == GGML_TYPE_Q4_K;
    Matrix(gateType, weights, 0, w, products, rows*8, stream, inter, experts, streamOrder, packed);
    if (NeedsDs4(downType)) {
        ActivateAndQuantizeVecHalf<true><<<w.capacity, 128, 0, stream>>>(
            products, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity);
    } else {
        ActivateAndQuantizeVecHalf<false><<<w.capacity, 128, 0, stream>>>(
            products, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity);
    }
    Matrix(downType, weights, 1, w, products, rows*8, stream, inter, experts, streamOrder, packed);
    ReduceHalfProducts(w, output, scores, kDModel, 8, stream, shared, gate);
}

} // namespace soa_prefill
