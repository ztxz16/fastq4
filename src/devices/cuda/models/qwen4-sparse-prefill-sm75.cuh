#include "qwen4-mma-sm75.cuh"
// Turing, eight queries per CTA. Each warp owns two rows of eight heads,
// retaining both Q and the FP32 PV accumulator across the union of selected pages.
namespace qwen4_sm75 {

template<bool FP8>
__global__ __launch_bounds__(128, 2) void UnionPrefill(
        const half *query, const void *key, const void *value, half *output,
        const int *pages, const unsigned *masks, const int *counts,
        int rows, int maxPages, int shift, float scale, Qwen4CacheAddress address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int group = gridDim.x - 1 - blockIdx.x;
    const int count = counts[group];
    if (count < 0) return;
    const int head = blockIdx.y;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int h = lane / 4, pair = (lane % 4) * 2;
    const int first = group * 8 + warp * 2;
    const int base = group * maxPages;
    const unsigned all = 0xffffffffu;

    __shared__ uint4 sk[16][32], sv[16][32];
    // Stage 96 columns of Q in shared memory so that the accumulator
    // can stay in registers and two CTAs still fit on a Turing SM.
    constexpr int tail = 12, keep = 32 - tail;
    __shared__ uint4 shQ[tail][64];
    unsigned q[keep][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = min(first + i, rows - 1);
        const unsigned *src = reinterpret_cast<const unsigned *>(
            query + ((size_t(head * 8 + h) * rows + row) * 256 + pair));
#pragma unroll
        for (int d = 0; d < keep; ++d) q[d][i] = src[d * 4];
#pragma unroll
        for (int j = 0; j < tail / 4; ++j) {
            const int r = j * 4 + lane / 8;
            const int col = lane % 8;
            const half *a = query + ((size_t(head * 8 + col) * rows + row) * 256);
            shQ[r][warp * 16 + 8 * i + col] =
                *reinterpret_cast<const uint4 *>(a + (keep + r) * 8);
        }
    }
    float result[32][4] = {};
    float maxima[2] = {-1.e30f, -1.e30f}, sums[2] = {};
    const int mask = (1 << shift) - 1;
    const int stride = address.heads * 256;
    // Qwen4Fp8Unpack8<true> widens E4M3 at 1/256 of its value.
    // Restore K's scale here and V's in the final normalization.
    constexpr float unpackScale = FP8 ? 256.f : 1.f;
    const float dotScale = scale * unpackScale;

    auto pow2 = [](float x) {
        float r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    };
    // A plan page is four consecutive tokens, always within one physical
    // cache page. Each byte of bits gives one token's query mask.
    struct Entry { unsigned bits, k, v; };
    __shared__ Entry meta[128];
    for (int b = 0; b < count; b += 4) {
        if (b % 128 == 0) {
            const int i = b + threadIdx.x;
            const int token = i < count ? pages[base + i] * 4 : 0;
            const unsigned p = token >> shift;
            __syncthreads();
            meta[threadIdx.x] = {i < count ? masks[base + i] : 0u,
                                 (unsigned(address.keyPages[p]) << shift) + (token & mask),
                                 (unsigned(address.valuePages[p]) << shift) + (token & mask)};
            __syncthreads();
        }
        const Entry e = meta[b % 128 + warp];
        const unsigned pm[2] = {
            meta[b % 128 + pair / 4].bits >> ((pair % 4) * 8 + warp * 2),
            meta[b % 128 + pair / 4 + 2].bits >> ((pair % 4) * 8 + warp * 2)
        };
        const int offset = head * 256 + lane * 8;
        using Scalar = std::conditional_t<FP8, uint8_t, half>;
        using Vec = std::conditional_t<FP8, uint2, uint4>;
        const auto *k = static_cast<const Scalar *>(key) + size_t(e.k) * stride + offset;
        const auto *v = static_cast<const Scalar *>(value) + size_t(e.v) * stride + offset;
        Vec kVec[4], vVec[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool live = e.bits & (255u << (i * 8));
            kVec[i] = live ? *reinterpret_cast<const Vec *>(k + i * stride) : Vec{};
            vVec[i] = live ? *reinterpret_cast<const Vec *>(v + i * stride) : Vec{};
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = warp * 4 + i;
            if constexpr (FP8) {
                sk[r][lane ^ (r & 7)] = Qwen4Fp8Unpack8<true>(kVec[i]);
                sv[r][lane ^ (r & 7)] = Qwen4Fp8Unpack8<true>(vVec[i]);
            } else {
                sk[r][lane ^ (r & 7)] = kVec[i];
                sv[r][lane ^ (r & 7)] = vVec[i];
            }
        }
        __syncthreads();

        const int rk = (lane & 7) + (lane / 16) * 8;
        float z[2][4] = {};
#pragma unroll
        for (int d = 0; d < 32; d += 2) {
            unsigned a[4];
            Load4<false>(a, &sk[rk][(d + ((lane / 8) & 1)) ^ (lane & 7)]);
            unsigned y[4];
            if (d < keep) {
                y[0] = q[d][0]; y[1] = q[d][1];
                y[2] = q[d+1][0]; y[3] = q[d+1][1];
            } else {
                Load4<false>(y, &shQ[d - keep + lane / 16][16 * warp + lane % 16]);
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                Mma(z[n], y[0], y[1], a[2*n]);
                Mma(z[n], y[2], y[3], a[2*n+1]);
            }
        }
        // One running softmax per query/head. Each lane keeps a partial
        // denominator. The four lanes sharing that head reduce it once at exit.
        unsigned prob[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float s[4], mx = maxima[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool active = pm[j/2] & (1u << (i + (j%2)*8));
                s[j] = active ? __half2float(__float2half_rn(z[j/2][2*i+j%2] * dotScale)) * 1.44269504f : -1.e38f;
                mx = fmaxf(mx, s[j]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(all, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(all, mx, 2));
            if (__any_sync(all, mx > maxima[i])) {
                const float factor = pow2(maxima[i] - mx);
#pragma unroll
                for (int d = 0; d < 32; ++d) {
                    result[d][2*i] *= factor;
                    result[d][2*i+1] *= factor;
                }
                sums[i] *= factor;
            }
            maxima[i] = mx;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float x = pow2(s[2*j] - mx);
                const float y = pow2(s[2*j+1] - mx);
                sums[i] += x + y;
                const half2 p = __floats2half2_rn(x, y);
                prob[j][i] = *reinterpret_cast<const unsigned *>(&p);
            }
        }
#pragma unroll
        for (int d = 0; d < 32; d += 2) {
            unsigned a[4];
            Load4<true>(a, &sv[lane % 16][(d + lane / 16) ^ (lane & 7)]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                Mma(result[d+n], prob[0][0], prob[0][1], a[2*n]);
                Mma(result[d+n], prob[1][0], prob[1][1], a[2*n+1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (first + i >= rows) continue;
        float total = sums[i];
        total += __shfl_xor_sync(all, total, 1);
        total += __shfl_xor_sync(all, total, 2);
        const float norm = total > 0.f ? unpackScale / total : 0.f;
        half *dst = output + (size_t(head * 8 + h) * rows + first + i) * 256 + pair;
#pragma unroll
        for (int d = 0; d < 32; ++d)
            *reinterpret_cast<half2 *>(dst + d*8) = __floats2half2_rn(result[d][2*i] * norm, result[d][2*i+1] * norm);
    }
#endif
}

} // namespace qwen4_sm75
