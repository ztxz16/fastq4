#include "qwen4-device.cuh"
#include "models/qwen4_prefill_capture.h"
#include "causal-conv-decode.cuh"
namespace {
    // FP32 sequence recurrence with independent column tiles and register state.
    __global__ void Qwen4PrefillNormalizeKernel(const float *qkv, float *qk,
            int keyHeads, int valueHeads, float eps, float inv) {
        const int head = blockIdx.x % keyHeads, row = blockIdx.x / keyHeads;
        const int lane = threadIdx.x;
        const size_t channels = size_t(2 * keyHeads + valueHeads) * 128;
        const float *qp = qkv + size_t(row) * channels + head * 128;
        const float *kp = qp + keyHeads * 128;
        float4 q = reinterpret_cast<const float4 *>(qp)[lane];
        float4 k = reinterpret_cast<const float4 *>(kp)[lane];
        float qs = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
        float ks = k.x*k.x + k.y*k.y + k.z*k.z + k.w*k.w;
        for (int shift = 16; shift; shift >>= 1) {
            qs += __shfl_down_sync(0xffffffffu, qs, shift);
            ks += __shfl_down_sync(0xffffffffu, ks, shift);
        }
        const float qn = rsqrtf(__shfl_sync(0xffffffffu, qs, 0) / 128 + eps);
        const float kn = rsqrtf(__shfl_sync(0xffffffffu, ks, 0) / 128 + eps);
        q.x = (q.x * qn * inv) * inv; q.y = (q.y * qn * inv) * inv;
        q.z = (q.z * qn * inv) * inv; q.w = (q.w * qn * inv) * inv;
        k.x = k.x * kn * inv; k.y = k.y * kn * inv;
        k.z = k.z * kn * inv; k.w = k.w * kn * inv;
        float *target = qk + size_t(blockIdx.x) * 256;
        reinterpret_cast<float4 *>(target)[lane] = q;
        reinterpret_cast<float4 *>(target + 128)[lane] = k;
    }

    template<typename T>
    __global__ void Qwen4PrefillGatesKernel(const T *alpha, const T *beta,
            const float *aLog, const float *dtBias, float2 *gates,
            int heads, size_t count, bool betaIsProbability) {
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < count; i += size_t(gridDim.x) * blockDim.x) {
            const int h = i % heads;
            const float x = float(alpha[i]) + dtBias[h];
            const float sp = x > 20.f ? x : log1p(expf(x));
            gates[i] = make_float2(expf(-expf((double)aLog[h]) * sp),
                                   betaIsProbability ? float(beta[i]) : 1.0 / (1.0 + expf(-float(beta[i]))));
        }
    }

    template <typename GateT>
    __device__ __forceinline__ float Qwen4GdnGateToFloat(GateT v) {
        if constexpr (std::is_same_v<GateT, half>) return __half2float(v);
        else if constexpr (std::is_same_v<GateT, __nv_bfloat16>) return __bfloat162float(v);
        else return float(v);
    }

    __device__ __forceinline__ float4 Qwen4GdnLoad4(const half *ptr, int lane) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(ptr) + lane);
        const half2 h0 = *reinterpret_cast<const half2 *>(&raw.x);
        const half2 h1 = *reinterpret_cast<const half2 *>(&raw.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // WMMA leaves the mapping between accumulator registers and matrix coordinates
    // unspecified. Load a numbered tile through the same API to get the coordinates
    // used by this device. All warps can then reuse the original shared storage.
    struct GdnAccumulatorLayout {
        using Fragment = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>;
        int offsets[Fragment::num_elements];

        __device__ explicit GdnAccumulatorLayout(float *scratch) {
            for (int i = threadIdx.x; i < 256; i += blockDim.x) scratch[i] = float(i);
            __syncthreads();
            Fragment positions;
            nvcuda::wmma::load_matrix_sync(positions, scratch, 16, nvcuda::wmma::mem_row_major);
            #pragma unroll
            for (int i = 0; i < Fragment::num_elements; ++i) offsets[i] = int(positions.x[i]);
            __syncthreads();
        }

        template <typename F>
        __device__ __forceinline__ void Visit(const Fragment &fragment, F emit) const {
            #pragma unroll
            for (int i = 0; i < Fragment::num_elements; ++i)
                emit(offsets[i] / 16, offsets[i] % 16, fragment.x[i]);
        }

        __device__ __forceinline__ void StoreHalf(const Fragment &fragment, half *tile, int stride) const {
            Visit(fragment, [&](int row, int col, float value) { tile[row * stride + col] = __float2half_rn(value); });
        }
    };
#endif

    template <typename GateT>
    __global__ __launch_bounds__(256, 2)
    void Qwen4GdnChunkPrepareWU_8W(
            const half * __restrict__ qkv,
            const GateT * __restrict__ alpha, const GateT * __restrict__ beta,
            const float * __restrict__ aLog, const float * __restrict__ dtBias,
            half * __restrict__ outW, half * __restrict__ outU,
            half * __restrict__ outM,
            half * __restrict__ outQ, half * __restrict__ outK,
            float * __restrict__ outG,
            int keyHeads, int valueHeads, int sequence, int numChunks,
            float eps, float inv, bool betaIsProb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        const int chunk = blockIdx.x;
        const int head = blockIdx.y;
        const int headsPerKey = valueHeads / keyHeads;
        const int keyHead = head / headsPerKey;
        const bool writeQK = (head % headsPerKey) == 0;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const size_t channels = size_t(2 * keyHeads + valueHeads) * 128;
        const size_t rowBase = size_t(chunk) * 64;
        const size_t chunkIdx = size_t(head) * numChunks + chunk;
        const size_t khChunkIdx = size_t(keyHead) * numChunks + chunk;

        __shared__ __align__(32) half shK[64][136];       // 17,408 B
        __shared__ __align__(32) union {
            struct {
                half q[64][136];                          // 17,408 B
                half m[64][64];                           //  8,192 B
            } qm;
            struct {
                float a[64][64];                          // 16,384 B
                half l[64][72];                           //  9,216 B
            } wy;
        } sh1;
        __shared__ float shG[64], shBeta[64], shExpG[64];

        const GdnAccumulatorLayout layout(&sh1.wy.a[0][0]);

        if (tid < 64) {
            // Pad the last WY tile with identity updates, including the log decay.
            if (rowBase + tid >= sequence) {
                shG[tid] = shBeta[tid] = 0.0f;
            } else {
                const size_t gi = (rowBase + tid) * valueHeads + head;
                const float x = Qwen4GdnGateToFloat(alpha[gi]) + dtBias[head];
                const float sp = x > 20.0f ? x : log1pf(__expf(x));
                shG[tid] = -expf(aLog[head]) * sp;
                const float bv = Qwen4GdnGateToFloat(beta[gi]);
                shBeta[tid] = betaIsProb ? bv : (1.0f / (1.0f + __expf(-bv)));
            }
        }
        __syncthreads();
        if (tid < 64) {
            float val = shG[tid];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float up = __shfl_up_sync(0xffffffffu, val, off);
                if (lane >= off) val += up;
            }
            shG[tid] = val;
        }
        __syncthreads();
        if (tid >= 32 && tid < 64) shG[tid] += shG[31];
        __syncthreads();
        if (tid < 64) {
            outG[chunkIdx * 64 + tid] = shG[tid];
            shExpG[tid] = __expf(shG[tid]);
        }

        const float inv2 = inv * inv;
        for (int r = warp; r < 64; r += 8) {
            const size_t tRow = rowBase + r;
            const half *qp = qkv + (tRow < sequence ? tRow : 0) * channels + keyHead * 128;
            const half *kp = qp + keyHeads * 128;
            float4 q = tRow < sequence ? Qwen4GdnLoad4(qp, lane) : make_float4(0, 0, 0, 0);
            float4 k = tRow < sequence ? Qwen4GdnLoad4(kp, lane) : make_float4(0, 0, 0, 0);
            float qs = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
            float ks = k.x*k.x + k.y*k.y + k.z*k.z + k.w*k.w;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) {
                qs += __shfl_xor_sync(0xffffffffu, qs, sh);
                ks += __shfl_xor_sync(0xffffffffu, ks, sh);
            }
            const float qn = rsqrtf(qs * (1.0f / 128.0f) + eps) * inv2;
            const float kn = rsqrtf(ks * (1.0f / 128.0f) + eps) * inv;
            const half2 qh0 = __floats2half2_rn(q.x * qn, q.y * qn);
            const half2 qh1 = __floats2half2_rn(q.z * qn, q.w * qn);
            const half2 kh0 = __floats2half2_rn(k.x * kn, k.y * kn);
            const half2 kh1 = __floats2half2_rn(k.z * kn, k.w * kn);
            const int c4 = lane << 2;
            *reinterpret_cast<half2 *>(&sh1.qm.q[r][c4 + 0]) = qh0;
            *reinterpret_cast<half2 *>(&sh1.qm.q[r][c4 + 2]) = qh1;
            *reinterpret_cast<half2 *>(&shK[r][c4 + 0]) = kh0;
            *reinterpret_cast<half2 *>(&shK[r][c4 + 2]) = kh1;
            if (writeQK) {
                const size_t dstOff = khChunkIdx * (64 * 128) + r * 128 + c4;
                union { half2 h2[2]; uint2 u2; } qpck, kpck;
                qpck.h2[0] = qh0; qpck.h2[1] = qh1;
                kpck.h2[0] = kh0; kpck.h2[1] = kh1;
                *reinterpret_cast<uint2 *>(outQ + dstOff) = qpck.u2;
                *reinterpret_cast<uint2 *>(outK + dstOff) = kpck.u2;
            }
        }
        __syncthreads();

        auto getTri = [](int t, int &br, int &bc) {
            if (t == 0) { br = 0; bc = 0; }
            else if (t < 3) { br = 1; bc = t - 1; }
            else if (t < 6) { br = 2; bc = t - 3; }
            else { br = 3; bc = t - 6; }
        };

        // Causal M = tril((Q @ K^T) * exp(G_i - G_j)) -> sh1.qm.m -> coalesced outM.
        for (int tIdx = warp; tIdx < 10; tIdx += 8) {
            int br, bc; getTri(tIdx, br, bc);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fk;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fm;
            wmma::fill_fragment(fm, 0.0f);
            #pragma unroll
            for (int d = 0; d < 128; d += 16) {
                wmma::load_matrix_sync(fq, &sh1.qm.q[br * 16][d], 136);
                wmma::load_matrix_sync(fk, &shK[bc * 16][d], 136);
                wmma::mma_sync(fm, fq, fk, fm);
            }
            layout.Visit(fm, [&](int r, int c, float value) {
                const int row = br * 16 + r, col = bc * 16 + c;
                sh1.qm.m[row][col] = __float2half_rn(row >= col ? value * __expf(shG[row] - shG[col]) : 0.0f);
            });
        }
        __syncthreads();
        half *dstM = outM + chunkIdx * 4096;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 3, c8 = (i & 7) << 3;
            *reinterpret_cast<uint4 *>(dstM + r * 64 + c8) =
                ((r >> 4) >= (c8 >> 4)) ? *reinterpret_cast<const uint4 *>(&sh1.qm.m[r][c8]) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // Strictly lower-triangular A_ij -> sh1.wy.a (diag) & sh1.wy.l (off-diag half directly).
        for (int tIdx = warp; tIdx < 10; tIdx += 8) {
            int br, bc; getTri(tIdx, br, bc);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            #pragma unroll
            for (int d = 0; d < 128; d += 16) {
                wmma::load_matrix_sync(fa, &shK[br * 16][d], 136);
                wmma::load_matrix_sync(fb, &shK[bc * 16][d], 136);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            layout.Visit(fc, [&](int r, int c, float value) {
                const int row = br * 16 + r, col = bc * 16 + c;
                const float a = row > col ? shBeta[row] * __expf(shG[row] - shG[col]) * value : 0.0f;
                if (br == bc) sh1.wy.a[row][col] = a;
                else sh1.wy.l[bc * 16 + r][br * 16 + c] = __float2half_rn(a);
            });
        }
        __syncthreads();

        // Warps 0..3 invert four 16x16 diagonal blocks || Warps 4..7 scale shK by beta * exp(G).
        if (warp < 4) {
            const int b = warp * 16;
#if __CUDA_ARCH__ == 750
            // Solve a column in registers. sh1.wy.a remains the original A
            // throughout, so no inter-lane synchronization is necessary.
            if (lane < 16) {
                float column[16];
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    column[i] = -sh1.wy.a[b + i][b + lane];
#pragma unroll
                for (int m = 1; m < 15; ++m) {
#pragma unroll
                    for (int i = m + 1; i < 16; ++i)
                        if (lane < m) column[i] = fmaf(-sh1.wy.a[b + i][b + m], column[m], column[i]);
                }
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    sh1.wy.l[b + i][b + lane] = __float2half_rn(i > lane ? column[i] : float(i == lane));
            }
#else
            for (int i = 1; i < 16; ++i) {
                float s = 0.0f;
                if (lane < i) {
                    s = -sh1.wy.a[b + i][b + lane];
                    for (int m = lane + 1; m < i; ++m)
                        s = fmaf(-sh1.wy.a[b + i][b + m], sh1.wy.a[b + m][b + lane], s);
                }
                __syncwarp();
                if (lane < i) sh1.wy.a[b + i][b + lane] = s;
                __syncwarp();
            }
            if (lane < 16) sh1.wy.a[b + lane][b + lane] = 1.0f;
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4, c = idx & 15;
                sh1.wy.l[b + r][b + c] = __float2half_rn(sh1.wy.a[b + r][b + c]);
            }
#endif
        } else {
            const int w4 = warp - 4;
            for (int r = w4; r < 64; r += 4) {
                const half2 sc2 = __float2half2_rn(shBeta[r] * shExpG[r]);
                half2 *p = reinterpret_cast<half2 *>(&shK[r][lane << 2]);
                p[0] = __hmul2(p[0], sc2); p[1] = __hmul2(p[1], sc2);
            }
        }
        __syncthreads();

        // Register-direct 3-phase WMMA solve for 6 off-diagonal blocks of L = (I + A)^-1.
        auto solveOff = [&](int br, int bc) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            for (int k = bc; k < br; ++k) {
                wmma::load_matrix_sync(fa, &sh1.wy.l[k * 16][br * 16], 72);
                wmma::load_matrix_sync(fb, &sh1.wy.l[k * 16][bc * 16], 72);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            const int r0 = br * 16, c0 = bc * 16;
            layout.Visit(fc, [&](int r, int c, float value) {
                sh1.wy.l[r0 + r][c0 + c] = __float2half_rn(-value);
            });
            __syncwarp();
            wmma::fill_fragment(fc, 0.0f);
            wmma::load_matrix_sync(fa, &sh1.wy.l[r0][r0], 72);
            wmma::load_matrix_sync(fb, &sh1.wy.l[r0][c0], 72);
            wmma::mma_sync(fc, fa, fb, fc);
            layout.StoreHalf(fc, &sh1.wy.l[r0][c0], 72);
        };
        if (warp == 0) solveOff(1, 0);
        else if (warp == 1) solveOff(2, 1);
        else if (warp == 2) solveOff(3, 2);
        __syncthreads();
        if (warp == 0) solveOff(2, 0);
        else if (warp == 1) solveOff(3, 1);
        __syncthreads();
        if (warp == 0) solveOff(3, 0);
        __syncthreads();

        half *shOutHalf = reinterpret_cast<half *>(&sh1.wy.a[0][0]);
        const int wr = warp >> 1, wc = warp & 1;
        const int dMax = (wr + 1) * 16;
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fl;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fk;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fw[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) wmma::fill_fragment(fw[n], 0.0f);
            for (int d = 0; d < dMax; d += 16) {
                wmma::load_matrix_sync(fl, &sh1.wy.l[wr * 16][d], 72);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    wmma::load_matrix_sync(fk, &shK[d][wc * 64 + n * 16], 136);
                    wmma::mma_sync(fw[n], fl, fk, fw[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                layout.StoreHalf(fw[n], shOutHalf + wr * 16 * 128 + wc * 64 + n * 16, 128);
        }
        __syncthreads();
        half *dstW = outW + chunkIdx * (64 * 128);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 4, c8 = (i & 15) << 3;
            *reinterpret_cast<uint4 *>(dstW + r * 128 + c8) = *reinterpret_cast<const uint4 *>(shOutHalf + r * 128 + c8);
        }

        const size_t vOff = size_t(2 * keyHeads + head) * 128;
        for (int r = warp; r < 64; r += 8) {
            const float b = shBeta[r];
            const float4 vv = rowBase + r < sequence
                ? Qwen4GdnLoad4(qkv + (rowBase + r) * channels + vOff, lane)
                : make_float4(0, 0, 0, 0);
            const int c4 = lane << 2;
            *reinterpret_cast<half2 *>(&shK[r][c4 + 0]) = __floats2half2_rn(vv.x * b, vv.y * b);
            *reinterpret_cast<half2 *>(&shK[r][c4 + 2]) = __floats2half2_rn(vv.z * b, vv.w * b);
        }
        __syncthreads();

        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fl;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fu[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) wmma::fill_fragment(fu[n], 0.0f);
            for (int d = 0; d < dMax; d += 16) {
                wmma::load_matrix_sync(fl, &sh1.wy.l[wr * 16][d], 72);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    wmma::load_matrix_sync(fv, &shK[d][wc * 64 + n * 16], 136);
                    wmma::mma_sync(fu[n], fl, fv, fu[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                layout.StoreHalf(fu[n], shOutHalf + wr * 16 * 128 + wc * 64 + n * 16, 128);
        }
        __syncthreads();
        half *dstU = outU + chunkIdx * (64 * 128);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 4, c8 = (i & 15) << 3;
            *reinterpret_cast<uint4 *>(dstU + r * 128 + c8) = *reinterpret_cast<const uint4 *>(shOutHalf + r * 128 + c8);
        }
#endif
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __device__ __forceinline__ void StoreGdnValueResidual8(const half *input, const float *predicted, half *output) {
        union { uint4 packed; half2 pairs[4]; } values;
        values.packed = __ldg(reinterpret_cast<const uint4 *>(input));
        const float4 *corrections = reinterpret_cast<const float4 *>(predicted);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 t = corrections[i];
            const float2 lo = __half22float2(values.pairs[2 * i]);
            const float2 hi = __half22float2(values.pairs[2 * i + 1]);
            values.pairs[2 * i] = __floats2half2_rn(lo.x - t.x, lo.y - t.y);
            values.pairs[2 * i + 1] = __floats2half2_rn(hi.x - t.z, hi.y - t.w);
        }
        *reinterpret_cast<uint4 *>(output) = values.packed;
    }

    // Four warps stage a 64-row tile. Q and K are scaled per row before WMMA.
    template <int Columns, bool Scale>
    __device__ __forceinline__ void LoadGdnRecurrentTile(
            const half *src, half (&dst)[64][Columns + 8], const float *rowScale = nullptr) {
        constexpr int vectorsPerRow = Columns / 8;
        #pragma unroll
        for (int step = 0; step < 64 * vectorsPerRow / 128; ++step) {
            const int i = threadIdx.x + step * 128;
            const int row = i / vectorsPerRow;
            const int col = (i % vectorsPerRow) * 8;
            union { uint4 packed; half2 pairs[4]; } values;
            values.packed = __ldg(reinterpret_cast<const uint4 *>(src + row * Columns + col));
            if constexpr (Scale) {
                const half2 scale = __float2half2_rn(rowScale[row]);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) values.pairs[pair] = __hmul2(values.pairs[pair], scale);
            }
            *reinterpret_cast<uint4 *>(&dst[row][col]) = values.packed;
        }
    }
#endif

    // Keep the recurrent state in WMMA fragments across chunks.
    __global__ __launch_bounds__(128, 2)
    void Qwen4GdnChunkRecurrentWU_4W(
            const half * __restrict__ inW, const half * __restrict__ inU,
            const half * __restrict__ inM,
            const half * __restrict__ inQ, const half * __restrict__ inK,
            const float * __restrict__ inG,
            const float * __restrict__ stateIn, float * __restrict__ stateOut,
            float * __restrict__ output,
            int keyHeads, int valueHeads, int sequence, int numChunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        const int head = blockIdx.x;
        const int vTile = blockIdx.y;
        const int vBase = vTile * 32;
        const int keyHead = head / (valueHeads / keyHeads);
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int rBase = warp * 16;
        const int mBase = warp * 32;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s00, s01, s10, s11;
        const size_t stateBase = size_t(head) * 128 * 128 + vBase;
        wmma::load_matrix_sync(s00, stateIn + stateBase + (mBase + 0) * 128 + 0, 128, wmma::mem_row_major);
        wmma::load_matrix_sync(s01, stateIn + stateBase + (mBase + 0) * 128 + 16, 128, wmma::mem_row_major);
        wmma::load_matrix_sync(s10, stateIn + stateBase + (mBase + 16) * 128 + 0, 128, wmma::mem_row_major);
        wmma::load_matrix_sync(s11, stateIn + stateBase + (mBase + 16) * 128 + 16, 128, wmma::mem_row_major);

        __shared__ __align__(32) half shS[128][40];
        __shared__ __align__(32) half shX[64][136];
        __shared__ __align__(32) half shV[64][40];
        __shared__ __align__(32) union {
            float tmp[64][36];
            half m[64][72];
        } shTmp;
        __shared__ float shExpG[64], shExpDecay[64];

        const GdnAccumulatorLayout layout(&shTmp.tmp[0][0]);
        const size_t headChunkBase = size_t(head) * numChunks;
        const size_t khChunkBase = size_t(keyHead) * numChunks;

        for (int c = 0; c < numChunks; ++c) {
            const size_t cid = headChunkBase + c;
            const size_t khCid = khChunkBase + c;
            const size_t rowBase = size_t(c) * 64;

            if (tid < 64) {
                const float g = inG[cid * 64 + tid];
                const float gLast = inG[cid * 64 + 63];
                shExpG[tid] = __expf(g);
                shExpDecay[tid] = __expf(gLast - g);
            }
            layout.StoreHalf(s00, &shS[mBase][0], 40);
            layout.StoreHalf(s01, &shS[mBase][16], 40);
            layout.StoreHalf(s10, &shS[mBase + 16][0], 40);
            layout.StoreHalf(s11, &shS[mBase + 16][16], 40);
            LoadGdnRecurrentTile<128, false>(inW + cid * (64 * 128), shX);
            __syncthreads();
            const float decay = shExpG[63];

            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
                wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    wmma::load_matrix_sync(fa, &shX[rBase][d], 136);
                    wmma::load_matrix_sync(fb0, &shS[d][0], 40);
                    wmma::load_matrix_sync(fb1, &shS[d][16], 40);
                    wmma::mma_sync(fc0, fa, fb0, fc0);
                    wmma::mma_sync(fc1, fa, fb1, fc1);
                }
                wmma::store_matrix_sync(&shTmp.tmp[rBase][0], fc0, 36, wmma::mem_row_major);
                wmma::store_matrix_sync(&shTmp.tmp[rBase][16], fc1, 36, wmma::mem_row_major);
            }
            __syncthreads();

            const half *uPtr = inU + cid * (64 * 128) + vBase;
            {
                const int uRow0 = tid >> 2;
                const int uCol8 = (tid & 3) << 3;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = uRow0 + s * 32;
                    StoreGdnValueResidual8(uPtr + r * 128 + uCol8, &shTmp.tmp[r][uCol8], &shV[r][uCol8]);
                }
            }
            __syncthreads();
            LoadGdnRecurrentTile<128, true>(inQ + khCid * (64 * 128), shX, shExpG);
            LoadGdnRecurrentTile<64, false>(inM + cid * (64 * 64), shTmp.m);
            __syncthreads();

            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo0, fo1;
                wmma::fill_fragment(fo0, 0.0f); wmma::fill_fragment(fo1, 0.0f);
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    wmma::load_matrix_sync(fa, &shX[rBase][d], 136);
                    wmma::load_matrix_sync(fb0, &shS[d][0], 40);
                    wmma::load_matrix_sync(fb1, &shS[d][16], 40);
                    wmma::mma_sync(fo0, fa, fb0, fo0);
                    wmma::mma_sync(fo1, fa, fb1, fo1);
                }
                const int dMax = rBase + 16;
                for (int d = 0; d < dMax; d += 16) {
                    wmma::load_matrix_sync(fa, &shTmp.m[rBase][d], 72);
                    wmma::load_matrix_sync(fb0, &shV[d][0], 40);
                    wmma::load_matrix_sync(fb1, &shV[d][16], 40);
                    wmma::mma_sync(fo0, fa, fb0, fo0);
                    wmma::mma_sync(fo1, fa, fb1, fo1);
                }
                __syncthreads();
                wmma::store_matrix_sync(&shTmp.tmp[rBase][0], fo0, 36, wmma::mem_row_major);
                wmma::store_matrix_sync(&shTmp.tmp[rBase][16], fo1, 36, wmma::mem_row_major);
            }
            LoadGdnRecurrentTile<128, true>(inK + khCid * (64 * 128), shX, shExpDecay);
            __syncthreads();

            {
                const int oRow0 = tid >> 3;
                const int oCol4 = (tid & 7) << 2;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int r = oRow0 + s * 16;
                    if (rowBase + r >= sequence) continue;
                    *reinterpret_cast<float4 *>(&output[((rowBase + r) * valueHeads + head) * 128 + vBase + oCol4]) =
                        *reinterpret_cast<const float4 *>(&shTmp.tmp[r][oCol4]);
                }
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                s00.x[e] *= decay; s01.x[e] *= decay;
                s10.x[e] *= decay; s11.x[e] *= decay;
            }
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> fk0, fk1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv0, fv1;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    wmma::load_matrix_sync(fk0, &shX[ks][mBase], 136);
                    wmma::load_matrix_sync(fk1, &shX[ks][mBase + 16], 136);
                    wmma::load_matrix_sync(fv0, &shV[ks][0], 40);
                    wmma::load_matrix_sync(fv1, &shV[ks][16], 40);
                    wmma::mma_sync(s00, fk0, fv0, s00);
                    wmma::mma_sync(s01, fk0, fv1, s01);
                    wmma::mma_sync(s10, fk1, fv0, s10);
                    wmma::mma_sync(s11, fk1, fv1, s11);
                }
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 0) * 128 + 0, s00, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 0) * 128 + 16, s01, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 16) * 128 + 0, s10, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 16) * 128 + 16, s11, 128, wmma::mem_row_major);
#endif
    }

    // Bit-exact V16 specialization (8 CTAs per value head) to saturate SM70 when valueHeads <= 16 (e.g. TP2).
    __global__ __launch_bounds__(128, 2)
    void Qwen4GdnChunkRecurrentWU_V16_4W(
            const half * __restrict__ inW, const half * __restrict__ inU,
            const half * __restrict__ inM,
            const half * __restrict__ inQ, const half * __restrict__ inK,
            const float * __restrict__ inG,
            const float * __restrict__ stateIn, float * __restrict__ stateOut,
            float * __restrict__ output,
            int keyHeads, int valueHeads, int sequence, int numChunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        const int head = blockIdx.x;
        const int vTile = blockIdx.y;
        const int vBase = vTile * 16;
        const int keyHead = head / (valueHeads / keyHeads);
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int rBase = warp * 16;
        const int mBase = warp * 32;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s0, s1;
        const size_t stateBase = size_t(head) * 128 * 128 + vBase;
        wmma::load_matrix_sync(s0, stateIn + stateBase + (mBase + 0) * 128, 128, wmma::mem_row_major);
        wmma::load_matrix_sync(s1, stateIn + stateBase + (mBase + 16) * 128, 128, wmma::mem_row_major);

        __shared__ __align__(32) half shS[128][24];
        __shared__ __align__(32) half shX[64][136];
        __shared__ __align__(32) half shV[64][24];
        __shared__ __align__(32) union {
            float tmp[64][20];
            half m[64][72];
        } shTmp;
        __shared__ float shExpG[64], shExpDecay[64];

        const GdnAccumulatorLayout layout(&shTmp.tmp[0][0]);
        const size_t headChunkBase = size_t(head) * numChunks;
        const size_t khChunkBase = size_t(keyHead) * numChunks;

        for (int c = 0; c < numChunks; ++c) {
            const size_t cid = headChunkBase + c;
            const size_t khCid = khChunkBase + c;
            const size_t rowBase = size_t(c) * 64;

            if (tid < 64) {
                const float g = inG[cid * 64 + tid];
                const float gLast = inG[cid * 64 + 63];
                shExpG[tid] = __expf(g);
                shExpDecay[tid] = __expf(gLast - g);
            }
            layout.StoreHalf(s0, &shS[mBase][0], 24);
            layout.StoreHalf(s1, &shS[mBase + 16][0], 24);
            LoadGdnRecurrentTile<128, false>(inW + cid * (64 * 128), shX);
            __syncthreads();
            const float decay = shExpG[63];

            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
                wmma::fill_fragment(fc, 0.0f);
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    wmma::load_matrix_sync(fa, &shX[rBase][d], 136);
                    wmma::load_matrix_sync(fb, &shS[d][0], 24);
                    wmma::mma_sync(fc, fa, fb, fc);
                }
                wmma::store_matrix_sync(&shTmp.tmp[rBase][0], fc, 20, wmma::mem_row_major);
            }
            __syncthreads();

            const half *uPtr = inU + cid * (64 * 128) + vBase;
            {
                const int r = tid >> 1;
                const int uCol8 = (tid & 1) << 3;
                StoreGdnValueResidual8(uPtr + r * 128 + uCol8, &shTmp.tmp[r][uCol8], &shV[r][uCol8]);
            }
            __syncthreads();
            LoadGdnRecurrentTile<128, true>(inQ + khCid * (64 * 128), shX, shExpG);
            LoadGdnRecurrentTile<64, false>(inM + cid * (64 * 64), shTmp.m);
            __syncthreads();

            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
                wmma::fill_fragment(fo, 0.0f);
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    wmma::load_matrix_sync(fa, &shX[rBase][d], 136);
                    wmma::load_matrix_sync(fb, &shS[d][0], 24);
                    wmma::mma_sync(fo, fa, fb, fo);
                }
                const int dMax = rBase + 16;
                for (int d = 0; d < dMax; d += 16) {
                    wmma::load_matrix_sync(fa, &shTmp.m[rBase][d], 72);
                    wmma::load_matrix_sync(fb, &shV[d][0], 24);
                    wmma::mma_sync(fo, fa, fb, fo);
                }
                __syncthreads();
                wmma::store_matrix_sync(&shTmp.tmp[rBase][0], fo, 20, wmma::mem_row_major);
            }
            LoadGdnRecurrentTile<128, true>(inK + khCid * (64 * 128), shX, shExpDecay);
            __syncthreads();

            {
                const int oRow0 = tid >> 2;
                const int oCol4 = (tid & 3) << 2;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = oRow0 + s * 32;
                    if (rowBase + r >= sequence) continue;
                    *reinterpret_cast<float4 *>(&output[((rowBase + r) * valueHeads + head) * 128 + vBase + oCol4]) =
                        *reinterpret_cast<const float4 *>(&shTmp.tmp[r][oCol4]);
                }
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                s0.x[e] *= decay;
                s1.x[e] *= decay;
            }
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> fk0, fk1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    wmma::load_matrix_sync(fk0, &shX[ks][mBase], 136);
                    wmma::load_matrix_sync(fk1, &shX[ks][mBase + 16], 136);
                    wmma::load_matrix_sync(fv, &shV[ks][0], 24);
                    wmma::mma_sync(s0, fk0, fv, s0);
                    wmma::mma_sync(s1, fk1, fv, s1);
                }
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 0) * 128, s0, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 16) * 128, s1, 128, wmma::mem_row_major);
#endif
    }

    __global__ __launch_bounds__(128)
    void Qwen4PrefillRecurrentKernel(const float * __restrict__ qkv, const float * __restrict__ qk,
            const float2 * __restrict__ gates, const float * __restrict__ initial,
            float * __restrict__ state, float * __restrict__ output,
            int keyHeads, int valueHeads, int sequence) {
        // SPLIT=8 blocks per valueHead (16 V-cols/block, 8 K-groups x 16 K-elems/thread):
        // doubles SM occupancy vs SPLIT=4 and cuts barriers from 3 to 2 per token via double-buffered q/k.
        constexpr int SPLIT = 8;
        constexpr int V_COLS = 16;
        constexpr int K_PER_T = 16;
        const int head = (blockIdx.x / SPLIT) % valueHeads;
        const int batch = blockIdx.x / (SPLIT * valueHeads);
        const int first = (blockIdx.x % SPLIT) * V_COLS;
        const int tid = threadIdx.x;
        const int col = tid & (V_COLS - 1);
        const int group = tid >> 4;
        const int warp = tid >> 5;
        const int keyHead = head / (valueHeads / keyHeads);
        const size_t channels = size_t(2 * keyHeads + valueHeads) * 128;
        const size_t stateBase = (size_t(batch) * valueHeads + head) * 128 * 128;
        __shared__ float query[2][128], key[2][128], memoryPart[4][V_COLS], outputPart[4][V_COLS];
        float values[K_PER_T];
        #pragma unroll
        for (int i = 0; i < K_PER_T; ++i)
            values[i] = initial[stateBase + (group * K_PER_T + i) * 128 + first + col];
        size_t row = size_t(batch) * sequence;
        const float *norm = qk + (row * keyHeads + keyHead) * 256;
        query[0][tid] = norm[tid];
        key[0][tid] = norm[128 + tid];
        float nextV = qkv[row * channels + (2 * keyHeads + head) * 128 + first + col];
        float2 nextGate = gates[row * valueHeads + head];
        __syncthreads();
        for (int t = 0; t < sequence; ++t, ++row) {
            const int cur = t & 1, nxt = cur ^ 1;
            const float v = nextV, decay = nextGate.x, beta = nextGate.y;
            float nQ = 0.f, nK = 0.f;
            if (t + 1 < sequence) {
                norm = qk + ((row + 1) * keyHeads + keyHead) * 256;
                nQ = norm[tid]; nK = norm[128 + tid];
                nextV = qkv[(row + 1) * channels + (2 * keyHeads + head) * 128 + first + col];
                nextGate = gates[(row + 1) * valueHeads + head];
            }
            float memory = 0.f;
            #pragma unroll
            for (int i = 0; i < K_PER_T; ++i) {
                values[i] *= decay;
                memory = fmaf(values[i], key[cur][group * K_PER_T + i], memory);
            }
            memory += __shfl_xor_sync(0xffffffff, memory, V_COLS);
            if ((tid & 31) < V_COLS) memoryPart[warp][col] = memory;
            __syncthreads();
            const float sum = ((memoryPart[0][col] + memoryPart[1][col]) +
                               memoryPart[2][col]) + memoryPart[3][col];
            const float delta = (v - sum) * beta;
            float result = 0.f;
            #pragma unroll
            for (int i = 0; i < K_PER_T; ++i) {
                values[i] = fmaf(key[cur][group * K_PER_T + i], delta, values[i]);
                result = fmaf(values[i], query[cur][group * K_PER_T + i], result);
            }
            result += __shfl_xor_sync(0xffffffff, result, V_COLS);
            if ((tid & 31) < V_COLS) outputPart[warp][col] = result;
            if (t + 1 < sequence) {
                query[nxt][tid] = nQ;
                key[nxt][tid] = nK;
            }
            __syncthreads();
            if (tid < V_COLS)
                output[(row * valueHeads + head) * 128 + first + col] =
                    ((outputPart[0][col] + outputPart[1][col]) + outputPart[2][col]) + outputPart[3][col];
        }
        #pragma unroll
        for (int i = 0; i < K_PER_T; ++i)
            state[stateBase + (group * K_PER_T + i) * 128 + first + col] = values[i];
    }

    template<bool OUT_OF_PLACE_STATE>
    __global__ void CausalDepthwiseConv1DDecodeKernel(
            const void *input, int inputType, const float *weight,
            float *state, float *output, int total, int channels,
            int kernel, bool silu, float *nextState) {
        const int item = blockIdx.x * blockDim.x + threadIdx.x;
        if (item >= total) {
            return;
        }
        const int channel = item % channels;
        const float *previous = state + (uint64_t)item * kernel;
        float *stateRow = (OUT_OF_PLACE_STATE ? nextState : state) + (uint64_t)item * kernel;
        for (int tap = 0; tap + 1 < kernel; tap++) {
            stateRow[tap] = previous[tap + 1];
        }
        stateRow[kernel - 1] =
            Qwen4CudaLoadActivation(input, inputType, item);
        const float *weightRow = weight + (uint64_t)channel * kernel;
        float value = fastllm::cuda_conv::Dot<float, float, false>(stateRow, weightRow, kernel);
        if (silu) {
            value = value / (1.0 + expf(-value));
        }
        output[item] = value;
    }

    template <typename T, typename OutputT>
    __global__ void CausalDepthwiseConv1DPrefillKernel(
            const T *input, const float *weight, const float *state,
            OutputT *output, uint64_t total, int sequence, int channels,
            int kernel, bool silu) {
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int channel = (int)(item % channels);
            const uint64_t row = item / channels;
            const int token = (int)(row % sequence);
            const int batch = (int)(row / sequence);
            const float *weightRow = weight + (uint64_t)channel * kernel;
            const float *stateRow = state +
                ((uint64_t)batch * channels + channel) * kernel;
            float value = fastllm::cuda_conv::At<T, float, float, false>(
                input + (uint64_t)batch * sequence * channels + channel,
                stateRow, weightRow, token, channels, kernel, kernel);
            if (silu) {
                // Keep bitwise parity with FastllmSiluKernel(float).
                value = value / (1.0 + expf(-value));
            }
            output[item] = Qwen4CudaCastFromFloat<OutputT>(value);
        }
    }

    template <typename T>
    __device__ __forceinline__ void StoreConvHistory(
            const T *input, float *history, int sequence, int channels, int kernel) {
        for (int slot = 0; slot < kernel; ++slot) {
            const int token = sequence - kernel + slot;
            history[slot] = token < 0 ? history[slot + sequence]
                                      : Qwen4CudaToFloat(input[uint64_t(token) * channels]);
        }
    }

    // Only the first tile reads history. It snapshots those three samples
    // before writing the final four, with one owner per batch/channel.
    // Arithmetic order and FP32 history match the general convolution kernel.
    template <typename InputT, typename OutputT, int Tile, bool PDL = false>
    __global__ void CausalDepthwiseConv1DPrefillTileKernel(
            const InputT *input, const float *weight, float *state,
            OutputT *output, int sequence, int channels, int tiles) {
        static_assert(Tile >= 4, "Only the first tile may read the incoming four-tap history");
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        if (channel >= channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int batch = blockIdx.y / tiles, begin = (blockIdx.y % tiles) * Tile;
        const InputT *x = input + uint64_t(batch) * sequence * channels + channel;
        float *history = state + (uint64_t(batch) * channels + channel) * 4;
        const float *w = weight + uint64_t(channel) * 4;
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
#endif
        float a = begin < 3 ? history[begin + 1] : Qwen4CudaToFloat(x[uint64_t(begin - 3) * channels]);
        float b = begin < 2 ? history[begin + 2] : Qwen4CudaToFloat(x[uint64_t(begin - 2) * channels]);
        float c = begin < 1 ? history[begin + 3] : Qwen4CudaToFloat(x[uint64_t(begin - 1) * channels]);
        if (!begin) StoreConvHistory(x, history, sequence, channels, 4);
#pragma unroll
        for (int offset = 0; offset < Tile; ++offset) {
            const int token = begin + offset;
            if (token >= sequence) break;
            const float d = Qwen4CudaToFloat(x[uint64_t(token) * channels]);
            float value = fastllm::cuda_conv::Accumulate<InputT, false>(0.f, a, w0);
            value = fastllm::cuda_conv::Accumulate<InputT, false>(value, b, w1);
            value = fastllm::cuda_conv::Accumulate<InputT, false>(value, c, w2);
            value = fastllm::cuda_conv::Accumulate<InputT, false>(value, d, w3);
            const auto index = (uint64_t(batch) * sequence + token) * channels + channel;
            if constexpr (std::is_same_v<OutputT, half>)
                output[index] = fastllm::cuda_conv::SiluHalfRZ(value);
            else
                output[index] = Qwen4CudaCastFromFloat<OutputT>(fastllm::cuda_conv::SiluPromoted(value));
            a = b; b = c; c = d;
        }
    }

    template<int Tile, typename OutputT = half>
    __global__ void CausalDepthwiseConv1DPrefillHalfVec4Kernel(
            const half * __restrict__ input, const float * __restrict__ weight,
            float * __restrict__ state, OutputT * __restrict__ output,
            int sequence, int channels, int tiles) {
        static_assert(Tile >= 4, "Tile must cover 4-tap history");
        static_assert(std::is_same_v<OutputT, half> || std::is_same_v<OutputT, float>);
        const int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
        const int chBase = vecIdx * 4;
        if (chBase >= channels) return;
        const int vecCols = channels >> 2;
        const int batch = blockIdx.y / tiles;
        const int begin = (blockIdx.y % tiles) * Tile;

        const uint2 *x4 = reinterpret_cast<const uint2 *>(input + uint64_t(batch) * sequence * channels);
        using OutVec4 = std::conditional_t<std::is_same_v<OutputT, half>, ushort4, float4>;
        OutVec4 *y4 = reinterpret_cast<OutVec4 *>(output + uint64_t(batch) * sequence * channels);
        float *histBase = state + (uint64_t(batch) * channels + chBase) * 4;
        const float4 *w4 = reinterpret_cast<const float4 *>(weight + uint64_t(chBase) * 4);
        const float4 wc0 = __ldg(w4 + 0), wc1 = __ldg(w4 + 1), wc2 = __ldg(w4 + 2), wc3 = __ldg(w4 + 3);

        auto loadToken4 = [&](int tok) -> float4 {
            const uint2 u = __ldg(x4 + uint64_t(tok) * vecCols + vecIdx);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        };
        auto loadHist = [&](int tap) -> float4 {
            return make_float4(
                histBase[0 * 4 + tap],
                histBase[1 * 4 + tap],
                histBase[2 * 4 + tap],
                histBase[3 * 4 + tap]);
        };

        float4 a = (begin < 3) ? loadHist(begin + 1) : loadToken4(begin - 3);
        float4 b = (begin < 2) ? loadHist(begin + 2) : loadToken4(begin - 2);
        float4 c = (begin < 1) ? loadHist(begin + 3) : loadToken4(begin - 1);

        if (begin == 0) {
            const int take = min(sequence, 4);
            float4 h[4];
            for (int k = 0; k < 4; ++k) h[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int i = 0; i < take; ++i) {
                h[4 - take + i] = loadToken4(sequence - take + i);
            }
            if (take < 4) {
                for (int i = 0; i < 4 - take; ++i) {
                    h[i] = loadHist(i + take);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                histBase[0 * 4 + i] = h[i].x;
                histBase[1 * 4 + i] = h[i].y;
                histBase[2 * 4 + i] = h[i].z;
                histBase[3 * 4 + i] = h[i].w;
            }
        }

        const int limit = min(Tile, sequence - begin);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ != 700 && __CUDA_ARCH__ != 1200)
        #pragma unroll 4
#endif
        for (int offset = 0; offset < limit; ++offset) {
            const int tok = begin + offset;
            const float4 d = loadToken4(tok);
            const float v0 = fmaf(d.x, wc0.w, fmaf(c.x, wc0.z, fmaf(b.x, wc0.y, a.x * wc0.x)));
            const float v1 = fmaf(d.y, wc1.w, fmaf(c.y, wc1.z, fmaf(b.y, wc1.y, a.y * wc1.x)));
            const float v2 = fmaf(d.z, wc2.w, fmaf(c.z, wc2.z, fmaf(b.z, wc2.y, a.z * wc2.x)));
            const float v3 = fmaf(d.w, wc3.w, fmaf(c.w, wc3.z, fmaf(b.w, wc3.y, a.w * wc3.x)));
            if constexpr (std::is_same_v<OutputT, half>) {
                y4[uint64_t(tok) * vecCols + vecIdx] = make_ushort4(
                    __half_as_ushort(fastllm::cuda_conv::SiluHalfRZ(v0)),
                    __half_as_ushort(fastllm::cuda_conv::SiluHalfRZ(v1)),
                    __half_as_ushort(fastllm::cuda_conv::SiluHalfRZ(v2)),
                    __half_as_ushort(fastllm::cuda_conv::SiluHalfRZ(v3)));
            } else {
                y4[uint64_t(tok) * vecCols + vecIdx] = make_float4(
                    fastllm::cuda_conv::SiluPromoted(v0),
                    fastllm::cuda_conv::SiluPromoted(v1),
                    fastllm::cuda_conv::SiluPromoted(v2),
                    fastllm::cuda_conv::SiluPromoted(v3));
            }
            a = b; b = c; c = d;
        }
    }

    static constexpr int kQwen4BatchGdnMaxReqs = 32;

    struct Qwen4BatchConv1DSpec {
        float *states[kQwen4BatchGdnMaxReqs];
        half *captureOut[kQwen4BatchGdnMaxReqs];
        int startRow[kQwen4BatchGdnMaxReqs];
        int seqLen[kQwen4BatchGdnMaxReqs];
        int count;
    };

    struct Qwen4BatchConv1DItem {
        float *state;
        half *captureOut;
        int startRow;
        int seqLen;
    };
    static_assert(sizeof(Qwen4BatchConv1DItem) == sizeof(FastllmCudaGdnSeqConvItem),
                  "Qwen4BatchConv1DItem must match FastllmCudaGdnSeqConvItem");

    struct Qwen4BatchConv1DSpecVal {
        Qwen4BatchConv1DSpec val;
        __device__ __forceinline__ int Count() const { return val.count; }
        __device__ __forceinline__ float *State(int i) const { return val.states[i]; }
        __device__ __forceinline__ half *CaptureOut(int i) const { return val.captureOut[i]; }
        __device__ __forceinline__ int StartRow(int i) const { return val.startRow[i]; }
        __device__ __forceinline__ int SeqLen(int i) const { return val.seqLen[i]; }
    };
    struct Qwen4BatchConv1DSpecPtr {
        const Qwen4BatchConv1DItem *items;
        int count;
        __device__ __forceinline__ int Count() const { return count; }
        __device__ __forceinline__ float *State(int i) const { return items[i].state; }
        __device__ __forceinline__ half *CaptureOut(int i) const { return items[i].captureOut; }
        __device__ __forceinline__ int StartRow(int i) const { return items[i].startRow; }
        __device__ __forceinline__ int SeqLen(int i) const { return items[i].seqLen; }
    };

    template <int Tile, bool PDL = false, class SpecArg = Qwen4BatchConv1DSpecVal>
    __global__ void CausalDepthwiseConv1DPrefillBatchKernel(
            const half * __restrict__ input, const float * __restrict__ weight,
            SpecArg specArg, float * __restrict__ output,
            int channels, int tiles) {
        static_assert(Tile >= 4, "Only the first tile may read the incoming four-tap history");
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        const int req = blockIdx.y / tiles;
        const int begin = (blockIdx.y % tiles) * Tile;
        if (channel >= channels || req >= specArg.Count()) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int sequence = specArg.SeqLen(req);
        if (begin >= sequence) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int rowBase = specArg.StartRow(req);
        const half *x = input + uint64_t(rowBase) * channels + channel;
        float *history = specArg.State(req) + uint64_t(channel) * 4;
        half *capBase = specArg.CaptureOut(req);
        half *cap = capBase ? (capBase + channel) : nullptr;
        const float *w = weight + uint64_t(channel) * 4;
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
#endif
        float a = begin < 3 ? history[begin + 1] : Qwen4CudaToFloat(x[uint64_t(begin - 3) * channels]);
        float b = begin < 2 ? history[begin + 2] : Qwen4CudaToFloat(x[uint64_t(begin - 2) * channels]);
        float c = begin < 1 ? history[begin + 3] : Qwen4CudaToFloat(x[uint64_t(begin - 1) * channels]);
        if (!begin) StoreConvHistory(x, history, sequence, channels, 4);
#pragma unroll
        for (int offset = 0; offset < Tile; ++offset) {
            const int token = begin + offset;
            if (token >= sequence) break;
            const half raw = x[uint64_t(token) * channels];
            if (cap) cap[uint64_t(token) * channels] = raw;
            const float d = Qwen4CudaToFloat(raw);
            float value = fastllm::cuda_conv::Accumulate<half, false>(0.f, a, w0);
            value = fastllm::cuda_conv::Accumulate<half, false>(value, b, w1);
            value = fastllm::cuda_conv::Accumulate<half, false>(value, c, w2);
            value = fastllm::cuda_conv::Accumulate<half, false>(value, d, w3);
            const auto index = uint64_t(rowBase + token) * channels + channel;
            output[index] = fastllm::cuda_conv::SiluPromoted(value);
            a = b; b = c; c = d;
        }
    }

    template <bool PDL = false, class SpecArg = Qwen4BatchConv1DSpecVal, typename T = half>
    __global__ void CausalDepthwiseConv1DPrefillBatchSingleTileKernel(
            const T * __restrict__ input, const float * __restrict__ weight,
            SpecArg specArg, float * __restrict__ output, int channels) {
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        const int req = blockIdx.y;
        if (channel >= channels || req >= specArg.Count()) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int sequence = specArg.SeqLen(req);
        if (sequence <= 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int rowBase = specArg.StartRow(req);
        const T *x = input + uint64_t(rowBase) * channels + channel;
        float4 *history4 = reinterpret_cast<float4 *>(specArg.State(req)) + channel;
        T *capBase = reinterpret_cast<T *>(specArg.CaptureOut(req));
        T *cap = capBase ? (capBase + channel) : nullptr;
        const float4 wv = reinterpret_cast<const float4 *>(weight)[channel];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
#endif
        const float4 hv = *history4;
        float s0 = hv.x, s1 = hv.y, s2 = hv.z, s3 = hv.w;
        float *outBase = output + uint64_t(rowBase) * channels + channel;
        auto apply = [&](int token, T raw) {
            if (cap) cap[uint64_t(token) * channels] = raw;
            const float d = Qwen4CudaToFloat(raw);
            float value = fastllm::cuda_conv::Accumulate<T, false>(0.f, s1, wv.x);
            value = fastllm::cuda_conv::Accumulate<T, false>(value, s2, wv.y);
            value = fastllm::cuda_conv::Accumulate<T, false>(value, s3, wv.z);
            value = fastllm::cuda_conv::Accumulate<T, false>(value, d, wv.w);
            outBase[uint64_t(token) * channels] = fastllm::cuda_conv::SiluPromoted(value);
            s0 = s1; s1 = s2; s2 = s3; s3 = d;
        };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        // Issue the independent input loads before the serial four-tap update.
        if (sequence <= 8) {
            T values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < sequence) values[i] = x[uint64_t(i) * channels];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < sequence) apply(i, values[i]);
        } else
#endif
        {
            for (int token = 0; token < sequence; ++token)
                apply(token, x[uint64_t(token) * channels]);
        }
        *history4 = make_float4(s0, s1, s2, s3);
    }


    struct Qwen4BatchGdnSeqSpec {
        float *states[kQwen4BatchGdnMaxReqs];
        float *nextStates[kQwen4BatchGdnMaxReqs];
        float *updates[kQwen4BatchGdnMaxReqs];
        void *alphaCap[kQwen4BatchGdnMaxReqs];
        void *betaCap[kQwen4BatchGdnMaxReqs];
        const float *pendingUpdates[kQwen4BatchGdnMaxReqs];
        int startRow[kQwen4BatchGdnMaxReqs];
        int seqLen[kQwen4BatchGdnMaxReqs];
        int pendingCommitted[kQwen4BatchGdnMaxReqs];
        int count;
    };

    struct Qwen4BatchGdnSeqItem {
        float *state;
        float *nextState;
        float *updates;
        void *alphaCap;
        void *betaCap;
        const float *pendingUpdates;
        int startRow;
        int seqLen;
        int pendingCommitted;
    };

    struct Qwen4BatchGdnSeqSpecVal {
        Qwen4BatchGdnSeqSpec val;
        __device__ __forceinline__ int Count() const { return val.count; }
        __device__ __forceinline__ float *State(int i) const { return val.states[i]; }
        __device__ __forceinline__ float *NextState(int i) const { return val.nextStates[i]; }
        __device__ __forceinline__ float *Updates(int i) const { return val.updates[i]; }
        __device__ __forceinline__ void *AlphaCap(int i) const { return val.alphaCap[i]; }
        __device__ __forceinline__ void *BetaCap(int i) const { return val.betaCap[i]; }
        __device__ __forceinline__ const float *PendingUpdates(int i) const { return val.pendingUpdates[i]; }
        __device__ __forceinline__ int StartRow(int i) const { return val.startRow[i]; }
        __device__ __forceinline__ int SeqLen(int i) const { return val.seqLen[i]; }
        __device__ __forceinline__ int PendingCommitted(int i) const { return val.pendingCommitted[i]; }
    };
    struct Qwen4BatchGdnSeqSpecPtr {
        const Qwen4BatchGdnSeqItem *items;
        int count;
        __device__ __forceinline__ int Count() const { return count; }
        __device__ __forceinline__ float *State(int i) const { return items[i].state; }
        __device__ __forceinline__ float *NextState(int i) const { return items[i].nextState; }
        __device__ __forceinline__ float *Updates(int i) const { return items[i].updates; }
        __device__ __forceinline__ void *AlphaCap(int i) const { return items[i].alphaCap; }
        __device__ __forceinline__ void *BetaCap(int i) const { return items[i].betaCap; }
        __device__ __forceinline__ const float *PendingUpdates(int i) const { return items[i].pendingUpdates; }
        __device__ __forceinline__ int StartRow(int i) const { return items[i].startRow; }
        __device__ __forceinline__ int SeqLen(int i) const { return items[i].seqLen; }
        __device__ __forceinline__ int PendingCommitted(int i) const { return items[i].pendingCommitted; }
    };

    template <typename T, int VTILE = 16, int KGROUPS = 8, bool PDL = false, class SpecArg = Qwen4BatchGdnSeqSpecVal, bool FUSE_GATE = false>
    __global__ __launch_bounds__(VTILE * KGROUPS)
    void Qwen4GatedDeltaRuleSequenceRegBatchKernel(
            const float * __restrict__ qkv, const T * __restrict__ alpha, const T * __restrict__ beta,
            const float * __restrict__ aLog, const float * __restrict__ dtBias,
            SpecArg specArg, float * __restrict__ output,
            int keyHeads, int valueHeads, float recurrentEps, float inverseHead,
            const half * __restrict__ zGate = nullptr, const float * __restrict__ normWeight = nullptr,
            half * __restrict__ gatedOutput = nullptr, float normEps = 0.0f,
            bool tiledOutput = false, int * __restrict__ arriveCount = nullptr) {
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        constexpr int KPER = KEY_DIM / KGROUPS;
        constexpr int TILES = VALUE_DIM / VTILE;
        static_assert(VTILE * KGROUPS == 128, "RegBatchKernel requires 128 threads per CTA");

        const int req = blockIdx.y;
        if (req >= specArg.Count()) return;
        const int valueHead = blockIdx.x / TILES;
        const int tile = blockIdx.x - valueHead * TILES;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        const int tid = ty * VTILE + tx;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int valueChannel = tile * VTILE + tx;
        const int kBase = ty * KPER;

        float *headState = specArg.State(req) + (uint64_t)valueHead * KEY_DIM * VALUE_DIM;
        float *rawNextState = specArg.NextState(req);
        float *headNextState = rawNextState ? (rawNextState + (uint64_t)valueHead * KEY_DIM * VALUE_DIM) : nullptr;
        float *reqUpdates = specArg.Updates(req);
        T *reqAlphaCap = static_cast<T *>(specArg.AlphaCap(req));
        T *reqBetaCap = static_cast<T *>(specArg.BetaCap(req));
        const float *pendingUpdates = specArg.PendingUpdates(req);
        const int pendingCommitted = specArg.PendingCommitted(req);
        const int rowBase = specArg.StartRow(req);
        const int sequence = specArg.SeqLen(req);

        constexpr int WARPS = VTILE * KGROUPS / 32;
        __shared__ __align__(16) float sQ[8][KEY_DIM];
        __shared__ __align__(16) float sK[8][KEY_DIM];
        __shared__ float sG[8];
        float s[KPER];
#pragma unroll
        for (int r = 0; r < KPER; ++r) {
            s[r] = headState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel];
        }
        if (pendingCommitted > 0 && pendingUpdates) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
            // The commit and the new verifier use the same scratch in
            // disjoint phases. Read each accepted update once per CTA.
            const bool staged = VTILE == 32 && pendingCommitted <= 8;
            if (staged) {
                for (int pt = warp; pt < pendingCommitted; pt += WARPS) {
                    const float *u = pendingUpdates + ((uint64_t)pt * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    for (int j = lane; j < KEY_DIM; j += 32) sK[pt][j] = __ldg(u + j);
                    sQ[pt][lane] = __ldg(u + KEY_DIM + tile * VTILE + lane);
                    if (!lane) sG[pt] = __ldg(u + KEY_DIM + VALUE_DIM);
                }
                __syncthreads();
            }
#else
            constexpr bool staged = false;
#endif
            auto commit = [&](auto buffered) {
                constexpr bool useScratch = decltype(buffered)::value;
                for (int pt = 0; pt < pendingCommitted; ++pt) {
                    const float *u = pendingUpdates + ((uint64_t)pt * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    const float decay = useScratch ? sG[pt] : __ldg(&u[KEY_DIM + VALUE_DIM]);
                    const float delta = useScratch ? sQ[pt][tx] : __ldg(&u[KEY_DIM + valueChannel]);
#pragma unroll
                    for (int r = 0; r < KPER; ++r) {
                        const float k = useScratch ? sK[pt][kBase + r] : __ldg(&u[kBase + r]);
                        // Same rounded decay and rank-one FMA as the verifier.
                        s[r] = fmaf(k, delta, __fmul_rn(s[r], decay));
                    }
                }
            };
            if (staged) commit(std::true_type{});
            else commit(std::false_type{});
#pragma unroll
            for (int r = 0; r < KPER; ++r) {
                headState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel] = s[r];
            }
            if (staged) __syncthreads();
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif

        constexpr int reductionRows = VTILE == 16 ? WARPS : KGROUPS;
        constexpr int RED_STRIDE = (VTILE == 32) ? 32 : (VTILE + 1);
        __shared__ float sB[8];
        __shared__ float warpQ[4];
        __shared__ float warpK[4];
        __shared__ float red1[reductionRows][RED_STRIDE];
        __shared__ float red2[reductionRows][RED_STRIDE];
        __shared__ int sIsLast;

        const float aLogNegExp = -expf((double)aLog[valueHead]);
        const float dtBiasVal = dtBias[valueHead];

        if (sequence <= 8 && ((uintptr_t(qkv) & 15) == 0)) {
            // Precompute all <=8 token Q/K RMSNorm and alpha/beta gates in parallel across the 4 warps
            // with a single block barrier instead of 2 barriers + serial tid==0 expf per token.
            for (int token = warp; token < sequence; token += 4) {
                const uint64_t row = (uint64_t)(rowBase + token);
                const uint64_t qkvBase = row * qkvChannels;
                const float4 qv = reinterpret_cast<const float4 *>(qkv + qkvBase + keyHead * KEY_DIM)[lane];
                const float4 kv = reinterpret_cast<const float4 *>(qkv + qkvBase + (keyHeads + keyHead) * KEY_DIM)[lane];
                float qs = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
                float ks = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    qs += __shfl_xor_sync(0xffffffffu, qs, offset);
                    ks += __shfl_xor_sync(0xffffffffu, ks, offset);
                }
                const float qScale = rsqrtf(qs / KEY_DIM + recurrentEps);
                const float kScale = rsqrtf(ks / KEY_DIM + recurrentEps);
                const float4 qn = make_float4(
                    (qv.x * qScale * inverseHead) * inverseHead,
                    (qv.y * qScale * inverseHead) * inverseHead,
                    (qv.z * qScale * inverseHead) * inverseHead,
                    (qv.w * qScale * inverseHead) * inverseHead);
                const float4 kn = make_float4(
                    kv.x * kScale * inverseHead,
                    kv.y * kScale * inverseHead,
                    kv.z * kScale * inverseHead,
                    kv.w * kScale * inverseHead);
                reinterpret_cast<float4 *>(sQ[token])[lane] = qn;
                reinterpret_cast<float4 *>(sK[token])[lane] = kn;

                float gVal = 0.0f;
                if (lane == 0) {
                    const uint64_t gateIndex = row * valueHeads + valueHead;
                    const T rawA = alpha[gateIndex];
                    const T rawB = beta[gateIndex];
                    if (tile == 0) {
                        if (reqAlphaCap) reqAlphaCap[(uint64_t)token * valueHeads + valueHead] = rawA;
                        if (reqBetaCap) reqBetaCap[(uint64_t)token * valueHeads + valueHead] = rawB;
                    }
                    const float biasedAlpha = Qwen4CudaToFloat(rawA) + dtBiasVal;
                    const float softplus = biasedAlpha > 20.0f ? biasedAlpha : log1p(expf(biasedAlpha));
                    const float betaValue = Qwen4CudaToFloat(rawB);
                    sB[token] = 1.0f / (1.0f + expf(-betaValue));
                    gVal = expf(aLogNegExp * softplus);
                    sG[token] = gVal;
                }
                if (reqUpdates && tile == 0) {
                    float *record = reqUpdates + ((uint64_t)token * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    record[lane * 4 + 0] = kn.x;
                    record[lane * 4 + 1] = kn.y;
                    record[lane * 4 + 2] = kn.z;
                    record[lane * 4 + 3] = kn.w;
                    if (lane == 0) record[KEY_DIM + VALUE_DIM] = gVal;
                }
            }
            __syncthreads();

            for (int token = 0; token < sequence; ++token) {
                const uint64_t row = (uint64_t)(rowBase + token);
                const float val = __ldg(qkv + row * qkvChannels + (2 * keyHeads + valueHead) * KEY_DIM + valueChannel);
                const float bVal = sB[token];
                const float gVal = sG[token];
                const float *knRow = sK[token] + kBase;
                const float *qnRow = sQ[token] + kBase;

                float partMem = 0.0f;
#pragma unroll
                for (int r = 0; r < KPER; ++r) {
                    s[r] *= gVal;
                    partMem = fmaf(s[r], knRow[r], partMem);
                }
                if constexpr (VTILE == 16) {
                    partMem += __shfl_xor_sync(0xffffffffu, partMem, 16);
                    if (lane < 16) red1[warp][tx] = partMem;
                } else {
                    red1[ty][tx] = partMem;
                }
                __syncthreads();

                float memory = 0.0f;
#pragma unroll
                for (int w = 0; w < reductionRows; ++w) {
                    memory += red1[w][tx];
                }
                const float delta = (val - memory) * bVal;

                if (reqUpdates && ty == 0) {
                    float *record = reqUpdates + ((uint64_t)token * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    record[KEY_DIM + valueChannel] = delta;
                }

                float partCore = 0.0f;
#pragma unroll
                for (int r = 0; r < KPER; ++r) {
                    s[r] = fmaf(knRow[r], delta, s[r]);
                    partCore = fmaf(s[r], qnRow[r], partCore);
                }
                if constexpr (VTILE == 16) {
                    partCore += __shfl_xor_sync(0xffffffffu, partCore, 16);
                    if (lane < 16) red2[warp][tx] = partCore;
                } else {
                    red2[ty][tx] = partCore;
                }
                __syncthreads();
                if (ty == 0) {
                    float core = 0.0f;
#pragma unroll
                    for (int w = 0; w < reductionRows; ++w) {
                        core += red2[w][tx];
                    }
                    float *outPtr = output + (row * valueHeads + valueHead) * VALUE_DIM + valueChannel;
                    if constexpr (FUSE_GATE) {
                        __stcg(outPtr, core);
                    } else {
                        *outPtr = core;
                    }
                }
            }
        } else {
            for (int token = 0; token < sequence; ++token) {
                const uint64_t row = (uint64_t)(rowBase + token);
                const uint64_t qkvBase = row * qkvChannels;
                const float *queryRaw = qkv + qkvBase + keyHead * KEY_DIM;
                const float *keyRaw = qkv + qkvBase + (keyHeads + keyHead) * KEY_DIM;
                const float *value = qkv + qkvBase + (2 * keyHeads + valueHead) * KEY_DIM;

                const float qr = queryRaw[tid];
                const float kr = keyRaw[tid];
                float qs = qr * qr;
                float ks = kr * kr;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    qs += __shfl_down_sync(0xffffffffu, qs, offset);
                    ks += __shfl_down_sync(0xffffffffu, ks, offset);
                }
                if (lane == 0) {
                    warpQ[warp] = qs;
                    warpK[warp] = ks;
                }
                if (tid == 0) {
                    const uint64_t gateIndex = row * valueHeads + valueHead;
                    const T rawA = alpha[gateIndex];
                    const T rawB = beta[gateIndex];
                    if (tile == 0) {
                        if (reqAlphaCap) reqAlphaCap[(uint64_t)token * valueHeads + valueHead] = rawA;
                        if (reqBetaCap) reqBetaCap[(uint64_t)token * valueHeads + valueHead] = rawB;
                    }
                    const float biasedAlpha = Qwen4CudaToFloat(rawA) + dtBiasVal;
                    const float softplus = biasedAlpha > 20.0f ? biasedAlpha : log1p(expf(biasedAlpha));
                    const float betaValue = Qwen4CudaToFloat(rawB);
                    sB[0] = 1.0f / (1.0f + expf(-betaValue));
                    sG[0] = expf(aLogNegExp * softplus);
                }
                __syncthreads();

                const float qScale = rsqrtf((warpQ[0] + warpQ[1] + warpQ[2] + warpQ[3]) / KEY_DIM + recurrentEps);
                const float kScale = rsqrtf((warpK[0] + warpK[1] + warpK[2] + warpK[3]) / KEY_DIM + recurrentEps);
                const float qn = (qr * qScale * inverseHead) * inverseHead;
                const float kn = kr * kScale * inverseHead;
                sQ[0][tid] = qn;
                sK[0][tid] = kn;
                __syncthreads();

                const float bVal = sB[0];
                const float gVal = sG[0];
                float partMem = 0.0f;
#pragma unroll
                for (int r = 0; r < KPER; ++r) {
                    s[r] *= gVal;
                    partMem += s[r] * sK[0][kBase + r];
                }
                if constexpr (VTILE == 16) {
                    partMem += __shfl_xor_sync(0xffffffffu, partMem, 16);
                    if (lane < 16) red1[warp][tx] = partMem;
                } else {
                    red1[ty][tx] = partMem;
                }
                __syncthreads();

                float memory = 0.0f;
#pragma unroll
                for (int w = 0; w < reductionRows; ++w) {
                    memory += red1[w][tx];
                }
                const float delta = (value[valueChannel] - memory) * bVal;

                if (reqUpdates) {
                    float *record = reqUpdates + ((uint64_t)token * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    if (ty == 0) record[KEY_DIM + valueChannel] = delta;
                    if (tile == 0) {
                        record[tid] = kn;
                        if (tid == 0) record[KEY_DIM + VALUE_DIM] = gVal;
                    }
                }

                float partCore = 0.0f;
#pragma unroll
                for (int r = 0; r < KPER; ++r) {
                    s[r] += sK[0][kBase + r] * delta;
                    partCore += s[r] * sQ[0][kBase + r];
                }
                if constexpr (VTILE == 16) {
                    partCore += __shfl_xor_sync(0xffffffffu, partCore, 16);
                    if (lane < 16) red2[warp][tx] = partCore;
                } else {
                    red2[ty][tx] = partCore;
                }
                __syncthreads();
                if (ty == 0) {
                    float core = 0.0f;
#pragma unroll
                    for (int w = 0; w < reductionRows; ++w) {
                        core += red2[w][tx];
                    }
                    float *outPtr = output + (row * valueHeads + valueHead) * VALUE_DIM + valueChannel;
                    if constexpr (FUSE_GATE) {
                        __stcg(outPtr, core);
                    } else {
                        *outPtr = core;
                    }
                }
            }
        }

        if (headNextState) {
#pragma unroll
            for (int r = 0; r < KPER; ++r) {
                headNextState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel] = s[r];
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        // Recurrence is complete for all CTAs; allow PDL-enabled out_proj to launch
        // and prefetch static weights while the single last CTA per head finishes FUSE_GATE.
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        if constexpr (FUSE_GATE) {
            if (ty == 0) __threadfence();
            __syncthreads();
            const int headSlot = req * valueHeads + valueHead;
            if (tid == 0) {
                const int arr = atomicAdd(arriveCount + headSlot, 1) + 1;
                sIsLast = (arr == TILES) ? 1 : 0;
                if (sIsLast) atomicExch(arriveCount + headSlot, 0);
            }
            __syncthreads();
            if (sIsLast) {
                __threadfence();
                const float4 w = __ldg(reinterpret_cast<const float4 *>(normWeight) + lane);
                const int perKey = valueHeads / keyHeads;
                const int kh = valueHead / perKey;
                const int pk = valueHead - kh * perKey;
                const int outVh = tiledOutput ? (pk * keyHeads + kh) : valueHead;
                for (int tok = warp; tok < sequence; tok += WARPS) {
                    const uint64_t row = (uint64_t)(rowBase + tok);
                    const uint64_t inOff = (row * valueHeads + valueHead) * VALUE_DIM;
                    const uint64_t outOff = (row * valueHeads + outVh) * VALUE_DIM;
                    const float4 f = __ldcg(reinterpret_cast<const float4 *>(output + inOff) + lane);
                    const half2 r0 = __floats2half2_rn(f.x, f.y);
                    const half2 r1 = __floats2half2_rn(f.z, f.w);
                    const float2 v0 = __half22float2(r0);
                    const float2 v1 = __half22float2(r1);
                    float sum = v0.x * v0.x + v0.y * v0.y + v1.x * v1.x + v1.y * v1.y;
#pragma unroll
                    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, sh);
                    const float scale = rsqrtf(sum * (1.0f / 128.0f) + normEps);
                    const uint2 graw = *reinterpret_cast<const uint2 *>(zGate + inOff + lane * 4);
                    const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&graw.x));
                    const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&graw.y));
                    const float sig0 = 1.0f / (1.0f + __expf(-g0.x));
                    const float sig1 = 1.0f / (1.0f + __expf(-g0.y));
                    const float sig2 = 1.0f / (1.0f + __expf(-g1.x));
                    const float sig3 = 1.0f / (1.0f + __expf(-g1.y));
                    const half2 o0 = __floats2half2_rn(v0.x * scale * w.x * sig0, v0.y * scale * w.y * sig1);
                    const half2 o1 = __floats2half2_rn(v1.x * scale * w.z * sig2, v1.y * scale * w.w * sig3);
                    *reinterpret_cast<uint2 *>(gatedOutput + outOff + lane * 4) = make_uint2(
                        *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
                }
            }
        }
    }

    template <typename T>
    __global__ void CausalDepthwiseConv1DPrefillStateKernel(
            const T *input, float *state, int total, int sequence,
            int channels, int kernel) {
        const int item = blockIdx.x * blockDim.x + threadIdx.x;
        if (item >= total) {
            return;
        }
        const int batch = item / channels;
        const int channel = item % channels;
        StoreConvHistory(input + uint64_t(batch) * sequence * channels + channel,
                         state + uint64_t(item) * kernel, sequence, channels, kernel);
    }

    template <typename InputT, typename OutputT>
    void Qwen4LaunchCausalDepthwiseConv1DPrefill(
            const fastllm::Data &input, const fastllm::Data &weight,
            fastllm::Data &state, fastllm::Data &output,
            uint64_t outputCount, int outputBlocks,
            int stateItems, int stateBlocks,
            int sequence, int channels, int kernel, bool silu) {
        constexpr int threads = 256;
        // Short sequences need more independent channel blocks to fill the GPU.
        // Longer inputs already expose parallelism across time tiles.
        const bool shortSequence = sequence < 64;
        const int tile = shortSequence ? 4 : 8;
        const int tiles = (sequence - 1) / tile + 1;
        if (kernel == 4 && silu && input.cudaData != output.cudaData &&
            uint64_t(input.dims[0]) * tiles <= 65535) {
            const int block = shortSequence ? 32 : threads;
            const dim3 grid((channels - 1) / block + 1, input.dims[0] * tiles);
            const auto *x = static_cast<const InputT *>(input.cudaData);
            const auto *w = static_cast<const float *>(weight.cudaData);
            auto *history = static_cast<float *>(state.cudaData);
            auto *y = static_cast<OutputT *>(output.cudaData);
            if (shortSequence) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
                if (sequence <= 16 && FastllmCudaRuntimeArch() >= 90) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = grid; cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
                    if (cudaLaunchKernelEx(&cfg, CausalDepthwiseConv1DPrefillTileKernel<InputT, OutputT, 4, true>,
                            x, w, history, y, sequence, channels, tiles) == cudaSuccess) return;
                }
#endif
                CausalDepthwiseConv1DPrefillTileKernel<InputT, OutputT, 4, false>
                    <<<grid, block, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, tiles);
            } else {
                if constexpr (std::is_same_v<InputT, half> &&
                              (std::is_same_v<OutputT, half> || std::is_same_v<OutputT, float>)) {
                    const uintptr_t yAlignMask = std::is_same_v<OutputT, float> ? 15u : 7u;
                    if ((channels & 3) == 0 &&
                        (uintptr_t(x) & 7u) == 0u &&
                        (uintptr_t(y) & yAlignMask) == 0u &&
                        (uintptr_t(w) & 15u) == 0u) {
                        const int vecCols = channels >> 2;
                        // A 64-token tile only launches 16 CTAs on a typical
                        // short append. Expose time parallelism on Turing.
                        if (FastllmCudaRuntimeArch() == 75) {
                            constexpr int vecThreads = 64;
                            const int vecTiles = (sequence - 1) / 4 + 1;
                            if (uint64_t(input.dims[0]) * vecTiles <= 65535) {
                                const dim3 vgrid((vecCols - 1) / vecThreads + 1, input.dims[0] * vecTiles);
                                CausalDepthwiseConv1DPrefillHalfVec4Kernel<4, OutputT>
                                    <<<vgrid, vecThreads, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, vecTiles);
                                return;
                            }
                        }
                        const bool voltaHalf = std::is_same_v<OutputT, half> && (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120);
                        if (voltaHalf && channels <= 4096 && sequence >= 1024) {
                            constexpr int vecTile32 = 32;
                            const int vecTiles32 = (sequence + vecTile32 - 1) / vecTile32;
                            if (uint64_t(input.dims[0]) * vecTiles32 <= 65535) {
                                constexpr int vecThreads64 = 64;
                                const dim3 vgrid((vecCols + vecThreads64 - 1) / vecThreads64, input.dims[0] * vecTiles32);
                                CausalDepthwiseConv1DPrefillHalfVec4Kernel<vecTile32, OutputT>
                                    <<<vgrid, vecThreads64, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, vecTiles32);
                                return;
                            }
                        }
                        constexpr int vecTile = 64;
                        const int vecTiles = (sequence + vecTile - 1) / vecTile;
                        if (uint64_t(input.dims[0]) * vecTiles <= 65535) {
                            const int vecThreads = voltaHalf && channels > 4096 ? 128 : threads;
                            const dim3 vgrid((vecCols + vecThreads - 1) / vecThreads, input.dims[0] * vecTiles);
                            CausalDepthwiseConv1DPrefillHalfVec4Kernel<vecTile, OutputT>
                                <<<vgrid, vecThreads, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, vecTiles);
                            return;
                        }
                    }
                }
                CausalDepthwiseConv1DPrefillTileKernel<InputT, OutputT, 8>
                    <<<grid, block, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, tiles);
            }
            return;
        }
        CausalDepthwiseConv1DPrefillKernel<InputT, OutputT><<<
            outputBlocks, threads, 0, cudaStreamPerThread>>>(
                (const InputT*)input.cudaData,
                (const float*)weight.cudaData,
                (const float*)state.cudaData, (OutputT*)output.cudaData,
                outputCount, sequence, channels, kernel, silu);
        CausalDepthwiseConv1DPrefillStateKernel<<<
            stateBlocks, threads, 0, cudaStreamPerThread>>>(
                (const InputT*)input.cudaData, (float*)state.cudaData,
                stateItems, sequence, channels, kernel);
    }

    template <typename InputT>
    void Qwen4DispatchCausalDepthwiseConv1DPrefillOutput(
            const fastllm::Data &input, const fastllm::Data &weight,
            fastllm::Data &state, fastllm::Data &output,
            uint64_t outputCount, int outputBlocks,
            int stateItems, int stateBlocks,
            int sequence, int channels, int kernel, bool silu) {
        if (output.dataType == fastllm::DataType::FLOAT32) {
            Qwen4LaunchCausalDepthwiseConv1DPrefill<InputT, float>(
                input, weight, state, output, outputCount, outputBlocks,
                stateItems, stateBlocks, sequence, channels, kernel, silu);
        } else if (output.dataType == fastllm::DataType::FLOAT16) {
            Qwen4LaunchCausalDepthwiseConv1DPrefill<InputT, half>(
                input, weight, state, output, outputCount, outputBlocks,
                stateItems, stateBlocks, sequence, channels, kernel, silu);
        } else {
            Qwen4LaunchCausalDepthwiseConv1DPrefill<
                InputT, __nv_bfloat16>(
                    input, weight, state, output, outputCount,
                    outputBlocks, stateItems, stateBlocks,
                    sequence, channels, kernel, silu);
        }
    }

    __device__ __forceinline__ void Qwen4GdnOutputGateExactDevice(
            const float *input, const float *weight, const half *gate,
            half *output, float eps);
    __device__ __forceinline__ void Qwen4GdnOutputGateExactDevice(
            const float *input, const float *weight, const __nv_bfloat16 *gate,
            __nv_bfloat16 *output, float eps);

    struct Qwen4LinearReplayPointers {
        const void *convInput;
        const float *convWeight;
        const float *convCheckpoint;
        float *convState;
        float *convolved;
        const void *alpha;
        const void *beta;
        const float *aLog;
        const float *dtBias;
        const float *recurrentCheckpoint;
        float *recurrentState;
        float *coreOutput;
    };

    static_assert(sizeof(Qwen4LinearReplayPointers) == 12 * sizeof(void*),
                  "Qwen4 replay pointer table must not contain padding");

    struct Qwen4GdnDecodePointers {
        const float *qkv;
        const half *alpha, *beta, *gate;
        float *state, *nextState;
        half *output;
    };
    struct Qwen4GdnDecodeBatch {
        // A launch argument tile, not a limit on requests. Fits the 4 KiB
        // parameter space on older CUDA devices without device allocations.
        static constexpr int CAPACITY = (4096 - 256) / sizeof(Qwen4GdnDecodePointers);
        Qwen4GdnDecodePointers requests[CAPACITY];
    };
    struct Qwen4NoGdnDecodeBatch {};
    struct GdnStateRows {
        static constexpr int capacity = 32;
        float *state[capacity];
        int requestStride, gatePitch;
    };

    template <typename T, bool OUT_OF_PLACE_STATE, bool FUSE_OUTPUT = false, bool BATCHED = false,
              bool SEPARATE_STATES = false>
    __global__ __launch_bounds__(128) void Qwen4GatedDeltaRuleDecodeKernel(
            const float *qkv, const T *alpha, const T *beta,
            const float *aLog, const float *dtBias, float *state,
            float *stateOutput, float *output,
            int keyHeads, int valueHeads,
            int sequence, float recurrentEps, float inverseHead,
            bool betaIsProbability = false, const float *normWeight = nullptr, const half *outputGate = nullptr,
            float outputNormEps = 0.0f, bool tiledOutput = false,
            typename std::conditional<BATCHED, Qwen4GdnDecodeBatch, Qwen4NoGdnDecodeBatch>::type requests = {},
            typename std::conditional<SEPARATE_STATES, GdnStateRows, Qwen4NoGdnDecodeBatch>::type states = {}) {
        if constexpr (BATCHED) {
            static_assert(FUSE_OUTPUT && std::is_same<T,half>::value);
            const auto &request = requests.requests[blockIdx.y];
            qkv = request.qkv; alpha = request.alpha; beta = request.beta;
            state = request.state; stateOutput = request.nextState;
            output = reinterpret_cast<float *>(request.output);
            outputGate = request.gate;
        }
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        const int item = blockIdx.x;
        const int batchIndex = item / valueHeads;
        const int valueHead = item - batchIndex * valueHeads;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
        float *headState;
        if constexpr (SEPARATE_STATES) {
            headState = states.state[batchIndex] + (uint64_t)valueHead * KEY_DIM * VALUE_DIM;
        } else {
            headState = state + (uint64_t)item * KEY_DIM * VALUE_DIM;
        }
        float *headNextState = headState;
        if constexpr (OUT_OF_PLACE_STATE) {
            headNextState = stateOutput +
                (uint64_t)item * KEY_DIM * VALUE_DIM;
        }

        __shared__ __align__(8) float fusedCore[FUSE_OUTPUT ? VALUE_DIM : 1];
        __shared__ float queryNorm[KEY_DIM];
        __shared__ float keyNorm[KEY_DIM];
        __shared__ float normScales[2];
        __shared__ float gateValues[2];

        const int tid = threadIdx.x;
        for (int token = 0; token < sequence; token++) {
            uint64_t row = (uint64_t)batchIndex * sequence + token;
            if constexpr (SEPARATE_STATES) row = (uint64_t)batchIndex * states.requestStride;
            const uint64_t qkvBase = row * qkvChannels;
            const float *queryRaw =
                qkv + qkvBase + keyHead * KEY_DIM;
            const float *keyRaw = qkv + qkvBase +
                (keyHeads + keyHead) * KEY_DIM;
            const float *value = qkv + qkvBase +
                (2 * keyHeads + valueHead) * KEY_DIM;

            if (tid < 32) {
                const float4 queryValue = ((const float4*)queryRaw)[tid];
                const float4 keyValue = ((const float4*)keyRaw)[tid];
                float querySquares = queryValue.x * queryValue.x +
                                     queryValue.y * queryValue.y +
                                     queryValue.z * queryValue.z +
                                     queryValue.w * queryValue.w;
                float keySquares = keyValue.x * keyValue.x +
                                   keyValue.y * keyValue.y +
                                   keyValue.z * keyValue.z +
                                   keyValue.w * keyValue.w;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    querySquares += __shfl_down_sync(
                        0xffffffffu, querySquares, offset);
                    keySquares += __shfl_down_sync(
                        0xffffffffu, keySquares, offset);
                }
                if (tid == 0) {
                    normScales[0] = rsqrtf(
                        querySquares / KEY_DIM + recurrentEps);
                    normScales[1] = rsqrtf(
                        keySquares / KEY_DIM + recurrentEps);
                }
            }
            if (tid == 0) {
                uint64_t gateIndex = row * valueHeads + valueHead;
                if constexpr (SEPARATE_STATES) gateIndex = row * states.gatePitch + valueHead;
                const float alphaValue =
                    Qwen4CudaToFloat(alpha[gateIndex]);
                const float biasedAlpha =
                    alphaValue + dtBias[valueHead];
                const float softplus = biasedAlpha > 20.0f
                    ? biasedAlpha : log1p(expf(biasedAlpha));
                const float betaValue =
                    Qwen4CudaToFloat(beta[gateIndex]);
                // Preserve the established single-token expressions exactly.
                gateValues[0] = betaIsProbability ? betaValue : 1.0 / (1.0 + expf(-betaValue));
                gateValues[1] = expf(
                    -expf((double)aLog[valueHead]) * softplus);
            }
            __syncthreads();

            // Preserve the float32 write/read boundary between normalization
            // and the additional query scale used by the decode operation.
            queryNorm[tid] =
                queryRaw[tid] * normScales[0] * inverseHead;
            keyNorm[tid] = keyRaw[tid] * normScales[1] * inverseHead;
            __syncthreads();
            queryNorm[tid] *= inverseHead;
            __syncthreads();

            float memory = 0.0f;
            const float *headPreviousState = headState;
            if constexpr (OUT_OF_PLACE_STATE) {
                if (token > 0) {
                    headPreviousState = headNextState;
                }
            }
#pragma unroll
            for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
                const uint64_t stateIndex =
                    (uint64_t)keyChannel * VALUE_DIM + tid;
                const float previous = headPreviousState[stateIndex];
                const float scaled = previous * gateValues[1];
                memory += scaled * keyNorm[keyChannel];
            }
            const float delta =
                (value[tid] - memory) * gateValues[0];
            float core = 0.0f;
#pragma unroll
            for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
                const uint64_t stateIndex =
                    (uint64_t)keyChannel * VALUE_DIM + tid;
                // Recompute the rounded float32 decay product instead of
                // writing it to global memory in the first pass and loading
                // it here.  Every thread owns one value column, so the state
                // remains unchanged until this pass without introducing a
                // dependency.  This preserves the established arithmetic
                // while reducing recurrent-state traffic from four to three
                // float words per element.
                const float scaled =
                    headPreviousState[stateIndex] * gateValues[1];
                const float updated = scaled +
                                      keyNorm[keyChannel] * delta;
                headNextState[stateIndex] = updated;
                core += updated * queryNorm[keyChannel];
            }
            if constexpr (FUSE_OUTPUT) {
                // Keep the FP32 core on chip, then apply the same FP16
                // rounding boundaries as the standalone output-gate kernel.
                fusedCore[tid] = core;
                __syncthreads();
                if (tid < 32) {
                    const int outputHead = tiledOutput
                        ? (valueHead % repeat) * keyHeads + keyHead
                        : valueHead;
                    Qwen4GdnOutputGateExactDevice(
                        fusedCore, normWeight,
                        outputGate + (row * valueHeads + valueHead) * VALUE_DIM,
                        (half*)output + (row * valueHeads + outputHead) * VALUE_DIM,
                        outputNormEps);
                }
            } else {
                output[(row * valueHeads + valueHead) * VALUE_DIM + tid] = core;
            }
            __syncthreads();
        }
    }

    #include "strata-gdn.cuh"

    struct Qwen4LinearReplaySequenceBatch {
        static constexpr int MAX_LAYERS = 32;
        Qwen4LinearReplayPointers layers[MAX_LAYERS];
    };
    struct Qwen4NoLinearReplayBatch {};

    // Sequence state tiling. A warp owns 32 adjacent value
    // channels, so each lane retains the generic kernel's strictly increasing
    // K reduction order.  Four independent blocks per value head expose the
    // same 128 lanes to four times as many SMs while caching each state tile
    // across all speculative tokens.
    template <typename T, bool OUT_OF_PLACE_STATE, bool BATCHED_REPLAY = false, bool CAPTURE_UPDATES = false>
    __global__ __launch_bounds__(32)
    void Qwen4GatedDeltaRuleSequenceValueTileKernel(
            const float *qkv, const T *alpha, const T *beta,
            const float *aLog, const float *dtBias, float *state,
            float *stateOutput, float *output,
            int keyHeads, int valueHeads,
            int sequence, float recurrentEps, float inverseHead,
            bool betaIsProbability = false, typename std::conditional<BATCHED_REPLAY,
                Qwen4LinearReplaySequenceBatch, Qwen4NoLinearReplayBatch>::type
                layers = {}, float *updates = nullptr) {
        static_assert(!BATCHED_REPLAY || !OUT_OF_PLACE_STATE);
        if constexpr (BATCHED_REPLAY) {
            const auto &layer = layers.layers[blockIdx.y];
            qkv = layer.convolved;
            alpha = static_cast<const T *>(layer.alpha);
            beta = static_cast<const T *>(layer.beta);
            aLog = layer.aLog;
            dtBias = layer.dtBias;
            state = layer.recurrentState;
            output = layer.coreOutput;
        }
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        constexpr int VALUE_TILE = 32;
        constexpr int TILES = VALUE_DIM / VALUE_TILE;

        const int item = blockIdx.x / TILES;
        const int tile = blockIdx.x - item * TILES;
        const int batchIndex = item / valueHeads;
        const int valueHead = item - batchIndex * valueHeads;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
        const int lane = threadIdx.x;
        const int valueChannel = tile * VALUE_TILE + lane;
        float *headState = state +
            (uint64_t)item * KEY_DIM * VALUE_DIM;
        float *headNextState = headState;
        if constexpr (OUT_OF_PLACE_STATE) {
            headNextState = stateOutput +
                (uint64_t)item * KEY_DIM * VALUE_DIM;
        }

        __shared__ float stateTile[KEY_DIM * VALUE_TILE];
        __shared__ float queryNorm[KEY_DIM];
        __shared__ float keyNorm[KEY_DIM];
        __shared__ float normScales[2];
        __shared__ float gateValues[2];

#pragma unroll
        for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
            const uint64_t stateIndex =
                (uint64_t)keyChannel * VALUE_DIM + valueChannel;
            const float previous = headState[stateIndex];
            stateTile[keyChannel * VALUE_TILE + lane] = previous;
        }
        __syncwarp();

        for (int token = 0; token < sequence; token++) {
            const uint64_t row =
                (uint64_t)batchIndex * sequence + token;
            const uint64_t qkvBase = row * qkvChannels;
            const float *queryRaw =
                qkv + qkvBase + keyHead * KEY_DIM;
            const float *keyRaw = qkv + qkvBase +
                (keyHeads + keyHead) * KEY_DIM;
            const float *value = qkv + qkvBase +
                (2 * keyHeads + valueHead) * KEY_DIM;

            const float4 queryValue =
                reinterpret_cast<const float4 *>(queryRaw)[lane];
            const float4 keyValue =
                reinterpret_cast<const float4 *>(keyRaw)[lane];
            float querySquares = queryValue.x * queryValue.x +
                                 queryValue.y * queryValue.y +
                                 queryValue.z * queryValue.z +
                                 queryValue.w * queryValue.w;
            float keySquares = keyValue.x * keyValue.x +
                               keyValue.y * keyValue.y +
                               keyValue.z * keyValue.z +
                               keyValue.w * keyValue.w;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                querySquares += __shfl_down_sync(
                    0xffffffffu, querySquares, offset);
                keySquares += __shfl_down_sync(
                    0xffffffffu, keySquares, offset);
            }
            if (lane == 0) {
                normScales[0] = rsqrtf(
                    querySquares / KEY_DIM + recurrentEps);
                normScales[1] = rsqrtf(
                    keySquares / KEY_DIM + recurrentEps);
                const uint64_t gateIndex = row * valueHeads + valueHead;
                const float alphaValue =
                    Qwen4CudaToFloat(alpha[gateIndex]);
                const float biasedAlpha =
                    alphaValue + dtBias[valueHead];
                const float softplus = biasedAlpha > 20.0f
                    ? biasedAlpha : log1p(expf(biasedAlpha));
                const float betaValue =
                    Qwen4CudaToFloat(beta[gateIndex]);
                gateValues[0] = betaIsProbability ? betaValue : 1.0 / (1.0 + expf(-betaValue));
                gateValues[1] = expf(
                    -expf((double)aLog[valueHead]) * softplus);
            }
            __syncwarp();

#pragma unroll
            for (int part = 0; part < 4; part++) {
                const int channel = lane + part * 32;
                queryNorm[channel] =
                    queryRaw[channel] * normScales[0] * inverseHead;
                keyNorm[channel] =
                    keyRaw[channel] * normScales[1] * inverseHead;
            }
            __syncwarp();
#pragma unroll
            for (int part = 0; part < 4; part++) {
                const int channel = lane + part * 32;
                queryNorm[channel] *= inverseHead;
            }
            __syncwarp();

            float memory = 0.0f;
#pragma unroll
            for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
                const float scaled =
                    stateTile[keyChannel * VALUE_TILE + lane] *
                    gateValues[1];
                memory += scaled * keyNorm[keyChannel];
            }
            const float delta =
                (value[valueChannel] - memory) * gateValues[0];
            if constexpr (CAPTURE_UPDATES) {
                float *record = updates + (row * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                record[KEY_DIM + valueChannel] = delta;
                if (tile == 0) {
                    for (int channel = lane; channel < KEY_DIM; channel += 32)
                        record[channel] = keyNorm[channel];
                    if (lane == 0) record[KEY_DIM + VALUE_DIM] = gateValues[1];
                }
            }
            float core = 0.0f;
#pragma unroll
            for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
                const int stateIndex =
                    keyChannel * VALUE_TILE + lane;
                const float scaled =
                    stateTile[stateIndex] * gateValues[1];
                const float updated = scaled +
                    keyNorm[keyChannel] * delta;
                stateTile[stateIndex] = updated;
                core += updated * queryNorm[keyChannel];
            }
            output[(row * valueHeads + valueHead) * VALUE_DIM +
                   valueChannel] = core;
            __syncwarp();
        }

#pragma unroll
        for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
            headNextState[
                (uint64_t)keyChannel * VALUE_DIM + valueChannel] =
                stateTile[keyChannel * VALUE_TILE + lane];
        }
    }

    // Register-resident multi-warp GDN sequence recurrence (SM80+ general path).
    // Grid: batch * valueHeads * (VALUE_DIM / VTILE) CTAs; Block: dim3(VTILE, KGROUPS) = 128 threads.
    // Keeps each (key, value) state tile in per-thread registers across all sequence tokens,
    // eliminating the 16KB shared-memory state tile and exposing 8x more warps per head.
    template <typename T, bool OUT_OF_PLACE_STATE, bool CAPTURE_UPDATES = false,
              int VTILE = 16, int KGROUPS = 8, bool PDL = false>
    __global__ __launch_bounds__(VTILE * KGROUPS)
    void Qwen4GatedDeltaRuleSequenceRegKernel(
            const float * __restrict__ qkv, const T * __restrict__ alpha, const T * __restrict__ beta,
            const float * __restrict__ aLog, const float * __restrict__ dtBias,
            float * __restrict__ state, float * __restrict__ stateOutput, float * __restrict__ output,
            int keyHeads, int valueHeads, int sequence, float recurrentEps, float inverseHead,
            bool betaIsProbability = false, float * __restrict__ updates = nullptr) {
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        constexpr int KPER = KEY_DIM / KGROUPS;
        constexpr int TILES = VALUE_DIM / VTILE;
        static_assert(VTILE * KGROUPS == 128, "RegKernel requires 128 threads per CTA");

        const int item = blockIdx.x / TILES;
        const int tile = blockIdx.x - item * TILES;
        const int batchIndex = item / valueHeads;
        const int valueHead = item - batchIndex * valueHeads;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        const int tid = ty * VTILE + tx;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int valueChannel = tile * VTILE + tx;
        const int kBase = ty * KPER;

        float *headState = state + (uint64_t)item * KEY_DIM * VALUE_DIM;
        float *headNextState = headState;
        if constexpr (OUT_OF_PLACE_STATE) {
            headNextState = stateOutput + (uint64_t)item * KEY_DIM * VALUE_DIM;
        }

        float s[KPER];
#pragma unroll
        for (int r = 0; r < KPER; ++r) {
            s[r] = headState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel];
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif

        __shared__ float queryNorm[KEY_DIM];
        __shared__ float keyNorm[KEY_DIM];
        __shared__ float warpQ[4];
        __shared__ float warpK[4];
        __shared__ float gateValues[2];
        __shared__ float red1[KGROUPS][VTILE];
        __shared__ float red2[KGROUPS][VTILE];

        const float aLogNegExp = -expf((double)aLog[valueHead]);
        const float dtBiasVal = dtBias[valueHead];

        for (int token = 0; token < sequence; ++token) {
            const uint64_t row = (uint64_t)batchIndex * sequence + token;
            const uint64_t qkvBase = row * qkvChannels;
            const float *queryRaw = qkv + qkvBase + keyHead * KEY_DIM;
            const float *keyRaw = qkv + qkvBase + (keyHeads + keyHead) * KEY_DIM;
            const float *value = qkv + qkvBase + (2 * keyHeads + valueHead) * KEY_DIM;

            const float qr = queryRaw[tid];
            const float kr = keyRaw[tid];
            float qs = qr * qr;
            float ks = kr * kr;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                qs += __shfl_down_sync(0xffffffffu, qs, offset);
                ks += __shfl_down_sync(0xffffffffu, ks, offset);
            }
            if (lane == 0) {
                warpQ[warp] = qs;
                warpK[warp] = ks;
            }
            if (tid == 0) {
                const uint64_t gateIndex = row * valueHeads + valueHead;
                const float biasedAlpha = Qwen4CudaToFloat(alpha[gateIndex]) + dtBiasVal;
                const float softplus = biasedAlpha > 20.0f ? biasedAlpha : log1p(expf(biasedAlpha));
                const float betaValue = Qwen4CudaToFloat(beta[gateIndex]);
                gateValues[0] = betaIsProbability ? betaValue : 1.0 / (1.0 + expf(-betaValue));
                gateValues[1] = expf(aLogNegExp * softplus);
            }
            __syncthreads();

            const float qScale = rsqrtf((warpQ[0] + warpQ[1] + warpQ[2] + warpQ[3]) / KEY_DIM + recurrentEps);
            const float kScale = rsqrtf((warpK[0] + warpK[1] + warpK[2] + warpK[3]) / KEY_DIM + recurrentEps);
            const float qn = (qr * qScale * inverseHead) * inverseHead;
            const float kn = kr * kScale * inverseHead;
            queryNorm[tid] = qn;
            keyNorm[tid] = kn;
            __syncthreads();

            const float bVal = gateValues[0];
            const float gVal = gateValues[1];
            float partMem = 0.0f;
#pragma unroll
            for (int r = 0; r < KPER; ++r) {
                s[r] *= gVal;
                partMem += s[r] * keyNorm[kBase + r];
            }
            red1[ty][tx] = partMem;
            __syncthreads();

            float memory = 0.0f;
#pragma unroll
            for (int g = 0; g < KGROUPS; ++g) {
                memory += red1[g][tx];
            }
            const float delta = (value[valueChannel] - memory) * bVal;

            if constexpr (CAPTURE_UPDATES) {
                float *record = updates + (row * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                if (ty == 0) record[KEY_DIM + valueChannel] = delta;
                if (tile == 0) {
                    record[tid] = kn;
                    if (tid == 0) record[KEY_DIM + VALUE_DIM] = gVal;
                }
            }

            float partCore = 0.0f;
#pragma unroll
            for (int r = 0; r < KPER; ++r) {
                s[r] += keyNorm[kBase + r] * delta;
                partCore += s[r] * queryNorm[kBase + r];
            }
            red2[ty][tx] = partCore;
            __syncthreads();
            if (ty == 0) {
                float core = 0.0f;
#pragma unroll
                for (int g = 0; g < KGROUPS; ++g) {
                    core += red2[g][tx];
                }
                output[(row * valueHeads + valueHead) * VALUE_DIM + valueChannel] = core;
            }
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
#pragma unroll
        for (int r = 0; r < KPER; ++r) {
            headNextState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel] = s[r];
        }
    }

    __device__ __forceinline__ half2 Qwen4GdnRoundedPair(const half *input) {
        return *reinterpret_cast<const half2 *>(input);
    }
    __device__ __forceinline__ half2 Qwen4GdnRoundedPair(const float *input) {
        const float2 raw = *reinterpret_cast<const float2 *>(input);
        return __halves2half2(__float2half_rz(raw.x), __float2half_rz(raw.y));
    }

    // The verifier starts from FP32, chunk prefill from FP16. Both use the
    // reduction order and intermediate half rounding of the separate operations.
    template <typename T>
    __device__ __forceinline__ void Qwen4GdnNormGate(
            const T *input, const float *weight, const half *gate, half *output, float eps) {
        constexpr int CHANNELS = 128;
        const int lane = threadIdx.x & 31;
        const half2 rounded0 = Qwen4GdnRoundedPair(input + lane * 2);
        const half2 rounded1 = Qwen4GdnRoundedPair(input + (lane + 32) * 2);
        const float2 value0 = __half22float2(rounded0);
        const float2 value1 = __half22float2(rounded1);
        float sum0 = value0.x * value0.x + value0.y * value0.y;
        float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
            sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
        }
        float scale = 0.0f;
        if (lane == 0) {
            scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
        }
        scale = __shfl_sync(0xffffffffu, scale, 0);

        const half2 gate0 = reinterpret_cast<const half2 *>(gate)[lane];
        const half2 gate1 =
            reinterpret_cast<const half2 *>(gate)[lane + 32];
        half2 *output2 = reinterpret_cast<half2 *>(output);
        const float2 values[2] = {value0, value1};
        const half2 gates[2] = {gate0, gate1};
#pragma unroll
        for (int part = 0; part < 2; part++) {
            const int index = lane + part * 32;
            const half rms0 = __float2half_rn(
                values[part].x * scale * __ldg(weight + index * 2));
            const half rms1 = __float2half_rn(
                values[part].y * scale * __ldg(weight + index * 2 + 1));
            const half gateInput0 = __low2half(gates[part]);
            const half gateInput1 = __high2half(gates[part]);
#ifdef CUDA_NO_TENSOR_CORE
            const half sigmoid0 = __float2half_rn(
                1.0f / (1.0f + expf(-__half2float(gateInput0))));
            const half sigmoid1 = __float2half_rn(
                1.0f / (1.0f + expf(-__half2float(gateInput1))));
            const half result0 = __float2half_rn(
                __half2float(sigmoid0) * __half2float(rms0));
            const half result1 = __float2half_rn(
                __half2float(sigmoid1) * __half2float(rms1));
#else
            const half one = __float2half_rn(1.0f);
            const half sigmoid0 = __hdiv(
                one, __hadd(one, hexp(-gateInput0)));
            const half sigmoid1 = __hdiv(
                one, __hadd(one, hexp(-gateInput1)));
            const half result0 = __hmul(rms0, sigmoid0);
            const half result1 = __hmul(rms1, sigmoid1);
#endif
            output2[index] = __halves2half2(result0, result1);
        }
    }

    __device__ __forceinline__ void Qwen4GdnOutputGateExactDevice(
            const float *input, const float *weight, const half *gate, half *output, float eps) {
        Qwen4GdnNormGate(input, weight, gate, output, eps);
    }

    __device__ __forceinline__ void Qwen4GdnOutputGateExactDevice(
            const float *input, const float *weight, const __nv_bfloat16 *gate, __nv_bfloat16 *output, float eps) {
        constexpr int CHANNELS = 128;
        const int lane = threadIdx.x & 31;
        const __nv_bfloat162 r0 = __floats2bfloat162_rn(input[lane * 2], input[lane * 2 + 1]);
        const __nv_bfloat162 r1 = __floats2bfloat162_rn(input[(lane + 32) * 2], input[(lane + 32) * 2 + 1]);
        const float2 v0 = __bfloat1622float2(r0);
        const float2 v1 = __bfloat1622float2(r1);
        float sum0 = v0.x * v0.x + v0.y * v0.y;
        float sum1 = v1.x * v1.x + v1.y * v1.y;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
            sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
        }
        float scale = 0.0f;
        if (lane == 0) scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
        scale = __shfl_sync(0xffffffffu, scale, 0);
        const __nv_bfloat162 g0 = reinterpret_cast<const __nv_bfloat162 *>(gate)[lane];
        const __nv_bfloat162 g1 = reinterpret_cast<const __nv_bfloat162 *>(gate)[lane + 32];
        __nv_bfloat162 *out2 = reinterpret_cast<__nv_bfloat162 *>(output);
        const float2 vals[2] = {v0, v1};
        const float2 gs[2] = {__bfloat1622float2(g0), __bfloat1622float2(g1)};
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int idx = lane + part * 32;
            const float rms0 = __bfloat162float(__float2bfloat16_rn(vals[part].x * scale * __ldg(weight + idx * 2)));
            const float rms1 = __bfloat162float(__float2bfloat16_rn(vals[part].y * scale * __ldg(weight + idx * 2 + 1)));
            const float sig0 = 1.0f / (1.0f + __expf(-gs[part].x));
            const float sig1 = 1.0f / (1.0f + __expf(-gs[part].y));
            out2[idx] = __floats2bfloat162_rn(rms0 * sig0, rms1 * sig1);
        }
    }

    __global__ void Qwen4GdnChunkOutputGate(const half *core, const half *gate, const float *weight,
            half *output, int sequence, int padded, int heads, int totalRows, float eps) {
        const int row = blockIdx.x * 4 + threadIdx.x / 32;
        if (row >= totalRows) return;
        const int head = row % heads, token = (row / heads) % sequence;
        const size_t source = (size_t(row / heads / sequence) * heads + head) * padded + token;
        const size_t dest = size_t(row) * 128;
        Qwen4GdnNormGate(core + source * 128, weight, gate + dest, output + dest, eps);
    }

    template <bool PDL = false>
    __global__ __launch_bounds__(32) void Qwen4GdnOutputGateExactKernel(
            const float *input, const float *weight, const half *gate,
            half *output, float eps) {
        const uint64_t offset = (uint64_t)blockIdx.x * 128;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
        Qwen4GdnOutputGateExactDevice(input + offset, weight, gate + offset,
                                    output + offset, eps);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
    }

    template <bool Tiled = false, bool PDL = false, typename OutT = half>
    __global__ __launch_bounds__(128) void Qwen4GdnOutputGateExact4WKernel(
            const float * __restrict__ input, const float * __restrict__ weight,
            const OutT * __restrict__ gate, OutT * __restrict__ output,
            int totalRows, float eps, int keyHeads, int valueHeads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
        const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= totalRows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int lane = threadIdx.x & 31;
        const uint64_t offset = (uint64_t)row * 128;
        const float *inRow = input + offset;
        const OutT *gateRow = gate + offset;
        int destRow = row;
        if constexpr (Tiled) {
            const int tok = row / valueHeads;
            const int vh = row - tok * valueHeads;
            const int perKey = valueHeads / keyHeads;
            const int kh = vh / perKey;
            const int pk = vh - kh * perKey;
            destRow = tok * valueHeads + pk * keyHeads + kh;
        }
        OutT *outRow = output + (uint64_t)destRow * 128;

        const float4 f = *reinterpret_cast<const float4 *>(inRow + lane * 4);
        float2 v0, v1;
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            v0 = __bfloat1622float2(__floats2bfloat162_rn(f.x, f.y));
            v1 = __bfloat1622float2(__floats2bfloat162_rn(f.z, f.w));
        } else {
            v0 = __half22float2(__floats2half2_rn(f.x, f.y));
            v1 = __half22float2(__floats2half2_rn(f.z, f.w));
        }
        float sum = v0.x * v0.x + v0.y * v0.y + v1.x * v1.x + v1.y * v1.y;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
        const float scale = rsqrtf(sum * (1.0f / 128.0f) + eps);

        const float4 w = __ldg(reinterpret_cast<const float4 *>(weight) + lane);
        const uint2 graw = *reinterpret_cast<const uint2 *>(gateRow + lane * 4);
        float2 g0, g1;
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&graw.x));
            g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&graw.y));
        } else {
            g0 = __half22float2(*reinterpret_cast<const half2 *>(&graw.x));
            g1 = __half22float2(*reinterpret_cast<const half2 *>(&graw.y));
        }
        const float sig0 = 1.0f / (1.0f + __expf(-g0.x));
        const float sig1 = 1.0f / (1.0f + __expf(-g0.y));
        const float sig2 = 1.0f / (1.0f + __expf(-g1.x));
        const float sig3 = 1.0f / (1.0f + __expf(-g1.y));
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0.x * scale * w.x * sig0, v0.y * scale * w.y * sig1);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(v1.x * scale * w.z * sig2, v1.y * scale * w.w * sig3);
            *reinterpret_cast<uint2 *>(outRow + lane * 4) = make_uint2(
                *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
        } else {
            const half2 o0 = __floats2half2_rn(v0.x * scale * w.x * sig0, v0.y * scale * w.y * sig1);
            const half2 o1 = __floats2half2_rn(v1.x * scale * w.z * sig2, v1.y * scale * w.w * sig3);
            *reinterpret_cast<uint2 *>(outRow + lane * 4) = make_uint2(
                *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
    }

    __global__ void Qwen4LinearReplayRestoreKernel(
            const Qwen4LinearReplayPointers *layers,
            uint64_t totalVectors, int vectorsPerLayer,
            int convVectors) {
        for (uint64_t item =
                 (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
             item < totalVectors;
             item += (uint64_t)blockDim.x * gridDim.x) {
            const int layer = item / vectorsPerLayer;
            const int local = item - (uint64_t)layer * vectorsPerLayer;
            const Qwen4LinearReplayPointers &pointers = layers[layer];
            if (local < convVectors) {
                ((float4*)pointers.convState)[local] =
                    ((const float4*)pointers.convCheckpoint)[local];
            } else {
                const int recurrentLocal = local - convVectors;
                ((float4*)pointers.recurrentState)[recurrentLocal] =
                    ((const float4*)pointers.recurrentCheckpoint)[
                        recurrentLocal];
            }
        }
    }

    template <typename T>
    __global__ void Qwen4LinearReplayConvOutputKernel(
            const Qwen4LinearReplayPointers *layers,
            uint64_t total, int sequence, int channels,
            int kernel, bool silu) {
        for (uint64_t item =
                 (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
             item < total;
             item += (uint64_t)blockDim.x * gridDim.x) {
            const uint64_t layerStride =
                (uint64_t)sequence * channels;
            const int layer = item / layerStride;
            const uint64_t local = item - (uint64_t)layer * layerStride;
            const int token = local / channels;
            const int channel = local - (uint64_t)token * channels;
            const Qwen4LinearReplayPointers &pointers = layers[layer];
            const T *input = (const T*)pointers.convInput;
            const float *weightRow = pointers.convWeight +
                (uint64_t)channel * kernel;
            const float *stateRow = pointers.convState +
                (uint64_t)channel * kernel;
            float value = 0.0f;
            for (int tap = 0; tap < kernel; tap++) {
                const int sourceToken = token - kernel + 1 + tap;
                const float sample = sourceToken >= 0
                    ? Qwen4CudaToFloat(input[
                          (uint64_t)sourceToken * channels + channel])
                    : stateRow[kernel + sourceToken];
                value += sample * weightRow[tap];
            }
            if (silu) {
                value = value / (1.0 + expf(-value));
            }
            pointers.convolved[local] = value;
        }
    }

    template <typename T>
    __global__ void Qwen4LinearReplayConvStateKernel(
            const Qwen4LinearReplayPointers *layers,
            int total, int sequence, int channels, int kernel) {
        const int item = blockIdx.x * blockDim.x + threadIdx.x;
        if (item >= total) {
            return;
        }
        const int layer = item / channels;
        const int channel = item - layer * channels;
        const Qwen4LinearReplayPointers &pointers = layers[layer];
        const T *input = (const T*)pointers.convInput;
        float *stateRow = pointers.convState +
            (uint64_t)channel * kernel;
        if (sequence >= kernel) {
            for (int slot = 0; slot < kernel; slot++) {
                stateRow[slot] = Qwen4CudaToFloat(input[
                    ((uint64_t)sequence - kernel + slot) * channels +
                        channel]);
            }
        } else {
            for (int slot = 0; slot < kernel - sequence; slot++) {
                stateRow[slot] = stateRow[slot + sequence];
            }
            for (int token = 0; token < sequence; token++) {
                stateRow[kernel - sequence + token] =
                    Qwen4CudaToFloat(input[
                        (uint64_t)token * channels + channel]);
            }
        }
    }

    template <typename T>
    __global__ __launch_bounds__(128)
    void Qwen4LinearReplayGatedDeltaStateKernel(
            const Qwen4LinearReplayPointers *layers,
            int valueHeads, int keyHeads, int sequence,
            float recurrentEps, float inverseHead) {
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        const int item = blockIdx.x;
        const int layer = item / valueHeads;
        const int valueHead = item - layer * valueHeads;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels =
            (2 * keyHeads + valueHeads) * KEY_DIM;
        const Qwen4LinearReplayPointers &pointers = layers[layer];
        const float *qkv = pointers.convolved;
        const T *alpha = (const T*)pointers.alpha;
        const T *beta = (const T*)pointers.beta;
        float *headState = pointers.recurrentState +
            (uint64_t)valueHead * KEY_DIM * VALUE_DIM;
        float *output = pointers.coreOutput;

        __shared__ float queryNorm[KEY_DIM];
        __shared__ float keyNorm[KEY_DIM];
        __shared__ float normScales[2];
        __shared__ float gateValues[2];
        const int tid = threadIdx.x;

        for (int token = 0; token < sequence; token++) {
            const uint64_t qkvBase = (uint64_t)token * qkvChannels;
            const float *queryRaw = qkv + qkvBase +
                keyHead * KEY_DIM;
            const float *keyRaw = qkv + qkvBase +
                (keyHeads + keyHead) * KEY_DIM;
            const float *value = qkv + qkvBase +
                (2 * keyHeads + valueHead) * KEY_DIM;
            if (tid < 32) {
                const float4 queryValue = ((const float4*)queryRaw)[tid];
                const float4 keyValue = ((const float4*)keyRaw)[tid];
                float querySquares = queryValue.x * queryValue.x +
                                     queryValue.y * queryValue.y +
                                     queryValue.z * queryValue.z +
                                     queryValue.w * queryValue.w;
                float keySquares = keyValue.x * keyValue.x +
                                   keyValue.y * keyValue.y +
                                   keyValue.z * keyValue.z +
                                   keyValue.w * keyValue.w;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    querySquares += __shfl_down_sync(
                        0xffffffffu, querySquares, offset);
                    keySquares += __shfl_down_sync(
                        0xffffffffu, keySquares, offset);
                }
                if (tid == 0) {
                    normScales[0] = rsqrtf(
                        querySquares / KEY_DIM + recurrentEps);
                    normScales[1] = rsqrtf(
                        keySquares / KEY_DIM + recurrentEps);
                }
            }
            if (tid == 0) {
                const uint64_t gateIndex =
                    (uint64_t)token * valueHeads + valueHead;
                const float alphaValue =
                    Qwen4CudaToFloat(alpha[gateIndex]);
                const float biasedAlpha =
                    alphaValue + pointers.dtBias[valueHead];
                const float softplus = biasedAlpha > 20.0f
                    ? biasedAlpha : log1p(expf(biasedAlpha));
                const float betaValue =
                    Qwen4CudaToFloat(beta[gateIndex]);
                gateValues[0] = 1.0 / (1.0 + expf(-betaValue));
                gateValues[1] = expf(
                    -expf((double)pointers.aLog[valueHead]) * softplus);
            }
            __syncthreads();

            queryNorm[tid] =
                queryRaw[tid] * normScales[0] * inverseHead;
            keyNorm[tid] =
                keyRaw[tid] * normScales[1] * inverseHead;
            __syncthreads();
            queryNorm[tid] *= inverseHead;
            __syncthreads();

            float memory = 0.0f;
#pragma unroll
            for (int keyChannel = 0;
                 keyChannel < KEY_DIM; keyChannel++) {
                const uint64_t stateIndex =
                    (uint64_t)keyChannel * VALUE_DIM + tid;
                const float scaled =
                    headState[stateIndex] * gateValues[1];
                memory += scaled * keyNorm[keyChannel];
            }
            const float delta =
                (value[tid] - memory) * gateValues[0];
            float core = 0.0f;
#pragma unroll
            for (int keyChannel = 0;
                 keyChannel < KEY_DIM; keyChannel++) {
                const uint64_t stateIndex =
                    (uint64_t)keyChannel * VALUE_DIM + tid;
                const float scaled =
                    headState[stateIndex] * gateValues[1];
                const float updated = scaled +
                    keyNorm[keyChannel] * delta;
                headState[stateIndex] = updated;
                core += updated * queryNorm[keyChannel];
            }
            output[((uint64_t)token * valueHeads + valueHead) *
                       VALUE_DIM + tid] = core;
            __syncthreads();
        }
    }

    template <typename T, bool OUT_OF_PLACE_STATE>
    void Qwen4LaunchGatedDeltaRule(
            const fastllm::Data &qkv, const fastllm::Data &alpha,
            const fastllm::Data &beta, const fastllm::Data &aLog,
            const fastllm::Data &dtBias, fastllm::Data &state,
            fastllm::Data *stateOutput, fastllm::Data &output,
            int blocks, int keyHeads, int valueHeads, int sequence,
            float recurrentEps, float inverseHead,
            bool useValueTile, bool betaIsProbability) {
        float *nextState = OUT_OF_PLACE_STATE
            ? (float*)stateOutput->cudaData : nullptr;
        if (useValueTile) {
            Qwen4GatedDeltaRuleSequenceValueTileKernel<
                T, OUT_OF_PLACE_STATE><<<
                    blocks * 4, 32, 0, cudaStreamPerThread>>>(
                (const float*)qkv.cudaData, (const T*)alpha.cudaData,
                (const T*)beta.cudaData,
                (const float*)aLog.cudaData,
                (const float*)dtBias.cudaData,
                (float*)state.cudaData, nextState,
                (float*)output.cudaData, keyHeads, valueHeads,
                sequence, recurrentEps, inverseHead, betaIsProbability);
        } else {
            Qwen4GatedDeltaRuleDecodeKernel<T, OUT_OF_PLACE_STATE><<<
                blocks, 128, 0, cudaStreamPerThread>>>(
                (const float*)qkv.cudaData, (const T*)alpha.cudaData,
                (const T*)beta.cudaData,
                (const float*)aLog.cudaData,
                (const float*)dtBias.cudaData,
                (float*)state.cudaData, nextState,
                (float*)output.cudaData, keyHeads, valueHeads,
                sequence, recurrentEps, inverseHead, betaIsProbability);
        }
    }

    template <typename T>
    void Qwen4LaunchLinearReplaySequence(
            const std::vector<FastllmCudaQwen4LinearReplayItem> &items,
            int keyHeads, int valueHeads, int sequence, float recurrentEps) {
        Qwen4LinearReplaySequenceBatch layers{};
        for (size_t i = 0; i < items.size(); ++i) {
            auto &layer = layers.layers[i];
            const auto &item = items[i];
            layer.convolved = (float*)item.convolved->cudaData;
            layer.alpha = item.alpha->cudaData;
            layer.beta = item.beta->cudaData;
            layer.aLog = (float*)item.aLog->cudaData;
            layer.dtBias = (float*)item.dtBias->cudaData;
            layer.recurrentState = (float*)item.recurrentState->cudaData;
            layer.coreOutput = (float*)item.coreOutput->cudaData;
        }
        const float inverseHead = 1.0f / std::sqrt(128.0f);
        // Only the pointer source and independent layer grid differ from
        // separate sequence replays; retain the same kernel and lane mapping.
        Qwen4GatedDeltaRuleSequenceValueTileKernel<T, false, true><<<
            dim3(valueHeads * 4, items.size()), 32, 0, cudaStreamPerThread>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, keyHeads, valueHeads, sequence,
            recurrentEps, inverseHead, false, layers);
    }

    bool Qwen4CanRunGatedDeltaRule(
            const fastllm::Data &qkv, const fastllm::Data &alpha,
            const fastllm::Data &beta,
            const fastllm::Data &aLog, const fastllm::Data &dtBias,
            const fastllm::Data &state, const fastllm::Data &output,
            int keyHeads, int valueHeads, int keyDim, int valueDim,
            fastllm::DataType outputType) {
        for (const fastllm::Data *data :
                {&qkv, &alpha, &beta, &aLog, &dtBias, &state, &output}) {
            if (data->dataDevice != fastllm::DataDevice::CUDA ||
                data->cudaData == nullptr) {
                return false;
            }
        }
        const int batch = qkv.dims.empty() ? 0 : qkv.dims[0];
        const int sequence = qkv.dims.size() == 3 ? qkv.dims[1] : 0;
        const int qkvChannels = 2 * keyHeads * keyDim +
                                valueHeads * valueDim;
        if (qkv.dataType != fastllm::DataType::FLOAT32 ||
            state.dataType != fastllm::DataType::FLOAT32 ||
            aLog.dataType != fastllm::DataType::FLOAT32 ||
            dtBias.dataType != fastllm::DataType::FLOAT32 ||
            !Qwen4CudaActivationType(alpha.dataType) ||
            beta.dataType != alpha.dataType ||
            output.dataType != outputType || keyHeads <= 0 ||
            valueHeads <= 0 || valueHeads % keyHeads != 0 ||
            keyDim != 128 || valueDim != 128 || qkv.dims.size() != 3 ||
            sequence <= 0 || qkv.dims[2] != qkvChannels ||
            alpha.Count(0) !=
                (uint64_t)batch * sequence * valueHeads ||
            beta.Count(0) !=
                (uint64_t)batch * sequence * valueHeads ||
            aLog.Count(0) != (uint64_t)valueHeads ||
            dtBias.Count(0) != (uint64_t)valueHeads ||
            state.dims != std::vector<int>({batch, valueHeads, keyDim, valueDim})) {
            return false;
        }
        return true;
    }

}
namespace {
bool Qwen4DenseCudaTensor(const fastllm::Data &data, int device) {
    if (data.dataDevice != fastllm::CUDA || !data.cudaData || data.multiDeviceData ||
        (!data.dataDeviceIds.empty() && data.dataDeviceIds != std::vector<int>{device}) ||
        data.dims.empty() || data.strides.size() != data.dims.size()) return false;
    uint64_t stride = 1;
    for (int i = int(data.dims.size()) - 1; i >= 0; --i) {
        if (data.dims[i] <= 0 || (data.dims[i] > 1 && data.strides[i] != stride)) return false;
        stride *= data.dims[i];
    }
    return true;
}
struct CausalConvDecodeCase {
    const void *input;
    const float *weight;
    float *state, *nextState, *output;
    int inputType,total,channels,kernel;
    bool silu;
};
const fastllm::kernels::Family causalConvDecodeFamily{13,"conv.causal_depthwise.decode","1",{
    {"cuda.conv.decode.reference",json11::Json::object{{"backend","cuda"},{"kernel_size","arbitrary"},{"state","FP32"}}},
    {"cuda.conv.decode.vec4.block64",json11::Json::object{{"backend","cuda"},{"kernel_size",4},{"inputs","FP32/FP16/BF16"},{"state","FP32, 16-byte aligned"},{"threads",64},{"rows","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.conv.decode.vec4.block128",json11::Json::object{{"backend","cuda"},{"kernel_size",4},{"inputs","FP32/FP16/BF16"},{"state","FP32, 16-byte aligned"},{"threads",128},{"rows","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.conv.decode.vec4.block256",json11::Json::object{{"backend","cuda"},{"kernel_size",4},{"inputs","FP32/FP16/BF16"},{"state","FP32, 16-byte aligned"},{"threads",256},{"rows","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}}
}};
const bool causalConvDecodeRegistered=[] {fastllm::kernels::Register(&causalConvDecodeFamily);return true;}();
std::string CausalConvDecodeSupport(void *opaque,int implementation) {
    const auto &c=*static_cast<CausalConvDecodeCase*>(opaque);
    if(!implementation)return {};
    if(c.kernel!=4)return "requires four convolution taps";
    if((reinterpret_cast<uintptr_t>(c.weight)|reinterpret_cast<uintptr_t>(c.state)|
        reinterpret_cast<uintptr_t>(c.nextState))&15)return "requires 16-byte-aligned weights and state";
    return {};
}
bool RunCausalConvDecode(void *opaque,int implementation) {
    const auto &c=*static_cast<CausalConvDecodeCase*>(opaque);
    if(!implementation) {
        auto launch=[&](auto separateState) {
            CausalDepthwiseConv1DDecodeKernel<decltype(separateState)::value><<<
                (c.total+255)/256,256,0,cudaStreamPerThread>>>(c.input,c.inputType,c.weight,
                c.state,c.output,c.total,c.channels,c.kernel,c.silu,c.nextState);
        };
        if(c.state==c.nextState)launch(std::false_type{});else launch(std::true_type{});
    } else {
        auto launch=[&](auto scalar,auto threads) {
            using T=decltype(scalar);constexpr int block=decltype(threads)::value;
            fastllm_causal_conv::Decode4<T,block><<<
                (c.total+block-1)/block,block,0,cudaStreamPerThread>>>(
                (const T*)c.input,(const float4*)c.weight,(const float4*)c.state,
                (float4*)c.nextState,c.output,c.total,c.channels,c.silu);
        };
        auto dispatch=[&](auto scalar) {
            if(implementation==1)launch(scalar,std::integral_constant<int,64>{});
            else if(implementation==2)launch(scalar,std::integral_constant<int,128>{});
            else launch(scalar,std::integral_constant<int,256>{});
        };
        if(c.inputType==fastllm::FLOAT32)dispatch(float{});
        else if(c.inputType==fastllm::FLOAT16)dispatch(half{});
        else dispatch(__nv_bfloat16{});
    }
    return cudaPeekAtLastError()==cudaSuccess;
}
double MeasureCausalConvDecode(void *opaque,int implementation,int repeats) {
    auto &benchmark=*static_cast<fastllm::kernels::CudaOutputsCase*>(opaque);
    auto &trial=*static_cast<CausalConvDecodeCase*>(benchmark.operation.context);
    float *checkpoint=trial.state;
    try {
        fastllm::kernels::CudaCheck(cudaMemcpyAsync(trial.nextState,checkpoint,
            size_t(trial.total)*trial.kernel*sizeof(float),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
        trial.state=trial.nextState;
        const double ms=fastllm::kernels::CudaOutputsMeasure(opaque,implementation,repeats);
        trial.state=checkpoint;return ms;
    }catch(...){trial.state=checkpoint;throw;}
}
void SelectAndRunCausalConvDecode(CausalConvDecodeCase &operation) {
    using namespace fastllm;
    int selected=0;
    if(kernels::Enabled()) {
        const int aligned=CausalConvDecodeSupport(&operation,1).empty();
        kernels::Signature signature{{13,FastllmCudaRuntimeArch(),FastllmCudaGetDevice(),
            operation.total/operation.channels,operation.channels,operation.kernel,
            operation.inputType,operation.silu,aligned}};
        CausalConvDecodeCase trial=operation;
        Data stateScratch(FLOAT32),outputScratch(FLOAT32);
        kernels::CudaOutputsCase benchmark{{&trial,RunCausalConvDecode,
            CausalConvDecodeSupport,nullptr,0,false},{}};
        if(!FastllmCudaGraphIsCapturing() && !FastllmCudaGraphMemoryPoolActive() &&
                kernels::NeedsPreparation(signature)) {
            stateScratch.Resize({operation.total,operation.kernel});
            outputScratch.Resize({operation.total});
            for(Data *d:{&stateScratch,&outputScratch}) {
                d->ToDevice(CUDA,{FastllmCudaGetDevice()},false);d->Allocate(false);
            }
            trial.nextState=(float*)stateScratch.cudaData;trial.output=(float*)outputScratch.cudaData;
            benchmark.outputs={{trial.nextState,stateScratch.Count(0),FLOAT32},
                               {trial.output,outputScratch.Count(0),FLOAT32}};
        }
        selected=kernels::Select({&causalConvDecodeFamily,signature,&benchmark,
            FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive(),
            kernels::CudaOutputsUnsupported,MeasureCausalConvDecode,
            kernels::CudaOutputsValidate,kernels::CudaHardware,0});
    }
    // A submitted history update cannot be retried through another kernel.
    AssertInFastLLM(RunCausalConvDecode(&operation,selected<0?0:selected),
                   "Causal depthwise decode launch failed.");
}
} // namespace

bool FastllmCudaCausalDepthwiseConv1DDecodeBatch(const fastllm::Data &input, const fastllm::Data &weight,
        const std::vector<fastllm::Data *> &histories, fastllm::Data &output, int taps, bool silu) {
    using namespace fastllm;
    using namespace fastllm_causal_conv;
    const int device = FastllmCudaGetDevice();
    if (!Qwen4DenseCudaTensor(input, device) || !Qwen4DenseCudaTensor(weight, device) ||
        !Qwen4DenseCudaTensor(output, device) || !Qwen4CudaActivationType(input.dataType) ||
        weight.dataType != FLOAT32 || output.dataType != FLOAT32 || input.dims.size() != 3 ||
        input.dims[0] != 1 || size_t(input.dims[1]) != histories.size() ||
        output.dims != input.dims || taps <= 0) return false;
    const int channels = input.dims.back();
    if (weight.Count(0) != uint64_t(channels) * taps) return false;
    // Validate all write ranges before the first launch. A late rejection
    // must leave every request eligible for the caller's scalar fallback.
    using Range = std::pair<uintptr_t, uintptr_t>;
    auto range = [](const Data &d) -> Range {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(d.cudaData);
        return {begin, begin + d.GetBytes()};
    };
    auto overlaps = [](Range a, Range b) { return a.first < b.second && b.first < a.second; };
    std::vector<Range> writes{range(output)};
    bool vectorFour = taps == 4 && range(weight).first % alignof(float4) == 0;
    const std::vector<int> shape{1, channels, taps};
    for (const auto *state : histories) {
        if (!state || !Qwen4DenseCudaTensor(*state, device) || state->dataType != FLOAT32 ||
            state->dims != shape) return false;
        writes.push_back(range(*state));
        vectorFour &= writes.back().first % alignof(float4) == 0;
    }
    std::sort(writes.begin(), writes.end());
    for (size_t i = 0; i < writes.size(); ++i)
        if (overlaps(writes[i], range(input)) || overlaps(writes[i], range(weight)) ||
            (i && overlaps(writes[i - 1], writes[i]))) return false;

    constexpr int threads = 128;
    for (size_t first = 0; first < histories.size(); first += HistoryRows::capacity) {
        const int count = int(std::min<size_t>(HistoryRows::capacity, histories.size() - first));
        HistoryRows rows{};
        for (int r = 0; r < count; ++r) rows.state[r] = static_cast<float *>(histories[first + r]->cudaData);
        const dim3 grid((unsigned(channels) - 1) / threads + 1, count);
        const size_t offset = first * channels;
        auto launch = [&](auto *typedInput) {
            const float *w = static_cast<const float *>(weight.cudaData);
            float *dst = static_cast<float *>(output.cudaData) + offset;
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedInput)>>;
            if (vectorFour) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
                if (count == 1 && FastllmCudaRuntimeArch() >= 90) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = grid; cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
                    if (cudaLaunchKernelEx(&cfg, CausalDepthwiseConv1DDecodeRowsKernel<T, true, true>,
                            typedInput + offset, w, rows, dst, channels, taps, silu) == cudaSuccess) return;
                }
#endif
                CausalDepthwiseConv1DDecodeRowsKernel<T, true, false><<<grid, threads, 0, cudaStreamPerThread>>>(
                    typedInput + offset, w, rows, dst, channels, taps, silu);
            } else CausalDepthwiseConv1DDecodeRowsKernel<T, false, false><<<grid, threads, 0, cudaStreamPerThread>>>(
                typedInput + offset, w, rows, dst, channels, taps, silu);
        };
        if (input.dataType == FLOAT16) launch(static_cast<const half *>(input.cudaData));
        else if (input.dataType == BFLOAT16) launch(static_cast<const __nv_bfloat16 *>(input.cudaData));
        else launch(static_cast<const float *>(input.cudaData));
        AssertInFastLLM(cudaPeekAtLastError() == cudaSuccess, "Batched causal depthwise decode launch failed");
    }
    DeviceSync();
    return true;
}

bool FastllmCudaCausalDepthwiseConv1DDecode(
        const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &state, fastllm::Data &output,
        int kernel, bool silu, bool initializeState) {
    const int batch = input.dims.empty() ? 0 : input.dims[0];
    const int channels = input.dims.size() == 3 ? input.dims[1] : 0;
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        weight.dataDevice != fastllm::DataDevice::CUDA ||
        state.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        state.cudaData == nullptr || output.cudaData == nullptr ||
        !Qwen4CudaActivationType(input.dataType) ||
        weight.dataType != fastllm::DataType::FLOAT32 ||
        state.dataType != fastllm::DataType::FLOAT32 ||
        output.dataType != fastllm::DataType::FLOAT32 ||
        batch <= 0 || channels <= 0 || kernel <= 0 ||
        input.dims.size() != 3 || input.dims[2] != 1 ||
        weight.Count(0) != (uint64_t)channels * kernel ||
        state.dims != std::vector<int>({batch, channels, kernel}) ||
        output.dims != std::vector<int>({batch, 1, channels})) {
        return false;
    }
    if (initializeState) {
        FastllmCudaMemset0(state.cudaData, state.GetBytes());
    }
    CausalConvDecodeCase operation{input.cudaData,(const float*)weight.cudaData,
        (float*)state.cudaData,(float*)state.cudaData,(float*)output.cudaData,
        int(input.dataType),batch*channels,channels,kernel,silu};
    SelectAndRunCausalConvDecode(operation);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaCausalDepthwiseConv1DPrefill(
        const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &state, fastllm::Data &output,
        int kernel, bool silu, bool initializeState) {
    const int batch = input.dims.empty() ? 0 : input.dims[0];
    const int sequence = input.dims.size() == 3 ? input.dims[1] : 0;
    const int channels = input.dims.size() == 3 ? input.dims[2] : 0;
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        weight.dataDevice != fastllm::DataDevice::CUDA ||
        state.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        state.cudaData == nullptr || output.cudaData == nullptr ||
        !Qwen4CudaActivationType(input.dataType) ||
        weight.dataType != fastllm::DataType::FLOAT32 ||
        state.dataType != fastllm::DataType::FLOAT32 ||
        !Qwen4CudaActivationType(output.dataType) ||
        batch <= 0 || sequence <= 0 || channels <= 0 || kernel <= 0 ||
        input.dims.size() != 3 ||
        weight.Count(0) != (uint64_t)channels * kernel ||
        state.dims != std::vector<int>({batch, channels, kernel}) ||
        output.dims != input.dims) {
        return false;
    }
    if (initializeState) {
        FastllmCudaMemset0(state.cudaData, state.GetBytes());
    }
    constexpr int threads = 256;
    const uint64_t outputCount = (uint64_t)batch * sequence * channels;
    const int outputBlocks = std::min<uint64_t>(
        65535, (outputCount + threads - 1) / threads);
    const int stateItems = batch * channels;
    const int stateBlocks = (stateItems + threads - 1) / threads;
    if (input.dataType == fastllm::DataType::FLOAT32) {
        Qwen4DispatchCausalDepthwiseConv1DPrefillOutput<float>(
            input, weight, state, output, outputCount, outputBlocks,
            stateItems, stateBlocks, sequence, channels, kernel, silu);
    } else if (input.dataType == fastllm::DataType::FLOAT16) {
        Qwen4DispatchCausalDepthwiseConv1DPrefillOutput<half>(
            input, weight, state, output, outputCount, outputBlocks,
            stateItems, stateBlocks, sequence, channels, kernel, silu);
    } else {
        Qwen4DispatchCausalDepthwiseConv1DPrefillOutput<__nv_bfloat16>(
            input, weight, state, output, outputCount, outputBlocks,
            stateItems, stateBlocks, sequence, channels, kernel, silu);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GatedDeltaRuleDecode(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        fastllm::Data &state, fastllm::Data &output,
        int keyHeads, int valueHeads, int keyDim, int valueDim,
        float recurrentEps, fastllm::Data *stateOutput) {
    return FastllmCudaGatedDeltaRuleSequence(qkv, alpha, beta, aLog, dtBias, state, output,
        keyHeads, valueHeads, keyDim, valueDim, recurrentEps, stateOutput, false);
}

// One token per request, with the same FP32 accumulator and reduction order
// as BF16 single-token decode. The scheduler owns each request's state.
void FastllmCudaGdnBf16DecodeRows(const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta, const fastllm::Data &aLog, const fastllm::Data &dtBias,
        const std::vector<fastllm::Data*> &states, int keyHeads, int valueHeads, fastllm::Data &core) {
    const int width = 128 * valueHeads, channels = 128 * (2 * keyHeads + valueHeads);
    const int rows = states.size();
    for (int first = 0; first < rows; first += GdnStateRows::capacity) {
        GdnStateRows table{};
        table.requestStride = 1;
        table.gatePitch = valueHeads;
        const int count = std::min(rows - first, GdnStateRows::capacity);
        for (int row = 0; row < count; ++row) table.state[row] = (float*)states[first + row]->cudaData;
        Qwen4GatedDeltaRuleDecodeKernel<__nv_bfloat16, false, false, false, true>
            <<<count * valueHeads, 128, 0, cudaStreamPerThread>>>(
                (const float*)qkv.cudaData + size_t(first) * channels,
                (const __nv_bfloat16*)alpha.cudaData + size_t(first) * valueHeads,
                (const __nv_bfloat16*)beta.cudaData + size_t(first) * valueHeads,
                (const float*)aLog.cudaData, (const float*)dtBias.cudaData, nullptr, nullptr,
                (float*)core.cudaData + size_t(first) * width, keyHeads, valueHeads, 1,
                1e-6f / 128, 1.0f / std::sqrt(128.f), true, nullptr, nullptr, 0.f, false, {}, table);
    }
}

// Advance each request in place, saving the intermediate states needed for rollback.
void FastllmCudaGdnBf16VerifyRows(const fastllm::Data &qkv, const fastllm::Data &alpha, const fastllm::Data &beta,
                                  const fastllm::Data &aLog, const fastllm::Data &dtBias,
                                  const std::vector<fastllm::Data *> &states,
                                  std::vector<std::pair<fastllm::Data, fastllm::Data>> &prefixes, int steps,
                                  int keyHeads, int valueHeads, bool mergedBA, fastllm::Data &core) {
    const int width = 128 * valueHeads, channels = 128 * (2 * keyHeads + valueHeads);
    const int batch = states.size(), gatePitch = beta.dims.back();
    GdnStateRows table{};
    table.requestStride = steps;
    table.gatePitch = gatePitch;
    for (int b = 0; b < batch; ++b)
        table.state[b] = (float *)states[b]->cudaData;
    for (int t = 0; t < steps; ++t) {
        Qwen4GatedDeltaRuleDecodeKernel<__nv_bfloat16, false, false, false, true>
            <<<batch * valueHeads, 128, 0, cudaStreamPerThread>>>(
                (const float *)qkv.cudaData + t * channels,
                (const __nv_bfloat16 *)alpha.cudaData + t * gatePitch + (mergedBA ? valueHeads : 0),
                (const __nv_bfloat16 *)beta.cudaData + t * gatePitch, (const float *)aLog.cudaData,
                (const float *)dtBias.cudaData, nullptr, nullptr, (float *)core.cudaData + t * width, keyHeads,
                valueHeads, 1, 1e-6f / 128, 1.0f / std::sqrt(128.f), true, nullptr, nullptr, 0.f, false, {}, table);
        // In-place GDN and out-of-place GDN contract different FP32 products.
        // Snapshot after the update to retain the single-request reduction.
        if (t + 1 < steps) {
            for (int b = 0; b < batch; ++b) {
                auto status = cudaMemcpyAsync(prefixes[b * (steps - 1) + t].second.cudaData, states[b]->cudaData,
                                              states[b]->GetBytes(), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
                if (status != cudaSuccess)
                    throw std::runtime_error(cudaGetErrorString(status));
            }
        }
    }
}

bool FastllmCudaGatedDeltaRuleSequence(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        fastllm::Data &state, fastllm::Data &output,
        int keyHeads, int valueHeads, int keyDim, int valueDim,
        float recurrentEps, fastllm::Data *stateOutput, bool betaIsProbability) {
    const bool halfQkvInput = (qkv.dataType == fastllm::DataType::FLOAT16 &&
        qkv.dims.size() == 3 && qkv.dims[0] == 1 && keyDim == 128 && valueDim == 128 &&
        fastllm::qwen4::SupportsGdnConvPrefill(qkv.dims[1]));
    auto canRun = [&]() -> bool {
        if (!halfQkvInput) {
            return Qwen4CanRunGatedDeltaRule(qkv, alpha, beta, aLog, dtBias, state,
                output, keyHeads, valueHeads, keyDim, valueDim, fastllm::DataType::FLOAT32);
        }
        const fastllm::Data *ptrs[] = {&qkv, &alpha, &beta, &aLog, &dtBias, &state, &output};
        for (const fastllm::Data *data : ptrs) {
            if (data->dataDevice != fastllm::DataDevice::CUDA || data->cudaData == nullptr) return false;
        }
        const int batch = qkv.dims[0], sequence = qkv.dims[1];
        const int qkvChannels = 2 * keyHeads * keyDim + valueHeads * valueDim;
        return state.dataType == fastllm::DataType::FLOAT32 &&
            aLog.dataType == fastllm::DataType::FLOAT32 &&
            dtBias.dataType == fastllm::DataType::FLOAT32 &&
            Qwen4CudaActivationType(alpha.dataType) &&
            beta.dataType == alpha.dataType &&
            output.dataType == fastllm::DataType::FLOAT32 &&
            keyHeads > 0 && valueHeads > 0 && (valueHeads % keyHeads == 0) &&
            qkv.dims[2] == qkvChannels &&
            alpha.Count(0) == (uint64_t)batch * sequence * valueHeads &&
            beta.Count(0) == (uint64_t)batch * sequence * valueHeads &&
            aLog.Count(0) == (uint64_t)valueHeads &&
            dtBias.Count(0) == (uint64_t)valueHeads &&
            state.dims == std::vector<int>({batch, valueHeads, keyDim, valueDim}) &&
            output.dims == std::vector<int>({batch, sequence, valueHeads * valueDim});
    };
    if (!canRun() ||
        (stateOutput != nullptr &&
         (stateOutput->dataDevice != fastllm::DataDevice::CUDA ||
          stateOutput->cudaData == nullptr ||
          stateOutput->dataType != fastllm::DataType::FLOAT32 ||
          stateOutput->dims != state.dims))) {
        return false;
    }
    const int batch = qkv.dims[0];
    const int sequence = qkv.dims[1];
    const int blocks = batch * valueHeads;
    // RunLinearAttention constructs this value on the host and then uses it
    // as both the RMSNorm weight and the subsequent query scale.  Passing the
    // same host result avoids the one-ULP difference of device rsqrtf().
    const float inverseHead = 1.0f / std::sqrt((float)keyDim);
    // Keep a state tile on chip across recurrent steps. The benefit comes
    // from state reuse and additional independent blocks, not an ISA or a
    // particular speculative width. Single-token decode keeps its mapping.
    const bool useValueTile = sequence > 1;
    if (sequence >= 64) {
        cudaStreamCaptureStatus capture;
        const auto status = cudaStreamIsCapturing(cudaStreamPerThread, &capture);
        if (status != cudaSuccess) return false;
        const size_t rows = size_t(batch) * sequence;
        const size_t normBytes = rows * keyHeads * 256 * sizeof(float);
        const size_t gateCount = rows * valueHeads;
        // The WY tensor-core path stores intermediate matrices in FP16.
        // Keep the FP32 recurrence for callers supplying FP32 QKV.
        // Fixed prefill warms the exact shape first. Its graph pool pins the
        // borrowed WY scratch until the last serial window is destroyed.
        const bool eager = capture == cudaStreamCaptureStatusNone;
        const bool fixed = capture == cudaStreamCaptureStatusActive &&
            fastllm::FastQ4FixedPrefillCapture() && FastllmCudaGraphMemoryPoolActive();
        if (halfQkvInput && (eager || fixed)) {
            static thread_local int gdnCarveoutDev = -1;
            const int curDev = FastllmCudaGetDevice();
            const bool narrowValueTile = valueHeads <= 16 && (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120);
            if (eager && gdnCarveoutDev != curDev) {
                cudaFuncSetAttribute(Qwen4GdnChunkPrepareWU_8W<float>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Qwen4GdnChunkPrepareWU_8W<half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Qwen4GdnChunkPrepareWU_8W<__nv_bfloat16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Qwen4GdnChunkRecurrentWU_4W, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Qwen4GdnChunkRecurrentWU_V16_4W, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                gdnCarveoutDev = curDev;
            }
            const int numChunks = (sequence + 63) / 64;
            const size_t valueTile = size_t(valueHeads) * 64 * 128 * sizeof(half);
            const size_t keyTile = size_t(keyHeads) * 64 * 128 * sizeof(half);
            const size_t matrixTile = size_t(valueHeads) * 64 * 64 * sizeof(half);
            const size_t gateTile = size_t(valueHeads) * 64 * sizeof(float);
            const size_t chunkBytes = 2 * (valueTile + keyTile) + matrixTile + gateTile;
            const int stepChunks = std::min<size_t>(std::min(numChunks, 32), (size_t(64) << 20) / chunkBytes);
            if (stepChunks > 0) {
                const size_t wyNeed = stepChunks * chunkBytes;
                size_t available = 0;
                bool own = false;
                void *scratch = FastllmBorrowCudaTempBuffer(wyNeed, &available, &own);
                if (scratch && available >= wyNeed) {
                    auto *base = static_cast<uint8_t *>(scratch);
                    auto *bufW = reinterpret_cast<half *>(base); base += stepChunks * valueTile;
                    auto *bufU = reinterpret_cast<half *>(base); base += stepChunks * valueTile;
                    auto *bufM = reinterpret_cast<half *>(base); base += stepChunks * matrixTile;
                    auto *bufQ = reinterpret_cast<half *>(base); base += stepChunks * keyTile;
                    auto *bufK = reinterpret_cast<half *>(base); base += stepChunks * keyTile;
                    auto *bufG = reinterpret_cast<float *>(base);
                    const size_t qkvChannels = size_t(2 * keyHeads + valueHeads) * 128;
                    auto *stateDst = (float *)(stateOutput ? stateOutput->cudaData : state.cudaData);
                    for (int chunkStart = 0; chunkStart < numChunks; chunkStart += stepChunks) {
                        const int curChunks = std::min(stepChunks, numChunks - chunkStart);
                        const int curSeq = std::min(sequence - chunkStart * 64, curChunks * 64);
                        const size_t tokOff = size_t(chunkStart) * 64;
                        auto launchPrep = [&](auto *typedAlpha, auto *typedBeta) {
                            using GateT = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
                            const half *qkvPtr = (const half *)qkv.cudaData + tokOff * qkvChannels;
                            Qwen4GdnChunkPrepareWU_8W<GateT><<<dim3(curChunks, valueHeads), 256, 0, cudaStreamPerThread>>>(
                                qkvPtr, typedAlpha + tokOff * valueHeads, typedBeta + tokOff * valueHeads,
                                (const float *)aLog.cudaData, (const float *)dtBias.cudaData,
                                bufW, bufU, bufM, bufQ, bufK, bufG,
                                keyHeads, valueHeads, curSeq, curChunks,
                                recurrentEps, inverseHead, betaIsProbability);
                        };
                        if (alpha.dataType == fastllm::FLOAT32)
                            launchPrep((const float *)alpha.cudaData, (const float *)beta.cudaData);
                        else if (alpha.dataType == fastllm::FLOAT16)
                            launchPrep((const half *)alpha.cudaData, (const half *)beta.cudaData);
                        else
                            launchPrep((const __nv_bfloat16 *)alpha.cudaData, (const __nv_bfloat16 *)beta.cudaData);
                        auto recurrent = narrowValueTile ? Qwen4GdnChunkRecurrentWU_V16_4W : Qwen4GdnChunkRecurrentWU_4W;
                        recurrent<<<dim3(valueHeads, narrowValueTile ? 8 : 4), 128, 0, cudaStreamPerThread>>>(
                            bufW, bufU, bufM, bufQ, bufK, bufG,
                            chunkStart == 0 ? static_cast<const float *>(state.cudaData) : stateDst,
                            stateDst, static_cast<float *>(output.cudaData) + tokOff * valueHeads * 128,
                            keyHeads, valueHeads, curSeq, curChunks);
                    }
                    const auto launch = cudaGetLastError();
                    if (own && eager) DeviceSync();
                    FastllmReleaseCudaTempBuffer(scratch, own);
                    return launch == cudaSuccess;
                }
                if (own && eager) DeviceSync();
                FastllmReleaseCudaTempBuffer(scratch, own);
            }
        }
        if (halfQkvInput) return false;
        const size_t need = normBytes + gateCount * sizeof(float2);
        if ((eager || fixed) && need <= (size_t(256) << 20)) {
            size_t available = 0;
            bool own = false;
            void *scratch = FastllmBorrowCudaTempBuffer(need, &available, &own);
            if (scratch && available >= need) {
                auto *normalized = static_cast<float *>(scratch);
                auto *gates = reinterpret_cast<float2 *>(static_cast<uint8_t *>(scratch) + normBytes);
                Qwen4PrefillNormalizeKernel<<<rows * keyHeads, 32, 0, cudaStreamPerThread>>>(
                    (const float *)qkv.cudaData, normalized, keyHeads, valueHeads, recurrentEps, inverseHead);
                const int gateBlocks = int(std::min(size_t(1024), (gateCount + 255) / 256));
                auto prepareGates = [&](auto *typedAlpha) {
                    using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
                    Qwen4PrefillGatesKernel<T><<<gateBlocks, 256, 0, cudaStreamPerThread>>>(
                        typedAlpha, (const T *)beta.cudaData, (const float *)aLog.cudaData,
                        (const float *)dtBias.cudaData, gates, valueHeads, gateCount, betaIsProbability);
                };
                if (alpha.dataType == fastllm::FLOAT32) prepareGates((const float *)alpha.cudaData);
                else if (alpha.dataType == fastllm::FLOAT16) prepareGates((const half *)alpha.cudaData);
                else prepareGates((const __nv_bfloat16 *)alpha.cudaData);
                Qwen4PrefillRecurrentKernel<<<blocks * 8, 128, 0, cudaStreamPerThread>>>(
                    (const float *)qkv.cudaData, normalized, gates, (const float *)state.cudaData,
                    (float *)(stateOutput ? stateOutput->cudaData : state.cudaData),
                    (float *)output.cudaData, keyHeads, valueHeads, sequence);
                const auto launch = cudaGetLastError();
                FastllmReleaseCudaTempBuffer(scratch, own);
                if (eager) DeviceSync();
                return launch == cudaSuccess;
            }
            FastllmReleaseCudaTempBuffer(scratch, own);
        }
    }
    if (alpha.dataType == fastllm::DataType::FLOAT32) {
        if (stateOutput == nullptr) {
            Qwen4LaunchGatedDeltaRule<float, false>(
                qkv, alpha, beta, aLog, dtBias, state, nullptr, output,
                blocks, keyHeads, valueHeads, sequence, recurrentEps,
                inverseHead, useValueTile, betaIsProbability);
        } else {
            Qwen4LaunchGatedDeltaRule<float, true>(
                qkv, alpha, beta, aLog, dtBias, state, stateOutput, output,
                blocks, keyHeads, valueHeads, sequence, recurrentEps,
                inverseHead, useValueTile, betaIsProbability);
        }
    } else if (alpha.dataType == fastllm::DataType::FLOAT16) {
        if (stateOutput == nullptr) {
            Qwen4LaunchGatedDeltaRule<half, false>(
                qkv, alpha, beta, aLog, dtBias, state, nullptr, output,
                blocks, keyHeads, valueHeads, sequence, recurrentEps,
                inverseHead, useValueTile, betaIsProbability);
        } else {
            Qwen4LaunchGatedDeltaRule<half, true>(
                qkv, alpha, beta, aLog, dtBias, state, stateOutput, output,
                blocks, keyHeads, valueHeads, sequence, recurrentEps,
                inverseHead, useValueTile, betaIsProbability);
        }
    } else if (stateOutput == nullptr) {
        Qwen4LaunchGatedDeltaRule<__nv_bfloat16, false>(
            qkv, alpha, beta, aLog, dtBias, state, nullptr, output,
            blocks, keyHeads, valueHeads, sequence, recurrentEps,
            inverseHead, useValueTile, betaIsProbability);
    } else {
        Qwen4LaunchGatedDeltaRule<__nv_bfloat16, true>(
            qkv, alpha, beta, aLog, dtBias, state, stateOutput, output,
            blocks, keyHeads, valueHeads, sequence, recurrentEps,
            inverseHead, useValueTile, betaIsProbability);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace {
// Each graph branch owns its partials and completion counters.
template<class Requests>
bool TryTiledGdn(const Requests &requests, int count, const float *aLog, const float *dtBias,
                 const float *norm, int keyHeads, int valueHeads, float recurrentEps,
                 float normEps, float invHead, bool tiledOutput) {
    if (count < 1 || count > 8 || valueHeads < 1 || valueHeads > 64 ||
        FastllmCudaRuntimeArch() != 120) return false;
    const size_t heads = size_t(count) * valueHeads;
    int *counters = FastllmCudaSplitKGraphCounters::Scope::Take(heads);
    struct Workspace {
        void *ptr = nullptr;
        ~Workspace() { if (ptr) FastllmCudaFree(ptr); }
    } scratch;
    if (FastllmCudaTryMalloc(&scratch.ptr, heads * 128 * sizeof(float) + (counters ? 0 : heads * sizeof(int))) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    auto *core = static_cast<float *>(scratch.ptr);
    if (!counters) {
        counters = reinterpret_cast<int *>(core + heads * 128);
        fastllm::kernels::CudaCheck(cudaMemsetAsync(counters, 0, heads * sizeof(int), cudaStreamPerThread));
    }
    const dim3 grid(valueHeads * 8, count);
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(128);
    cfg.stream = cudaStreamPerThread;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    fastllm::kernels::CudaCheck(cudaLaunchKernelEx(&cfg,
        fastllm_strata_gdn::step_norm_tiled_kernel<16, 8, true, Requests>,
        requests, aLog, dtBias, norm, core, counters, keyHeads, valueHeads,
        recurrentEps, normEps, invHead, tiledOutput));
#else
    fastllm_strata_gdn::step_norm_tiled_kernel<16, 8, false, Requests><<<grid, 128, 0, cudaStreamPerThread>>>(
        requests, aLog, dtBias, norm, core, counters, keyHeads, valueHeads,
        recurrentEps, normEps, invHead, tiledOutput);
    fastllm::kernels::CudaCheck(cudaPeekAtLastError());
#endif
    return true;
}

struct GdnDecodeCase {
    std::vector<fastllm_strata_gdn::Request> requests;
    const float *aLog, *dtBias, *normWeight;
    int keyHeads, valueHeads;
    float recurrentEps, normEps;
    bool tiledOutput;
};
const fastllm::kernels::Family gdnDecodeFamily{12,"gdn.decode.fp16","2",{
    {"cuda.gdn.reference",json11::Json::object{{"backend","cuda"},{"arithmetic","original serial FP32 recurrence"}}},
    {"cuda.gdn.register.rg1",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, 9f7d977d"},{"state","FP32, head x 128 x 128"},{"activation","FP16"},{"row_groups",1},{"requests","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.gdn.register.rg2",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, 9f7d977d"},{"state","FP32, head x 128 x 128"},{"activation","FP16"},{"row_groups",2},{"requests","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.gdn.register.rg4",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, 9f7d977d"},{"state","FP32, head x 128 x 128"},{"activation","FP16"},{"row_groups",4},{"requests","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}}
}};
const bool gdnDecodeRegistered=[] {fastllm::kernels::Register(&gdnDecodeFamily);return true;}();
bool RunGdnDecode(void *opaque,int implementation) {
    const auto &c=*static_cast<GdnDecodeCase*>(opaque);
    constexpr int capacity=fastllm_strata_gdn::Requests::CAPACITY;
    static_assert(capacity == Qwen4GdnDecodeBatch::CAPACITY);
    for(size_t first=0;first<c.requests.size();first+=capacity) {
        const int count=std::min<size_t>(capacity,c.requests.size()-first);
        if(!implementation) {
            Qwen4GdnDecodeBatch tile{};
            for(int i=0;i<count;++i) {
                const auto &r=c.requests[first+i];
                tile.requests[i]={r.qkv,r.alpha,r.beta,r.gate,
                    const_cast<float*>(r.state),r.nextState,r.output};
            }
            auto launch=[&](auto separateState) {
                constexpr bool separate=decltype(separateState)::value;
                Qwen4GatedDeltaRuleDecodeKernel<half,separate,true,true><<<
                    dim3(c.valueHeads,count),128,0,cudaStreamPerThread>>>(
                    nullptr,nullptr,nullptr,c.aLog,c.dtBias,nullptr,nullptr,nullptr,
                    c.keyHeads,c.valueHeads,1,c.recurrentEps,1.f/std::sqrt(128.f),
                    false,c.normWeight,nullptr,c.normEps,c.tiledOutput,tile);
            };
            if(c.requests[first].state==c.requests[first].nextState)
                launch(std::false_type{});
            else launch(std::true_type{});
        } else {
            fastllm_strata_gdn::Requests tile{};
            for (int i = 0; i < count; ++i) tile.items[i] = c.requests[first + i];
            if (fastllm::kernels::Enabled() || (implementation != 1 && implementation != 2) ||
                !TryTiledGdn(tile, count, c.aLog, c.dtBias, c.normWeight, c.keyHeads, c.valueHeads,
                             c.recurrentEps, c.normEps, 1.f / std::sqrt(128.f), c.tiledOutput)) {
                auto launch=[&](auto groups) {
                    constexpr int rg=decltype(groups)::value;
                    fastllm_strata_gdn::step_norm_kernel<rg, false><<<
                        dim3(c.valueHeads,count),dim3(128,rg),0,cudaStreamPerThread>>>(
                        tile,c.aLog,c.dtBias,c.normWeight,c.keyHeads,c.valueHeads,
                        c.recurrentEps,c.normEps,1.f/std::sqrt(128.f),c.tiledOutput);
                };
                if(implementation==1)launch(std::integral_constant<int,1>{});
                else if(implementation==2)launch(std::integral_constant<int,2>{});
                else launch(std::integral_constant<int,4>{});
            }
        }
        if(cudaPeekAtLastError()!=cudaSuccess)return false;
    }
    return true;
}
double MeasureGdnDecode(void *opaque,int implementation,int repeats) {
    auto &benchmark=*static_cast<fastllm::kernels::CudaOutputsCase*>(opaque);
    auto &trial=*static_cast<GdnDecodeCase*>(benchmark.operation.context);
    const auto original=trial.requests;
    // Numeric validation reads an immutable checkpoint. Timing instead uses
    // private in-place states, matching inference for every candidate. Copy
    // the checkpoint once, outside the measured graph, never per iteration.
    try {
        for(auto &r:trial.requests) {
            fastllm::kernels::CudaCheck(cudaMemcpyAsync(r.nextState,r.state,
                size_t(trial.valueHeads)*128*128*sizeof(float),
                cudaMemcpyDeviceToDevice,cudaStreamPerThread));
            r.state=r.nextState;
        }
        const double ms=fastllm::kernels::CudaOutputsMeasure(opaque,implementation,repeats);
        trial.requests=original;
        return ms;
    } catch(...) {trial.requests=original;throw;}
}
void SelectAndRunGdnDecode(GdnDecodeCase &operation) {
    using namespace fastllm;
    int selected = FastllmCudaRuntimeArch() >= 80 ? 2 : 0;
    if(kernels::Enabled()) {
        uint32_t re,ne;
        std::memcpy(&re,&operation.recurrentEps,4);
        std::memcpy(&ne,&operation.normEps,4);
        kernels::Signature signature{{12,FastllmCudaRuntimeArch(),FastllmCudaGetDevice(),
            int64_t(operation.requests.size()),operation.keyHeads,operation.valueHeads,
            128,re,ne,operation.tiledOutput}};
        // Validation clears its outputs and timing replays the operation.
        // Trial writes must never touch live recurrent states. Read the current
        // state as an immutable checkpoint and direct every trial to scratch.
        GdnDecodeCase trial=operation;
        Data stateScratch(FLOAT32),outputScratch(FLOAT16);
        kernels::CudaOutputsCase benchmark{{&trial,RunGdnDecode,
            [](void*,int){return std::string{};},nullptr,0,false},{}};
        if(!FastllmCudaGraphIsCapturing() && !FastllmCudaGraphMemoryPoolActive() &&
                kernels::NeedsPreparation(signature)) {
            const int count=int(operation.requests.size());
            stateScratch.Resize({count,operation.valueHeads,128,128});
            outputScratch.Resize({count,operation.valueHeads,128});
            for(Data *d:{&stateScratch,&outputScratch}) {
                d->ToDevice(CUDA,{FastllmCudaGetDevice()},false);d->Allocate(false);
            }
            for(int i=0;i<count;++i) {
                trial.requests[i].nextState=(float*)stateScratch.cudaData+
                    size_t(i)*operation.valueHeads*128*128;
                trial.requests[i].output=(half*)outputScratch.cudaData+
                    size_t(i)*operation.valueHeads*128;
                benchmark.outputs.push_back({trial.requests[i].nextState,
                    size_t(operation.valueHeads)*128*128,FLOAT32});
                benchmark.outputs.push_back({trial.requests[i].output,
                    size_t(operation.valueHeads)*128,FLOAT16});
            }
        }
        selected=kernels::Select({&gdnDecodeFamily,signature,&benchmark,
            FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive(),
            kernels::CudaOutputsUnsupported,MeasureGdnDecode,
            kernels::CudaOutputsValidate,kernels::CudaHardware,0});
    }
    // A failed launch may already have updated some state tiles. Never retry
    // the recurrence; report the error just as for the original fused path.
    AssertInFastLLM(RunGdnDecode(&operation,selected<0?0:selected),
                   "GDN decode launch failed.");
}
} // namespace

static bool Qwen4CanRunGdnDecodeOutput(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta, const fastllm::Data &aLog,
        const fastllm::Data &dtBias, const fastllm::Data &normWeight,
        const fastllm::Data &gate, fastllm::Data &state,
        fastllm::Data &output, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput) {
    const fastllm::DataType actType = alpha.dataType;
    if ((actType != fastllm::DataType::FLOAT16 && actType != fastllm::DataType::BFLOAT16) ||
        !Qwen4CanRunGatedDeltaRule(qkv, alpha, beta, aLog, dtBias, state,
            output, keyHeads, valueHeads, 128, 128, actType) ||
        qkv.dims[0] <= 0 || qkv.dims[1] != 1 ||
        normWeight.dataDevice != fastllm::DataDevice::CUDA ||
        gate.dataDevice != fastllm::DataDevice::CUDA ||
        normWeight.cudaData == nullptr || gate.cudaData == nullptr ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        gate.dataType != actType ||
        normWeight.Count(0) != 128 || !(normEps > 0.0f) ||
        gate.Count(0) != (uint64_t)qkv.dims[0] * valueHeads * 128 ||
        output.Count(0) != gate.Count(0)) {
        return false;
    }
    const int device = FastllmCudaGetDevice();
    if (output.multiDeviceData ||
        (!output.dataDeviceIds.empty() && output.dataDeviceIds[0] != device)) {
        return false;
    }
    const fastllm::Data *inputs[] = {
        &qkv, &alpha, &beta, &aLog, &dtBias, &normWeight, &gate, &state};
    for (const fastllm::Data *data : inputs) {
        if (data->multiDeviceData ||
            (!data->dataDeviceIds.empty() && data->dataDeviceIds[0] != device) ||
            data->cudaData == output.cudaData) {
            return false;
        }
    }
    return true;
}

bool FastllmCudaQwen4GatedDeltaRuleDecodeOutput(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta, const fastllm::Data &aLog,
        const fastllm::Data &dtBias, const fastllm::Data &normWeight,
        const fastllm::Data &gate, fastllm::Data &state,
        fastllm::Data &output, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput) {
    if (!Qwen4CanRunGdnDecodeOutput(qkv,alpha,beta,aLog,dtBias,normWeight,gate,state,
            output,keyHeads,valueHeads,recurrentEps,normEps,tiledOutput)) return false;
    if (alpha.dataType == fastllm::DataType::BFLOAT16) {
        const float invHead = 1.f / std::sqrt(128.f);
        constexpr int cap = fastllm_strata_gdn::RequestsT<__nv_bfloat16>::CAPACITY;
        for (int first = 0; first < qkv.dims[0]; first += cap) {
            const int count = std::min(cap, qkv.dims[0] - first);
            fastllm_strata_gdn::RequestsT<__nv_bfloat16> tile{};
            for (int i = 0; i < count; ++i) {
                const int b = first + i;
                float *cur = (float*)state.cudaData + size_t(b) * valueHeads * 128 * 128;
                tile.items[i] = {(const float*)qkv.cudaData + size_t(b) * (2 * keyHeads + valueHeads) * 128,
                    (const __nv_bfloat16*)alpha.cudaData + size_t(b) * valueHeads,
                    (const __nv_bfloat16*)beta.cudaData + size_t(b) * valueHeads,
                    (const __nv_bfloat16*)gate.cudaData + size_t(b) * valueHeads * 128,
                    cur, cur, (__nv_bfloat16*)output.cudaData + size_t(b) * valueHeads * 128};
            }
            if (!TryTiledGdn(tile, count, (const float*)aLog.cudaData, (const float*)dtBias.cudaData,
                    (const float*)normWeight.cudaData, keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput)) {
                fastllm_strata_gdn::step_norm_kernel<2, false, fastllm_strata_gdn::RequestsT<__nv_bfloat16>><<<
                    dim3(valueHeads, count), dim3(128, 2), 0, cudaStreamPerThread>>>(
                    tile, (const float*)aLog.cudaData, (const float*)dtBias.cudaData, (const float*)normWeight.cudaData,
                    keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput);
            }
        }
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                               "Qwen4 fused BF16 GDN decode launch failed.");
        DeviceSync();
        return true;
    }
    GdnDecodeCase operation{{}, (const float*)aLog.cudaData,
        (const float*)dtBias.cudaData, (const float*)normWeight.cudaData,
        keyHeads, valueHeads, recurrentEps, normEps, tiledOutput};
    for (int i=0; i<qkv.dims[0]; ++i) {
        float *current=(float*)state.cudaData+size_t(i)*valueHeads*128*128;
        operation.requests.push_back({(const float*)qkv.cudaData+size_t(i)*(2*keyHeads+valueHeads)*128,
            (const half*)alpha.cudaData+size_t(i)*valueHeads,
            (const half*)beta.cudaData+size_t(i)*valueHeads,
            (const half*)gate.cudaData+size_t(i)*valueHeads*128,
            current,current,(half*)output.cudaData+size_t(i)*valueHeads*128});
    }
    SelectAndRunGdnDecode(operation);
    // A submitted state update must never be retried through the fallback.
    fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                           "Qwen4 fused GDN decode launch failed.");
    DeviceSync();
    return true;
}

bool FastllmCudaQwen4GatedDeltaRuleDecodeOutputBatch(
        const std::vector<FastllmCudaQwen4GdnDecodeRequest> &requests,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        const fastllm::Data &normWeight, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput) {
    using namespace fastllm;
    if (requests.empty()) return false;
    // Validate the entire batch before any recurrent state is updated.
    // Dense independent request states retain the original arithmetic and
    // are selected with blockIdx.y, so graph replay needs no pointer upload.
    std::vector<const Data *> reads{&aLog,&dtBias,&normWeight}, writes;
    auto dense = [](const Data &d) {
        if (d.dims.empty() || d.strides.size() != d.dims.size()) return false;
        uint64_t stride=1;
        for (int i=int(d.dims.size())-1;i>=0;--i) {
            if (d.dims[i]<=0 || (d.dims[i]>1 && uint64_t(d.strides[i])!=stride)) return false;
            stride*=d.dims[i];
        }
        return true;
    };
    for (const auto &r:requests) {
        if (!r.qkv || !r.alpha || !r.beta || !r.gate || !r.state || !r.output ||
            r.qkv->dims.empty() || r.qkv->dims[0]!=1 ||
            !Qwen4CanRunGdnDecodeOutput(*r.qkv,*r.alpha,*r.beta,aLog,dtBias,normWeight,
                *r.gate,*r.state,*r.output,keyHeads,valueHeads,recurrentEps,normEps,false)) return false;
        for (const Data *d:{r.qkv,r.alpha,r.beta,r.gate}) reads.push_back(d);
        writes.push_back(r.state); writes.push_back(r.output);
    }
    for (const Data *d:reads) if (!dense(*d)) return false;
    auto overlap=[](const Data &a,const Data &b) {
        uintptr_t x=reinterpret_cast<uintptr_t>(a.cudaData),y=reinterpret_cast<uintptr_t>(b.cudaData);
        return x<y+b.GetBytes() && y<x+a.GetBytes();
    };
    for (size_t i=0;i<writes.size();++i) {
        if (!dense(*writes[i])) return false;
        for (const Data *d:reads) if (overlap(*writes[i],*d)) return false;
        for (size_t j=0;j<i;++j) if (overlap(*writes[i],*writes[j])) return false;
    }
    const DataType actType = requests.front().alpha->dataType;
    for (const auto &r : requests) {
        if (r.alpha->dataType != actType) return false;
    }
    if (actType == BFLOAT16) {
        const float invHead = 1.f / std::sqrt(128.f);
        constexpr int cap = fastllm_strata_gdn::RequestsT<__nv_bfloat16>::CAPACITY;
        for (size_t first = 0; first < requests.size(); first += cap) {
            const int count = int(std::min<size_t>(cap, requests.size() - first));
            fastllm_strata_gdn::RequestsT<__nv_bfloat16> tile{};
            for (int i = 0; i < count; ++i) {
                const auto &r = requests[first + i];
                tile.items[i] = {(const float*)r.qkv->cudaData,
                    (const __nv_bfloat16*)r.alpha->cudaData, (const __nv_bfloat16*)r.beta->cudaData,
                    (const __nv_bfloat16*)r.gate->cudaData, (const float*)r.state->cudaData,
                    (float*)r.state->cudaData, (__nv_bfloat16*)r.output->cudaData};
            }
            if (!TryTiledGdn(tile, count, (const float*)aLog.cudaData, (const float*)dtBias.cudaData,
                    (const float*)normWeight.cudaData, keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput)) {
                fastllm_strata_gdn::step_norm_kernel<2, false, fastllm_strata_gdn::RequestsT<__nv_bfloat16>><<<
                    dim3(valueHeads, count), dim3(128, 2), 0, cudaStreamPerThread>>>(
                    tile, (const float*)aLog.cudaData, (const float*)dtBias.cudaData, (const float*)normWeight.cudaData,
                    keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput);
            }
        }
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                               "Qwen4 fused BF16 GDN decode batch launch failed.");
        DeviceSync();
        return true;
    }
    GdnDecodeCase operation{{}, (const float*)aLog.cudaData,
        (const float*)dtBias.cudaData, (const float*)normWeight.cudaData,
        keyHeads, valueHeads, recurrentEps, normEps, tiledOutput};
    for (const auto &r:requests) {
        operation.requests.push_back({(const float*)r.qkv->cudaData,
            (const half*)r.alpha->cudaData,(const half*)r.beta->cudaData,
            (const half*)r.gate->cudaData,(const float*)r.state->cudaData,
            (float*)r.state->cudaData,(half*)r.output->cudaData});
    }
    SelectAndRunGdnDecode(operation);
    DeviceSync();
    return true;
}

bool FastllmCudaQwen4TryGdnChunkOutput(const fastllm::Data &core, const fastllm::Data &gate,
        const fastllm::Data &weight, fastllm::Data &output, float eps) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    if (core.dims.size() != 4 || gate.dims.size() != 4 || core.dataType != FLOAT16 ||
        gate.dataType != FLOAT16 || weight.dataType != FLOAT32 || core.dims[3] != 128 ||
        gate.dims[3] != 128 || weight.Count(0) != 128 || gate.dims[0] != core.dims[0] ||
        gate.dims[1] > core.dims[2] || gate.dims[2] != core.dims[1] ||
        !Qwen4DenseCudaTensor(core, device) || !Qwen4DenseCudaTensor(gate, device) ||
        !Qwen4DenseCudaTensor(weight, device) || !(eps > 0.f)) return false;
    const uint64_t rows = gate.Count(0) / 128;
    if (rows > INT_MAX) return false;
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.ToDevice(CUDA, {device}, false);
    output.Resize(gate.dims);
    output.Allocate(false);
    Qwen4GdnChunkOutputGate<<<(rows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
        (const half *)core.cudaData, (const half *)gate.cudaData, (const float *)weight.cudaData,
        (half *)output.cudaData, gate.dims[1], core.dims[2], gate.dims[2], rows, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GdnOutputGateExact(
        const fastllm::Data &input,
        const fastllm::Data &normWeight,
        const fastllm::Data &gate,
        fastllm::Data &output, float eps,
        bool tiledOutput, int keyHeads, int valueHeads) {
    constexpr int CHANNELS = 128;
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        normWeight.dataDevice != fastllm::DataDevice::CUDA ||
        gate.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT32 ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        (gate.dataType != fastllm::DataType::FLOAT16 && gate.dataType != fastllm::DataType::BFLOAT16) ||
        output.dataType != gate.dataType ||
        input.cudaData == nullptr || normWeight.cudaData == nullptr ||
        gate.cudaData == nullptr || output.cudaData == nullptr ||
        input.multiDeviceData || normWeight.multiDeviceData ||
        gate.multiDeviceData || output.multiDeviceData ||
        input.dims.empty() || input.dims.back() != CHANNELS ||
        input.dims != gate.dims || input.dims != output.dims ||
        normWeight.Count(0) != CHANNELS || !(eps > 0.0f)) {
        return false;
    }
    const uint64_t count = input.Count(0);
    if (count == 0 || count % CHANNELS != 0 ||
        count / CHANNELS > (uint64_t)std::numeric_limits<int>::max()) {
        return false;
    }
    const int device = input.dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    const auto onDevice = [&](const fastllm::Data &data) {
        return data.dataDeviceIds.empty() ||
               data.dataDeviceIds[0] == device;
    };
    if (!onDevice(normWeight) || !onDevice(gate) || !onDevice(output)) {
        return false;
    }

    const int totalRows = (int)(count / CHANNELS);
    const bool validTiled = tiledOutput && keyHeads > 0 && valueHeads > 0 &&
        (valueHeads % keyHeads) == 0 && (totalRows % valueHeads) == 0;
    if (tiledOutput && !validTiled) return false;
    const bool aligned4W =
        ((uintptr_t(input.cudaData) | uintptr_t(normWeight.cudaData)) & 15u) == 0u &&
        ((uintptr_t(gate.cudaData) | uintptr_t(output.cudaData)) & 7u) == 0u;
    if (validTiled && !aligned4W) return false;
    if (gate.dataType == fastllm::DataType::BFLOAT16) {
        if (!aligned4W) return false;
        if (validTiled) {
            Qwen4GdnOutputGateExact4WKernel<true, false, __nv_bfloat16><<<
                (totalRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                (const float*)input.cudaData, (const float*)normWeight.cudaData,
                (const __nv_bfloat16*)gate.cudaData, (__nv_bfloat16*)output.cudaData,
                totalRows, eps, keyHeads, valueHeads);
        } else {
            Qwen4GdnOutputGateExact4WKernel<false, false, __nv_bfloat16><<<
                (totalRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                (const float*)input.cudaData, (const float*)normWeight.cudaData,
                (const __nv_bfloat16*)gate.cudaData, (__nv_bfloat16*)output.cudaData,
                totalRows, eps, keyHeads, valueHeads);
        }
        DeviceSync();
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    if (FastllmCudaRuntimeArch() >= 90) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cudaStreamPerThread;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        if (aligned4W) {
            cfg.gridDim = dim3((totalRows + 3) / 4);
            cfg.blockDim = dim3(128);
            if (validTiled) {
                launchedPdl = (cudaLaunchKernelEx(&cfg, Qwen4GdnOutputGateExact4WKernel<true, true>,
                    (const float*)input.cudaData, (const float*)normWeight.cudaData,
                    (const half*)gate.cudaData, (half*)output.cudaData,
                    totalRows, eps, keyHeads, valueHeads) == cudaSuccess);
            } else {
                launchedPdl = (cudaLaunchKernelEx(&cfg, Qwen4GdnOutputGateExact4WKernel<false, true>,
                    (const float*)input.cudaData, (const float*)normWeight.cudaData,
                    (const half*)gate.cudaData, (half*)output.cudaData,
                    totalRows, eps, keyHeads, valueHeads) == cudaSuccess);
            }
        } else {
            cfg.gridDim = dim3(totalRows);
            cfg.blockDim = dim3(32);
            launchedPdl = (cudaLaunchKernelEx(&cfg, Qwen4GdnOutputGateExactKernel<true>,
                (const float*)input.cudaData, (const float*)normWeight.cudaData,
                (const half*)gate.cudaData, (half*)output.cudaData, eps) == cudaSuccess);
        }
    }
#endif
    if (!launchedPdl) {
        if (aligned4W) {
            if (validTiled) {
                Qwen4GdnOutputGateExact4WKernel<true, false><<<
                    (totalRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                    (const float*)input.cudaData, (const float*)normWeight.cudaData,
                    (const half*)gate.cudaData, (half*)output.cudaData,
                    totalRows, eps, keyHeads, valueHeads);
            } else {
                Qwen4GdnOutputGateExact4WKernel<false, false><<<
                    (totalRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                    (const float*)input.cudaData, (const float*)normWeight.cudaData,
                    (const half*)gate.cudaData, (half*)output.cudaData,
                    totalRows, eps, keyHeads, valueHeads);
            }
        } else {
            Qwen4GdnOutputGateExactKernel<false><<<
                totalRows, 32, 0, cudaStreamPerThread>>>(
                (const float*)input.cudaData, (const float*)normWeight.cudaData,
                (const half*)gate.cudaData, (half*)output.cudaData, eps);
        }
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace {
struct Qwen4LinearCommitBatch {
    // A launch-argument tile, not a limit on layer or request count.
    static constexpr int CAPACITY = 32;
    FastllmCudaQwen4LinearUpdate layers[CAPACITY];
};
__global__ void Qwen4CommitLinearUpdatesKernel(Qwen4LinearCommitBatch batch, int committed, int mode) {
    const auto &p = batch.layers[blockIdx.y];
    const uint64_t begin = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (mode != 1) {
        if (p.batch == 1 && p.heads == int(gridDim.x) && committed > 0 && committed <= 8) {
            const int valueHead = blockIdx.x;
            __shared__ float shU[8][260];
            for (int token = 0; token < committed; ++token) {
                const float *u = p.updates + (uint64_t(token) * p.heads + valueHead) * 257;
                for (int t = threadIdx.x; t < 257; t += blockDim.x) {
                    shU[token][t] = u[t];
                }
            }
            __syncthreads();
            const uint64_t headBase = uint64_t(valueHead) * (128 * 32);
            const float4 * __restrict__ src = reinterpret_cast<const float4 *>(p.recurrentCheckpoint) + headBase;
            float4 * __restrict__ dst = reinterpret_cast<float4 *>(p.recurrentState) + headBase;
            const int valVec = threadIdx.x & 31;
            const int keyStart = threadIdx.x >> 5;
            const int valOff = 128 + valVec * 4;
#pragma unroll 4
            for (int key = keyStart; key < 128; key += 8) {
                const int idx = key * 32 + valVec;
                float4 state;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                    : "=f"(state.x), "=f"(state.y), "=f"(state.z), "=f"(state.w) : "l"(src + idx));
#else
                state = src[idx];
#endif
                for (int token = 0; token < committed; ++token) {
                    const float k = shU[token][key];
                    const float decay = shU[token][256];
                    const float4 uv = *reinterpret_cast<const float4 *>(&shU[token][valOff]);
                    // Preserve the verifier's rounded decay then rank-one update.
                    state.x = __fmul_rn(state.x, decay); state.x = fmaf(k, uv.x, state.x);
                    state.y = __fmul_rn(state.y, decay); state.y = fmaf(k, uv.y, state.y);
                    state.z = __fmul_rn(state.z, decay); state.z = fmaf(k, uv.z, state.z);
                    state.w = __fmul_rn(state.w, decay); state.w = fmaf(k, uv.w, state.w);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst + idx), "f"(state.x), "f"(state.y), "f"(state.z), "f"(state.w) : "memory");
#else
                dst[idx] = state;
#endif
            }
        } else {
            const uint64_t vectors = uint64_t(p.batch) * p.heads * 128 * 32;
            for (uint64_t i = begin; i < vectors; i += stride) {
                const int head = i / (128 * 32);
                const int request = head / p.heads, valueHead = head % p.heads;
                const int key = (i / 32) % 128, value = (i % 32) * 4;
                float4 state = reinterpret_cast<const float4 *>(p.recurrentCheckpoint)[i];
                for (int token = 0; token < committed; ++token) {
                    const float *u = p.updates + ((uint64_t(request) * p.rows + token) * p.heads + valueHead) * 257;
                    const float k = u[key], decay = u[256];
                    // Preserve rounded decay then rank-one update.
                    state.x = __fmul_rn(state.x, decay); state.x = fmaf(k, u[128 + value], state.x);
                    state.y = __fmul_rn(state.y, decay); state.y = fmaf(k, u[129 + value], state.y);
                    state.z = __fmul_rn(state.z, decay); state.z = fmaf(k, u[130 + value], state.z);
                    state.w = __fmul_rn(state.w, decay); state.w = fmaf(k, u[131 + value], state.w);
                }
                reinterpret_cast<float4 *>(p.recurrentState)[i] = state;
            }
        }
    }
    if (mode != 2) {
        const uint64_t conv = uint64_t(p.batch) * p.channels * p.kernel;
        for (uint64_t i = begin; i < conv; i += stride) {
            const int tap = i % p.kernel, channel = (i / p.kernel) % p.channels;
            const int request = i / (uint64_t(p.kernel) * p.channels);
            const int token = committed + tap - p.kernel;
            float value;
            if (token < 0) value = p.convCheckpoint[i + committed];
            else {
                const uint64_t source = (uint64_t(request) * p.rows + token) * p.channels + channel;
                if (p.inputType == int(fastllm::FLOAT32)) value = static_cast<const float *>(p.input)[source];
                else if (p.inputType == int(fastllm::FLOAT16)) value = Qwen4CudaToFloat(static_cast<const half *>(p.input)[source]);
                else value = Qwen4CudaToFloat(static_cast<const __nv_bfloat16 *>(p.input)[source]);
            }
            p.convState[i] = value;
        }
    }
}
}

bool FastllmCudaQwen4GatedDeltaRuleCaptureUpdates(
        const fastllm::Data &qkv, const fastllm::Data &alpha, const fastllm::Data &beta,
        const fastllm::Data &aLog, const fastllm::Data &dtBias, fastllm::Data &state,
        fastllm::Data &nextState, fastllm::Data &output, fastllm::Data &updates,
        int keyHeads, int valueHeads, float recurrentEps) {
    using namespace fastllm;
    if (!Qwen4CanRunGatedDeltaRule(qkv, alpha, beta, aLog, dtBias, state, output,
            keyHeads, valueHeads, 128, 128, FLOAT32) || !(recurrentEps > 0)) return false;
    const int device = FastllmCudaGetDevice(), rows = qkv.dims[1], batch = qkv.dims[0];
    for (const Data *d : {&qkv, &alpha, &beta, &aLog, &dtBias,
                         static_cast<const Data *>(&state), static_cast<const Data *>(&nextState),
                         static_cast<const Data *>(&output), static_cast<const Data *>(&updates)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    if (nextState.dataType != FLOAT32 || nextState.dims != state.dims ||
        nextState.cudaData == state.cudaData || updates.dataType != FLOAT32 ||
        updates.dims != std::vector<int>({batch, rows, valueHeads, 257}) ||
        output.dims != std::vector<int>({batch, rows, valueHeads * 128})) return false;
    const float inverseHead = 1.0f / std::sqrt(128.0f);
    auto launch = [&](auto *typedAlpha) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
        if (FastllmCudaRuntimeArch() >= 80) {
            bool pdlOk = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(batch * valueHeads * 8);
                cfg.blockDim = dim3(16, 8);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                pdlOk = (cudaLaunchKernelEx(&cfg, Qwen4GatedDeltaRuleSequenceRegKernel<T, true, true, 16, 8, true>,
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), static_cast<float *>(state.cudaData),
                    static_cast<float *>(nextState.cudaData), static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, rows, recurrentEps, inverseHead, false, static_cast<float *>(updates.cudaData)) == cudaSuccess);
            }
#endif
            if (!pdlOk) {
                Qwen4GatedDeltaRuleSequenceRegKernel<T, true, true, 16, 8, false><<<
                    batch * valueHeads * 8, dim3(16, 8), 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), static_cast<float *>(state.cudaData),
                    static_cast<float *>(nextState.cudaData), static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, rows, recurrentEps, inverseHead, false, static_cast<float *>(updates.cudaData));
            }
        } else {
            Qwen4GatedDeltaRuleSequenceValueTileKernel<T, true, false, true><<<
                batch * valueHeads * 4, 32, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(qkv.cudaData), typedAlpha,
                static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                static_cast<const float *>(dtBias.cudaData), static_cast<float *>(state.cudaData),
                static_cast<float *>(nextState.cudaData), static_cast<float *>(output.cudaData),
                keyHeads, valueHeads, rows, recurrentEps, inverseHead, false, {}, static_cast<float *>(updates.cudaData));
        }
    };
    if (alpha.dataType == FLOAT32) launch(static_cast<const float *>(alpha.cudaData));
    else if (alpha.dataType == FLOAT16) launch(static_cast<const half *>(alpha.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(alpha.cudaData));
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 recurrent update capture failed.");
    DeviceSync();
    return true;
}

bool FastllmCudaQwen4BatchGdnConv1DSequence(
        const fastllm::Data &qkv, const fastllm::Data &weight,
        const std::vector<FastllmCudaQwen4BatchGdnConvItem> &items,
        fastllm::Data &output, int kernel) {
    using namespace fastllm;
    const int count = int(items.size());
    if (count <= 0 || count > kQwen4BatchGdnMaxReqs || kernel != 4) return false;
    const int device = FastllmCudaGetDevice();
    if (!Qwen4DenseCudaTensor(qkv, device) || !Qwen4DenseCudaTensor(weight, device) ||
        !Qwen4DenseCudaTensor(output, device)) return false;
    if (qkv.dataType != FLOAT16 || weight.dataType != FLOAT32 || output.dataType != FLOAT32 ||
        qkv.dims.size() != 3 || qkv.dims[0] != 1 || output.dims != qkv.dims) return false;
    const int totalRows = qkv.dims[1];
    const int channels = qkv.dims[2];
    if (channels <= 0 || weight.Count(0) != uint64_t(channels) * 4) return false;

    Qwen4BatchConv1DSpec spec{};
    spec.count = count;
    int maxSeq = 0;
    for (int i = 0; i < count; ++i) {
        const auto &it = items[i];
        if (!it.convState || !Qwen4DenseCudaTensor(*it.convState, device) ||
            it.convState->dataType != FLOAT32 || it.convState->Count(0) != uint64_t(channels) * 4 ||
            it.seqLen <= 0 || it.startRow < 0 || it.startRow + it.seqLen > totalRows) return false;
        spec.states[i] = static_cast<float *>(it.convState->cudaData);
        if (it.convCapture) {
            if (!Qwen4DenseCudaTensor(*it.convCapture, device) || it.convCapture->dataType != FLOAT16 ||
                it.convCapture->dims != std::vector<int>({1, it.seqLen, channels})) return false;
            spec.captureOut[i] = static_cast<half *>(it.convCapture->cudaData);
        } else {
            spec.captureOut[i] = nullptr;
        }
        spec.startRow[i] = it.startRow;
        spec.seqLen[i] = it.seqLen;
        if (it.seqLen > maxSeq) maxSeq = it.seqLen;
    }
    if (maxSeq <= 8 && count <= 65535 && ((uintptr_t(weight.cudaData) & 15) == 0)) {
        bool allAligned = true;
        for (int i = 0; i < count; ++i) {
            if ((uintptr_t(spec.states[i]) & 15) != 0) { allAligned = false; break; }
        }
        if (allAligned) {
            const dim3 grid1((channels + 63) / 64, count);
            bool launchedPdl1 = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid1;
                cfg.blockDim = dim3(64);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                launchedPdl1 = (cudaLaunchKernelEx(&cfg, CausalDepthwiseConv1DPrefillBatchSingleTileKernel<true, Qwen4BatchConv1DSpecVal>,
                    static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
                    Qwen4BatchConv1DSpecVal{spec}, static_cast<float *>(output.cudaData), channels) == cudaSuccess);
            }
#endif
            if (!launchedPdl1) {
                CausalDepthwiseConv1DPrefillBatchSingleTileKernel<false, Qwen4BatchConv1DSpecVal><<<grid1, 64, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
                    Qwen4BatchConv1DSpecVal{spec}, static_cast<float *>(output.cudaData), channels);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }
    const int tiles = (maxSeq + 3) / 4;
    if (uint64_t(count) * tiles > 65535) return false;
    const dim3 grid((channels + 31) / 32, count * tiles);
    bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    if (FastllmCudaRuntimeArch() >= 90) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(32);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cudaStreamPerThread;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        launchedPdl = (cudaLaunchKernelEx(&cfg, CausalDepthwiseConv1DPrefillBatchKernel<4, true, Qwen4BatchConv1DSpecVal>,
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            Qwen4BatchConv1DSpecVal{spec}, static_cast<float *>(output.cudaData), channels, tiles) == cudaSuccess);
    }
#endif
    if (!launchedPdl) {
        CausalDepthwiseConv1DPrefillBatchKernel<4, false, Qwen4BatchConv1DSpecVal><<<grid, 32, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            Qwen4BatchConv1DSpecVal{spec}, static_cast<float *>(output.cudaData), channels, tiles);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4BatchGdnCaptureUpdates(
        const fastllm::Data &qkv, const fastllm::Data &alpha, const fastllm::Data &beta,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        const std::vector<FastllmCudaQwen4BatchGdnSeqItem> &items,
        fastllm::Data &output, int keyHeads, int valueHeads, float recurrentEps) {
    using namespace fastllm;
    const int count = int(items.size());
    if (count <= 0 || count > kQwen4BatchGdnMaxReqs || FastllmCudaRuntimeArch() < 80) return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *d : {&qkv, &alpha, &beta, &aLog, &dtBias, static_cast<const Data *>(&output)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    if (keyHeads <= 0 || valueHeads <= 0 || (valueHeads % keyHeads) != 0 ||
        qkv.dataType != FLOAT32 || aLog.dataType != FLOAT32 || dtBias.dataType != FLOAT32 ||
        output.dataType != FLOAT32 || alpha.dataType != beta.dataType ||
        (alpha.dataType != FLOAT32 && alpha.dataType != FLOAT16 && alpha.dataType != BFLOAT16)) return false;
    if (qkv.dims.size() != 3 || qkv.dims[0] != 1 || alpha.dims.size() != 3 || alpha.dims[0] != 1 ||
        beta.dims != alpha.dims || output.dims.size() != 3 || output.dims[0] != 1) return false;
    const int totalRows = qkv.dims[1];
    if (qkv.dims[2] != (2 * keyHeads + valueHeads) * 128 ||
        alpha.dims[1] != totalRows || alpha.dims[2] != valueHeads ||
        output.dims[1] != totalRows || output.dims[2] != valueHeads * 128 ||
        aLog.Count(0) != uint64_t(valueHeads) || dtBias.Count(0) != uint64_t(valueHeads)) return false;

    Qwen4BatchGdnSeqSpec spec{};
    spec.count = count;
    for (int i = 0; i < count; ++i) {
        const auto &it = items[i];
        if (!it.state || !it.updates ||
            !Qwen4DenseCudaTensor(*it.state, device) ||
            !Qwen4DenseCudaTensor(*it.updates, device) ||
            it.state->dataType != FLOAT32 || it.updates->dataType != FLOAT32 ||
            it.state->dims != std::vector<int>({1, valueHeads, 128, 128}) ||
            it.updates->dims != std::vector<int>({1, it.seqLen, valueHeads, 257}) ||
            it.seqLen <= 0 || it.startRow < 0 || it.startRow + it.seqLen > totalRows) return false;
        float *nextPtr = nullptr;
        if (it.nextState) {
            if (!Qwen4DenseCudaTensor(*it.nextState, device) || it.nextState->dataType != FLOAT32 ||
                it.nextState->dims != std::vector<int>({1, valueHeads, 128, 128})) return false;
            nextPtr = static_cast<float *>(it.nextState->cudaData);
        }
        const float *pendPtr = nullptr;
        int pendCount = 0;
        if (it.pendingCommitted > 0) {
            if (!it.pendingUpdates || !Qwen4DenseCudaTensor(*it.pendingUpdates, device) ||
                it.pendingUpdates->dataType != FLOAT32 || it.pendingUpdates->dims.size() != 4 ||
                it.pendingUpdates->dims[0] != 1 || it.pendingUpdates->dims[1] < it.pendingCommitted ||
                it.pendingUpdates->dims[2] != valueHeads || it.pendingUpdates->dims[3] != 257 ||
                it.pendingUpdates->cudaData == it.updates->cudaData) return false;
            pendPtr = static_cast<const float *>(it.pendingUpdates->cudaData);
            pendCount = it.pendingCommitted;
        }
        spec.states[i] = static_cast<float *>(it.state->cudaData);
        spec.nextStates[i] = nextPtr;
        spec.updates[i] = static_cast<float *>(it.updates->cudaData);
        spec.pendingUpdates[i] = pendPtr;
        spec.pendingCommitted[i] = pendCount;
        if (it.alphaCapture) {
            if (!Qwen4DenseCudaTensor(*it.alphaCapture, device) ||
                it.alphaCapture->dataType != alpha.dataType ||
                it.alphaCapture->dims != std::vector<int>({1, it.seqLen, valueHeads})) return false;
            spec.alphaCap[i] = it.alphaCapture->cudaData;
        }
        if (it.betaCapture) {
            if (!Qwen4DenseCudaTensor(*it.betaCapture, device) ||
                it.betaCapture->dataType != beta.dataType ||
                it.betaCapture->dims != std::vector<int>({1, it.seqLen, valueHeads})) return false;
            spec.betaCap[i] = it.betaCapture->cudaData;
        }
        spec.startRow[i] = it.startRow;
        spec.seqLen[i] = it.seqLen;
    }

    const float inverseHead = 1.0f / std::sqrt(128.0f);
    auto launch = [&](auto *typedAlpha) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
        auto runV = [&](auto vtTag) {
            constexpr int VT = decltype(vtTag)::value;
            constexpr int KG = 128 / VT;
            const dim3 grid(valueHeads * (128 / VT), count);
            bool pdlOk = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(VT, KG);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                pdlOk = (cudaLaunchKernelEx(&cfg, Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, true, Qwen4BatchGdnSeqSpecVal>,
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), Qwen4BatchGdnSeqSpecVal{spec}, static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, recurrentEps, inverseHead,
                    static_cast<const half *>(nullptr), static_cast<const float *>(nullptr),
                    static_cast<half *>(nullptr), 0.0f, false, static_cast<int *>(nullptr)) == cudaSuccess);
            }
#endif
            if (!pdlOk) {
                Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, false, Qwen4BatchGdnSeqSpecVal><<<grid, dim3(VT, KG), 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), Qwen4BatchGdnSeqSpecVal{spec}, static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, recurrentEps, inverseHead);
            }
        };
        runV(std::integral_constant<int, 32>{});
    };
    if (alpha.dataType == FLOAT32) launch(static_cast<const float *>(alpha.cudaData));
    else if (alpha.dataType == FLOAT16) launch(static_cast<const half *>(alpha.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(alpha.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4PrepareLinearUpdates(
        const std::vector<FastllmCudaQwen4LinearCommitItem> &items, int committedInputs,
        std::vector<FastllmCudaQwen4LinearUpdate> &prepared) {
    using namespace fastllm;
    if (items.empty() || committedInputs <= 0) return false;
    const int device = FastllmCudaGetDevice();
    // Validate all sources before submitting any state mutation.
    for (const auto &p : items) {
        for (const Data *d : {p.convInput, p.convCheckpoint, p.recurrentCheckpoint, p.updates,
                static_cast<const Data *>(p.convState), static_cast<const Data *>(p.recurrentState)})
            if (!d || !Qwen4DenseCudaTensor(*d, device)) return false;
        const auto &s = *p.recurrentState, &c = *p.convState, &u = *p.updates, &input = *p.convInput;
        if (s.dataType != FLOAT32 || s.dims.size() != 4 || s.dims[2] != 128 || s.dims[3] != 128 ||
            p.recurrentCheckpoint->dataType != FLOAT32 || p.recurrentCheckpoint->dims != s.dims ||
            c.dataType != FLOAT32 || c.dims.size() != 3 || c.dims[0] != s.dims[0] ||
            p.convCheckpoint->dataType != FLOAT32 || p.convCheckpoint->dims != c.dims ||
            p.convCheckpoint->cudaData == c.cudaData || u.dataType != FLOAT32 ||
            u.dims.size() != 4 || u.dims[0] != s.dims[0] || u.dims[1] < committedInputs ||
            u.dims[2] != s.dims[1] || u.dims[3] != 257 ||
            !Qwen4CudaActivationType(input.dataType) ||
            input.dims != std::vector<int>({s.dims[0], u.dims[1], c.dims[1]}) ||
            ((uintptr_t(s.cudaData) | uintptr_t(p.recurrentCheckpoint->cudaData)) & 15)) return false;
    }
    prepared.clear(); prepared.reserve(items.size());
    for (const auto &p : items) {
        const auto &c = *p.convState, &s = *p.recurrentState;
        prepared.push_back({p.convInput->cudaData,
            static_cast<const float *>(p.convCheckpoint->cudaData),
            static_cast<const float *>(p.recurrentCheckpoint->cudaData),
            static_cast<const float *>(p.updates->cudaData), static_cast<float *>(c.cudaData),
            static_cast<float *>(s.cudaData), s.dims[0], s.dims[1], c.dims[1],
            p.updates->dims[1], c.dims[2], int(p.convInput->dataType)});
    }
    return true;
}

void FastllmCudaQwen4LaunchLinearUpdates(
        const std::vector<FastllmCudaQwen4LinearUpdate> &prepared, int committedInputs, void *stream, int mode) {
    int blocksX = (mode == 1) ? 4 : 32;
    if (mode != 1 && !prepared.empty() && prepared[0].batch == 1 &&
        prepared[0].heads > 0 && prepared[0].heads <= 32) {
        bool uniformHeads = true;
        for (size_t i = 1; i < prepared.size(); ++i) {
            if (prepared[i].batch != 1 || prepared[i].heads != prepared[0].heads) {
                uniformHeads = false;
                break;
            }
        }
        if (uniformHeads) blocksX = prepared[0].heads;
    }
    for (size_t begin = 0; begin < prepared.size(); begin += Qwen4LinearCommitBatch::CAPACITY) {
        Qwen4LinearCommitBatch batch{};
        const int count = int(std::min(size_t(Qwen4LinearCommitBatch::CAPACITY), prepared.size() - begin));
        std::copy_n(prepared.data() + begin, count, batch.layers);
        Qwen4CommitLinearUpdatesKernel<<<dim3(blocksX, count), 256, 0,
            stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread>>>(batch, committedInputs, mode);
        if (cudaGetLastError() != cudaSuccess)
            fastllm::AssertInFastLLM(false, "Qwen4 recurrent update commit failed.");
    }
}

bool FastllmCudaQwen4CommitLinearUpdates(
        const std::vector<FastllmCudaQwen4LinearCommitItem> &items, int committedInputs) {
    std::vector<FastllmCudaQwen4LinearUpdate> prepared;
    if (!FastllmCudaQwen4PrepareLinearUpdates(items, committedInputs, prepared)) return false;
    FastllmCudaQwen4LaunchLinearUpdates(prepared, committedInputs, nullptr);
    return true;
}

bool FastllmCudaQwen4ReplayLinearAttentionBatch(
        const std::vector<FastllmCudaQwen4LinearReplayItem> &items,
        fastllm::Data &pointerWorkspace,
        std::vector<uint8_t> &pointerCache,
        int sequence, int convKernel, bool silu,
        int keyHeads, int valueHeads, int keyDim, int valueDim,
        float recurrentEps, bool batchRecurrent, bool synchronize) {
    if (items.empty() || sequence <= 0 || convKernel <= 0 ||
        keyHeads <= 0 || valueHeads <= 0 ||
        valueHeads % keyHeads != 0 ||
        keyDim != 128 || valueDim != 128) {
        return false;
    }
    const int qkvChannels =
        2 * keyHeads * keyDim + valueHeads * valueDim;
    const fastllm::Data *firstInput = items.front().convInput;
    if (firstInput == nullptr ||
        firstInput->dataDevice != fastllm::DataDevice::CUDA ||
        firstInput->cudaData == nullptr ||
        !Qwen4CudaActivationType(firstInput->dataType)) {
        return false;
    }
    const int device = firstInput->dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : firstInput->dataDeviceIds[0];
    const fastllm::DataType inputType = firstInput->dataType;
    fastllm::DataType gateType = fastllm::DataType::FLOAT32;
    bool gateTypeReady = false;
    auto onDevice = [&](const fastllm::Data *data) {
        return data != nullptr &&
            data->dataDevice == fastllm::DataDevice::CUDA &&
            data->cudaData != nullptr &&
            (data->dataDeviceIds.empty() ||
             data->dataDeviceIds[0] == device);
    };

    const size_t pointerBytes =
        items.size() * sizeof(Qwen4LinearReplayPointers);
    bool pointerCacheMatches = pointerCache.size() == pointerBytes;
    auto makeReplayPointers = [](
            const FastllmCudaQwen4LinearReplayItem &item) {
        return Qwen4LinearReplayPointers {
            item.convInput->cudaData,
            (const float*)item.convWeight->cudaData,
            (const float*)item.convCheckpoint->cudaData,
            (float*)item.convState->cudaData,
            (float*)item.convolved->cudaData,
            item.alpha->cudaData,
            item.beta->cudaData,
            (const float*)item.aLog->cudaData,
            (const float*)item.dtBias->cudaData,
            (const float*)item.recurrentCheckpoint->cudaData,
            (float*)item.recurrentState->cudaData,
            (float*)item.coreOutput->cudaData
        };
    };
    auto hasExactDims3 = [](const fastllm::Data *data,
                            int dim0, int dim1, int dim2) {
        return data->dims.size() == 3 &&
            data->dims[0] == dim0 && data->dims[1] == dim1 &&
            data->dims[2] == dim2;
    };
    auto hasExactDims4 = [](const fastllm::Data *data,
                            int dim0, int dim1, int dim2, int dim3) {
        return data->dims.size() == 4 &&
            data->dims[0] == dim0 && data->dims[1] == dim1 &&
            data->dims[2] == dim2 && data->dims[3] == dim3;
    };
    size_t pointerOffset = 0;
    for (const auto &item : items) {
        if (!onDevice(item.convInput) || !onDevice(item.convWeight) ||
            !onDevice(item.convCheckpoint) ||
            !onDevice(item.convState) || !onDevice(item.convolved) ||
            !onDevice(item.alpha) || !onDevice(item.beta) ||
            !onDevice(item.aLog) || !onDevice(item.dtBias) ||
            !onDevice(item.recurrentCheckpoint) ||
            !onDevice(item.recurrentState) ||
            !onDevice(item.coreOutput) ||
            item.convInput->dataType != inputType ||
            item.convInput->dims.size() != 3 ||
            item.convInput->dims[0] != 1 ||
            item.convInput->dims[1] < sequence ||
            item.convInput->dims[2] != qkvChannels ||
            item.convWeight->dataType != fastllm::DataType::FLOAT32 ||
            item.convWeight->Count(0) !=
                (uint64_t)qkvChannels * convKernel ||
            item.convCheckpoint->dataType !=
                fastllm::DataType::FLOAT32 ||
            !hasExactDims3(
                item.convCheckpoint, 1, qkvChannels, convKernel) ||
            item.convState->dataType != fastllm::DataType::FLOAT32 ||
            !hasExactDims3(
                item.convState, 1, qkvChannels, convKernel) ||
            item.convolved->dataType != fastllm::DataType::FLOAT32 ||
            !hasExactDims3(
                item.convolved, 1, sequence, qkvChannels) ||
            !Qwen4CudaActivationType(item.alpha->dataType) ||
            item.beta->dataType != item.alpha->dataType ||
            item.alpha->Count(0) <
                (uint64_t)sequence * valueHeads ||
            item.beta->Count(0) <
                (uint64_t)sequence * valueHeads ||
            item.aLog->dataType != fastllm::DataType::FLOAT32 ||
            item.dtBias->dataType != fastllm::DataType::FLOAT32 ||
            item.aLog->Count(0) != (uint64_t)valueHeads ||
            item.dtBias->Count(0) != (uint64_t)valueHeads ||
            item.recurrentState->dataType !=
                fastllm::DataType::FLOAT32 ||
            item.recurrentCheckpoint->dataType !=
                fastllm::DataType::FLOAT32 ||
            !hasExactDims4(
                item.recurrentCheckpoint, 1, valueHeads,
                keyDim, valueDim) ||
            !hasExactDims4(
                item.recurrentState, 1, valueHeads,
                keyDim, valueDim) ||
            item.coreOutput->dataType !=
                fastllm::DataType::FLOAT32 ||
            !hasExactDims3(
                item.coreOutput, 1, sequence,
                valueHeads * valueDim)) {
            return false;
        }
        if (!gateTypeReady) {
            gateType = item.alpha->dataType;
            gateTypeReady = true;
        } else if (gateType != item.alpha->dataType) {
            return false;
        }
        if (pointerCacheMatches) {
            const Qwen4LinearReplayPointers current =
                makeReplayPointers(item);
            pointerCacheMatches = std::memcmp(
                pointerCache.data() + pointerOffset, &current,
                sizeof(current)) == 0;
        }
        pointerOffset += sizeof(Qwen4LinearReplayPointers);
    }

    FastllmCudaSetDevice(device);
    const bool workspaceCompatible =
        pointerWorkspace.dataType == fastllm::DataType::INT8 &&
        pointerWorkspace.dataDevice == fastllm::DataDevice::CUDA &&
        pointerWorkspace.cudaData != nullptr &&
        pointerWorkspace.Count(0) == pointerBytes &&
        !pointerWorkspace.dataDeviceIds.empty() &&
        pointerWorkspace.dataDeviceIds[0] == device;
    if (!workspaceCompatible) {
        pointerWorkspace.dataType = fastllm::DataType::INT8;
        pointerWorkspace.UpdateUnitSize();
        pointerWorkspace.Resize({(int)pointerBytes});
        pointerWorkspace.ToDevice(
            fastllm::DataDevice::CUDA, std::vector<int>({device}));
        pointerWorkspace.Allocate(false);
    }
    if (pointerWorkspace.cudaData == nullptr) {
        return false;
    }
    const bool pointersChanged =
        !workspaceCompatible || !pointerCacheMatches;
    if (pointersChanged) {
        pointerCache.resize(pointerBytes);
        for (size_t i = 0; i < items.size(); i++) {
            const Qwen4LinearReplayPointers current =
                makeReplayPointers(items[i]);
            std::memcpy(
                pointerCache.data() +
                    i * sizeof(Qwen4LinearReplayPointers),
                &current, sizeof(current));
        }
        if (cudaMemcpy(
                pointerWorkspace.cudaData, pointerCache.data(), pointerBytes,
                cudaMemcpyHostToDevice) != cudaSuccess) {
            pointerCache.clear();
            return false;
        }
    }
    const Qwen4LinearReplayPointers *devicePointers =
        (const Qwen4LinearReplayPointers*)pointerWorkspace.cudaData;
    constexpr int threads = 256;
    const int convVectors = qkvChannels * convKernel / 4;
    const int recurrentVectors = valueHeads * keyDim * valueDim / 4;
    bool restoreRecurrent = false;
    for (const auto &item : items) {
        restoreRecurrent = restoreRecurrent ||
            item.recurrentCheckpoint->cudaData !=
                item.recurrentState->cudaData;
    }
    const int vectorsPerLayer = convVectors +
        (restoreRecurrent ? recurrentVectors : 0);
    const uint64_t restoreVectors =
        (uint64_t)items.size() * vectorsPerLayer;
    const int restoreBlocks = std::min<uint64_t>(
        65535, (restoreVectors + threads - 1) / threads);
    Qwen4LinearReplayRestoreKernel<<<
        restoreBlocks, threads, 0, cudaStreamPerThread>>>(
        devicePointers, restoreVectors, vectorsPerLayer, convVectors);
    const uint64_t convCount =
        (uint64_t)items.size() * sequence * qkvChannels;
    const int convBlocks = std::min<uint64_t>(
        65535, (convCount + threads - 1) / threads);
    const int stateCount = (int)items.size() * qkvChannels;
    const int stateBlocks = (stateCount + threads - 1) / threads;
    if (inputType == fastllm::DataType::FLOAT32) {
        Qwen4LinearReplayConvOutputKernel<float><<<
            convBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, convCount, sequence, qkvChannels,
            convKernel, silu);
        Qwen4LinearReplayConvStateKernel<float><<<
            stateBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, stateCount, sequence, qkvChannels,
            convKernel);
    } else if (inputType == fastllm::DataType::FLOAT16) {
        Qwen4LinearReplayConvOutputKernel<half><<<
            convBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, convCount, sequence, qkvChannels,
            convKernel, silu);
        Qwen4LinearReplayConvStateKernel<half><<<
            stateBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, stateCount, sequence, qkvChannels,
            convKernel);
    } else {
        Qwen4LinearReplayConvOutputKernel<__nv_bfloat16><<<
            convBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, convCount, sequence, qkvChannels,
            convKernel, silu);
        Qwen4LinearReplayConvStateKernel<__nv_bfloat16><<<
            stateBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, stateCount, sequence, qkvChannels,
            convKernel);
    }

    if (!batchRecurrent) {
        // Preserve the sequence kernel's reduction order on pipeline stages.
        if (sequence > 1 && sequence <= 4 &&
            items.size() <= Qwen4LinearReplaySequenceBatch::MAX_LAYERS) {
            if (gateType == fastllm::DataType::FLOAT32) {
                Qwen4LaunchLinearReplaySequence<float>(items,
                    keyHeads, valueHeads, sequence, recurrentEps);
            } else if (gateType == fastllm::DataType::FLOAT16) {
                Qwen4LaunchLinearReplaySequence<half>(items,
                    keyHeads, valueHeads, sequence, recurrentEps);
            } else {
                Qwen4LaunchLinearReplaySequence<__nv_bfloat16>(items,
                    keyHeads, valueHeads, sequence, recurrentEps);
            }
        } else {
            // Keep the established per-layer recurrence arithmetic for placement
            // paths that previously replayed through GatedDeltaRuleSequence.
            // Batched restore/convolution still remove their copies and slicing.
            for (const auto &item : items) {
                fastllm::Data alpha, beta;
                alpha.FakeFrom(*item.alpha, 0);
                beta.FakeFrom(*item.beta, 0);
                alpha.Resize({1, sequence, valueHeads});
                beta.Resize({1, sequence, valueHeads});
                if (!FastllmCudaQwen4GatedDeltaRuleDecode(
                        *item.convolved, alpha, beta, *item.aLog, *item.dtBias,
                        *item.recurrentState, *item.coreOutput, keyHeads, valueHeads,
                        keyDim, valueDim, recurrentEps, nullptr)) return false;
            }
        }
        if (synchronize) ForceDeviceSync();
        return cudaGetLastError() == cudaSuccess;
    }
    const int recurrentBlocks = (int)items.size() * valueHeads;
    const float inverseHead = 1.0f / std::sqrt((float)keyDim);
    if (gateType == fastllm::DataType::FLOAT32) {
        Qwen4LinearReplayGatedDeltaStateKernel<float><<<
            recurrentBlocks, 128, 0, cudaStreamPerThread>>>(
            devicePointers, valueHeads, keyHeads, sequence,
            recurrentEps, inverseHead);
    } else if (gateType == fastllm::DataType::FLOAT16) {
        Qwen4LinearReplayGatedDeltaStateKernel<half><<<
            recurrentBlocks, 128, 0, cudaStreamPerThread>>>(
            devicePointers, valueHeads, keyHeads, sequence,
            recurrentEps, inverseHead);
    } else {
        Qwen4LinearReplayGatedDeltaStateKernel<__nv_bfloat16><<<
            recurrentBlocks, 128, 0, cudaStreamPerThread>>>(
            devicePointers, valueHeads, keyHeads, sequence,
            recurrentEps, inverseHead);
    }
    // The model executor may dispatch the following layer on another host
    // thread (and therefore another per-thread CUDA stream).  Complete this
    // rejected-prefix transition before publishing the restored caches.
    if (synchronize) ForceDeviceSync();
    return cudaGetLastError() == cudaSuccess;
}


namespace {

// Fused CausalDepthwiseConv1D(kernel=4, silu=true) + GdnPostConvExactHalf128.
// Preserves exact FP16 SiluHalfRZ + FP32 RMSNorm + FP16 half2 rounding boundaries
// while eliminating the 67 MB intermediate convolved QKV buffer write + read per layer.
// Grid: dim3(keyHeads, batch * chunks), Block: 128 threads (4 warps x 16 tokens = 64 tokens/CTA).
template <bool WRITE_DEAD_OUTPUTS, bool INITIALIZE_STATE>
__global__ __launch_bounds__(128)
void FastllmQwen35GdnConvPostConvExactHalf128Kernel(
        const half * __restrict__ qkvInput,
        const float * __restrict__ convWeight,
        float * __restrict__ convState,
        const float * __restrict__ normWeight,
        const half * __restrict__ gInput,
        const half * __restrict__ betaInput,
        half * __restrict__ qOutput,
        half * __restrict__ kOutput,
        half * __restrict__ vOutput,
        half * __restrict__ gOutput,
        half * __restrict__ betaOutput,
        half * __restrict__ kBetaOutput,
        half * __restrict__ vBetaOutput,
        int seqLen, int paddedSeqLen, int chunks,
        int keyHeads, int valueHeads, float eps, half qScale) {
    constexpr int CHANNELS = 128;
    constexpr int WARP_TOKENS = 16;

    const int head = blockIdx.x;
    const int batchIndex = blockIdx.y / chunks;
    const int chunkIdx = blockIdx.y - batchIndex * chunks;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int begin = chunkIdx * 64 + warp * WARP_TOKENS;
    const int headGroup = valueHeads / keyHeads;

    const int totalChannels = (keyHeads * 2 + valueHeads) * CHANNELS;
    const size_t inputStride = static_cast<size_t>(totalChannels);
    const half *qkvBatch = qkvInput + static_cast<size_t>(batchIndex) * seqLen * inputStride;
    float *stateBatch = convState + static_cast<size_t>(batchIndex) * totalChannels * 4;
    const float4 *convW4 = reinterpret_cast<const float4 *>(convWeight);

    const int validEnd = max(0, min(WARP_TOKENS, seqLen - begin));

    auto loadTok4 = [&](int tok, int chHead) -> float4 {
        const half2 *row2 = reinterpret_cast<const half2 *>(
            qkvBatch + static_cast<size_t>(tok) * inputStride + chHead);
        const float2 lo = __half22float2(row2[lane]);
        const float2 hi = __half22float2(row2[lane + 32]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    };
    auto loadHist4 = [&](int tap, int c0, int c1, int c2, int c3) -> float4 {
        if constexpr (INITIALIZE_STATE) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            return make_float4(
                stateBatch[static_cast<size_t>(c0) * 4 + tap],
                stateBatch[static_cast<size_t>(c1) * 4 + tap],
                stateBatch[static_cast<size_t>(c2) * 4 + tap],
                stateBatch[static_cast<size_t>(c3) * 4 + tap]);
        }
    };
    auto updateState4 = [&](int chHead, int c0, int c1, int c2, int c3) {
        const int take = min(seqLen, 4);
        float4 nh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) nh[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < take; ++i) {
            nh[4 - take + i] = loadTok4(seqLen - take + i, chHead);
        }
        if (take < 4) {
            for (int i = 0; i < 4 - take; ++i) {
                nh[i] = loadHist4(i + take, c0, c1, c2, c3);
            }
        }
        float *h0 = stateBatch + static_cast<size_t>(c0) * 4;
        float *h1 = stateBatch + static_cast<size_t>(c1) * 4;
        float *h2 = stateBatch + static_cast<size_t>(c2) * 4;
        float *h3 = stateBatch + static_cast<size_t>(c3) * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            h0[i] = nh[i].x;
            h1[i] = nh[i].y;
            h2[i] = nh[i].z;
            h3[i] = nh[i].w;
        }
    };

    // ==================== LOOP 1: Q & K Conv + RMSNorm + q/k/kBeta/g ====================
    if (validEnd > 0) {
        const int qChHead = head * CHANNELS;
        const int kChHead = (keyHeads + head) * CHANNELS;
        const int qc0 = qChHead + lane * 2, qc1 = qc0 + 1;
        const int qc2 = qChHead + (lane + 32) * 2, qc3 = qc2 + 1;
        const int kc0 = kChHead + lane * 2, kc1 = kc0 + 1;
        const int kc2 = kChHead + (lane + 32) * 2, kc3 = kc2 + 1;

        const float4 qw0 = convW4[qc0], qw1 = convW4[qc1], qw2 = convW4[qc2], qw3 = convW4[qc3];
        const float4 kw0 = convW4[kc0], kw1 = convW4[kc1], kw2 = convW4[kc2], kw3 = convW4[kc3];

        float4 qA = (begin < 3) ? loadHist4(begin + 1, qc0, qc1, qc2, qc3) : loadTok4(begin - 3, qChHead);
        float4 qB = (begin < 2) ? loadHist4(begin + 2, qc0, qc1, qc2, qc3) : loadTok4(begin - 2, qChHead);
        float4 qC = (begin < 1) ? loadHist4(begin + 3, qc0, qc1, qc2, qc3) : loadTok4(begin - 1, qChHead);
        float4 kA = (begin < 3) ? loadHist4(begin + 1, kc0, kc1, kc2, kc3) : loadTok4(begin - 3, kChHead);
        float4 kB = (begin < 2) ? loadHist4(begin + 2, kc0, kc1, kc2, kc3) : loadTok4(begin - 2, kChHead);
        float4 kC = (begin < 1) ? loadHist4(begin + 3, kc0, kc1, kc2, kc3) : loadTok4(begin - 1, kChHead);

        if (begin == 0) {
            updateState4(qChHead, qc0, qc1, qc2, qc3);
            updateState4(kChHead, kc0, kc1, kc2, kc3);
        }

        const float w0 = __ldg(normWeight + lane * 2);
        const float w1 = __ldg(normWeight + lane * 2 + 1);
        const float w2 = __ldg(normWeight + (lane + 32) * 2);
        const float w3 = __ldg(normWeight + (lane + 32) * 2 + 1);
        const half2 qScale2 = __halves2half2(qScale, qScale);

        for (int offset = 0; offset < validEnd; ++offset) {
            const int token = begin + offset;
            const int row = batchIndex * seqLen + token;

            const float4 qD = loadTok4(token, qChHead);
            const float qv0 = fmaf(qD.x, qw0.w, fmaf(qC.x, qw0.z, fmaf(qB.x, qw0.y, qA.x * qw0.x)));
            const float qv1 = fmaf(qD.y, qw1.w, fmaf(qC.y, qw1.z, fmaf(qB.y, qw1.y, qA.y * qw1.x)));
            const float qv2 = fmaf(qD.z, qw2.w, fmaf(qC.z, qw2.z, fmaf(qB.z, qw2.y, qA.z * qw2.x)));
            const float qv3 = fmaf(qD.w, qw3.w, fmaf(qC.w, qw3.z, fmaf(qB.w, qw3.y, qA.w * qw3.x)));
            qA = qB; qB = qC; qC = qD;

            const float4 kD = loadTok4(token, kChHead);
            const float kv0 = fmaf(kD.x, kw0.w, fmaf(kC.x, kw0.z, fmaf(kB.x, kw0.y, kA.x * kw0.x)));
            const float kv1 = fmaf(kD.y, kw1.w, fmaf(kC.y, kw1.z, fmaf(kB.y, kw1.y, kA.y * kw1.x)));
            const float kv2 = fmaf(kD.z, kw2.w, fmaf(kC.z, kw2.z, fmaf(kB.z, kw2.y, kA.z * kw2.x)));
            const float kv3 = fmaf(kD.w, kw3.w, fmaf(kC.w, kw3.z, fmaf(kB.w, kw3.y, kA.w * kw3.x)));
            kA = kB; kB = kC; kC = kD;

            // Preserve exact FP16 SiluHalfRZ rounding boundary before RMSNorm.
            const float2 qValue0 = make_float2(
                __half2float(fastllm::cuda_conv::SiluHalfRZ(qv0)),
                __half2float(fastllm::cuda_conv::SiluHalfRZ(qv1)));
            const float2 qValue1 = make_float2(
                __half2float(fastllm::cuda_conv::SiluHalfRZ(qv2)),
                __half2float(fastllm::cuda_conv::SiluHalfRZ(qv3)));
            const float2 kValue0 = make_float2(
                __half2float(fastllm::cuda_conv::SiluHalfRZ(kv0)),
                __half2float(fastllm::cuda_conv::SiluHalfRZ(kv1)));
            const float2 kValue1 = make_float2(
                __half2float(fastllm::cuda_conv::SiluHalfRZ(kv2)),
                __half2float(fastllm::cuda_conv::SiluHalfRZ(kv3)));

            float qSum0 = qValue0.x * qValue0.x + qValue0.y * qValue0.y;
            float qSum1 = qValue1.x * qValue1.x + qValue1.y * qValue1.y;
            float kSum0 = kValue0.x * kValue0.x + kValue0.y * kValue0.y;
            float kSum1 = kValue1.x * kValue1.x + kValue1.y * kValue1.y;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) {
                qSum0 += __shfl_down_sync(0xffffffffu, qSum0, sh);
                qSum1 += __shfl_down_sync(0xffffffffu, qSum1, sh);
                kSum0 += __shfl_down_sync(0xffffffffu, kSum0, sh);
                kSum1 += __shfl_down_sync(0xffffffffu, kSum1, sh);
            }
            float qNormScale = 0.0f;
            float kNormScale = 0.0f;
            if (lane == 0) {
                qNormScale = rsqrtf((qSum0 + qSum1) / CHANNELS + eps);
                kNormScale = rsqrtf((kSum0 + kSum1) / CHANNELS + eps);
            }
            qNormScale = __shfl_sync(0xffffffffu, qNormScale, 0);
            kNormScale = __shfl_sync(0xffffffffu, kNormScale, 0);

            const half2 qNormHalf0 = __float22half2_rn(make_float2(
                qValue0.x * qNormScale * w0, qValue0.y * qNormScale * w1));
            const half2 qNormHalf1 = __float22half2_rn(make_float2(
                qValue1.x * qNormScale * w2, qValue1.y * qNormScale * w3));
            const half2 kNormHalf0 = __float22half2_rn(make_float2(
                kValue0.x * kNormScale * w0, kValue0.y * kNormScale * w1));
            const half2 kNormHalf1 = __float22half2_rn(make_float2(
                kValue1.x * kNormScale * w2, kValue1.y * kNormScale * w3));
            const half2 qScaled0 = __hmul2(qNormHalf0, qScale2);
            const half2 qScaled1 = __hmul2(qNormHalf1, qScale2);

            for (int group = 0; group < headGroup; ++group) {
                const int valueHead = head * headGroup + group;
                const size_t scalarIdx = static_cast<size_t>(row) * valueHeads + valueHead;
                const half betaVal = betaInput[scalarIdx];
                const half2 beta2 = __halves2half2(betaVal, betaVal);
                const size_t outputRow =
                    (static_cast<size_t>(batchIndex) * valueHeads + valueHead) * paddedSeqLen + token;
                const size_t outputBase = outputRow * CHANNELS;
                half2 *qOut2 = reinterpret_cast<half2 *>(qOutput + outputBase);
                half2 *kOut2 = reinterpret_cast<half2 *>(kOutput + outputBase);
                half2 *kBetaOut2 = reinterpret_cast<half2 *>(kBetaOutput + outputBase);
                qOut2[lane] = qScaled0;
                qOut2[lane + 32] = qScaled1;
                kOut2[lane] = kNormHalf0;
                kOut2[lane + 32] = kNormHalf1;
                kBetaOut2[lane] = __hmul2(kNormHalf0, beta2);
                kBetaOut2[lane + 32] = __hmul2(kNormHalf1, beta2);
                if (lane == 0) {
                    gOutput[outputRow] = gInput[scalarIdx];
                    if constexpr (WRITE_DEAD_OUTPUTS) {
                        betaOutput[outputRow] = betaVal;
                    }
                }
            }
        }
    }

    // ==================== LOOP 2: Per-Group V Conv + vBeta ====================
    for (int group = 0; group < headGroup; ++group) {
        const int valueHead = head * headGroup + group;
        if (validEnd > 0) {
            const int vChHead = (keyHeads * 2 + valueHead) * CHANNELS;
            const int vc0 = vChHead + lane * 2, vc1 = vc0 + 1;
            const int vc2 = vChHead + (lane + 32) * 2, vc3 = vc2 + 1;
            const float4 vw0 = convW4[vc0], vw1 = convW4[vc1], vw2 = convW4[vc2], vw3 = convW4[vc3];

            float4 vA = (begin < 3) ? loadHist4(begin + 1, vc0, vc1, vc2, vc3) : loadTok4(begin - 3, vChHead);
            float4 vB = (begin < 2) ? loadHist4(begin + 2, vc0, vc1, vc2, vc3) : loadTok4(begin - 2, vChHead);
            float4 vC = (begin < 1) ? loadHist4(begin + 3, vc0, vc1, vc2, vc3) : loadTok4(begin - 1, vChHead);

            if (begin == 0) {
                updateState4(vChHead, vc0, vc1, vc2, vc3);
            }

            for (int offset = 0; offset < validEnd; ++offset) {
                const int token = begin + offset;
                const int row = batchIndex * seqLen + token;

                const float4 vD = loadTok4(token, vChHead);
                const float vv0 = fmaf(vD.x, vw0.w, fmaf(vC.x, vw0.z, fmaf(vB.x, vw0.y, vA.x * vw0.x)));
                const float vv1 = fmaf(vD.y, vw1.w, fmaf(vC.y, vw1.z, fmaf(vB.y, vw1.y, vA.y * vw1.x)));
                const float vv2 = fmaf(vD.z, vw2.w, fmaf(vC.z, vw2.z, fmaf(vB.z, vw2.y, vA.z * vw2.x)));
                const float vv3 = fmaf(vD.w, vw3.w, fmaf(vC.w, vw3.z, fmaf(vB.w, vw3.y, vA.w * vw3.x)));
                vA = vB; vB = vC; vC = vD;

                const half2 vVal0 = __halves2half2(
                    fastllm::cuda_conv::SiluHalfRZ(vv0),
                    fastllm::cuda_conv::SiluHalfRZ(vv1));
                const half2 vVal1 = __halves2half2(
                    fastllm::cuda_conv::SiluHalfRZ(vv2),
                    fastllm::cuda_conv::SiluHalfRZ(vv3));

                const size_t scalarIdx = static_cast<size_t>(row) * valueHeads + valueHead;
                const half betaVal = betaInput[scalarIdx];
                const half2 beta2 = __halves2half2(betaVal, betaVal);
                const size_t outputRow =
                    (static_cast<size_t>(batchIndex) * valueHeads + valueHead) * paddedSeqLen + token;
                const size_t outputBase = outputRow * CHANNELS;
                half2 *vBetaOut2 = reinterpret_cast<half2 *>(vBetaOutput + outputBase);
                if constexpr (WRITE_DEAD_OUTPUTS) {
                    half2 *vOut2 = reinterpret_cast<half2 *>(vOutput + outputBase);
                    vOut2[lane] = vVal0;
                    vOut2[lane + 32] = vVal1;
                }
                vBetaOut2[lane] = __hmul2(vVal0, beta2);
                vBetaOut2[lane + 32] = __hmul2(vVal1, beta2);
            }
        }
    }

    // ==================== PADDING ZERO-FILL (token >= seqLen) ====================
    if (validEnd < WARP_TOKENS) {
        const half2 zero2 = __float2half2_rn(0.0f);
        const half zero1 = __float2half(0.0f);
        for (int offset = validEnd; offset < WARP_TOKENS; ++offset) {
            const int token = begin + offset;
            if (token >= paddedSeqLen) break;
            for (int group = 0; group < headGroup; ++group) {
                const int valueHead = head * headGroup + group;
                const size_t outputRow =
                    (static_cast<size_t>(batchIndex) * valueHeads + valueHead) * paddedSeqLen + token;
                const size_t outputBase = outputRow * CHANNELS;
                half2 *qOut2 = reinterpret_cast<half2 *>(qOutput + outputBase);
                half2 *kOut2 = reinterpret_cast<half2 *>(kOutput + outputBase);
                half2 *kBetaOut2 = reinterpret_cast<half2 *>(kBetaOutput + outputBase);
                half2 *vBetaOut2 = reinterpret_cast<half2 *>(vBetaOutput + outputBase);
                qOut2[lane] = zero2;
                qOut2[lane + 32] = zero2;
                kOut2[lane] = zero2;
                kOut2[lane + 32] = zero2;
                kBetaOut2[lane] = zero2;
                kBetaOut2[lane + 32] = zero2;
                vBetaOut2[lane] = zero2;
                vBetaOut2[lane + 32] = zero2;
                if constexpr (WRITE_DEAD_OUTPUTS) {
                    half2 *vOut2 = reinterpret_cast<half2 *>(vOutput + outputBase);
                    vOut2[lane] = zero2;
                    vOut2[lane + 32] = zero2;
                }
                if (lane == 0) {
                    gOutput[outputRow] = zero1;
                    if constexpr (WRITE_DEAD_OUTPUTS) {
                        betaOutput[outputRow] = zero1;
                    }
                }
            }
        }
    }
}

} // namespace

bool FastllmCudaQwen35GdnConvPostConvExactFloat16(
        const fastllm::Data &qkvInput, const fastllm::Data &convWeight,
        fastllm::Data &convState, const fastllm::Data &normWeight,
        const fastllm::Data &gInput, const fastllm::Data &betaInput,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
        fastllm::Data &g, fastllm::Data &beta,
        fastllm::Data &kBeta, fastllm::Data &vBeta) {
    auto isDenseCuda = [](const fastllm::Data &data) {
        if (data.dataDevice != fastllm::DataDevice::CUDA ||
            data.cudaData == nullptr || data.dims.empty() ||
            data.strides.size() != data.dims.size()) {
            return false;
        }
        uint64_t expected = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; i--) {
            if (data.strides[i] != expected) return false;
            expected *= (uint64_t)data.dims[i];
        }
        return true;
    };
    const int totalChannels = (keyHeads * 2 + valueHeads) * kDim;
    if (batch <= 0 || seqLen <= 0 ||
        keyHeads <= 0 || valueHeads < keyHeads ||
        valueHeads % keyHeads != 0 ||
        kDim != 128 || vDim != 128 ||
        !std::isfinite(normEps) || normEps < 0.0f ||
        !std::isfinite(qScale) ||
        qkvInput.dataType != fastllm::DataType::FLOAT16 ||
        convWeight.dataType != fastllm::DataType::FLOAT32 ||
        gInput.dataType != fastllm::DataType::FLOAT16 ||
        betaInput.dataType != fastllm::DataType::FLOAT16 ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        !isDenseCuda(qkvInput) || !isDenseCuda(convWeight) ||
        !isDenseCuda(gInput) || !isDenseCuda(betaInput) || !isDenseCuda(normWeight) ||
        qkvInput.Count(0) != static_cast<uint64_t>(batch) * seqLen * totalChannels ||
        convWeight.Count(0) != static_cast<uint64_t>(totalChannels) * 4 ||
        gInput.Count(0) != static_cast<uint64_t>(batch) * seqLen * valueHeads ||
        betaInput.Count(0) != static_cast<uint64_t>(batch) * seqLen * valueHeads ||
        normWeight.Count(0) != static_cast<uint64_t>(kDim)) {
        return false;
    }

    if (!convState.dims.empty() &&
        (convState.dims != std::vector<int>({batch, totalChannels, 4}) ||
         convState.dataType != fastllm::DataType::FLOAT32 ||
         convState.dataDevice != fastllm::DataDevice::CUDA)) {
        return false;
    }

    int prevDev = -1;
    const int targetDev = qkvInput.dataDeviceIds.empty() ? FastllmCudaGetDevice() : qkvInput.dataDeviceIds[0];
    cudaGetDevice(&prevDev);
    if (targetDev >= 0 && targetDev != prevDev) cudaSetDevice(targetDev);

    bool initializeState = false;
    if (convState.dims.empty()) {
        convState.dataType = fastllm::DataType::FLOAT32;
        convState.UpdateUnitSize();
        convState.Resize({batch, totalChannels, 4});
        convState.dataDevice = qkvInput.dataDevice;
        convState.dataDeviceIds = qkvInput.dataDeviceIds;
        convState.Allocate(false);
        initializeState = true;
    } else if (convState.cudaData == nullptr) {
        convState.Allocate(false);
        initializeState = true;
    }
    if (convState.cudaData == nullptr) {
        if (prevDev >= 0 && prevDev != targetDev) cudaSetDevice(prevDev);
        return false;
    }

    const int chunks = (seqLen + 63) / 64;
    const int paddedSeqLen = chunks * 64;
    const char *skipDeadOutputsEnv = std::getenv(
        "FASTLLM_CUDA_QWEN35_GDN_SKIP_DEAD_POSTCONV_OUTPUTS");
    const bool skipDeadOutputs =
        skipDeadOutputsEnv == nullptr || skipDeadOutputsEnv[0] == 0 ||
        std::strcmp(skipDeadOutputsEnv, "0") != 0;

    auto prepareOutput = [&](fastllm::Data &output, const std::vector<int> &dims) {
        output.dataType = fastllm::DataType::FLOAT16;
        output.dataDevice = qkvInput.dataDevice;
        output.dataDeviceIds = qkvInput.dataDeviceIds;
        output.Resize(dims);
        output.Allocate(false);
        return output.cudaData != nullptr;
    };
    bool ok =
        prepareOutput(q, {batch, valueHeads, paddedSeqLen, kDim}) &&
        prepareOutput(k, {batch, valueHeads, paddedSeqLen, kDim}) &&
        prepareOutput(g, {batch, valueHeads, paddedSeqLen}) &&
        prepareOutput(kBeta, {batch, valueHeads, paddedSeqLen, kDim}) &&
        prepareOutput(vBeta, {batch, valueHeads, paddedSeqLen, vDim});
    if (ok && !skipDeadOutputs) {
        ok = prepareOutput(v, {batch, valueHeads, paddedSeqLen, vDim}) &&
             prepareOutput(beta, {batch, valueHeads, paddedSeqLen});
    }
    if (!ok) {
        if (prevDev >= 0 && prevDev != targetDev) cudaSetDevice(prevDev);
        return false;
    }

    const dim3 grid(keyHeads, batch * chunks);
    const half qScaleH = __float2half(qScale);
    if (skipDeadOutputs) {
        if (initializeState) {
            FastllmQwen35GdnConvPostConvExactHalf128Kernel<false, true>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(qkvInput.cudaData),
                static_cast<const float *>(convWeight.cudaData),
                static_cast<float *>(convState.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<const half *>(gInput.cudaData),
                static_cast<const half *>(betaInput.cudaData),
                static_cast<half *>(q.cudaData), static_cast<half *>(k.cudaData),
                nullptr, static_cast<half *>(g.cudaData), nullptr,
                static_cast<half *>(kBeta.cudaData), static_cast<half *>(vBeta.cudaData),
                seqLen, paddedSeqLen, chunks, keyHeads, valueHeads, normEps, qScaleH);
        } else {
            FastllmQwen35GdnConvPostConvExactHalf128Kernel<false, false>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(qkvInput.cudaData),
                static_cast<const float *>(convWeight.cudaData),
                static_cast<float *>(convState.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<const half *>(gInput.cudaData),
                static_cast<const half *>(betaInput.cudaData),
                static_cast<half *>(q.cudaData), static_cast<half *>(k.cudaData),
                nullptr, static_cast<half *>(g.cudaData), nullptr,
                static_cast<half *>(kBeta.cudaData), static_cast<half *>(vBeta.cudaData),
                seqLen, paddedSeqLen, chunks, keyHeads, valueHeads, normEps, qScaleH);
        }
    } else {
        if (initializeState) {
            FastllmQwen35GdnConvPostConvExactHalf128Kernel<true, true>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(qkvInput.cudaData),
                static_cast<const float *>(convWeight.cudaData),
                static_cast<float *>(convState.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<const half *>(gInput.cudaData),
                static_cast<const half *>(betaInput.cudaData),
                static_cast<half *>(q.cudaData), static_cast<half *>(k.cudaData),
                static_cast<half *>(v.cudaData), static_cast<half *>(g.cudaData),
                static_cast<half *>(beta.cudaData),
                static_cast<half *>(kBeta.cudaData), static_cast<half *>(vBeta.cudaData),
                seqLen, paddedSeqLen, chunks, keyHeads, valueHeads, normEps, qScaleH);
        } else {
            FastllmQwen35GdnConvPostConvExactHalf128Kernel<true, false>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(qkvInput.cudaData),
                static_cast<const float *>(convWeight.cudaData),
                static_cast<float *>(convState.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<const half *>(gInput.cudaData),
                static_cast<const half *>(betaInput.cudaData),
                static_cast<half *>(q.cudaData), static_cast<half *>(k.cudaData),
                static_cast<half *>(v.cudaData), static_cast<half *>(g.cudaData),
                static_cast<half *>(beta.cudaData),
                static_cast<half *>(kBeta.cudaData), static_cast<half *>(vBeta.cudaData),
                seqLen, paddedSeqLen, chunks, keyHeads, valueHeads, normEps, qScaleH);
        }
    }
    const cudaError_t err = cudaGetLastError();
    if (prevDev >= 0 && prevDev != targetDev) cudaSetDevice(prevDev);
    return err == cudaSuccess;
}

namespace fastllm::qwen4 {

size_t BatchConv1DSpecBytes(int count) {
    const size_t raw = size_t(std::max(1, count)) * sizeof(Qwen4BatchConv1DItem);
    return (raw + 255u) & ~size_t(255u);
}

size_t BatchGdnSeqSpecBytes(int count) {
    const size_t raw = size_t(std::max(1, count)) * sizeof(Qwen4BatchGdnSeqItem);
    return (raw + 255u) & ~size_t(255u);
}

size_t BatchDecodePtrTableBytes(int count) {
    const size_t raw = size_t(std::max(1, count)) * sizeof(float *);
    return (raw + 255u) & ~size_t(255u);
}

bool FillBatchDecodeConv1DSpec(void *hostOut, const std::vector<Data*> &histories,
                               int channels, int taps, int device) {
    using namespace fastllm;
    const int count = int(histories.size());
    if (!hostOut || count <= 0 || count > 65535 || channels <= 0 || taps != 4) return false;
    auto **dst = static_cast<float **>(hostOut);
    const std::vector<int> shape{1, channels, taps};
    for (int i = 0; i < count; ++i) {
        const auto *st = histories[i];
        if (!st || !Qwen4DenseCudaTensor(*st, device) || st->dataType != FLOAT32 ||
            st->dims != shape || (reinterpret_cast<uintptr_t>(st->cudaData) & 15u) != 0u)
            return false;
        dst[i] = static_cast<float *>(st->cudaData);
    }
    return true;
}

bool FillBatchDecodeGdnSpec(void *hostOut, const std::vector<Data*> &states,
                            int valueHeads, int device) {
    using namespace fastllm;
    const int count = int(states.size());
    if (!hostOut || count <= 0 || count > 65535 || valueHeads <= 0) return false;
    auto **dst = static_cast<float **>(hostOut);
    const std::vector<int> shape{1, valueHeads, 128, 128};
    for (int i = 0; i < count; ++i) {
        const auto *st = states[i];
        if (!st || !Qwen4DenseCudaTensor(*st, device) || st->dataType != FLOAT32 || st->dims != shape)
            return false;
        dst[i] = static_cast<float *>(st->cudaData);
    }
    return true;
}

bool LaunchBatchGdnDecodeConv1DIndirect(const Data &qkv, const Data &weight,
                                        const void *deviceSpec, int count, int taps, Data &output) {
    using namespace fastllm;
    using namespace fastllm_causal_conv;
    if (!deviceSpec || count <= 0 || count > 65535 || taps != 4) return false;
    const int device = FastllmCudaGetDevice();
    if (!Qwen4DenseCudaTensor(qkv, device) || !Qwen4DenseCudaTensor(weight, device) ||
        !Qwen4DenseCudaTensor(output, device) || !Qwen4CudaActivationType(qkv.dataType) ||
        weight.dataType != FLOAT32 || output.dataType != FLOAT32 || qkv.dims.size() != 3 ||
        qkv.dims[0] != 1 || qkv.dims[1] != count || output.dims != qkv.dims) return false;
    const int channels = qkv.dims[2];
    if (channels <= 0 || weight.Count(0) != uint64_t(channels) * 4 ||
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15u) != 0u) return false;
    constexpr int threads = 128;
    const dim3 grid((unsigned(channels) - 1) / threads + 1, count);
    const HistoryRowsPtr hptr{static_cast<float *const *>(deviceSpec)};
    auto launch = [&](auto *typedInput) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedInput)>>;
        const float *w = static_cast<const float *>(weight.cudaData);
        float *dst = static_cast<float *>(output.cudaData);
        bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
        if (FastllmCudaRuntimeArch() >= 90) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = dim3(threads);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = cudaStreamPerThread;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            launchedPdl = (cudaLaunchKernelEx(&cfg,
                CausalDepthwiseConv1DDecodeRowsKernel<T, true, true, HistoryRowsPtr>,
                typedInput, w, hptr, dst, channels, 4, true) == cudaSuccess);
        }
#endif
        if (!launchedPdl) {
            CausalDepthwiseConv1DDecodeRowsKernel<T, true, false, HistoryRowsPtr>
                <<<grid, threads, 0, cudaStreamPerThread>>>(
                typedInput, w, hptr, dst, channels, 4, true);
        }
    };
    if (qkv.dataType == FLOAT16) launch(static_cast<const half *>(qkv.cudaData));
    else if (qkv.dataType == BFLOAT16) launch(static_cast<const __nv_bfloat16 *>(qkv.cudaData));
    else launch(static_cast<const float *>(qkv.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

bool LaunchBatchGdnDecodeOutputIndirect(const Data &qkv, const Data &alpha, const Data &beta,
                                        const Data &z, const Data &aLog, const Data &dtBias,
                                        const Data &norm, const void *deviceSpec, int count,
                                        int keyHeads, int valueHeads, float recurrentEps,
                                        float normEps, Data &output, bool tiledOutput) {
    using namespace fastllm;
    if (!deviceSpec || count <= 0 || count > 65535 || keyHeads <= 0 || valueHeads <= 0 ||
        (valueHeads % keyHeads) != 0) return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *d : {&qkv, &alpha, &beta, &z, &aLog, &dtBias, &norm, static_cast<const Data *>(&output)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    const int qkvChannels = (2 * keyHeads + valueHeads) * 128;
    const int gateChannels = valueHeads * 128;
    const DataType actType = alpha.dataType;
    if (qkv.dataType != FLOAT32 || (actType != FLOAT16 && actType != BFLOAT16) ||
        beta.dataType != actType || z.dataType != actType ||
        aLog.dataType != FLOAT32 || dtBias.dataType != FLOAT32 ||
        norm.dataType != FLOAT32 || output.dataType != actType ||
        qkv.dims != std::vector<int>({1, count, qkvChannels}) ||
        alpha.dims != std::vector<int>({1, count, valueHeads}) ||
        beta.dims != std::vector<int>({1, count, valueHeads}) ||
        z.dims != std::vector<int>({1, count, gateChannels}) ||
        output.dims != std::vector<int>({1, count, gateChannels})) return false;
    const float invHead = 1.f / std::sqrt(128.f);
    auto *const *statePtrs = static_cast<float *const *>(deviceSpec);
    auto runTyped = [&](auto tag) {
        using T = decltype(tag);
        fastllm_strata_gdn::IndirectRequestsT<T> batch{
            static_cast<const float *>(qkv.cudaData),
            static_cast<const T *>(alpha.cudaData),
            static_cast<const T *>(beta.cudaData),
            static_cast<const T *>(z.cudaData),
            statePtrs,
            static_cast<T *>(output.cudaData),
            size_t(qkvChannels), size_t(gateChannels), size_t(gateChannels),
            valueHeads
        };
        if (TryTiledGdn(batch, count, static_cast<const float *>(aLog.cudaData),
                        static_cast<const float *>(dtBias.cudaData), static_cast<const float *>(norm.cudaData),
                        keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput)) return true;
        fastllm_strata_gdn::step_norm_kernel<2, false, fastllm_strata_gdn::IndirectRequestsT<T>><<<
            dim3(valueHeads, count), dim3(128, 2), 0, cudaStreamPerThread>>>(
            batch, static_cast<const float *>(aLog.cudaData),
            static_cast<const float *>(dtBias.cudaData),
            static_cast<const float *>(norm.cudaData),
            keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput);
        return cudaGetLastError() == cudaSuccess;
    };
    return actType == BFLOAT16 ? runTyped(__nv_bfloat16{}) : runTyped(half{});
}

bool FillBatchConv1DSpec(void *hostOut, const std::vector<GdnSeqConvRow> &rows,
                         int totalRows, int channels, int device) {
    using namespace fastllm;
    const int count = int(rows.size());
    if (!hostOut || count <= 0 || count > 65535 || channels <= 0 || totalRows <= 0) return false;
    auto *dst = static_cast<Qwen4BatchConv1DItem *>(hostOut);
    for (int i = 0; i < count; ++i) {
        const auto &it = rows[i];
        if (!it.convState || !Qwen4DenseCudaTensor(*it.convState, device) ||
            it.convState->dataType != FLOAT32 || it.convState->Count(0) != uint64_t(channels) * 4 ||
            (reinterpret_cast<uintptr_t>(it.convState->cudaData) & 15u) != 0u ||
            it.seqLen <= 0 || it.startRow < 0 || it.startRow > totalRows - it.seqLen)
            return false;
        half *capPtr = nullptr;
        if (it.convCapture) {
            if (!Qwen4DenseCudaTensor(*it.convCapture, device) || (it.convCapture->dataType != FLOAT16 && it.convCapture->dataType != BFLOAT16) ||
                it.convCapture->dims != std::vector<int>({1, it.seqLen, channels})) return false;
            capPtr = static_cast<half *>(it.convCapture->cudaData);
        }
        dst[i] = {static_cast<float *>(it.convState->cudaData), capPtr, it.startRow, it.seqLen};
    }
    return true;
}

// A shape-keyed verification graph can only capture a kernel that reloads request pointers.
static bool SupportsIndirectGdnSequence(int count) {
    return count > 0 && count <= 65535 && FastllmCudaRuntimeArch() >= 70;
}

bool FillBatchGdnSeqSpec(void *hostOut, const std::vector<GdnSeqCaptureRow> &rows,
                         int totalRows, GdnHeads heads, DataType alphaType, int device) {
    using namespace fastllm;
    const int count = int(rows.size());
    if (!hostOut || !SupportsIndirectGdnSequence(count) ||
        heads.keyDim != 128 || heads.valueDim != 128) return false;
    auto *dst = static_cast<Qwen4BatchGdnSeqItem *>(hostOut);
    for (int i = 0; i < count; ++i) {
        const auto &it = rows[i];
        if (!it.state || !it.updates ||
            !Qwen4DenseCudaTensor(*it.state, device) ||
            !Qwen4DenseCudaTensor(*it.updates, device) ||
            it.state->dataType != FLOAT32 || it.updates->dataType != FLOAT32 ||
            it.state->dims != std::vector<int>({1, heads.values, 128, 128}) ||
            it.updates->dims != std::vector<int>({1, it.seqLen, heads.values, 257}) ||
            it.seqLen <= 0 || it.startRow < 0 || it.startRow + it.seqLen > totalRows) return false;
        float *nextPtr = nullptr;
        if (it.nextState) {
            if (!Qwen4DenseCudaTensor(*it.nextState, device) || it.nextState->dataType != FLOAT32 ||
                it.nextState->dims != std::vector<int>({1, heads.values, 128, 128})) return false;
            nextPtr = static_cast<float *>(it.nextState->cudaData);
        }
        const float *pendPtr = nullptr;
        int pendCount = 0;
        if (it.pendingCommitted > 0) {
            if (!it.pendingUpdates || !Qwen4DenseCudaTensor(*it.pendingUpdates, device) ||
                it.pendingUpdates->dataType != FLOAT32 || it.pendingUpdates->dims.size() != 4 ||
                it.pendingUpdates->dims[0] != 1 || it.pendingUpdates->dims[1] < it.pendingCommitted ||
                it.pendingUpdates->dims[2] != heads.values || it.pendingUpdates->dims[3] != 257 ||
                it.pendingUpdates->cudaData == it.updates->cudaData) return false;
            pendPtr = static_cast<const float *>(it.pendingUpdates->cudaData);
            pendCount = it.pendingCommitted;
        }
        void *aCap = nullptr, *bCap = nullptr;
        if (it.alphaCapture) {
            if (!Qwen4DenseCudaTensor(*it.alphaCapture, device) ||
                it.alphaCapture->dataType != alphaType ||
                it.alphaCapture->dims != std::vector<int>({1, it.seqLen, heads.values})) return false;
            aCap = it.alphaCapture->cudaData;
        }
        if (it.betaCapture) {
            if (!Qwen4DenseCudaTensor(*it.betaCapture, device) ||
                it.betaCapture->dataType != alphaType ||
                it.betaCapture->dims != std::vector<int>({1, it.seqLen, heads.values})) return false;
            bCap = it.betaCapture->cudaData;
        }
        dst[i] = {
            static_cast<float *>(it.state->cudaData),
            nextPtr,
            static_cast<float *>(it.updates->cudaData),
            aCap, bCap, pendPtr, it.startRow, it.seqLen, pendCount
        };
    }
    return true;
}

bool LaunchBatchGdnConv1DIndirect(const Data &qkv, const Data &weight,
                                  const void *deviceSpec, int count,
                                  Data &output) {
    using namespace fastllm;
    if (!deviceSpec || count <= 0 || count > 65535)
        return false;
    const int device = FastllmCudaGetDevice();
    if (!Qwen4DenseCudaTensor(qkv, device) || !Qwen4DenseCudaTensor(weight, device) ||
        !Qwen4DenseCudaTensor(output, device)) return false;
    if ((qkv.dataType != FLOAT16 && qkv.dataType != BFLOAT16) || weight.dataType != FLOAT32 || output.dataType != FLOAT32 ||
        qkv.dims.size() != 3 || qkv.dims[0] != 1 || output.dims != qkv.dims) return false;
    const int channels = qkv.dims[2];
    if (channels <= 0 || weight.Count(0) != uint64_t(channels) * 4 ||
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15u) != 0u) return false;

    const Qwen4BatchConv1DSpecPtr specPtr{static_cast<const Qwen4BatchConv1DItem *>(deviceSpec), count};
    const dim3 grid1((channels + 63) / 64, count);
    // Capture the original activation bits for rollback, and promote the
    // convolution to FP32 exactly as in the non-indirect path.
    if (qkv.dataType == BFLOAT16) {
        CausalDepthwiseConv1DPrefillBatchSingleTileKernel<false, Qwen4BatchConv1DSpecPtr, __nv_bfloat16>
            <<<grid1, 64, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            specPtr, static_cast<float *>(output.cudaData), channels);
        return cudaGetLastError() == cudaSuccess;
    }
    bool launchedPdl1 = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    if (FastllmCudaRuntimeArch() >= 90) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid1;
        cfg.blockDim = dim3(64);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cudaStreamPerThread;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        launchedPdl1 = (cudaLaunchKernelEx(&cfg,
            CausalDepthwiseConv1DPrefillBatchSingleTileKernel<true, Qwen4BatchConv1DSpecPtr>,
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            specPtr, static_cast<float *>(output.cudaData), channels) == cudaSuccess);
    }
#endif
    if (!launchedPdl1) {
        CausalDepthwiseConv1DPrefillBatchSingleTileKernel<false, Qwen4BatchConv1DSpecPtr>
            <<<grid1, 64, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            specPtr, static_cast<float *>(output.cudaData), channels);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool LaunchBatchGdnCaptureUpdatesIndirect(const Data &qkv, const Data &alpha, const Data &beta,
                                          const Data &aLog, const Data &dtBias,
                                          const void *deviceSpec, int count,
                                          Data &output, int keyHeads, int valueHeads, float recurrentEps) {
    using namespace fastllm;
    if (!deviceSpec || !SupportsIndirectGdnSequence(count))
        return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *d : {&qkv, &alpha, &beta, &aLog, &dtBias, static_cast<const Data *>(&output)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    if (keyHeads <= 0 || valueHeads <= 0 || (valueHeads % keyHeads) != 0 ||
        qkv.dataType != FLOAT32 || aLog.dataType != FLOAT32 || dtBias.dataType != FLOAT32 ||
        output.dataType != FLOAT32 || alpha.dataType != beta.dataType ||
        (alpha.dataType != FLOAT32 && alpha.dataType != FLOAT16 && alpha.dataType != BFLOAT16))
        return false;
    const Qwen4BatchGdnSeqSpecPtr specPtr{static_cast<const Qwen4BatchGdnSeqItem *>(deviceSpec), count};
    const float inverseHead = 1.0f / std::sqrt(128.0f);
    auto launch = [&](auto *typedAlpha) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
        auto runV = [&](auto vtTag) {
            constexpr int VT = decltype(vtTag)::value;
            constexpr int KG = 128 / VT;
            const dim3 grid(valueHeads * (128 / VT), count);
            bool pdlOk = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(VT, KG);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                pdlOk = (cudaLaunchKernelEx(&cfg,
                    Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, true, Qwen4BatchGdnSeqSpecPtr>,
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), specPtr, static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, recurrentEps, inverseHead,
                    static_cast<const half *>(nullptr), static_cast<const float *>(nullptr),
                    static_cast<half *>(nullptr), 0.0f, false, static_cast<int *>(nullptr)) == cudaSuccess);
            }
#endif
            if (!pdlOk) {
                Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, false, Qwen4BatchGdnSeqSpecPtr>
                    <<<grid, dim3(VT, KG), 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), specPtr, static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, recurrentEps, inverseHead);
            }
        };
        if (count == 1 && FastllmCudaRuntimeArch() >= 120) {
            runV(std::integral_constant<int, 16>{});
        } else {
            runV(std::integral_constant<int, 32>{});
        }
    };
    if (alpha.dataType == FLOAT32) launch(static_cast<const float *>(alpha.cudaData));
    else if (alpha.dataType == FLOAT16) launch(static_cast<const half *>(alpha.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(alpha.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

bool LaunchBatchGdnCaptureUpdatesFusedGateIndirect(
        const Data &qkv, const Data &alpha, const Data &beta,
        const Data &aLog, const Data &dtBias, const Data &z, const Data &normWeight,
        const void *deviceSpec, int count,
        Data &coreOut, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput) {
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    if (!deviceSpec || !SupportsIndirectGdnSequence(count) || arch < 80 ||
        (count > 8 && arch != 120) || valueHeads < 1 || valueHeads > 64) {
        return false;
    }
    const int device = FastllmCudaGetDevice();
    for (const Data *d : {&qkv, &alpha, &beta, &aLog, &dtBias, &z, &normWeight, static_cast<const Data *>(&coreOut)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    if (keyHeads <= 0 || valueHeads <= 0 || (valueHeads % keyHeads) != 0 ||
        qkv.dataType != FLOAT32 || aLog.dataType != FLOAT32 || dtBias.dataType != FLOAT32 ||
        normWeight.dataType != FLOAT32 || z.dataType != FLOAT16 || coreOut.dataType != FLOAT16 ||
        alpha.dataType != beta.dataType ||
        (alpha.dataType != FLOAT32 && alpha.dataType != FLOAT16 && alpha.dataType != BFLOAT16) ||
        normWeight.Count(0) != 128 || !(normEps > 0.0f) ||
        (reinterpret_cast<uintptr_t>(normWeight.cudaData) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(z.cudaData) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(coreOut.cudaData) & 7u) != 0u) {
        return false;
    }
    const int totalRows = qkv.dims[1];
    if (z.dims != std::vector<int>({1, totalRows, valueHeads * 128}) ||
        coreOut.dims != z.dims) return false;

    const size_t heads = size_t(count) * valueHeads;
    const size_t rawFloats = size_t(totalRows) * valueHeads * 128;
    int *counters = FastllmCudaSplitKGraphCounters::Scope::Take(heads);
    struct Workspace {
        void *ptr = nullptr;
        ~Workspace() { if (ptr) FastllmCudaFree(ptr); }
    } scratch;
    if (FastllmCudaTryMalloc(&scratch.ptr, rawFloats * sizeof(float) + (counters ? 0 : heads * sizeof(int))) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    auto *rawCore = static_cast<float *>(scratch.ptr);
    if (!counters) {
        counters = reinterpret_cast<int *>(rawCore + rawFloats);
        if (cudaMemsetAsync(counters, 0, heads * sizeof(int), cudaStreamPerThread) != cudaSuccess) return false;
    }

    const Qwen4BatchGdnSeqSpecPtr specPtr{static_cast<const Qwen4BatchGdnSeqItem *>(deviceSpec), count};
    const float inverseHead = 1.0f / std::sqrt(128.0f);
    auto launch = [&](auto *typedAlpha) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
        auto runV = [&](auto vtTag) {
            constexpr int VT = decltype(vtTag)::value;
            constexpr int KG = 128 / VT;
            const dim3 grid(valueHeads * (128 / VT), count);
            bool pdlOk = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(VT, KG);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                pdlOk = (cudaLaunchKernelEx(&cfg,
                    Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, true, Qwen4BatchGdnSeqSpecPtr, true>,
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), specPtr, rawCore,
                    keyHeads, valueHeads, recurrentEps, inverseHead,
                    static_cast<const half *>(z.cudaData), static_cast<const float *>(normWeight.cudaData),
                    static_cast<half *>(coreOut.cudaData), normEps, tiledOutput, counters) == cudaSuccess);
            }
#endif
            if (!pdlOk) {
                Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, false, Qwen4BatchGdnSeqSpecPtr, true>
                    <<<grid, dim3(VT, KG), 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), specPtr, rawCore,
                    keyHeads, valueHeads, recurrentEps, inverseHead,
                    static_cast<const half *>(z.cudaData), static_cast<const float *>(normWeight.cudaData),
                    static_cast<half *>(coreOut.cudaData), normEps, tiledOutput, counters);
            }
        };
        if (count == 1 && FastllmCudaRuntimeArch() >= 120) {
            runV(std::integral_constant<int, 16>{});
        } else {
            runV(std::integral_constant<int, 32>{});
        }
    };
    if (alpha.dataType == FLOAT32) launch(static_cast<const float *>(alpha.cudaData));
    else if (alpha.dataType == FLOAT16) launch(static_cast<const half *>(alpha.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(alpha.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

} // namespace fastllm::qwen4
