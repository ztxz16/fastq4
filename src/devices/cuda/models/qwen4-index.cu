#include "qwen4-rank.cuh"
namespace {
    template <typename T>
    __global__ void Qwen4QSAScoreKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int rows, int blocks, int heads, int headDim,
            float inverseSqrt, int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        const int lane = threadIdx.x & 31;
        const int warpInBlock = threadIdx.x >> 5;
        const int warpsPerBlock = blockDim.x >> 5;
        const uint64_t total = (uint64_t)rows * blocks;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        const int actualBlocks = decodeMeta == nullptr
            ? blocks : (decodeMeta[0] + 1) / compressRatio;
        for (uint64_t item =
                 (uint64_t)blockIdx.x * warpsPerBlock + warpInBlock;
             item < total;
             item += (uint64_t)warpsPerBlock * gridDim.x) {
            const int row = item / blocks;
            const int block = item - (uint64_t)row * blocks;
            const int rowBlocks = dynamicQueryStart >= 0
                ? (dynamicQueryStart + row + 1) / compressRatio
                : actualBlocks;
            if (block >= rowBlocks) {
                continue;
            }
            const float *blockKey = compressedKeys +
                                    (uint64_t)pages.Row(block) * headDim;
            float dot = 0.0f;
            if (lane < heads) {
                const T *headQuery = query +
                    ((uint64_t)row * heads + lane) * headDim;
                // One lane owns one indexer head and retains the reference's
                // serial column accumulation order. The warp only parallelizes
                // independent heads, so score values and TopK ties stay stable.
                for (int column = 0; column < headDim; column++) {
                    dot += Qwen4CudaToFloat(headQuery[column]) *
                           blockKey[column];
                }
            }
            float score = 0.0f;
            for (int head = 0; head < heads; head++) {
                score += fmaxf(__shfl_sync(0xffffffffu, dot, head), 0.0f);
            }
            if (lane == 0) {
                scores[item] = score * inverseSqrt;
            }
        }
    }

    template <typename T>
    __global__ void Qwen4QSAScoreSerialKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int rows, int blocks, int heads, int headDim,
            float inverseSqrt, int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        const uint64_t total = (uint64_t)rows * blocks;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        const int actualBlocks = decodeMeta == nullptr
            ? blocks : (decodeMeta[0] + 1) / compressRatio;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int row = item / blocks;
            const int block = item - (uint64_t)row * blocks;
            const int rowBlocks = dynamicQueryStart >= 0
                ? (dynamicQueryStart + row + 1) / compressRatio
                : actualBlocks;
            if (block >= rowBlocks) {
                continue;
            }
            const float *blockKey = compressedKeys +
                                    (uint64_t)pages.Row(block) * headDim;
            float score = 0.0f;
            for (int head = 0; head < heads; head++) {
                const T *headQuery = query +
                    ((uint64_t)row * heads + head) * headDim;
                float dot = 0.0f;
                // Match the reference and warp kernel's per-head serial
                // accumulation order exactly. A thread owns the independent
                // score item, avoiding a mostly idle warp when heads is four.
                for (int column = 0; column < headDim; column++) {
                    dot += Qwen4CudaToFloat(headQuery[column]) *
                           blockKey[column];
                }
                score += fmaxf(dot, 0.0f);
            }
            scores[item] = score * inverseSqrt;
        }
    }

    template <typename T>
    __global__ void Qwen4QSAScoreFourHeadKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int rows, int blocks, int heads, int headDim,
            float inverseSqrt, int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        constexpr int lanesPerItem = 4;
        const int lane = threadIdx.x & (lanesPerItem - 1);
        const int itemInBlock = threadIdx.x / lanesPerItem;
        const int itemsPerBlock = blockDim.x / lanesPerItem;
        const uint64_t total = (uint64_t)rows * blocks;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        const int actualBlocks = decodeMeta == nullptr
            ? blocks : (decodeMeta[0] + 1) / compressRatio;
        for (uint64_t item =
                 (uint64_t)blockIdx.x * itemsPerBlock + itemInBlock;
             item < total;
             item += (uint64_t)itemsPerBlock * gridDim.x) {
            const int row = item / blocks;
            const int block = item - (uint64_t)row * blocks;
            const int rowBlocks = dynamicQueryStart >= 0
                ? (dynamicQueryStart + row + 1) / compressRatio
                : actualBlocks;
            if (block >= rowBlocks) {
                continue;
            }
            const float *blockKey = compressedKeys +
                                    (uint64_t)pages.Row(block) * headDim;
            float dot = 0.0f;
            if (lane < heads) {
                const T *headQuery = query +
                    ((uint64_t)row * heads + lane) * headDim;
                if (headDim == 128) {
#pragma unroll
                    for (int column = 0; column < 128; column++) {
                        dot += Qwen4CudaToFloat(headQuery[column]) *
                               blockKey[column];
                    }
                } else {
                    for (int column = 0; column < headDim; column++) {
                        dot += Qwen4CudaToFloat(headQuery[column]) *
                               blockKey[column];
                    }
                }
            }
            float score = 0.0f;
            for (int head = 0; head < heads; head++) {
                score += fmaxf(__shfl_sync(
                    0xffffffffu, dot, head, lanesPerItem), 0.0f);
            }
            if (lane == 0) {
                scores[item] = score * inverseSqrt;
            }
        }
    }

    // Coalesced key loads for one decode query. Shared-memory transposition
    // retains the original serial FP32 dot order and ordered head reduction,
    // including exact score ties, while avoiding strided global loads.
    template <typename T>
    __global__ void Qwen4QSAScoreDecodeKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int blocks, float inverseSqrt, int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        constexpr int tileKeys = 32, heads = 4, dim = 128;
        __shared__ float keys[dim][tileKeys + 1];
        __shared__ float queries[dim][heads + 1];
        const int position = queryStart == -2 && decodeMeta ? decodeMeta[0] : queryStart;
        const int actual = position >= 0 ? (position + 1) / compressRatio :
            (decodeMeta ? (decodeMeta[0] + 1) / compressRatio : blocks);
        const int valid = min(blocks, actual);
        const int firstKey = blockIdx.x * tileKeys;
        if (firstKey >= valid) return;
        #pragma unroll
        for (int i = threadIdx.x; i < tileKeys * dim; i += tileKeys * heads) {
            const int key = i / dim, column = i % dim;
            keys[column][key] = firstKey + key < valid
                ? compressedKeys[(uint64_t)pages.Row(firstKey + key) * dim + column] : 0.0f;
        }
        #pragma unroll
        for (int i = threadIdx.x; i < heads * dim; i += tileKeys * heads)
            queries[i % dim][i / dim] = Qwen4CudaToFloat(query[i]);
        __syncthreads();
        const int head = threadIdx.x % heads;
        const int key = threadIdx.x / heads;
        float dot = 0.0f;
#pragma unroll
        for (int column = 0; column < dim; ++column)
            dot += queries[column][head] * keys[column][key];
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < heads; ++h)
            score += fmaxf(__shfl_sync(0xffffffffu, dot, h, heads), 0.0f);
        if (head == 0 && firstKey + key < valid)
            scores[firstKey + key] = score * inverseSqrt;
    }

    // Reuse keys across queries while preserving the FP32 FMA and head order.
    template <typename T, bool PackedLoads = false>
    __global__ void Qwen4QSAScorePrefillKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int rows, int blocks, int queryStart, int compressRatio) {
        static_assert(!PackedLoads || std::is_same_v<T, half>);
        constexpr int rowsPerThread = PackedLoads ? 4 : 2, keysPerThread = 4;
        constexpr int tileRows = 4 * rowsPerThread, tileKeys = 128, heads = 4, dim = 128, depth = 16;
        __shared__ float keys[depth][tileKeys + 1];
        __shared__ float queries[depth][tileRows * heads + 1];
        const int firstRow = blockIdx.y * tileRows, firstKey = blockIdx.x * tileKeys;
        if (queryStart >= 0 && firstKey >= (queryStart + min(rows, firstRow + tileRows)) / compressRatio)
            return;
        const int keyLane = threadIdx.x % 32;
        const int rowLane = threadIdx.x / 32 * rowsPerThread;
        float dots[rowsPerThread * heads][keysPerThread] = {};
        for (int d = 0; d < dim; d += depth) {
            if constexpr (PackedLoads) {
                // SM75: resolve one physical row per float4 and reuse this key tile for 16 queries.
                for (int i = threadIdx.x; i < tileKeys * depth / 4; i += blockDim.x) {
                    const int key = i / (depth / 4), c = (i % (depth / 4)) * 4;
                    const float4 v = firstKey + key < blocks
                        ? Qwen4LoadBlock4(compressedKeys + uint64_t(pages.Row(firstKey + key)) * dim + d, c / 4)
                        : make_float4(0.f, 0.f, 0.f, 0.f);
                    keys[c][key] = v.x;
                    keys[c + 1][key] = v.y;
                    keys[c + 2][key] = v.z;
                    keys[c + 3][key] = v.w;
                }
                for (int i = threadIdx.x; i < tileRows * heads * depth / 4; i += blockDim.x) {
                    const int q = i / (depth / 4), c = (i % (depth / 4)) * 4;
                    const float4 v = firstRow + q / heads < rows
                        ? Qwen4LoadBlock4(query + (uint64_t(firstRow) * heads + q) * dim + d, c / 4)
                        : make_float4(0.f, 0.f, 0.f, 0.f);
                    queries[c][q] = v.x;
                    queries[c + 1][q] = v.y;
                    queries[c + 2][q] = v.z;
                    queries[c + 3][q] = v.w;
                }
            } else {
                for (int i = threadIdx.x; i < tileKeys * depth; i += blockDim.x) {
                    const int key = i / depth, c = i % depth;
                    keys[c][key] = firstKey + key < blocks
                        ? compressedKeys[uint64_t(pages.Row(firstKey + key)) * dim + d + c] : 0.f;
                }
                for (int i = threadIdx.x; i < tileRows * heads * depth; i += blockDim.x) {
                    const int q = i / depth, c = i % depth;
                    queries[c][q] = firstRow + q / heads < rows
                        ? Qwen4CudaToFloat(query[(uint64_t(firstRow) * heads + q) * dim + d + c]) : 0.f;
                }
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < depth; ++c) {
                float k[keysPerThread];
#pragma unroll
                for (int t = 0; t < keysPerThread; ++t) k[t] = keys[c][keyLane + t * 32];
#pragma unroll
                for (int q = 0; q < rowsPerThread * heads; ++q) {
                    const float v = queries[c][rowLane * heads + q];
#pragma unroll
                    for (int t = 0; t < keysPerThread; ++t)
                        dots[q][t] = __fmaf_rn(v, k[t], dots[q][t]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < rowsPerThread; ++r) {
            const int row = firstRow + rowLane + r;
            const int valid = queryStart < 0 ? blocks : min(blocks, (queryStart + row + 1) / compressRatio);
#pragma unroll
            for (int t = 0; t < keysPerThread; ++t) {
                const int key = firstKey + keyLane + t * 32;
                if (row < rows && key < valid) {
                    float score = 0.f;
#pragma unroll
                    for (int h = 0; h < heads; ++h) score += fmaxf(dots[r * heads + h][t], 0.f);
                    scores[uint64_t(row) * blocks + key] = score * (1.f / sqrtf(float(dim)));
                }
            }
        }
    }

    // SM70 WMMA FP16 QSA score prefill: 16 queries (64 head-rows) x 64 keys, 4 warps.
    // Uses SM70 WMMA FP32 accumulator layout where even/odd lane pairs hold all 4 heads of the same query.
    __global__ __launch_bounds__(128, 4) void Qwen4QSAScorePrefillSm70Kernel(
            const half * __restrict__ query, const float * __restrict__ compressedKeys,
            Qwen4IndexPages pages, float * __restrict__ scores,
            int rows, int blocks, int queryStart, int compressRatio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        constexpr int BQ = 16;
        constexpr int BK = 64;
        constexpr int HEADS = 4;
        constexpr int DIM = 128;
        constexpr int KD = 32;
        constexpr int STR = KD + 8;

        const int firstRow = blockIdx.y * BQ;
        const int firstKey = blockIdx.x * BK;
        if (queryStart >= 0 && firstKey >= (queryStart + min(rows, firstRow + BQ)) / compressRatio)
            return;

        __shared__ __align__(32) half shQ[BQ * HEADS][STR];
        __shared__ __align__(32) half shK[BK][STR];
        __shared__ int shPageRow[BK];

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;

        if (tid < BK) {
            const int gkey = firstKey + tid;
            shPageRow[tid] = gkey < blocks ? pages.Row(gkey) : -1;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

        const int qRow0 = tid >> 2;
        const int qCol = (tid & 3) << 3;
        const int kRow0 = tid >> 3;
        const int kCol = (tid & 7) << 2;

        for (int d = 0; d < DIM; d += KD) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int qr = qRow0 + s * 32;
                const int grow = firstRow + (qr >> 2);
                if (grow < rows) {
                    *reinterpret_cast<uint4 *>(&shQ[qr][qCol]) =
                        *reinterpret_cast<const uint4 *>(query + (uint64_t(firstRow) * HEADS + qr) * DIM + d + qCol);
                } else {
                    *reinterpret_cast<uint4 *>(&shQ[qr][qCol]) = make_uint4(0, 0, 0, 0);
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kr = kRow0 + s * 16;
                const int prow = shPageRow[kr];
                if (prow >= 0) {
                    const float4 fv = *reinterpret_cast<const float4 *>(compressedKeys + uint64_t(prow) * DIM + d + kCol);
                    half2 h0 = __floats2half2_rn(fv.x, fv.y);
                    half2 h1 = __floats2half2_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2 *>(&shK[kr][kCol]) = make_uint2(
                        *reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1));
                } else {
                    *reinterpret_cast<uint2 *>(&shK[kr][kCol]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < KD; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
                wmma::load_matrix_sync(qa, &shQ[warp * 16][kk], STR);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
                    wmma::load_matrix_sync(kb, &shK[j * 16][kk], STR);
                    wmma::mma_sync(acc[j], qa, kb, acc[j]);
                }
            }
            __syncthreads();
        }

        const int lr0 = (lane & 1) + ((lane & 4) << 1) + ((lane & 16) >> 2);
        const int lc0 = (lane & 2) + (lane & 8);
        const int qLocal = (warp << 2) + (lr0 >> 2);
        const int grow = firstRow + qLocal;
        if (grow >= rows) return;
        const int valid = queryStart < 0 ? blocks : min(blocks, (queryStart + grow + 1) / compressRatio);
        constexpr float invSqrtDim = 0.08838834764831845f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s0 = fmaxf(acc[j].x[0], 0.f) + fmaxf(acc[j].x[2], 0.f);
            float s1 = fmaxf(acc[j].x[1], 0.f) + fmaxf(acc[j].x[3], 0.f);
            float s4 = fmaxf(acc[j].x[4], 0.f) + fmaxf(acc[j].x[6], 0.f);
            float s5 = fmaxf(acc[j].x[5], 0.f) + fmaxf(acc[j].x[7], 0.f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 1);
            s5 += __shfl_xor_sync(0xffffffffu, s5, 1);
            if ((lane & 1) == 0) {
                const int baseKey = firstKey + j * 16 + lc0;
                float *out = scores + uint64_t(grow) * blocks;
                if (baseKey + 0 < valid) out[baseKey + 0] = s0 * invSqrtDim;
                if (baseKey + 1 < valid) out[baseKey + 1] = s1 * invSqrtDim;
                if (baseKey + 4 < valid) out[baseKey + 4] = s4 * invSqrtDim;
                if (baseKey + 5 < valid) out[baseKey + 5] = s5 * invSqrtDim;
            }
        }
#endif
    }

    // SM80+ Tensor-Core FP16->FP32 QSA score prefill: 32 queries (128 head-rows) x 64 keys, 8 warps.
    // Uses mma.sync.m16n8k16.f32.f16.f16.f32 with register-only 2-shuffle 4-head ReLU reduction.
    template <typename T>
    __global__ __launch_bounds__(256, 4) void Qwen4QSAScorePrefillSm80Kernel(
            const T * __restrict__ query, const float * __restrict__ compressedKeys,
            Qwen4IndexPages pages, float * __restrict__ scores,
            int rows, int blocks, int queryStart, int compressRatio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr int BQ = 32;
        constexpr int BK = 64;
        constexpr int HEADS = 4;
        constexpr int DIM = 128;
        constexpr int KD = 32;
        constexpr int STR = KD + 8;

        const int firstRow = blockIdx.y * BQ;
        const int firstKey = blockIdx.x * BK;
        if (queryStart >= 0 && firstKey >= (queryStart + min(rows, firstRow + BQ)) / compressRatio)
            return;

        __shared__ __align__(16) half shQ[BQ * HEADS][STR];
        __shared__ __align__(16) half shK[BK][STR];
        __shared__ int shPageRow[BK];

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;

        if (tid < BK) {
            const int gkey = firstKey + tid;
            shPageRow[tid] = gkey < blocks ? pages.Row(gkey) : -1;
        }
        __syncthreads();

        float acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
        }

        const int qaRow = warp * 16 + (lane & 15);
        const int qaColOff = (lane >> 4) * 8;
        const int kbRow = lane & 7;
        const int kbColOff = ((lane >> 3) & 1) * 8;
        const int kRow0 = tid >> 3;         // 0..31
        const int kCol = (tid & 7) << 2;    // 0, 4, ..., 28

        for (int d = 0; d < DIM; d += KD) {
            if constexpr (std::is_same_v<T, half>) {
                const int qRow0 = tid >> 2;       // 0..63
                const int qCol = (tid & 3) << 3;  // 0, 8, 16, 24
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int qr = qRow0 + s * 64;
                    const int grow = firstRow + (qr >> 2);
                    *reinterpret_cast<uint4 *>(&shQ[qr][qCol]) = (grow < rows)
                        ? *reinterpret_cast<const uint4 *>(query + (uint64_t(firstRow) * HEADS + qr) * DIM + d + qCol)
                        : make_uint4(0, 0, 0, 0);
                }
            } else {
                const int qRow0 = tid >> 3;       // 0..31
                const int qCol = (tid & 7) << 2;  // 0, 4, ..., 28
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int qr = qRow0 + s * 32;
                    const int grow = firstRow + (qr >> 2);
                    if (grow < rows) {
                        const float4 fv = *reinterpret_cast<const float4 *>(query + (uint64_t(firstRow) * HEADS + qr) * DIM + d + qCol);
                        half2 h0 = __floats2half2_rn(fv.x, fv.y);
                        half2 h1 = __floats2half2_rn(fv.z, fv.w);
                        *reinterpret_cast<uint2 *>(&shQ[qr][qCol]) = make_uint2(
                            *reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1));
                    } else {
                        *reinterpret_cast<uint2 *>(&shQ[qr][qCol]) = make_uint2(0, 0);
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int kr = kRow0 + s * 32;
                const int prow = shPageRow[kr];
                if (prow >= 0) {
                    const float4 fv = *reinterpret_cast<const float4 *>(compressedKeys + uint64_t(prow) * DIM + d + kCol);
                    half2 h0 = __floats2half2_rn(fv.x, fv.y);
                    half2 h1 = __floats2half2_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2 *>(&shK[kr][kCol]) = make_uint2(
                        *reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1));
                } else {
                    *reinterpret_cast<uint2 *>(&shK[kr][kCol]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < KD; kk += 16) {
                unsigned qa[4];
                const uint32_t qaAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&shQ[qaRow][kk + qaColOff]));
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(qa[0]), "=r"(qa[1]), "=r"(qa[2]), "=r"(qa[3])
                    : "r"(qaAddr));
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    unsigned kb[2];
                    const uint32_t kbAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&shK[j * 8 + kbRow][kk + kbColOff]));
                    asm volatile(
                        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(kb[0]), "=r"(kb[1])
                        : "r"(kbAddr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                        : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "r"(kb[0]), "r"(kb[1]));
                }
            }
            __syncthreads();
        }

        const int group = lane >> 2;     // 0..7: 0..3 -> q0,q2 heads 0..3; 4..7 -> q1,q3 heads 0..3
        const int pair = (lane & 3) * 2; // 0, 2, 4, 6
        const int q0Local = warp * 4 + (group >> 2);
        const int q2Local = q0Local + 2;
        const int grow0 = firstRow + q0Local;
        const int grow2 = firstRow + q2Local;
        const int valid0 = grow0 < rows ? (queryStart < 0 ? blocks : min(blocks, (queryStart + grow0 + 1) / compressRatio)) : 0;
        const int valid2 = grow2 < rows ? (queryStart < 0 ? blocks : min(blocks, (queryStart + grow2 + 1) / compressRatio)) : 0;
        constexpr float invSqrtDim = 0.08838834764831845f;

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s0 = fmaxf(acc[j][0], 0.0f);
            float s1 = fmaxf(acc[j][1], 0.0f);
            float s2 = fmaxf(acc[j][2], 0.0f);
            float s3 = fmaxf(acc[j][3], 0.0f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
            s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
            s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
            if ((group & 3) == 0) {
                const int key = firstKey + j * 8 + pair;
                if (grow0 < rows) {
                    float *out0 = scores + uint64_t(grow0) * blocks;
                    if (key < valid0) out0[key] = s0 * invSqrtDim;
                    if (key + 1 < valid0) out0[key + 1] = s1 * invSqrtDim;
                }
                if (grow2 < rows) {
                    float *out2 = scores + uint64_t(grow2) * blocks;
                    if (key < valid2) out2[key] = s2 * invSqrtDim;
                    if (key + 1 < valid2) out2[key + 1] = s3 * invSqrtDim;
                }
            }
        }
#endif
    }

    // Multi-SM (SM75+) Tensor Core HMMA QSA score prefill:
    // Four query heads per row, 8 warps (256 threads).
    // Uses m16n8k8 on SM75 and m16n8k16 on SM80+ with FP32 accumulation and
    // warp-shuffle 4-head ReLU reduction (zero SMEM reduction traffic).
    // Split each FP32 compressed key into a leading half and a half residual.
    template<int BQ, int BK>
    __global__ __launch_bounds__(256, 2) void Qwen4QSAScorePrefillHmmaKernel(
            const half * __restrict__ query, const float * __restrict__ compressedKeys,
            Qwen4IndexPages pages, float * __restrict__ scores,
            int rows, int blocks, int queryStart, int compressRatio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        static_assert(BQ % 16 == 0 && BK % 32 == 0 && BK <= 256);
        constexpr int HEADS = 4;
        constexpr int BM = BQ * HEADS;
        constexpr int DIM = 128;
        constexpr int KD = 32;
        constexpr int WARPS_M = 4;
        constexpr int WARPS_N = 2;
        constexpr int WM_TILES = (BM / WARPS_M) / 16;
        constexpr int WN_TILES = (BK / WARPS_N) / 8;

        const int firstRow = blockIdx.x * BQ;
        const int firstKey = blockIdx.y * BK;
        if (firstRow >= rows || firstKey >= blocks)
            return;
        if (queryStart >= 0 && firstKey >= (queryStart + min(rows, firstRow + BQ)) / compressRatio)
            return;

        __shared__ __align__(16) half shQ[BM][KD];
        __shared__ __align__(16) half shKHi[BK][KD];
        __shared__ __align__(16) half shKLo[BK][KD];
        __shared__ int shPageRow[BK];

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int warpM = warp >> 1;
        const int warpN = warp & 1;

        if (tid < BK) {
            const int gkey = firstKey + tid;
            shPageRow[tid] = gkey < blocks ? pages.Row(gkey) : -1;
        }
        __syncthreads();

        float acc[WM_TILES][WN_TILES][4];
#pragma unroll
        for (int m = 0; m < WM_TILES; ++m)
#pragma unroll
            for (int n = 0; n < WN_TILES; ++n)
                acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

        const int rA_off = lane & 15;
        const int cA_bit = lane >> 4;
        const int rB_off = lane & 7;
        const int cB_bit = (lane >> 3) & 1;

        constexpr int Q_ITERS = (BM * (KD / 8)) / 256;
        constexpr int K_ITERS = (BK * (KD / 4)) / 256;
        uint4 qReg[Q_ITERS];
        float4 kReg[K_ITERS];

        auto loadQReg = [&](int d) {
#pragma unroll
            for (int it = 0; it < Q_ITERS; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 2;
                const int chunk = i & 3;
                const int grow = firstRow + (r >> 2);
                qReg[it] = (grow < rows)
                    ? *reinterpret_cast<const uint4 *>(query + (uint64_t(firstRow) * HEADS + r) * DIM + d + chunk * 8)
                    : make_uint4(0, 0, 0, 0);
            }
        };
        auto loadKReg = [&](int d) {
#pragma unroll
            for (int it = 0; it < K_ITERS; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 3;
                const int f4 = i & 7;
                const int prow = shPageRow[r];
                kReg[it] = (prow >= 0)
                    ? *reinterpret_cast<const float4 *>(compressedKeys + uint64_t(prow) * DIM + d + f4 * 4)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        };
        auto storeQK = [&]() {
#pragma unroll
            for (int it = 0; it < Q_ITERS; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 2;
                const int chunk = i & 3;
                *reinterpret_cast<uint4 *>(&shQ[r][(chunk ^ (r & 3)) * 8]) = qReg[it];
            }
#pragma unroll
            for (int it = 0; it < K_ITERS; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 3;
                const int f4 = i & 7;
                const int chunk = f4 >> 1;
                const int sub = f4 & 1;
                const int dstChunk = chunk ^ (r & 3);
                const float4 fv = kReg[it];
                const half2 h0 = __floats2half2_rn(fv.x, fv.y);
                const half2 h1 = __floats2half2_rn(fv.z, fv.w);
                *reinterpret_cast<uint2 *>(&shKHi[r][dstChunk * 8 + sub * 4]) = make_uint2(
                    *reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const half2 l0 = __floats2half2_rn(fv.x - f0.x, fv.y - f0.y);
                const half2 l1 = __floats2half2_rn(fv.z - f1.x, fv.w - f1.y);
                *reinterpret_cast<uint2 *>(&shKLo[r][dstChunk * 8 + sub * 4]) = make_uint2(
                    *reinterpret_cast<const uint32_t *>(&l0), *reinterpret_cast<const uint32_t *>(&l1));
            }
        };

        loadQReg(0);
        loadKReg(0);
        storeQK();
        __syncthreads();

        for (int d = 0; d < DIM; d += KD) {
            if (d + KD < DIM) {
                loadQReg(d + KD);
                loadKReg(d + KD);
            }
#pragma unroll
            for (int kk = 0; kk < KD; kk += 16) {
                const int kc = kk >> 3;
                unsigned aFrag[WM_TILES][4];
#pragma unroll
                for (int m = 0; m < WM_TILES; ++m) {
                    const int rA = warpM * (WM_TILES * 16) + m * 16 + rA_off;
                    const int cA = (kc + cA_bit) ^ (rA & 3);
                    const uint32_t addrA = static_cast<uint32_t>(__cvta_generic_to_shared(&shQ[rA][cA * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(aFrag[m][0]), "=r"(aFrag[m][1]), "=r"(aFrag[m][2]), "=r"(aFrag[m][3])
                                 : "r"(addrA));
                }
#pragma unroll
                for (int n = 0; n < WN_TILES; n += 2) {
                    const int rB = warpN * (WN_TILES * 8) + n * 8 + rB_off + ((lane >> 4) * 8);
                    const int cB = (kc + cB_bit) ^ (rB & 3);
                    const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&shKHi[rB][cB * 8]));
                    unsigned b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrB));
#pragma unroll
                    for (int m = 0; m < WM_TILES; ++m) {
#if __CUDA_ARCH__ >= 800
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                     : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b0), "r"(b1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                                     : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b2), "r"(b3));
#else
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                            : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(b0), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b1));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                            : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(b2), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b3));
#endif
                    }
                    const uint32_t addrBL = static_cast<uint32_t>(__cvta_generic_to_shared(&shKLo[rB][cB * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrBL));
#pragma unroll
                    for (int m = 0; m < WM_TILES; ++m) {
#if __CUDA_ARCH__ >= 800
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                     : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b0), "r"(b1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                                     : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b2), "r"(b3));
#else
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                            : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(b0), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b1));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                            : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(b2), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b3));
#endif
                    }
                }
            }
            if (d + KD < DIM) {
                __syncthreads();
                storeQK();
                __syncthreads();
            }
        }

        const int groupID = lane >> 2;
        const int tidInGroup = lane & 3;
        const int headSub = groupID & 3;
        const int qHalf = groupID >> 2;
        constexpr float invSqrtDim = 0.08838834764831845f;

#pragma unroll
        for (int m = 0; m < WM_TILES; ++m) {
            const int qBase = firstRow + (warpM * WM_TILES + m) * 4;
            const int row0 = qBase + qHalf;
            const int row2 = qBase + qHalf + 2;
            const int valid0 = (row0 < rows) ? (queryStart < 0 ? blocks : min(blocks, (queryStart + row0 + 1) / compressRatio)) : 0;
            const int valid2 = (row2 < rows) ? (queryStart < 0 ? blocks : min(blocks, (queryStart + row2 + 1) / compressRatio)) : 0;
#pragma unroll
            for (int n = 0; n < WN_TILES; ++n) {
                float v0 = fmaxf(acc[m][n][0], 0.f);
                float v1 = fmaxf(acc[m][n][1], 0.f);
                float v2 = fmaxf(acc[m][n][2], 0.f);
                float v3 = fmaxf(acc[m][n][3], 0.f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
                if (headSub == 0) {
                    const int key0 = firstKey + warpN * (WN_TILES * 8) + n * 8 + tidInGroup * 2;
                    if constexpr (BQ != 64) {
                        // Keep the small Turing tiles within the register budget
                        // even when the score pitch is an odd number of floats.
                        if (key0 < valid0) scores[uint64_t(row0) * blocks + key0] = v0 * invSqrtDim;
                        if (key0 + 1 < valid0) scores[uint64_t(row0) * blocks + key0 + 1] = v1 * invSqrtDim;
                        if (key0 < valid2) scores[uint64_t(row2) * blocks + key0] = v2 * invSqrtDim;
                        if (key0 + 1 < valid2) scores[uint64_t(row2) * blocks + key0 + 1] = v3 * invSqrtDim;
                        continue;
                    }
                    if (key0 + 1 < valid0) {
                        float *dst0 = scores + uint64_t(row0) * blocks + key0;
                        if ((reinterpret_cast<uintptr_t>(dst0) & 7u) == 0u) {
                            *reinterpret_cast<float2 *>(dst0) = make_float2(v0 * invSqrtDim, v1 * invSqrtDim);
                        } else {
                            dst0[0] = v0 * invSqrtDim;
                            dst0[1] = v1 * invSqrtDim;
                        }
                    } else if (key0 < valid0) {
                        scores[uint64_t(row0) * blocks + key0] = v0 * invSqrtDim;
                    }
                    if (key0 + 1 < valid2) {
                        float *dst2 = scores + uint64_t(row2) * blocks + key0;
                        if ((reinterpret_cast<uintptr_t>(dst2) & 7u) == 0u) {
                            *reinterpret_cast<float2 *>(dst2) = make_float2(v2 * invSqrtDim, v3 * invSqrtDim);
                        } else {
                            dst2[0] = v2 * invSqrtDim;
                            dst2[1] = v3 * invSqrtDim;
                        }
                    } else if (key0 < valid2) {
                        scores[uint64_t(row2) * blocks + key0] = v2 * invSqrtDim;
                    }
                }
            }
        }
#endif
    }

    // Pre-split FP32 compressed keys into contiguous FP16 hi+lo halves once per layer.
    // Preserves the exact FP32 hi+lo arithmetic of Qwen4QSAScorePrefillHmmaKernel
    // while removing per-tile page lookups and redundant FP32->FP16 conversions.
    __global__ void Qwen4SplitCompressedKeysKernel(
            const float * __restrict__ compressedKeys, Qwen4IndexPages pages,
            half * __restrict__ kHi, half * __restrict__ kLo, int blocks) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= blocks * 32) return;
        const int block = idx >> 5;
        const int vecInBlock = idx & 31;
        const int physRow = pages.Row(block);
        const float4 fv = reinterpret_cast<const float4 *>(
            compressedKeys + uint64_t(physRow) * 128)[vecInBlock];
        const half2 h0 = __floats2half2_rn(fv.x, fv.y);
        const half2 h1 = __floats2half2_rn(fv.z, fv.w);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const half2 l0 = __floats2half2_rn(fv.x - f0.x, fv.y - f0.y);
        const half2 l1 = __floats2half2_rn(fv.z - f1.x, fv.w - f1.y);
        reinterpret_cast<uint2 *>(kHi)[idx] = {
            *reinterpret_cast<const uint32_t *>(&h0),
            *reinterpret_cast<const uint32_t *>(&h1)};
        reinterpret_cast<uint2 *>(kLo)[idx] = {
            *reinterpret_cast<const uint32_t *>(&l0),
            *reinterpret_cast<const uint32_t *>(&l1)};
    }

    // SM80+ 2-stage cp.async HMMA QSA score prefill operating on pre-split KHi/KLo.
    // Keeps full FP32 compressed-key precision (hi + lo) with 0 register spills
    // and 2 CTAs/SM (48 KB dynamic shared memory).
    __global__ __launch_bounds__(256, 2) void Qwen4QSAScorePrefillSplitCpAsyncKernel(
            const half * __restrict__ query,
            const half * __restrict__ kHi, const half * __restrict__ kLo,
            float * __restrict__ scores, int rows, int blocks,
            int queryStart, int compressRatio, int skipRowBlocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr int BQ = 64, BK = 64, HEADS = 4, BM = 256, DIM = 128, KD = 32;
        constexpr int WM = 4, WN = 4;

        const int firstRow = blockIdx.x * BQ;
        const int firstKey = blockIdx.y * BK;
        if (firstRow >= rows || firstKey >= blocks) return;
        const int maxValid = (queryStart < 0)
            ? blocks : min(blocks, (queryStart + min(rows, firstRow + BQ)) / compressRatio);
        if (firstKey >= maxValid) return;
        if (skipRowBlocks > 0 && maxValid <= skipRowBlocks) return;

        extern __shared__ __align__(16) uint8_t smemRaw[];
        half (*shQ)[BM][KD] = reinterpret_cast<half (*)[BM][KD]>(smemRaw);
        half (*shKHi)[BK][KD] = reinterpret_cast<half (*)[BK][KD]>(smemRaw + 32768);
        half (*shKLo)[BK][KD] = reinterpret_cast<half (*)[BK][KD]>(smemRaw + 40960);

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int warpM = warp >> 1;
        const int warpN = warp & 1;

        auto cpAsync16 = [](void *smemPtr, const void *globPtr, bool pred) {
            const uint32_t smemAddr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
            if (pred) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(smemAddr), "l"(globPtr));
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(smemAddr), "l"(globPtr));
            }
        };

        auto issueStage = [&](int st, int d) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 2;
                const int c = i & 3;
                cpAsync16(&shQ[st][r][(c ^ (r & 3)) * 8],
                          query + (uint64_t(firstRow) * HEADS + r) * DIM + d + c * 8,
                          firstRow + (r >> 2) < rows);
            }
            const int kr = tid >> 2;
            const int kc = tid & 3;
            const int kDstC = kc ^ (kr & 3);
            const bool kOk = (firstKey + kr) < blocks;
            const uint64_t kOff = uint64_t(firstKey + kr) * DIM + d + kc * 8;
            cpAsync16(&shKHi[st][kr][kDstC * 8], kHi + kOff, kOk);
            cpAsync16(&shKLo[st][kr][kDstC * 8], kLo + kOff, kOk);
            asm volatile("cp.async.commit_group;\n");
        };

        issueStage(0, 0);
        issueStage(1, KD);

        float acc[WM][WN][4];
#pragma unroll
        for (int m = 0; m < WM; ++m)
#pragma unroll
            for (int n = 0; n < WN; ++n)
                acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

        const int rA_off = lane & 15;
        const int cA_bit = lane >> 4;
        const int rB_off = (lane & 7) + ((lane >> 4) * 8);
        const int cB_bit = (lane >> 3) & 1;

#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int st = step & 1;
            if (step < 3) asm volatile("cp.async.wait_group 1;\n");
            else asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

#pragma unroll
            for (int k = 0; k < KD; k += 16) {
                unsigned a0[WM], a1[WM], a2[WM], a3[WM];
#pragma unroll
                for (int m = 0; m < WM; ++m) {
                    const int rA = warpM * 64 + m * 16 + rA_off;
                    const int cA = ((k >> 3) + cA_bit) ^ (rA & 3);
                    const uint32_t addrA = static_cast<uint32_t>(__cvta_generic_to_shared(&shQ[st][rA][cA * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0[m]), "=r"(a1[m]), "=r"(a2[m]), "=r"(a3[m]) : "r"(addrA));
                }
#pragma unroll
                for (int n = 0; n < WN; n += 2) {
                    const int rB = warpN * 32 + n * 8 + rB_off;
                    const int cB = ((k >> 3) + cB_bit) ^ (rB & 3);
                    unsigned b0, b1, b2, b3;
                    const uint32_t addrBH = static_cast<uint32_t>(__cvta_generic_to_shared(&shKHi[st][rB][cB * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrBH));
#pragma unroll
                    for (int m = 0; m < WM; ++m) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                     : "r"(a0[m]), "r"(a1[m]), "r"(a2[m]), "r"(a3[m]), "r"(b0), "r"(b1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                                     : "r"(a0[m]), "r"(a1[m]), "r"(a2[m]), "r"(a3[m]), "r"(b2), "r"(b3));
                    }
                    const uint32_t addrBL = static_cast<uint32_t>(__cvta_generic_to_shared(&shKLo[st][rB][cB * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrBL));
#pragma unroll
                    for (int m = 0; m < WM; ++m) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                     : "r"(a0[m]), "r"(a1[m]), "r"(a2[m]), "r"(a3[m]), "r"(b0), "r"(b1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                                     : "r"(a0[m]), "r"(a1[m]), "r"(a2[m]), "r"(a3[m]), "r"(b2), "r"(b3));
                    }
                }
            }
            if (step + 2 < 4) {
                __syncthreads();
                issueStage(st, (step + 2) * KD);
            }
        }

        const int groupID = lane >> 2;
        const int tidInGroup = lane & 3;
        const int headSub = groupID & 3;
        const int qHalf = groupID >> 2;
        constexpr float invSqrtDim = 0.08838834764831845f;

#pragma unroll
        for (int m = 0; m < WM; ++m) {
            const int qBase = firstRow + (warpM * WM + m) * 4;
            const int row0 = qBase + qHalf;
            const int row2 = qBase + qHalf + 2;
            const int valid0 = (row0 < rows) ? (queryStart < 0 ? blocks : min(blocks, (queryStart + row0 + 1) / compressRatio)) : 0;
            const int valid2 = (row2 < rows) ? (queryStart < 0 ? blocks : min(blocks, (queryStart + row2 + 1) / compressRatio)) : 0;
#pragma unroll
            for (int n = 0; n < WN; ++n) {
                float v0 = fmaxf(acc[m][n][0], 0.f);
                float v1 = fmaxf(acc[m][n][1], 0.f);
                float v2 = fmaxf(acc[m][n][2], 0.f);
                float v3 = fmaxf(acc[m][n][3], 0.f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
                if (headSub == 0) {
                    const int key0 = firstKey + warpN * 32 + n * 8 + tidInGroup * 2;
                    if (key0 + 1 < valid0) {
                        float *dst0 = scores + uint64_t(row0) * blocks + key0;
                        if ((reinterpret_cast<uintptr_t>(dst0) & 7u) == 0u) {
                            *reinterpret_cast<float2 *>(dst0) = make_float2(v0 * invSqrtDim, v1 * invSqrtDim);
                        } else {
                            dst0[0] = v0 * invSqrtDim;
                            dst0[1] = v1 * invSqrtDim;
                        }
                    } else if (key0 < valid0) {
                        scores[uint64_t(row0) * blocks + key0] = v0 * invSqrtDim;
                    }
                    if (key0 + 1 < valid2) {
                        float *dst2 = scores + uint64_t(row2) * blocks + key0;
                        if ((reinterpret_cast<uintptr_t>(dst2) & 7u) == 0u) {
                            *reinterpret_cast<float2 *>(dst2) = make_float2(v2 * invSqrtDim, v3 * invSqrtDim);
                        } else {
                            dst2[0] = v2 * invSqrtDim;
                            dst2[1] = v3 * invSqrtDim;
                        }
                    } else if (key0 < valid2) {
                        scores[uint64_t(row2) * blocks + key0] = v2 * invSqrtDim;
                    }
                }
            }
        }
#endif
    }

    template <int cachedItems, int threads = 256>
    __global__ __launch_bounds__(threads) void Qwen4QSARadixSelectKernel(
            const float *scores, int32_t *selectedBlocks,
            int rows, int blocks, int selectedK,
            int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        const int rowIndex = blockIdx.x;
        if (rowIndex >= rows) {
            return;
        }
        const float *row = scores + (uint64_t)rowIndex * blocks;
        int32_t *output = selectedBlocks +
                          (uint64_t)rowIndex * selectedK;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        const int rowBlocks = dynamicQueryStart >= 0
            ? (dynamicQueryStart + rowIndex + 1) / compressRatio
            : (decodeMeta == nullptr
                ? blocks : (decodeMeta[0] + 1) / compressRatio);
        Qwen4QSARadixSelectRow<cachedItems, threads>(row, output, rowBlocks, selectedK);
    }

    template <int THREADS = 512, int MAX_CAND = 2048>
    __global__ __launch_bounds__(THREADS, 2) void Qwen4QSARadixSelectFast2PassKernel(
            const float * __restrict__ scores, int32_t * __restrict__ selectedBlocks,
            int rows, int blocks, int selectedK,
            int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        const int rowIndex = blockIdx.x;
        if (rowIndex >= rows) return;
        const float *row = scores + (uint64_t)rowIndex * blocks;
        int32_t *output = selectedBlocks + (uint64_t)rowIndex * selectedK;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr ? decodeMeta[0] : queryStart;
        const int rowBlocks = dynamicQueryStart >= 0
            ? (dynamicQueryStart + rowIndex + 1) / compressRatio
            : (decodeMeta == nullptr ? blocks : (decodeMeta[0] + 1) / compressRatio);
        Qwen4QSARadixSelectFast2PassRow<THREADS, MAX_CAND>(row, output, rowBlocks, selectedK);
    }

    template <int THREADS>
    __device__ __forceinline__ uint32_t Qwen4QsaBlockScanExcl(
            uint32_t val, uint32_t *warpTotals, int tid) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        uint32_t x = val;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            uint32_t y = __shfl_up_sync(0xffffffffu, x, d);
            if (lane >= d) x += y;
        }
        if (lane == 31) warpTotals[warp] = x;
        __syncthreads();
        if (warp == 0) {
            constexpr int NW = THREADS / 32;
            uint32_t w = (lane < NW) ? warpTotals[lane] : 0u;
#pragma unroll
            for (int d = 1; d < NW; d <<= 1) {
                uint32_t y = __shfl_up_sync(0xffffffffu, w, d);
                if (lane >= d) w += y;
            }
            if (lane < NW) warpTotals[lane] = w;
        }
        __syncthreads();
        return ((warp > 0) ? warpTotals[warp - 1] : 0u) + x - val;
    }

    // Warp-bitonic sort of 512 int32s using 256 threads (2 elems/thread, 6 SMEM stages).
    __device__ __forceinline__ void Qwen4QsaSort512Block256(
            int32_t *buf, int32_t *tmp, int tid) {
        int32_t v0 = buf[tid * 2];
        int32_t v1 = buf[tid * 2 + 1];
        const int lane = tid & 31;
        auto cmpSwap = [](int32_t &a, int32_t &b, bool asc) {
            if ((a > b) == asc) { int32_t t = a; a = b; b = t; }
        };
        cmpSwap(v0, v1, ((tid * 2) & 2) == 0);
#pragma unroll
        for (int k = 4; k <= 64; k <<= 1) {
            const bool asc = ((tid * 2) & k) == 0;
            for (int j = k >> 1; j >= 2; j >>= 1) {
                const int d = j >> 1;
                const bool keepMin = (asc != ((lane & d) != 0));
                int32_t o0 = __shfl_xor_sync(0xffffffffu, v0, d);
                int32_t o1 = __shfl_xor_sync(0xffffffffu, v1, d);
                v0 = keepMin ? min(v0, o0) : max(v0, o0);
                v1 = keepMin ? min(v1, o1) : max(v1, o1);
            }
            cmpSwap(v0, v1, asc);
        }
        int32_t *cur = buf, *nxt = tmp;
        cur[tid * 2] = v0;
        cur[tid * 2 + 1] = v1;
        __syncthreads();
        for (int k = 128; k <= 512; k <<= 1) {
            const bool asc = ((tid * 2) & k) == 0;
            for (int j = k >> 1; j >= 64; j >>= 1) {
                const int p0 = tid * 2;
                const int q0 = p0 ^ j;
                const bool keepMin = (asc != (p0 > q0));
                v0 = keepMin ? min(cur[p0], cur[q0]) : max(cur[p0], cur[q0]);
                v1 = keepMin ? min(cur[p0 + 1], cur[q0 + 1]) : max(cur[p0 + 1], cur[q0 + 1]);
                if (j > 64) {
                    nxt[p0] = v0;
                    nxt[p0 + 1] = v1;
                    __syncthreads();
                    int32_t *s = cur; cur = nxt; nxt = s;
                }
            }
#pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                const bool keepMin = (asc != ((lane & d) != 0));
                int32_t o0 = __shfl_xor_sync(0xffffffffu, v0, d);
                int32_t o1 = __shfl_xor_sync(0xffffffffu, v1, d);
                v0 = keepMin ? min(v0, o0) : max(v0, o0);
                v1 = keepMin ? min(v1, o1) : max(v1, o1);
            }
            cmpSwap(v0, v1, asc);
            if (k < 512) {
                nxt[tid * 2] = v0;
                nxt[tid * 2 + 1] = v1;
                __syncthreads();
                int32_t *s = cur; cur = nxt; nxt = s;
            } else {
                buf[tid * 2] = v0;
                buf[tid * 2 + 1] = v1;
            }
        }
        __syncthreads();
    }

    // Warp-bitonic sort of 512 int32s using 512 threads (1 elem/thread, 10 SMEM stages).
    __device__ __forceinline__ void Qwen4QsaSort512Block512(
            int32_t *buf, int32_t *tmp, int tid, int selectedK) {
        const int lane = tid & 31;
        int32_t v = (tid < selectedK) ? buf[tid] : 0x7fffffff;
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool asc = (tid & k) == 0;
            for (int j = k >> 1; j > 0; j >>= 1) {
                const bool keepMin = (asc != ((lane & j) != 0));
                int32_t o = __shfl_xor_sync(0xffffffffu, v, j);
                v = keepMin ? min(v, o) : max(v, o);
            }
        }
        int32_t *cur = buf, *nxt = tmp;
        cur[tid] = v;
        __syncthreads();
        for (int k = 64; k <= 512; k <<= 1) {
            const bool asc = (tid & k) == 0;
            for (int j = k >> 1; j >= 32; j >>= 1) {
                const int ixj = tid ^ j;
                const bool keepMin = (asc != (tid > ixj));
                v = keepMin ? min(cur[tid], cur[ixj]) : max(cur[tid], cur[ixj]);
                if (j > 32) {
                    nxt[tid] = v;
                    __syncthreads();
                    int32_t *s = cur; cur = nxt; nxt = s;
                }
            }
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const bool keepMin = (asc != ((lane & j) != 0));
                int32_t o = __shfl_xor_sync(0xffffffffu, v, j);
                v = keepMin ? min(v, o) : max(v, o);
            }
            if (k < 512) {
                nxt[tid] = v;
                __syncthreads();
                int32_t *s = cur; cur = nxt; nxt = s;
            } else {
                buf[tid] = v;
            }
        }
        __syncthreads();
    }

    // 1-pass register-resident radix select + fused index expansion (compressRatio==4,
    // selectedK<=512, rowBlocks<=THREADS*16). Uses ~6 KB SMEM (high occupancy),
    // exact smallest-index tie-breaking, and eliminates selectedBlocks + ExpandIndices.
    template <int THREADS, int ITEMS = 16>
    __global__ __launch_bounds__(THREADS, 2) void Qwen4QSARadixSelectCompactRegFusedKernel(
            const float * __restrict__ scores, int32_t * __restrict__ indices,
            int rows, int scoreCapacity, int selectedK, int outputWidth,
            int queryStart, int keyLength) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const int rowIdx = blockIdx.x;
        if (rowIdx >= rows) return;
        const int tid = threadIdx.x;
        const int lane = tid & 31;

        const int visibleLength = queryStart >= 0 ? (queryStart + rowIdx + 1) : keyLength;
        const int rowBlocks = visibleLength >> 2;
        int32_t *dst = indices + uint64_t(rowIdx) * outputWidth;

        if (rowBlocks <= selectedK) {
            for (int col = tid; col < outputWidth; col += THREADS) {
                dst[col] = (col < visibleLength) ? col : -1;
            }
            return;
        }

        __shared__ uint32_t hist[1024];
        __shared__ int32_t outBuf[512];
        __shared__ uint32_t warpTotals[THREADS / 32];
        __shared__ uint32_t shPrefix, shRem, shBucket, shHiCount, shHasNeg;

        for (int i = tid; i < 1024; i += THREADS) hist[i] = 0;
        if (tid == 0) { shHasNeg = 0; shHiCount = 0; }
        __syncthreads();

        const float *row = scores + uint64_t(rowIdx) * scoreCapacity;
        const int vecCount = rowBlocks >> 2;
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        const int tailBase = vecCount << 2;
        const bool hasTail = aligned16 && (tailBase < rowBlocks);

        uint32_t regOrd[ITEMS];
        uint32_t tailOrd = 0u;
        uint32_t localNeg = 0u;

        auto bin10 = [&](uint32_t o) -> uint32_t {
            if (o < 0x80000000u) { localNeg = 1u; return 0u; }
            return (o >> 21) & 0x3FFu;
        };

        if (aligned16) {
#pragma unroll
            for (int g = 0; g < ITEMS / 4; ++g) {
                const int vi = tid + g * THREADS;
                if (vi < vecCount) {
                    const float4 v = row4[vi];
                    const uint32_t o0 = Qwen4QSAOrderedFloatBits(v.x);
                    const uint32_t o1 = Qwen4QSAOrderedFloatBits(v.y);
                    const uint32_t o2 = Qwen4QSAOrderedFloatBits(v.z);
                    const uint32_t o3 = Qwen4QSAOrderedFloatBits(v.w);
                    regOrd[g * 4 + 0] = o0;
                    regOrd[g * 4 + 1] = o1;
                    regOrd[g * 4 + 2] = o2;
                    regOrd[g * 4 + 3] = o3;
                    const uint32_t b0 = bin10(o0), b1 = bin10(o1), b2 = bin10(o2), b3 = bin10(o3);
                    if (b0 == b1 && b1 == b2 && b2 == b3) {
                        const unsigned m = __match_any_sync(__activemask(), b0);
                        if (lane == (__ffs(m) - 1)) atomicAdd(&hist[b0], 4u * __popc(m));
                    } else {
                        atomicAdd(&hist[b0], 1u);
                        atomicAdd(&hist[b1], 1u);
                        atomicAdd(&hist[b2], 1u);
                        atomicAdd(&hist[b3], 1u);
                    }
                } else {
                    regOrd[g * 4 + 0] = regOrd[g * 4 + 1] = regOrd[g * 4 + 2] = regOrd[g * 4 + 3] = 0u;
                }
            }
            if (hasTail && tailBase + tid < rowBlocks) {
                tailOrd = Qwen4QSAOrderedFloatBits(row[tailBase + tid]);
                atomicAdd(&hist[bin10(tailOrd)], 1u);
            }
        } else {
            for (int g = 0; g < ITEMS; ++g) {
                const int idx = tid + g * THREADS;
                if (idx < rowBlocks) {
                    const uint32_t o = Qwen4QSAOrderedFloatBits(row[idx]);
                    regOrd[g] = o;
                    atomicAdd(&hist[bin10(o)], 1u);
                } else {
                    regOrd[g] = 0u;
                }
            }
        }
        if (localNeg) atomicOr(&shHasNeg, 1u);
        __syncthreads();

        constexpr int BPT = 1024 / THREADS;
        const int baseBin = 1023 - tid * BPT;
        uint32_t lSum = 0, bv[BPT];
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            bv[j] = hist[baseBin - j];
            lSum += bv[j];
        }
        const uint32_t pfx = Qwen4QsaBlockScanExcl<THREADS>(lSum, warpTotals, tid);
        if (pfx < (uint32_t)selectedK && pfx + lSum >= (uint32_t)selectedK) {
            uint32_t acc = pfx;
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                if (acc < (uint32_t)selectedK && acc + bv[j] >= (uint32_t)selectedK) {
                    const uint32_t pb = baseBin - j;
                    shPrefix = (0x400u | pb) << 21;
                    shRem = (uint32_t)selectedK - acc;
                    shBucket = bv[j];
                    break;
                }
                acc += bv[j];
            }
        }
        __syncthreads();

        if (shHasNeg && shPrefix == 0x80000000u) {
            if (tid == 0) { shPrefix = 0; shRem = (uint32_t)selectedK; shBucket = (uint32_t)rowBlocks; }
            __syncthreads();
            for (int r = 0; r < 4; ++r) {
                if (shBucket <= 1u || shRem == shBucket) break;
                const int sh = 24 - r * 8;
                const uint32_t msk = (r == 0) ? 0u : (~0u << (32 - r * 8));
                if (tid < 256) hist[tid] = 0;
                __syncthreads();
                const uint32_t cp = shPrefix, cr = shRem;
                if (aligned16) {
#pragma unroll
                    for (int g = 0; g < ITEMS / 4; ++g) {
                        if (tid + g * THREADS < vecCount) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const uint32_t o = regOrd[g * 4 + c];
                                if ((o & msk) == cp) atomicAdd(&hist[(o >> sh) & 0xFFu], 1u);
                            }
                        }
                    }
                    if (hasTail && tailBase + tid < rowBlocks && (tailOrd & msk) == cp)
                        atomicAdd(&hist[(tailOrd >> sh) & 0xFFu], 1u);
                } else {
                    for (int g = 0; g < ITEMS; ++g)
                        if (tid + g * THREADS < rowBlocks && (regOrd[g] & msk) == cp)
                            atomicAdd(&hist[(regOrd[g] >> sh) & 0xFFu], 1u);
                }
                __syncthreads();
                const int b = 255 - tid;
                const uint32_t cv = (tid < 256) ? hist[b] : 0u;
                const uint32_t hi = Qwen4QsaBlockScanExcl<THREADS>(cv, warpTotals, tid);
                if (tid < 256 && hi < cr && hi + cv >= cr) {
                    shPrefix = cp | (uint32_t(b) << sh);
                    shRem = cr - hi;
                    shBucket = cv;
                }
                __syncthreads();
            }
        } else {
            constexpr int shifts[3] = {14, 7, 0};
            constexpr uint32_t masks[3] = {0xFFE00000u, 0xFFFFC000u, 0xFFFFFF80u};
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                if (shBucket <= 1u || shRem == shBucket) break;
                if (tid < 128) hist[tid] = 0;
                __syncthreads();
                const uint32_t cp = shPrefix, cr = shRem;
                if (aligned16) {
#pragma unroll
                    for (int g = 0; g < ITEMS / 4; ++g) {
                        if (tid + g * THREADS < vecCount) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const uint32_t o = regOrd[g * 4 + c];
                                if ((o & masks[r]) == cp) atomicAdd(&hist[(o >> shifts[r]) & 0x7Fu], 1u);
                            }
                        }
                    }
                    if (hasTail && tailBase + tid < rowBlocks && (tailOrd & masks[r]) == cp)
                        atomicAdd(&hist[(tailOrd >> shifts[r]) & 0x7Fu], 1u);
                } else {
                    for (int g = 0; g < ITEMS; ++g)
                        if (tid + g * THREADS < rowBlocks && (regOrd[g] & masks[r]) == cp)
                            atomicAdd(&hist[(regOrd[g] >> shifts[r]) & 0x7Fu], 1u);
                }
                __syncthreads();
                const int b = 127 - tid;
                const uint32_t cv = (tid < 128) ? hist[b] : 0u;
                const uint32_t hi = Qwen4QsaBlockScanExcl<THREADS>(cv, warpTotals, tid);
                if (tid < 128 && hi < cr && hi + cv >= cr) {
                    shPrefix = cp | (uint32_t(b) << shifts[r]);
                    shRem = cr - hi;
                    shBucket = cv;
                }
                __syncthreads();
            }
        }

        const uint32_t pivot = shPrefix;
        const bool takeAllGe = (shRem == shBucket);
        const uint32_t tiesNeeded = takeAllGe ? 0u : shRem;
        const uint32_t laneMaskLt = (1u << lane) - 1u;

        auto emitHi = [&](bool take, int32_t idx) {
            const unsigned m = __ballot_sync(0xffffffffu, take);
            if (m) {
                uint32_t base = 0;
                if (lane == 0) base = atomicAdd(&shHiCount, __popc(m));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (take) outBuf[base + __popc(m & laneMaskLt)] = idx;
            }
        };

        if (aligned16) {
#pragma unroll
            for (int g = 0; g < ITEMS / 4; ++g) {
                const int vi = tid + g * THREADS;
                const bool vOk = vi < vecCount;
                const int base = vi << 2;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t o = regOrd[g * 4 + c];
                    emitHi(vOk && (takeAllGe ? (o >= pivot) : (o > pivot)), base + c);
                }
            }
            if (hasTail) {
                const bool vOk = tailBase + tid < rowBlocks;
                emitHi(vOk && (takeAllGe ? (tailOrd >= pivot) : (tailOrd > pivot)), tailBase + tid);
            }
        } else {
            for (int g = 0; g < ITEMS; ++g) {
                const int idx = tid + g * THREADS;
                const uint32_t o = regOrd[g];
                emitHi((idx < rowBlocks) && (takeAllGe ? (o >= pivot) : (o > pivot)), idx);
            }
        }
        __syncthreads();

        if (tiesNeeded > 0) {
            if (tid == 0) { shPrefix = 0; shRem = tiesNeeded; }
            __syncthreads();
            for (int r = 0; r < 2; ++r) {
                const int sh = 7 - r * 7;
                const uint32_t msk = (r == 0) ? 0u : 0xFFFFFF80u;
                if (tid < 128) hist[tid] = 0;
                __syncthreads();
                const uint32_t cp = shPrefix, cr = shRem;
                if (aligned16) {
#pragma unroll
                    for (int g = 0; g < ITEMS / 4; ++g) {
                        const int vi = tid + g * THREADS;
                        if (vi < vecCount) {
                            const int base = vi << 2;
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                if (regOrd[g * 4 + c] == pivot && (((uint32_t)(base + c)) & msk) == cp)
                                    atomicAdd(&hist[((base + c) >> sh) & 0x7Fu], 1u);
                        }
                    }
                    if (hasTail && tailBase + tid < rowBlocks && tailOrd == pivot && (((uint32_t)(tailBase + tid)) & msk) == cp)
                        atomicAdd(&hist[((tailBase + tid) >> sh) & 0x7Fu], 1u);
                } else {
                    for (int g = 0; g < ITEMS; ++g) {
                        const int idx = tid + g * THREADS;
                        if (idx < rowBlocks && regOrd[g] == pivot && (((uint32_t)idx) & msk) == cp)
                            atomicAdd(&hist[(idx >> sh) & 0x7Fu], 1u);
                    }
                }
                __syncthreads();
                const uint32_t cv = (tid < 128) ? hist[tid] : 0u;
                const uint32_t lo = Qwen4QsaBlockScanExcl<THREADS>(cv, warpTotals, tid);
                if (tid < 128 && lo < cr && lo + cv >= cr) {
                    shPrefix = cp | (uint32_t(tid) << sh);
                    shRem = cr - lo;
                }
                __syncthreads();
            }
            const int32_t cutoff = (int32_t)shPrefix;
            if (aligned16) {
#pragma unroll
                for (int g = 0; g < ITEMS / 4; ++g) {
                    const int vi = tid + g * THREADS;
                    const bool vOk = vi < vecCount;
                    const int base = vi << 2;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        emitHi(vOk && regOrd[g * 4 + c] == pivot && (base + c) <= cutoff, base + c);
                }
                if (hasTail)
                    emitHi((tailBase + tid < rowBlocks) && tailOrd == pivot && (tailBase + tid) <= cutoff, tailBase + tid);
            } else {
                for (int g = 0; g < ITEMS; ++g) {
                    const int idx = tid + g * THREADS;
                    emitHi((idx < rowBlocks) && regOrd[g] == pivot && idx <= cutoff, idx);
                }
            }
            __syncthreads();
        }

        if constexpr (THREADS == 256) {
            if (tid * 2 >= selectedK) outBuf[tid * 2] = 0x7fffffff;
            if (tid * 2 + 1 >= selectedK) outBuf[tid * 2 + 1] = 0x7fffffff;
            __syncthreads();
            Qwen4QsaSort512Block256(outBuf, reinterpret_cast<int32_t *>(hist), tid);
        } else {
            Qwen4QsaSort512Block512(outBuf, reinterpret_cast<int32_t *>(hist), tid, selectedK);
        }

        const int selectedTokens = selectedK << 2;
        const int remainder = visibleLength - (rowBlocks << 2);
        for (int col = tid; col < selectedTokens; col += THREADS) {
            dst[col] = (outBuf[col >> 2] << 2) | (col & 3);
        }
        if (tid < outputWidth - selectedTokens) {
            dst[selectedTokens + tid] = (tid < remainder) ? ((rowBlocks << 2) + tid) : -1;
        }
#endif
    }

    // 2-pass streaming radix select + fused index expansion for long contexts
    // (rowBlocks > 8192, e.g. 64K/128K/200K, compressRatio==4, selectedK<=512).
    // Uses 2048-bin positive-fast histogram, warp-ballot scatter, 10-stage
    // warp-bitonic sort, and fused coalesced indices write.
    template <int THREADS = 512, int MAX_CAND = 2048>
    __global__ __launch_bounds__(THREADS, 2) void Qwen4QSARadixSelectStreamFusedKernel(
            const float * __restrict__ scores, int32_t * __restrict__ indices,
            int rows, int scoreCapacity, int selectedK, int outputWidth,
            int queryStart, int keyLength) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const int rowIdx = blockIdx.x;
        if (rowIdx >= rows) return;
        const int tid = threadIdx.x;
        const int lane = tid & 31;

        const int visibleLength = queryStart >= 0 ? (queryStart + rowIdx + 1) : keyLength;
        const int rowBlocks = visibleLength >> 2;
        int32_t *dst = indices + uint64_t(rowIdx) * outputWidth;

        if (rowBlocks <= selectedK) {
            for (int col = tid; col < outputWidth; col += THREADS) {
                dst[col] = (col < visibleLength) ? col : -1;
            }
            return;
        }

        // On Turing keep two CTAs in 64 KiB. Use finer bins for ordinary
        // positive scores, then resolve the remaining bits exactly. Clamped
        // end bins always take the full 32-bit selection path.
        constexpr bool fine = __CUDA_ARCH__ == 750;
        constexpr int BINS = 2048, candidates = fine ? 3072 : MAX_CAND;
        constexpr int tagShift = fine ? 16 : 20;
        constexpr uint32_t tagBase = fine ? 0xbc00u : 0x800u;
        union SharedMem {
            uint32_t hist[BINS];
            struct {
                uint32_t candKey[candidates];
                int32_t  candIdx[candidates];
            } cand;
        };
        __shared__ SharedMem sm;
        __shared__ uint32_t subHist[256];
        __shared__ int32_t outBuf[512];
        __shared__ uint32_t warpTotals[THREADS / 32];
        __shared__ uint32_t shPivotBin, shStrictHigher, shBucketCount, shHiCount, shCandCount;
        __shared__ uint32_t shPrefix, shRem, shHasNeg;

        for (int i = tid; i < BINS; i += THREADS) sm.hist[i] = 0;
        if (tid == 0) { shHasNeg = 0; shHiCount = 0; shCandCount = 0; }
        __syncthreads();

        const float *row = scores + uint64_t(rowIdx) * scoreCapacity;
        const int vecCount = rowBlocks >> 2;
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        const int tailBase = vecCount << 2;
        uint32_t localNeg = 0u;

        auto bin11 = [&](uint32_t o) -> uint32_t {
            if constexpr (fine) return min(BINS - 1, max(0, int(o >> tagShift) - int(tagBase)));
            if (o < 0x80000000u) { localNeg = 1u; return 0u; }
            return (o >> 20) & 0x7FFu;
        };

        if (aligned16) {
            for (int vi = tid; vi < vecCount; vi += THREADS) {
                const float4 v = row4[vi];
                const uint32_t b0 = bin11(Qwen4QSAOrderedFloatBits(v.x));
                const uint32_t b1 = bin11(Qwen4QSAOrderedFloatBits(v.y));
                const uint32_t b2 = bin11(Qwen4QSAOrderedFloatBits(v.z));
                const uint32_t b3 = bin11(Qwen4QSAOrderedFloatBits(v.w));
                if (b0 == b1 && b1 == b2 && b2 == b3) {
                    const unsigned m = __match_any_sync(__activemask(), b0);
                    if (lane == (__ffs(m) - 1)) atomicAdd(&sm.hist[b0], 4u * __popc(m));
                } else {
                    atomicAdd(&sm.hist[b0], 1u);
                    atomicAdd(&sm.hist[b1], 1u);
                    atomicAdd(&sm.hist[b2], 1u);
                    atomicAdd(&sm.hist[b3], 1u);
                }
            }
            if (tailBase + tid < rowBlocks) {
                atomicAdd(&sm.hist[bin11(Qwen4QSAOrderedFloatBits(row[tailBase + tid]))], 1u);
            }
        } else {
            for (int i = tid; i < rowBlocks; i += THREADS) {
                atomicAdd(&sm.hist[bin11(Qwen4QSAOrderedFloatBits(row[i]))], 1u);
            }
        }
        if (localNeg) atomicOr(&shHasNeg, 1u);
        __syncthreads();

        constexpr int BPT = BINS / THREADS;
        const int baseBin = (BINS - 1) - tid * BPT;
        uint32_t lSum = 0, bv[BPT];
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            bv[j] = sm.hist[baseBin - j];
            lSum += bv[j];
        }
        const uint32_t pfx = Qwen4QsaBlockScanExcl<THREADS>(lSum, warpTotals, tid);
        if (pfx < (uint32_t)selectedK && pfx + lSum >= (uint32_t)selectedK) {
            uint32_t acc = pfx;
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                if (acc < (uint32_t)selectedK && acc + bv[j] >= (uint32_t)selectedK) {
                    shPivotBin = baseBin - j;
                    shStrictHigher = acc;
                    shBucketCount = bv[j];
                    break;
                }
                acc += bv[j];
            }
        }
        __syncthreads();

        const uint32_t pivotBin = shPivotBin;
        const uint32_t bucketCount = shBucketCount;
        const uint32_t laneMaskLt = (1u << lane) - 1u;

        auto emitBallotHi = [&](bool isHi, int32_t idx) {
            const unsigned m = __ballot_sync(0xffffffffu, isHi);
            if (m) {
                uint32_t base = 0;
                if (lane == 0) base = atomicAdd(&shHiCount, __popc(m));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (isHi) outBuf[base + __popc(m & laneMaskLt)] = idx;
            }
        };
        auto emitBallotCand = [&](bool isEq, uint32_t ord, int32_t idx) {
            const unsigned m = __ballot_sync(0xffffffffu, isEq);
            if (m) {
                uint32_t base = 0;
                if (lane == 0) base = atomicAdd(&shCandCount, __popc(m));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (isEq) {
                    const uint32_t p = base + __popc(m & laneMaskLt);
                    sm.cand.candKey[p] = ord;
                    sm.cand.candIdx[p] = idx;
                }
            }
        };

        const bool exactBin = fine ? pivotBin > 0 && pivotBin < BINS - 1 : pivotBin > 0 || !shHasNeg;
        if (bucketCount <= candidates && exactBin) {
            const uint32_t pivTag = tagBase + pivotBin;
            if (aligned16) {
                const int fullIters = (vecCount + THREADS - 1) / THREADS;
                for (int it = 0; it < fullIters; ++it) {
                    const int vi = tid + it * THREADS;
                    const bool ok = vi < vecCount;
                    const int base = vi << 2;
                    float4 v = ok ? row4[vi] : make_float4(0.f, 0.f, 0.f, 0.f);
                    const uint32_t o[4] = {
                        Qwen4QSAOrderedFloatBits(v.x), Qwen4QSAOrderedFloatBits(v.y),
                        Qwen4QSAOrderedFloatBits(v.z), Qwen4QSAOrderedFloatBits(v.w)
                    };
                    const uint32_t t0 = o[0] >> tagShift;
                    const uint32_t t1 = o[1] >> tagShift;
                    const uint32_t t2 = o[2] >> tagShift;
                    const uint32_t t3 = o[3] >> tagShift;
                    const uint32_t tMax = max(max(t0, t1), max(t2, t3));
                    if (__any_sync(0xffffffffu, ok && (tMax >= pivTag))) {
                        const uint32_t t[4] = {t0, t1, t2, t3};
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            emitBallotHi(ok && (t[c] > pivTag), base + c);
                            emitBallotCand(ok && (t[c] == pivTag), o[c], base + c);
                        }
                    }
                }
                if (tailBase < rowBlocks) {
                    const bool ok = tailBase + tid < rowBlocks;
                    const uint32_t o = ok ? Qwen4QSAOrderedFloatBits(row[tailBase + tid]) : 0u;
                    const uint32_t tg = o >> tagShift;
                    if (__any_sync(0xffffffffu, ok && (tg >= pivTag))) {
                        emitBallotHi(ok && (tg > pivTag), tailBase + tid);
                        emitBallotCand(ok && (tg == pivTag), o, tailBase + tid);
                    }
                }
            } else {
                const int fullIters = (rowBlocks + THREADS - 1) / THREADS;
                for (int it = 0; it < fullIters; ++it) {
                    const int idx = tid + it * THREADS;
                    const bool ok = idx < rowBlocks;
                    const uint32_t o = ok ? Qwen4QSAOrderedFloatBits(row[idx]) : 0u;
                    const uint32_t tg = o >> tagShift;
                    emitBallotHi(ok && (tg > pivTag), idx);
                    emitBallotCand(ok && (tg == pivTag), o, idx);
                }
            }
            __syncthreads();

            const uint32_t candN = shCandCount;
            const uint32_t need = (uint32_t)selectedK - shHiCount;
            if (need == candN) {
                for (uint32_t i = tid; i < candN; i += THREADS)
                    outBuf[shHiCount + i] = sm.cand.candIdx[i];
            } else {
                if (tid == 0) { shPrefix = pivTag << tagShift; shRem = need; }
                __syncthreads();
                constexpr int shifts[3] = {16, 8, 0};
                constexpr uint32_t masks[3] = {0xfff00000u, 0xffff0000u, 0xffffff00u};
                constexpr uint32_t bitMask[3] = {0x0fu, 0xffu, 0xffu};
#pragma unroll
                for (int r = fine ? 1 : 0; r < 3; ++r) {
                    const int nb = (r == 0) ? 16 : 256;
                    if (tid < nb) subHist[tid] = 0;
                    __syncthreads();
                    const uint32_t curP = shPrefix, curRem = shRem;
                    for (uint32_t i = tid; i < candN; i += THREADS) {
                        const uint32_t k = sm.cand.candKey[i];
                        if ((k & masks[r]) == curP)
                            atomicAdd(&subHist[(k >> shifts[r]) & bitMask[r]], 1u);
                    }
                    __syncthreads();
                    const int b = (nb - 1) - tid;
                    const uint32_t c = (tid < nb) ? subHist[b] : 0u;
                    const uint32_t hi = Qwen4QsaBlockScanExcl<THREADS>(c, warpTotals, tid);
                    if (tid < nb && hi < curRem && hi + c >= curRem) {
                        shPrefix = curP | (uint32_t(b) << shifts[r]);
                        shRem = curRem - hi;
                    }
                    __syncthreads();
                }
                const uint32_t pivot = shPrefix;
                if (tid == 0) shBucketCount = 0;
                __syncthreads();
                for (uint32_t i = tid; i < candN; i += THREADS) {
                    const uint32_t k = sm.cand.candKey[i];
                    if (k > pivot) {
                        const uint32_t pos = atomicAdd(&shHiCount, 1u);
                        outBuf[pos] = sm.cand.candIdx[i];
                    } else if (k == pivot) {
                        atomicAdd(&shBucketCount, 1u);
                    }
                }
                __syncthreads();
                const uint32_t tiesNeeded = (uint32_t)selectedK - shHiCount;
                const uint32_t eqCount = shBucketCount;
                if (tiesNeeded > 0) {
                    if (tiesNeeded == eqCount) {
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            if (sm.cand.candKey[i] == pivot) {
                                const uint32_t pos = atomicAdd(&shHiCount, 1u);
                                outBuf[pos] = sm.cand.candIdx[i];
                            }
                        }
                    } else {
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            sm.cand.candKey[i] = (sm.cand.candKey[i] == pivot)
                                ? (uint32_t)sm.cand.candIdx[i] : 0xffffffffu;
                        }
                        __syncthreads();
                        if (tid == 0) { shPrefix = 0; shRem = tiesNeeded; }
                        __syncthreads();
                        for (int r = 0; r < 4; ++r) {
                            const int sh = 24 - r * 8;
                            const uint32_t msk = (r == 0) ? 0u : (~0u << (32 - r * 8));
                            if (tid < 256) subHist[tid] = 0;
                            __syncthreads();
                            const uint32_t curP = shPrefix, curRem = shRem;
                            for (uint32_t i = tid; i < candN; i += THREADS) {
                                const uint32_t idx = sm.cand.candKey[i];
                                if (idx != 0xffffffffu && (idx & msk) == curP)
                                    atomicAdd(&subHist[(idx >> sh) & 0xffu], 1u);
                            }
                            __syncthreads();
                            const uint32_t c = (tid < 256) ? subHist[tid] : 0u;
                            const uint32_t lo = Qwen4QsaBlockScanExcl<THREADS>(c, warpTotals, tid);
                            if (tid < 256 && lo < curRem && lo + c >= curRem) {
                                shPrefix = curP | (uint32_t(tid) << sh);
                                shRem = curRem - lo;
                            }
                            __syncthreads();
                        }
                        const uint32_t cutoffIdx = shPrefix;
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            const uint32_t idx = sm.cand.candKey[i];
                            if (idx <= cutoffIdx) {
                                const uint32_t pos = atomicAdd(&shHiCount, 1u);
                                outBuf[pos] = (int32_t)idx;
                            }
                        }
                    }
                }
            }
        } else {
            // Streaming radix fallback for overflow and saturated bins.
            if (tid == 0) { shPrefix = 0; shRem = (uint32_t)selectedK; }
            __syncthreads();
            for (int r = 0; r < 4; ++r) {
                const int sh = 24 - r * 8;
                const uint32_t msk = (r == 0) ? 0u : (~0u << (32 - r * 8));
                if (tid < 256) subHist[tid] = 0;
                __syncthreads();
                const uint32_t cp = shPrefix, cr = shRem;
                for (int i = tid; i < rowBlocks; i += THREADS) {
                    const uint32_t o = Qwen4QSAOrderedFloatBits(row[i]);
                    if ((o & msk) == cp) {
                        const unsigned tag = (o >> sh) & 0xffu;
                        const unsigned match = __match_any_sync(__activemask(), tag);
                        if (lane == __ffs(match) - 1) atomicAdd(&subHist[tag], __popc(match));
                    }
                }
                __syncthreads();
                const int b = 255 - tid;
                const uint32_t c = (tid < 256) ? subHist[b] : 0u;
                const uint32_t hi = Qwen4QsaBlockScanExcl<THREADS>(c, warpTotals, tid);
                if (tid < 256 && hi < cr && hi + c >= cr) {
                    shPrefix = cp | (uint32_t(b) << sh);
                    shRem = cr - hi;
                }
                __syncthreads();
            }
            const uint32_t pivot = shPrefix;
            const int fullIters = (rowBlocks + THREADS - 1) / THREADS;
            for (int it = 0; it < fullIters; ++it) {
                const int idx = tid + it * THREADS;
                const bool ok = idx < rowBlocks;
                const uint32_t o = ok ? Qwen4QSAOrderedFloatBits(row[idx]) : 0u;
                emitBallotHi(ok && (o > pivot), idx);
            }
            __syncthreads();
            // Walk ties in ascending logical order. The exclusive scan
            // includes one count per warp; the last lane sees the total.
            for (int it = 0; it < fullIters; ++it) {
                const int idx = tid + it * THREADS;
                const bool eq = idx < rowBlocks && Qwen4QSAOrderedFloatBits(row[idx]) == pivot;
                const unsigned bits = __ballot_sync(0xffffffffu, eq);
                const unsigned less = Qwen4QsaBlockScanExcl<THREADS>(lane == 0 ? __popc(bits) : 0,
                                                                     warpTotals, tid);
                const unsigned rank = __shfl_sync(0xffffffffu, less, 0) + __popc(bits & laneMaskLt);
                const unsigned base = shHiCount;
                if (eq && base + rank < selectedK) outBuf[base + rank] = idx;
                __syncthreads();
                if (tid == THREADS - 1) shHiCount += less;
                __syncthreads();
                if (shHiCount >= selectedK) break;
            }
        }
        __syncthreads();

        Qwen4QsaSort512Block512(outBuf, reinterpret_cast<int32_t *>(sm.hist), tid, selectedK);

        const int selectedTokens = selectedK << 2;
        const int remainder = visibleLength - (rowBlocks << 2);
        for (int col = tid; col < selectedTokens; col += THREADS) {
            dst[col] = (outBuf[col >> 2] << 2) | (col & 3);
        }
        if (tid < outputWidth - selectedTokens) {
            dst[selectedTokens + tid] = (tid < remainder) ? ((rowBlocks << 2) + tid) : -1;
        }
#endif
    }

    __global__ void Qwen4QSAExpandIndicesKernel(
            const int32_t *selectedBlocks, int32_t *indices,
            int rows, int selectedK, int compressRatio,
            int completeBlocks, int keyLength, int outputWidth,
            int queryStart, const int32_t *decodeMeta,
            const int32_t *pageTable = nullptr, int pageLen = 0) {
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        if (decodeMeta != nullptr) {
            keyLength = decodeMeta[0] + 1;
            completeBlocks = keyLength / compressRatio;
        }
        const uint64_t total = (uint64_t)rows * outputWidth;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int row = item / outputWidth;
            const int column = item - (uint64_t)row * outputWidth;
            const int visibleLength = dynamicQueryStart >= 0
                ? dynamicQueryStart + row + 1 : keyLength;
            const int rowBlocks = dynamicQueryStart >= 0
                ? visibleLength / compressRatio : completeBlocks;
            const int selectedTokens = min(selectedK, rowBlocks) *
                                       compressRatio;
            if (column < selectedTokens) {
                const int block = selectedBlocks[
                    (uint64_t)row * selectedK + column / compressRatio];
                indices[item] = block * compressRatio +
                                column % compressRatio;
            } else {
                const int tail = column - selectedTokens;
                const int remainder = visibleLength -
                                      rowBlocks * compressRatio;
                indices[item] = tail < remainder
                    ? rowBlocks * compressRatio + tail : -1;
            }
            if (pageTable != nullptr && indices[item] >= 0) {
                const int token = indices[item];
                indices[item] = pageTable[token / pageLen] * pageLen + token % pageLen;
            }
        }
    }

    template <typename T>
    __global__ void Qwen4QSAFillMaskKernel(T *mask, uint64_t count) {
        for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x +
                              threadIdx.x;
             index < count; index += (uint64_t)blockDim.x * gridDim.x) {
            mask[index] = Qwen4CudaFromFloat<T>(1.0f);
        }
    }

    template <typename T>
    __global__ void Qwen4QSAScatterMaskKernel(
            const int32_t *indices, T *mask, int rows,
            int width, int keyLength) {
        const int count = rows * width;
        for (int index = blockIdx.x * blockDim.x + threadIdx.x;
             index < count; index += blockDim.x * gridDim.x) {
            const int row = index / width;
            const int token = indices[index];
            if (token >= 0 && token < keyLength) {
                mask[(uint64_t)row * keyLength + token] =
                    Qwen4CudaFromFloat<T>(0.0f);
            }
        }
    }

    __global__ void Qwen4QSAAppendGraphKernel(
            const float *rawKey, const float *position,
            const int32_t *decodeMeta, float *tailKeys,
            float *tailPositions, int headDim, int tokenOffset,
            int compressRatio, const int32_t *validRows) {
        if (validRows && tokenOffset >= *validRows) return;
        const int slot = (decodeMeta[0] + tokenOffset) % compressRatio;
        for (int column = threadIdx.x; column < headDim;
             column += blockDim.x) {
            tailKeys[(uint64_t)slot * headDim + column] =
                rawKey[column];
        }
        if (threadIdx.x == 0) {
            tailPositions[slot] = position[0];
        }
    }

    __global__ void Qwen4QSACommitGraphKernel(
            const float *compressedKey, const int32_t *decodeMeta,
            float *compressedKeys, Qwen4IndexPages pages, int headDim, int compressRatio,
            int tokenOffset, int compressedCapacity, const int32_t *validRows) {
        if (validRows && tokenOffset >= *validRows) return;
        const int keyLength = decodeMeta[0] + tokenOffset + 1;
        if (keyLength % compressRatio != 0) {
            return;
        }
        const int block = keyLength / compressRatio - 1;
        if (block < 0 || block >= compressedCapacity) {
            return;
        }
        for (int column = threadIdx.x; column < headDim;
             column += blockDim.x) {
            compressedKeys[(uint64_t)pages.Row(block) * headDim + column] =
                compressedKey[column];
        }
    }

    // Append up to one compression group's worth of rows. Both ordinary
    // decode and verification retain the separate operators' accumulation,
    // RMSNorm reduction and RoPE arithmetic when a group becomes complete.
    template<bool FullGroups = false>
    __global__ __launch_bounds__(64)
    void Qwen4QSAAppendCompress4ExactKernel(
            const float *rawKeys, const float *positions,
            const float *normWeight, float ropeTheta,
            const int32_t *decodeMeta, int previousLength,
            float *tailKeys,
            float *tailPositions, float *compressedKeys,
            int compressedCapacity, int sequence, float eps, const int32_t *validRows,
            Qwen4IndexPages pages = {}, int positionStride = 0, int axes = 1,
            int sectionH = 0, int sectionW = 0) {
        if constexpr (FullGroups) {
            if (blockIdx.x) {
                const int offset = int(blockIdx.x) * 4 - previousLength % 4;
                rawKeys += uint64_t(offset) * 128;
                positions += offset;
                previousLength += offset;
            }
        }
        if (validRows) sequence = min(sequence, *validRows);
        constexpr int kSequence = 4;
        constexpr int kHeadDim = 128;
        constexpr int kRotaryPart = 64;
        constexpr int kThreads = 64;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int baseLength = decodeMeta == nullptr
            ? previousLength : decodeMeta[0];
        const int oldTail = baseLength & (kSequence - 1);
        const int commitToken = kSequence - oldTail - 1;

        __shared__ __align__(16) float averaged[kHeadDim];
        __shared__ __align__(16) float normalized[kHeadDim];
        __shared__ float warpSums[2];
        __shared__ float scale;
        __shared__ int ropeIndex[3];
        __shared__ int commitBlock;

        if (oldTail + sequence >= kSequence) {
            // Reconstruct the tail exactly as it appears immediately after the
            // row that closes this compression group.  Slots before oldTail are
            // the persistent old tail; the rest come from the new token rows.
            for (int column = tid; column < kHeadDim;
                 column += kThreads) {
                float pooled = oldTail > 0
                    ? tailKeys[column]
                    : rawKeys[column];
#pragma unroll
                for (int slot = 1; slot < kSequence; slot++) {
                    const float member = slot < oldTail
                        ? tailKeys[(uint64_t)slot * kHeadDim + column]
                        : rawKeys[(uint64_t)(slot - oldTail) * kHeadDim +
                                  column];
                    pooled += member * 1.0f;
                }
                averaged[column] = pooled * (1.0f / (float)kSequence);
            }
            if (tid == 0) {
                for (int axis = 0; axis < axes; ++axis)
                    ropeIndex[axis] = int(oldTail ? tailPositions[axis] : positions[axis * positionStride]);
                commitBlock =
                    (baseLength + commitToken + 1) / kSequence - 1;
            }
            __syncthreads();

            // Match FastllmRMSNormKernelInner1<64>(float, channels=128):
            // lanes 0..31 each reduce one float4, the second warp contributes 0,
            // and warp 0 performs the same two-warp final reduction.
            float sum2 = 0.0f;
            if (tid < kHeadDim / 4) {
                const float4 value =
                    reinterpret_cast<const float4 *>(averaged)[tid];
                sum2 += value.x * value.x + value.y * value.y +
                        value.z * value.z + value.w * value.w;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum2 += __shfl_down_sync(0xffffffffu, sum2, offset);
            }
            if (lane == 0) {
                warpSums[warp] = sum2;
            }
            __syncthreads();
            if (warp == 0) {
                float value = lane < 2 ? warpSums[lane] : 0.0f;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    value += __shfl_down_sync(
                        0xffffffffu, value, offset);
                }
                if (lane == 0) {
                    scale = rsqrtf(value / kHeadDim + eps);
                }
            }
            __syncthreads();

            if (tid < kHeadDim / 4) {
                const float4 value =
                    reinterpret_cast<const float4 *>(averaged)[tid];
                const float4 weight =
                    reinterpret_cast<const float4 *>(normWeight)[tid];
                float4 output;
                output.x = value.x * scale * weight.x;
                output.y = value.y * scale * weight.y;
                output.z = value.z * scale * weight.z;
                output.w = value.w * scale * weight.w;
                reinterpret_cast<float4 *>(normalized)[tid] = output;
            }
            __syncthreads();

            if (commitBlock >= 0 && commitBlock < compressedCapacity) {
                const int block = pages.Row(commitBlock);
                if (tid < kRotaryPart / 2) {
                    const float angle = FastllmPreciseRopeAngle(
                        (float)ropeIndex[axes == 3 && tid % 3 == 1 && tid < 3 * sectionH ? 1 :
                                            axes == 3 && tid % 3 == 2 && tid < 3 * sectionW ? 2 : 0],
                        tid, kRotaryPart, ropeTheta);
                    const float currentSin = sinf(angle);
                    const float currentCos = cosf(angle);
                    const float low = normalized[tid];
                    const float high = normalized[
                        tid + kRotaryPart / 2];
                    compressedKeys[(uint64_t)block * kHeadDim + tid] =
                        low * currentCos - high * currentSin;
                    compressedKeys[(uint64_t)block * kHeadDim + tid +
                                   kRotaryPart / 2] =
                        low * currentSin + high * currentCos;
                }
                compressedKeys[(uint64_t)block * kHeadDim +
                               kRotaryPart + tid] =
                    normalized[kRotaryPart + tid];
            }
            __syncthreads();
        }

        if constexpr (FullGroups) return;
        // Only the incoming rows overwrite tail slots. Delay these writes
        // until compression has consumed the old prefix, if any.
        for (int item = tid; item < sequence * kHeadDim;
             item += kThreads) {
            const int token = item / kHeadDim;
            const int column = item - token * kHeadDim;
            const int slot = (oldTail + token) & (kSequence - 1);
            tailKeys[(uint64_t)slot * kHeadDim + column] =
                rawKeys[(uint64_t)token * kHeadDim + column];
        }
        if (tid < sequence) {
            const int slot = (oldTail + tid) & (kSequence - 1);
            tailPositions[slot] = positions[tid];
        }
    }

} // namespace

static bool Qwen4SelectBlocksRaw(const float *scores, int32_t *selectedBlocks,
        int rows, int scoreCapacity, int selectedK, int queryStart,
        int compressRatio, const int32_t *decodeMeta) {
    // Bound the per-thread row cache as capacity grows. Wider blocks spread
    // long decode rows across more warps; batched prefill uses the 2-pass
    // 12-bit radix selector on SM70+ for large candidate counts. Dispatch uses
    // physical capacity so graph replay can advance the logical length safely.
    if (rows > 1 && decodeMeta == nullptr) {
        if (selectedK > 0 && selectedK <= 512 && scoreCapacity >= 2048 &&
            Qwen4HasKernelImage<Qwen4QSARadixSelectFast2PassKernel<512, 2048>, 70>()) {
            Qwen4QSARadixSelectFast2PassKernel<512, 2048><<<rows, 512, 0, cudaStreamPerThread>>>(
                scores, selectedBlocks, rows, scoreCapacity, selectedK,
                queryStart, compressRatio, decodeMeta);
            const cudaError_t fastErr = cudaGetLastError();
            if (fastErr == cudaSuccess) return true;
            if (fastErr != cudaErrorInvalidConfiguration &&
                fastErr != cudaErrorLaunchOutOfResources &&
                fastErr != cudaErrorNoKernelImageForDevice &&
                fastErr != cudaErrorInvalidDeviceFunction) {
                return false;
            }
        }
        if (scoreCapacity >= 32768) {
            Qwen4QSARadixSelectKernel<0, 1024><<<rows, 1024, 0, cudaStreamPerThread>>>(
                scores, selectedBlocks, rows, scoreCapacity, selectedK,
                queryStart, compressRatio, decodeMeta);
            const cudaError_t wideErr = cudaGetLastError();
            if (wideErr == cudaSuccess) return true;
            if (wideErr != cudaErrorInvalidConfiguration &&
                wideErr != cudaErrorLaunchOutOfResources) {
                return false;
            }
        }
    }
    auto selectKernel = Qwen4QSARadixSelectKernel<0>;
    int selectThreads = 256;
    if (rows == 1) {
        static const struct {
            int threads;
            int items;
            decltype(selectKernel) kernel;
        } kernels[] = {
            {256, 8, Qwen4QSARadixSelectKernel<8>},
            {256, 16, Qwen4QSARadixSelectKernel<16>},
            {256, 24, Qwen4QSARadixSelectKernel<24>},
            {256, 32, Qwen4QSARadixSelectKernel<32>},
            {256, 40, Qwen4QSARadixSelectKernel<40>},
            {512, 32, Qwen4QSARadixSelectKernel<32, 512>},
            {512, 40, Qwen4QSARadixSelectKernel<40, 512>},
            {1024, 24, Qwen4QSARadixSelectKernel<24, 1024>},
            {1024, 32, Qwen4QSARadixSelectKernel<32, 1024>},
            {1024, 36, Qwen4QSARadixSelectKernel<36, 1024>},
            {1024, 40, Qwen4QSARadixSelectKernel<40, 1024>},
            {1024, 64, Qwen4QSARadixSelectKernel<64, 1024>},
            {1024, 72, Qwen4QSARadixSelectKernel<72, 1024>}
        };
        selectKernel = Qwen4QSARadixSelectKernel<0, 1024>;
        selectThreads = 1024;
        for (const auto &entry : kernels) {
            if (scoreCapacity <= entry.threads * entry.items) {
                selectKernel = entry.kernel;
                selectThreads = entry.threads;
                break;
            }
        }
    } else {
        // Prefill rows also benefit hugely from single-pass register caching
        // (avoids 6x global-memory re-reads per row across 4 radix passes + compact).
        static const struct {
            int items;
            decltype(selectKernel) kernel;
        } prefillKernels[] = {
            {8, Qwen4QSARadixSelectKernel<8>},
            {16, Qwen4QSARadixSelectKernel<16>},
            {24, Qwen4QSARadixSelectKernel<24>},
            {32, Qwen4QSARadixSelectKernel<32>},
            {40, Qwen4QSARadixSelectKernel<40>}
        };
        for (const auto &entry : prefillKernels) {
            if (scoreCapacity <= 256 * entry.items) {
                selectKernel = entry.kernel;
                selectThreads = 256;
                break;
            }
        }
    }
    selectKernel<<<rows, selectThreads, 0, cudaStreamPerThread>>>(
        scores, selectedBlocks, rows, scoreCapacity, selectedK,
        queryStart, compressRatio, decodeMeta);
    const cudaError_t selectError = cudaGetLastError();
    if (selectError != cudaSuccess) {
        // Configuration/resource errors enqueue no work. Preserve a small
        // generic fallback on devices that cannot launch the wider variant.
        if (selectError != cudaErrorInvalidConfiguration &&
            selectError != cudaErrorLaunchOutOfResources) {
            return false;
        }
        Qwen4QSARadixSelectKernel<0><<<rows, 256, 0, cudaStreamPerThread>>>(
            scores, selectedBlocks, rows, scoreCapacity, selectedK,
            queryStart, compressRatio, decodeMeta);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

static bool FastllmCudaQwen4QSASelectLaunch(
        const fastllm::Data &query,
        const fastllm::Data &compressedKeys,
        const int32_t *decodeMeta,
        float *scores, int32_t *selectedBlocks,
        fastllm::Data *indices,
        int rows, int scoreCapacity, int selectedK, int outputWidth,
        int heads, int headDim,
        int compressRatio, int queryStart, int keyLength, int firstRow = 0,
        const half *splitKHi = nullptr, const half *splitKLo = nullptr) {
    constexpr int threads = 256;
    constexpr int warpsPerBlock = threads / 32;
    const int scoreItemsPerBlock = heads == 4
        ? threads / 4 : (heads < 4 ? threads : warpsPerBlock);
    const int scoreBlocks = std::min<uint64_t>(
        1024,
        ((uint64_t)rows * scoreCapacity + scoreItemsPerBlock - 1) /
            scoreItemsPerBlock);
    const float inverseSqrt = 1.0f / std::sqrt((float)headDim);
    const int activeBlocks = queryStart < 0 ? scoreCapacity
        : std::min(scoreCapacity, (queryStart + rows) / compressRatio);
    const bool hmmaEligible = decodeMeta == nullptr && rows >= 1 &&
        rows <= 64 * 65535 && activeBlocks >= 64 && heads == 4 && headDim == 128 &&
        (activeBlocks + int64_t(63)) / 64 <= 65535;
    bool tiledPrefill = decodeMeta == nullptr && rows >= 16 &&
        rows <= 8 * 65535 && activeBlocks >= 64 && heads == 4 && headDim == 128;
    if (tiledPrefill) {
        // No SM-specific instructions or reduced-precision math are required.
        // Retain the established kernel on devices that cannot fit the tile.
        static thread_local int checkedDevice = -1;
        static thread_local bool supported = false;
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess) {
            tiledPrefill = false;
        } else {
            if (checkedDevice != device) {
                cudaDeviceProp properties{};
                supported = cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
                    properties.warpSize == 32 && properties.maxThreadsPerBlock >= threads &&
                    properties.sharedMemPerBlock >= 16 * (129 + 33) * sizeof(float);
                checkedDevice = device;
            }
            tiledPrefill = supported;
        }
    }
    auto launchScore = [&](const auto *typedQuery) {
        typedQuery += (size_t)firstRow * heads * headDim;
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedQuery)>>;
        if (rows == 1 && heads == 4 && headDim == 128) {
            Qwen4QSAScoreDecodeKernel<<<(scoreCapacity + 31) / 32, 128, 0, cudaStreamPerThread>>>(
                typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                scoreCapacity, inverseSqrt, queryStart, compressRatio, decodeMeta);
            const cudaError_t error = cudaGetLastError();
            if (error == cudaSuccess) return true;
            if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction)
                return false;
        }
        if (hmmaEligible) {
            if constexpr (std::is_same_v<T, half>) {
                const int skipRowBlocks = (indices != nullptr && queryStart >= 0) ? selectedK : 0;
                if (splitKHi != nullptr && splitKLo != nullptr &&
                    FastllmCudaRuntimeArch() >= 80 &&
                    Qwen4HasKernelImage<Qwen4QSAScorePrefillSplitCpAsyncKernel, 80>() &&
                    (uintptr_t(typedQuery) & 15u) == 0u &&
                    (uintptr_t(splitKHi) & 15u) == 0u && (uintptr_t(splitKLo) & 15u) == 0u) {
                    static thread_local int smemAttrDevice = -1;
                    static thread_local bool smemAttrOk = false;
                    int curDev = -1;
                    if (cudaGetDevice(&curDev) == cudaSuccess) {
                        if (smemAttrDevice != curDev) {
                            smemAttrOk = (cudaFuncSetAttribute(
                                Qwen4QSAScorePrefillSplitCpAsyncKernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) == cudaSuccess);
                            smemAttrDevice = curDev;
                        }
                    }
                    if (smemAttrOk) {
                        const dim3 grid((rows + 63) / 64, (activeBlocks + 63) / 64);
                        Qwen4QSAScorePrefillSplitCpAsyncKernel<<<grid, 256, 49152, cudaStreamPerThread>>>(
                            typedQuery, splitKHi, splitKLo, scores,
                            rows, scoreCapacity, queryStart, compressRatio, skipRowBlocks);
                        const cudaError_t error = cudaGetLastError();
                        if (error == cudaSuccess) return true;
                        if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                            error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                            return false;
                        }
                    }
                }
                if (Qwen4HasKernelImage<Qwen4QSAScorePrefillHmmaKernel<64, 64>, 75>() && (uintptr_t(typedQuery) & 15u) == 0u &&
                    (uintptr_t(Qwen4IndexPayload(compressedKeys)) & 15u) == 0u) {
                    auto run = [&](auto q, auto k) {
                        constexpr int bq = decltype(q)::value, bk = decltype(k)::value;
                        const dim3 grid((rows + bq - 1) / bq, (activeBlocks + bk - 1) / bk);
                        Qwen4QSAScorePrefillHmmaKernel<bq, bk><<<grid, 256, 0, cudaStreamPerThread>>>(
                            typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                            rows, scoreCapacity, queryStart, compressRatio);
                    };
                    // At 1M the bounded score arena fits only 48 queries.
                    // Match the last tile without enlarging the workspace,
                    // changing the key split or reordering the accumulations.
                    using Tile64 = std::integral_constant<int, 64>;
                    if (FastllmCudaRuntimeArch() == 75 && activeBlocks >= 1024) {
                        if (rows > 32 && rows <= 48)
                            run(std::integral_constant<int, 48>{}, Tile64{});
                        else
                            run(std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{});
                    } else {
                        run(Tile64{}, Tile64{});
                    }
                    const cudaError_t error = cudaGetLastError();
                    if (error == cudaSuccess) return true;
                    if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                        error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                        return false;
                    }
                }
            }
        }
        if (tiledPrefill) {
            if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>) {
                const int arch = FastllmCudaRuntimeArch();
                if (arch >= 80 &&
                    (uintptr_t(typedQuery) & 15u) == 0u &&
                    (uintptr_t(Qwen4IndexPayload(compressedKeys)) & 15u) == 0u) {
                    const dim3 grid((activeBlocks + 63) / 64, (rows + 31) / 32);
                    Qwen4QSAScorePrefillSm80Kernel<T><<<grid, 256, 0, cudaStreamPerThread>>>(
                        typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                        rows, scoreCapacity, queryStart, compressRatio);
                    const cudaError_t error = cudaGetLastError();
                    if (error == cudaSuccess) return true;
                    if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                        error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                        return false;
                    }
                }
            }
            if constexpr (std::is_same_v<T, half>) {
                const int arch = FastllmCudaRuntimeArch();
                const bool packed = arch == 75 && (uintptr_t(typedQuery) & 7u) == 0u;
                const bool wmma = arch == 70 && (uintptr_t(typedQuery) & 15u) == 0u;
                if ((packed || wmma) && (uintptr_t(Qwen4IndexPayload(compressedKeys)) & 15u) == 0u) {
                    const int tileKeys = packed ? 128 : 64;
                    const dim3 grid((activeBlocks - 1) / tileKeys + 1, (rows + 15) / 16);
                    auto kernel = packed ? Qwen4QSAScorePrefillKernel<T, true> : Qwen4QSAScorePrefillSm70Kernel;
                    kernel<<<grid, 128, 0, cudaStreamPerThread>>>(
                        typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                        rows, scoreCapacity, queryStart, compressRatio);
                    const cudaError_t error = cudaGetLastError();
                    if (error == cudaSuccess) return true;
                    if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                        error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                        return false;
                    }
                }
            }
            const dim3 grid((activeBlocks - 1) / 128 + 1, (rows + 7) / 8);
            Qwen4QSAScorePrefillKernel<<<grid, 128, 0, cudaStreamPerThread>>>(
                typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                rows, scoreCapacity, queryStart, compressRatio);
            const cudaError_t error = cudaGetLastError();
            if (error == cudaSuccess) return true;
            // These launch failures enqueue no work; retry the generic score
            // kernel. Execution faults must propagate, not be hidden by retry.
            if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                return false;
            }
        }
        auto kernel = heads == 4
            ? Qwen4QSAScoreFourHeadKernel<T>
            : (heads < 4 ? Qwen4QSAScoreSerialKernel<T> : Qwen4QSAScoreKernel<T>);
        kernel<<<scoreBlocks, threads, 0, cudaStreamPerThread>>>(
            typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
            rows, scoreCapacity, heads, headDim, inverseSqrt,
            queryStart, compressRatio, decodeMeta);
        return true;
    };
    const bool scored = query.dataType == fastllm::DataType::FLOAT32
        ? launchScore((const float*)query.cudaData)
        : query.dataType == fastllm::DataType::FLOAT16
            ? launchScore((const half*)query.cudaData)
            : launchScore((const __nv_bfloat16*)query.cudaData);
    if (!scored) return false;
    bool fusedSelected = false;
    if (indices != nullptr && decodeMeta == nullptr &&
        rows > 1 && selectedK > 0 && selectedK <= 512 && compressRatio == 4 &&
        outputWidth >= selectedK * 4) {
        int32_t *indicesDst = (int32_t*)indices->cudaData + (size_t)firstRow * outputWidth;
        if (activeBlocks <= 4096 && Qwen4HasKernelImage<Qwen4QSARadixSelectCompactRegFusedKernel<256, 16>, 70>()) {
            Qwen4QSARadixSelectCompactRegFusedKernel<256, 16><<<rows, 256, 0, cudaStreamPerThread>>>(
                scores, indicesDst, rows, scoreCapacity, selectedK, outputWidth, queryStart, keyLength);
            const cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess) fusedSelected = true;
            else if (err != cudaErrorInvalidConfiguration && err != cudaErrorLaunchOutOfResources &&
                     err != cudaErrorNoKernelImageForDevice && err != cudaErrorInvalidDeviceFunction) return false;
        } else if (activeBlocks <= 8192 && Qwen4HasKernelImage<Qwen4QSARadixSelectCompactRegFusedKernel<512, 16>, 70>()) {
            Qwen4QSARadixSelectCompactRegFusedKernel<512, 16><<<rows, 512, 0, cudaStreamPerThread>>>(
                scores, indicesDst, rows, scoreCapacity, selectedK, outputWidth, queryStart, keyLength);
            const cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess) fusedSelected = true;
            else if (err != cudaErrorInvalidConfiguration && err != cudaErrorLaunchOutOfResources &&
                     err != cudaErrorNoKernelImageForDevice && err != cudaErrorInvalidDeviceFunction) return false;
        } else if (Qwen4HasKernelImage<Qwen4QSARadixSelectStreamFusedKernel<512, 4096>, 70>()) {
            Qwen4QSARadixSelectStreamFusedKernel<512, 4096><<<rows, 512, 0, cudaStreamPerThread>>>(
                scores, indicesDst, rows, scoreCapacity, selectedK, outputWidth, queryStart, keyLength);
            const cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess) fusedSelected = true;
            else if (err != cudaErrorInvalidConfiguration && err != cudaErrorLaunchOutOfResources &&
                     err != cudaErrorNoKernelImageForDevice && err != cudaErrorInvalidDeviceFunction) return false;
        }
    }
    if (!fusedSelected) {
        if (!Qwen4SelectBlocksRaw(scores, selectedBlocks, rows, scoreCapacity,
                selectedK, queryStart, compressRatio, decodeMeta)) return false;
        if (indices != nullptr) {
            const int expandBlocks = std::min<uint64_t>(
                1024,
                ((uint64_t)rows * outputWidth + threads - 1) / threads);
            Qwen4QSAExpandIndicesKernel<<<
                expandBlocks, threads, 0, cudaStreamPerThread>>>(
                selectedBlocks, (int32_t*)indices->cudaData + (size_t)firstRow * outputWidth,
                rows, selectedK, compressRatio, scoreCapacity,
                keyLength, outputWidth, queryStart, decodeMeta);
        }
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4SelectBlocks(const fastllm::Data &scores,
        int selectedK, int queryStart, int compressRatio, fastllm::Data &selected) {
    using namespace fastllm;
    if (scores.dataDevice != DataDevice::CUDA || scores.dataType != FLOAT32 ||
        !scores.cudaData || scores.dims.size() != 3 || scores.dims[0] != 1 ||
        scores.dims[1] != 1 || scores.dims[2] <= 0 || selectedK <= 0 ||
        compressRatio <= 0 || queryStart < 0 ||
        (queryStart + 1) / compressRatio > scores.dims[2]) return false;
    selected.dataType = INT32;
    selected.UpdateUnitSize();
    selected.Resize({1, selectedK});
    selected.ToDevice(DataDevice::CUDA, scores.dataDeviceIds, false);
    selected.Allocate(false);
    return Qwen4SelectBlocksRaw((const float*)scores.cudaData,
        (int32_t*)selected.cudaData, 1, scores.dims[2], selectedK,
        queryStart, compressRatio, nullptr);
}

bool FastllmCudaQwen4ExpandSelectedBlocks(const fastllm::Data &selected,
        int keyLength, int queryStart, int compressRatio, fastllm::Data &indices,
        const fastllm::Data *pageTable, int pageLen) {
    using namespace fastllm;
    if (selected.dataDevice != DataDevice::CUDA || selected.dataType != INT32 ||
        !selected.cudaData || selected.dims.size() != 2 || selected.dims[0] <= 0 ||
        selected.dims[1] <= 0 || compressRatio <= 0 || queryStart < 0 ||
        (int64_t)queryStart + selected.dims[0] > keyLength) return false;
    if (pageTable != nullptr && (pageLen <= 0 ||
        pageTable->dataDevice != DataDevice::CUDA || pageTable->dataType != INT32 ||
        !pageTable->cudaData || pageTable->Count(0) < (uint64_t)(keyLength + pageLen - 1) / pageLen ||
        pageTable->dataDeviceIds != selected.dataDeviceIds)) return false;
    const int rows = selected.dims[0], count = selected.dims[1];
    const int width = count * compressRatio + compressRatio - 1;
    indices.dataType = INT32;
    indices.Resize({rows, width});
    indices.ToDevice(DataDevice::CUDA, selected.dataDeviceIds, false);
    indices.Allocate(false);
    const int blocks = std::min<uint64_t>(1024, ((uint64_t)rows * width + 255) / 256);
    Qwen4QSAExpandIndicesKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(
        (const int32_t *)selected.cudaData, (int32_t *)indices.cudaData,
        rows, count, compressRatio, keyLength / compressRatio,
        keyLength, width, queryStart, nullptr,
        pageTable == nullptr ? nullptr : (const int32_t*)pageTable->cudaData, pageLen);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaHybridDsaSelect(const fastllm::Data &scores, const fastllm::Data &position,
        const fastllm::Data &pageTable, int pageLen, fastllm::Data &indices) {
    using namespace fastllm;
    if (scores.dataDevice != DataDevice::CUDA || scores.dataType != FLOAT32 || !scores.cudaData ||
        scores.dims.size() != 3 || scores.dims[0] != 1 || scores.dims[1] != 1 || scores.dims[2] < 512 ||
        position.dataDevice != DataDevice::CUDA || position.dataType != INT32 || !position.cudaData ||
        position.Count(0) != 1 || position.dataDeviceIds != scores.dataDeviceIds ||
        pageTable.dataDevice != DataDevice::CUDA || pageTable.dataType != INT32 || !pageTable.cudaData ||
        pageTable.dataDeviceIds != scores.dataDeviceIds || pageLen <= 0) return false;
    Data selected(INT32);
    selected.Resize({1, 512});
    selected.ToDevice(DataDevice::CUDA, scores.dataDeviceIds, false);
    selected.Allocate(false);
    const auto *meta = (const int32_t *)position.cudaData;
    if (!Qwen4SelectBlocksRaw((const float*)scores.cudaData, (int32_t*)selected.cudaData,
            1, scores.dims[2], 512, -2, 4, meta)) return false;
    indices.dataType = INT32;
    indices.UpdateUnitSize();
    indices.Resize({1, 2051});
    indices.ToDevice(DataDevice::CUDA, scores.dataDeviceIds, false);
    indices.Allocate(false);
    Qwen4QSAExpandIndicesKernel<<<9, 256, 0, cudaStreamPerThread>>>(
        (const int32_t *)selected.cudaData, (int32_t *)indices.cudaData,
        1, 512, 4, scores.dims[2], 0, 2051, -2, meta,
        (const int32_t *)pageTable.cudaData, pageLen);
    return cudaGetLastError() == cudaSuccess;
}

// With a staged KVMem index, the front of the device's prefill arena
// is free until sparse attention. Reuse it instead of leaving a series
// of growing score allocations in the CUDA pool as the prompt advances.
struct Qwen4PrefillScores {
    std::unique_ptr<void, decltype(&FastllmCudaFree)> owned{nullptr, FastllmCudaFree};
    float *data = nullptr;
    Qwen4PrefillScores(const fastllm::Data &keys, int rows, int blocks) {
        const size_t bytes = size_t(rows) * blocks * sizeof(float);
        if (keys.isFake && !keys.pagedKVCacheData && !FastllmCudaGraphIsCapturingFast()) {
            size_t capacity = 0;
            void *arena = FastllmCudaTryGetFlashInferFloatWorkspace(&capacity);
            if (arena && fastllm::qwen4::QsaValueTail(arena, capacity, keys.GetBytes()) == keys.cudaData &&
                fastllm::qwen4::QsaPlanFits(arena, bytes, keys.cudaData)) {
                data = static_cast<float *>(arena);
                return;
            }
        }
        owned.reset(FastllmCudaMalloc(bytes));
        data = static_cast<float *>(owned.get());
    }
};

bool FastllmCudaQwen4QSASelect(
        const fastllm::Data &query,
        const fastllm::Data &compressedKeys,
        fastllm::Data &indices, int keyLength,
        int heads, int headDim, int tokenBudget,
        int compressRatio, int queryStart) {
    const int completeBlocks = compressRatio > 0
        ? keyLength / compressRatio : 0;
    const int selectedK = compressRatio > 0
        ? tokenBudget / compressRatio : 0;
    const int rows = heads > 0 && headDim > 0
        ? (int)(query.Count(0) / ((uint64_t)heads * headDim)) : 0;
    const int outputWidth = compressRatio > 0
        ? (queryStart >= 0
            ? tokenBudget + compressRatio - 1
            : tokenBudget + keyLength % compressRatio)
        : 0;
    if (query.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        indices.dataDevice != fastllm::DataDevice::CUDA ||
        query.cudaData == nullptr || compressedKeys.cudaData == nullptr ||
        indices.cudaData == nullptr || !Qwen4CudaActivationType(query.dataType) ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        indices.dataType != fastllm::DataType::INT32 ||
        compressedKeys.dims.size() != 2 ||
        compressedKeys.dims[0] < completeBlocks ||
        compressedKeys.dims[1] != headDim || rows <= 0 || heads <= 0 ||
        heads > 32 ||
        headDim <= 0 || tokenBudget <= 0 || compressRatio <= 0 ||
        tokenBudget % compressRatio != 0 || completeBlocks < selectedK ||
        (queryStart != -1 &&
         (queryStart < 0 || queryStart + rows > keyLength)) ||
        indices.dims != std::vector<int>({rows, outputWidth})) {
        return false;
    }

    // A query's top-K uses all its visible blocks, independently of other
    // query rows. Reuse the score storage on the same stream across tiles.
    const int tileRows = fastllm::qwen4::QsaScoreTileRows(rows, completeBlocks);
    Qwen4PrefillScores scores(compressedKeys, tileRows, completeBlocks);
    int32_t *selectedBlocks = (int32_t*)FastllmCudaMalloc(
        (size_t)tileRows * selectedK * sizeof(int32_t));
    if (scores.data == nullptr || selectedBlocks == nullptr) {
        FastllmCudaFree(selectedBlocks);
        return false;
    }
    half *splitKHi = nullptr;
    half *splitKLo = nullptr;
    if (rows > 1 && heads == 4 && headDim == 128 &&
        query.dataType == fastllm::DataType::FLOAT16 &&
        FastllmCudaRuntimeArch() >= 80 &&
        (uintptr_t(Qwen4IndexPayload(compressedKeys)) & 15u) == 0u) {
        const size_t splitBytes = (size_t)completeBlocks * headDim * sizeof(half);
        splitKHi = (half *)FastllmCudaMalloc(splitBytes);
        splitKLo = (half *)FastllmCudaMalloc(splitBytes);
        if (splitKHi != nullptr && splitKLo != nullptr) {
            const int totalVec = completeBlocks * 32;
            Qwen4SplitCompressedKeysKernel<<<(totalVec + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys),
                splitKHi, splitKLo, completeBlocks);
            if (cudaGetLastError() != cudaSuccess) {
                FastllmCudaFree(splitKHi);
                FastllmCudaFree(splitKLo);
                splitKHi = splitKLo = nullptr;
            }
        } else {
            FastllmCudaFree(splitKHi);
            FastllmCudaFree(splitKLo);
            splitKHi = splitKLo = nullptr;
        }
    }
    bool success = true;
    for (int first = 0; first < rows && success; first += tileRows) {
        success = FastllmCudaQwen4QSASelectLaunch(
            query, compressedKeys, nullptr, scores.data, selectedBlocks, &indices,
            std::min(tileRows, rows - first), completeBlocks, selectedK, outputWidth,
            heads, headDim, compressRatio, queryStart < 0 ? queryStart : queryStart + first,
            keyLength, first, splitKHi, splitKLo);
    }
    FastllmCudaFree(splitKHi);
    FastllmCudaFree(splitKLo);
    FastllmCudaFree(selectedBlocks);
    return success;
}

bool FastllmCudaQwen4QSASelectBlocksRange(
        const fastllm::Data &query,
        const fastllm::Data &compressedKeys,
        fastllm::Data &selectedBlocks, int keyLength,
        int heads, int headDim, int tokenBudget,
        int compressRatio, int queryStart,
        int rowStart, int rowCount) {
    const int completeBlocks = compressRatio > 0 ? keyLength / compressRatio : 0;
    const int selectedK = compressRatio > 0 ? tokenBudget / compressRatio : 0;
    const int totalRows = heads > 0 && headDim > 0
        ? (int)(query.Count(0) / ((uint64_t)heads * headDim)) : 0;
    if (query.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        selectedBlocks.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDeviceIds != query.dataDeviceIds || selectedBlocks.dataDeviceIds != query.dataDeviceIds ||
        query.cudaData == nullptr || compressedKeys.cudaData == nullptr ||
        selectedBlocks.cudaData == nullptr || !Qwen4CudaActivationType(query.dataType) ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        selectedBlocks.dataType != fastllm::DataType::INT32 ||
        compressedKeys.dims.size() != 2 ||
        compressedKeys.dims[0] < completeBlocks ||
        compressedKeys.dims[1] != headDim || totalRows <= 0 || heads <= 0 ||
        heads > 32 || headDim <= 0 || tokenBudget <= 0 || compressRatio <= 0 ||
        tokenBudget % compressRatio != 0 || completeBlocks < selectedK ||
        rowStart < 0 || rowCount <= 0 || int64_t(rowStart) + rowCount > totalRows ||
        (queryStart != -1 && (queryStart < 0 || int64_t(queryStart) + totalRows > keyLength)) ||
        selectedBlocks.dims != std::vector<int>({totalRows, selectedK})) {
        return false;
    }

    const int tileRows = fastllm::qwen4::QsaScoreTileRows(rowCount, completeBlocks);
    Qwen4PrefillScores scores(compressedKeys, tileRows, completeBlocks);
    if (!scores.data) return false;
    bool success = true;
    for (int offset = 0; offset < rowCount && success; offset += tileRows) {
        const int first = rowStart + offset;
        const int n = std::min(tileRows, rowCount - offset);
        int32_t *dst = static_cast<int32_t *>(selectedBlocks.cudaData) + (size_t)first * selectedK;
        success = FastllmCudaQwen4QSASelectLaunch(
            query, compressedKeys, nullptr, scores.data, dst, nullptr,
            n, completeBlocks, selectedK, 0,
            heads, headDim, compressRatio, queryStart < 0 ? queryStart : queryStart + first,
            keyLength, first);
    }
    return success;
}

bool FastllmCudaQwen4QSAAppendRaggedGraph(
        const fastllm::Data &rawKey,
        const fastllm::Data &position,
        const int32_t *decodeMeta, int tokenOffset,
        int compressRatio,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions, const int32_t *validRows) {
    const int headDim = tailKeys.dims.size() == 2
        ? tailKeys.dims[1] : 0;
    const int tailCapacity = tailKeys.expansionDims.size() == 2
        ? tailKeys.expansionDims[0]
        : (tailKeys.dims.size() == 2 ? tailKeys.dims[0] : 0);
    const int positionCapacity = tailPositions.expansionDims.size() == 1
        ? tailPositions.expansionDims[0]
        : (tailPositions.dims.size() == 1 ? tailPositions.dims[0] : 0);
    if (decodeMeta == nullptr || tokenOffset < 0 || compressRatio <= 0 ||
        rawKey.dataDevice != fastllm::DataDevice::CUDA ||
        position.dataDevice != fastllm::DataDevice::CUDA ||
        tailKeys.dataDevice != fastllm::DataDevice::CUDA ||
        tailPositions.dataDevice != fastllm::DataDevice::CUDA ||
        rawKey.cudaData == nullptr || position.cudaData == nullptr ||
        tailKeys.cudaData == nullptr || tailPositions.cudaData == nullptr ||
        rawKey.dataType != fastllm::DataType::FLOAT32 ||
        position.dataType != fastllm::DataType::FLOAT32 ||
        tailKeys.dataType != fastllm::DataType::FLOAT32 ||
        tailPositions.dataType != fastllm::DataType::FLOAT32 ||
        headDim <= 0 || rawKey.Count(0) != (uint64_t)headDim ||
        position.Count(0) < 1 || tailCapacity < compressRatio ||
        positionCapacity < compressRatio || tailKeys.strides.size() != 2 ||
        tailKeys.strides[0] != (uint64_t)headDim) {
        return false;
    }
    constexpr int threads = 128;
    Qwen4QSAAppendGraphKernel<<<
        1, threads, 0, cudaStreamPerThread>>>(
        (const float*)rawKey.cudaData,
        (const float*)position.cudaData, decodeMeta,
        (float*)tailKeys.cudaData,
        (float*)tailPositions.cudaData, headDim, tokenOffset,
        compressRatio, validRows);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4QSACommitRaggedGraph(
        const fastllm::Data &compressedKey,
        const int32_t *decodeMeta, int tokenOffset,
        int compressRatio,
        fastllm::Data &compressedKeys, const int32_t *validRows) {
    const int headDim = compressedKeys.dims.size() == 2
        ? compressedKeys.dims[1] : 0;
    const int capacity = compressedKeys.expansionDims.size() == 2
        ? compressedKeys.expansionDims[0]
        : (compressedKeys.dims.size() == 2
            ? compressedKeys.dims[0] : 0);
    if (decodeMeta == nullptr || tokenOffset < 0 || compressRatio <= 0 ||
        compressedKey.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKey.cudaData == nullptr ||
        compressedKeys.cudaData == nullptr ||
        compressedKey.dataType != fastllm::DataType::FLOAT32 ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        headDim <= 0 || capacity <= 0 ||
        compressedKey.Count(0) != (uint64_t)headDim ||
        compressedKeys.strides.size() != 2 ||
        compressedKeys.strides[0] != (uint64_t)headDim) {
        return false;
    }
    constexpr int threads = 128;
    Qwen4QSACommitGraphKernel<<<
        1, threads, 0, cudaStreamPerThread>>>(
        (const float*)compressedKey.cudaData, decodeMeta,
        Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), headDim,
        compressRatio, tokenOffset, capacity, validRows);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

static bool FastllmCudaQwen4QSAAppendCompress4Launch(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        const int32_t *decodeMeta, int previousLength,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps, const int32_t *validRows) {
    const int sequence = rawKeys.dims.size() == 2 ? rawKeys.dims[0] : 0;
    constexpr int ratio = 4;
    constexpr int headDim = 128;
    const int tailCapacity = tailKeys.expansionDims.size() == 2
        ? tailKeys.expansionDims[0]
        : (tailKeys.dims.size() == 2 ? tailKeys.dims[0] : 0);
    const int positionCapacity = tailPositions.expansionDims.size() == 1
        ? tailPositions.expansionDims[0]
        : (tailPositions.dims.size() == 1
            ? tailPositions.dims[0] : 0);
    const int compressedCapacity =
        compressedKeys.expansionDims.size() == 2
            ? compressedKeys.expansionDims[0]
            : (compressedKeys.dims.size() == 2
                ? compressedKeys.dims[0] : 0);
    if ((decodeMeta == nullptr && previousLength < 0) ||
        rawKeys.dataDevice != fastllm::DataDevice::CUDA ||
        positions.dataDevice != fastllm::DataDevice::CUDA ||
        normWeight.dataDevice != fastllm::DataDevice::CUDA ||
        tailKeys.dataDevice != fastllm::DataDevice::CUDA ||
        tailPositions.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        rawKeys.cudaData == nullptr || positions.cudaData == nullptr ||
        normWeight.cudaData == nullptr || tailKeys.cudaData == nullptr ||
        tailPositions.cudaData == nullptr ||
        compressedKeys.cudaData == nullptr ||
        rawKeys.dataType != fastllm::DataType::FLOAT32 ||
        positions.dataType != fastllm::DataType::FLOAT32 ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        tailKeys.dataType != fastllm::DataType::FLOAT32 ||
        tailPositions.dataType != fastllm::DataType::FLOAT32 ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        sequence < 1 || sequence > ratio ||
        rawKeys.dims != std::vector<int>({sequence, headDim}) ||
        positions.Count(0) < sequence ||
        normWeight.Count(0) != headDim ||
        ropeTheta <= 0.0f || tailCapacity < ratio ||
        positionCapacity < ratio || compressedCapacity <= 0 ||
        (decodeMeta == nullptr &&
         ((int64_t)previousLength + sequence) / ratio > compressedCapacity) ||
        tailKeys.strides.size() != 2 ||
        tailKeys.strides[0] != headDim ||
        compressedKeys.strides.size() != 2 ||
        compressedKeys.strides[0] != headDim) {
        return false;
    }
    Qwen4QSAAppendCompress4ExactKernel<<<
        1, 64, 0, cudaStreamPerThread>>>(
        (const float *)rawKeys.cudaData,
        (const float *)positions.cudaData,
        (const float *)normWeight.cudaData,
        ropeTheta,
        decodeMeta, previousLength,
        (float *)tailKeys.cudaData,
        (float *)tailPositions.cudaData,
        Qwen4IndexPayload(compressedKeys),
        compressedCapacity, sequence, eps, validRows, Qwen4IndexMapping(compressedKeys));
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4QSAAppendCompress4(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        int previousLength,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps) {
    return FastllmCudaQwen4QSAAppendCompress4Launch(
        rawKeys, positions, normWeight, ropeTheta,
        nullptr, previousLength, tailKeys, tailPositions,
        compressedKeys, eps, nullptr);
}

bool FastllmCudaQwen4QSAAppendCompress4RaggedGraph(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        const int32_t *decodeMeta,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps, const int32_t *validRows) {
    if (decodeMeta == nullptr) {
        return false;
    }
    return FastllmCudaQwen4QSAAppendCompress4Launch(
        rawKeys, positions, normWeight, ropeTheta,
        decodeMeta, 0, tailKeys, tailPositions,
        compressedKeys, eps, validRows);
}

bool FastllmCudaQwen4QSASelectGraph(
        const fastllm::Data &query,
        const fastllm::Data &compressedKeys,
        const int32_t *decodeMeta, fastllm::Data &scores,
        fastllm::Data &selectedBlocks, fastllm::Data &indices,
        int heads, int headDim, int tokenBudget,
        int compressRatio) {
    const int selectedK = compressRatio > 0
        ? tokenBudget / compressRatio : 0;
    const int rows = heads > 0 && headDim > 0
        ? (int)(query.Count(0) / ((uint64_t)heads * headDim)) : 0;
    const int outputWidth = indices.dims.size() == 2
        ? indices.dims[1] : 0;
    const int capacity = compressedKeys.expansionDims.size() == 2
        ? compressedKeys.expansionDims[0]
        : (compressedKeys.dims.size() == 2
            ? compressedKeys.dims[0] : 0);
    if (decodeMeta == nullptr ||
        query.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        scores.dataDevice != fastllm::DataDevice::CUDA ||
        selectedBlocks.dataDevice != fastllm::DataDevice::CUDA ||
        indices.dataDevice != fastllm::DataDevice::CUDA ||
        query.cudaData == nullptr || compressedKeys.cudaData == nullptr ||
        scores.cudaData == nullptr || selectedBlocks.cudaData == nullptr ||
        indices.cudaData == nullptr || !Qwen4CudaActivationType(query.dataType) ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        scores.dataType != fastllm::DataType::FLOAT32 ||
        selectedBlocks.dataType != fastllm::DataType::INT32 ||
        indices.dataType != fastllm::DataType::INT32 ||
        compressedKeys.dims.size() != 2 ||
        compressedKeys.dims[1] != headDim ||
        compressedKeys.strides.size() != 2 ||
        compressedKeys.strides[0] != (uint64_t)headDim ||
        rows <= 0 || heads <= 0 || heads > 32 || headDim <= 0 ||
        tokenBudget <= 0 || compressRatio <= 0 ||
        tokenBudget % compressRatio != 0 || capacity < selectedK ||
        outputWidth < tokenBudget ||
        outputWidth >= tokenBudget + compressRatio ||
        scores.dims != std::vector<int>({rows, capacity}) ||
        selectedBlocks.dims != std::vector<int>({rows, selectedK}) ||
        indices.dims != std::vector<int>({rows, outputWidth})) {
        return false;
    }

    const int queryStart = rows > 1 ? -2 : -1;
    return FastllmCudaQwen4QSASelectLaunch(
        query, compressedKeys, decodeMeta,
        reinterpret_cast<float *>(scores.cudaData),
        reinterpret_cast<int32_t *>(selectedBlocks.cudaData), &indices,
        rows, capacity, selectedK, outputWidth,
        heads, headDim, compressRatio, queryStart,
        capacity * compressRatio);
}

// Store only the unfinished group. Existing prefix slots survive an append
// that does not close a group; all reads by compression precede this launch.
__global__ static void Qwen4StoreIndexTail(const float *keys, const float *positions,
        float *tail, float *tailPositions, int previous, int rows, int axes, int axisStride) {
    const int remaining = (previous + rows) % 4;
    for (int i = threadIdx.x; i < remaining * 128; i += blockDim.x) {
        const int row = i / 128;
        const int source = rows - remaining + row;
        if (source < 0) continue;
        tail[i] = keys[uint64_t(source) * 128 + i % 128];
        if (i % 128 < axes)
            tailPositions[row * axes + i % 128] = positions[(i % 128) * axisStride + source];
    }
}

void FastllmCudaQwen4AppendPagedIndex(const fastllm::Data &keys, const fastllm::Data &positions,
        const fastllm::Data &norm, int previous, int axes, int sectionH, int sectionW, float eps,
        float theta, fastllm::Data &tail, fastllm::Data &tailPositions, fastllm::Data &blocks) {
    const int rows = keys.dims[0], completed = (previous % 4 + rows) / 4;
    const int stride = positions.Count(0) == uint64_t(rows) * 3 ? rows : 0;
    if (completed) {
        Qwen4QSAAppendCompress4ExactKernel<true><<<completed, 64, 0, cudaStreamPerThread>>>(
            (const float*)keys.cudaData, (const float*)positions.cudaData, (const float*)norm.cudaData, theta,
            nullptr, previous, (float*)tail.cudaData, (float*)tailPositions.cudaData, Qwen4IndexPayload(blocks),
            blocks.expansionDims[0], rows, eps, nullptr, Qwen4IndexMapping(blocks), stride, axes, sectionH, sectionW);
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess, "QSA paged compression failed.");
    }
    if ((previous + rows) % 4) {
        Qwen4StoreIndexTail<<<1, 128, 0, cudaStreamPerThread>>>((const float*)keys.cudaData,
            (const float*)positions.cudaData, (float*)tail.cudaData, (float*)tailPositions.cudaData,
            previous, rows, axes, stride);
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess, "QSA tail append failed.");
    }
}

bool FastllmCudaQwen4CompressPrefillGroups(const fastllm::Data &keys, const fastllm::Data &positions,
        const fastllm::Data &norm, int ratio, int rotary, float eps, float theta, fastllm::Data &output) {
    const int device = FastllmCudaGetDevice();
    if (ratio != 4 || rotary != 64 || keys.dims.size() != 2 || keys.dims[1] != 128 ||
        keys.dims[0] < 4 || positions.dims != std::vector<int>{keys.dims[0]} ||
        norm.dims != std::vector<int>{128} || keys.dataType != fastllm::FLOAT32 ||
        positions.dataType != keys.dataType || norm.dataType != keys.dataType ||
        !Qwen4AttentionCudaData(keys, device) || !Qwen4AttentionCudaData(positions, device) ||
        !Qwen4AttentionCudaData(norm, device) || (uintptr_t(norm.cudaData) & 15)) return false;
    const int blocks = keys.dims[0] / ratio;
    Qwen4AttentionAllocate(output, keys, {blocks, 128}, false);
    Qwen4QSAAppendCompress4ExactKernel<true><<<blocks, 64, 0, cudaStreamPerThread>>>(
        (const float *)keys.cudaData, (const float *)positions.cudaData, (const float *)norm.cudaData, theta,
        nullptr, 0, nullptr, nullptr, (float *)output.cudaData, blocks, 4, eps, nullptr);
    fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess, "QSA prefill group compression failed.");
    return true;
}

bool FastllmCudaQwen4QSABuildMask(
        const fastllm::Data &indices,
        const fastllm::Data &reference,
        fastllm::Data &mask, int keyLength) {
    const int rows = indices.dims.size() == 2 ? indices.dims[0] : 0;
    const int width = indices.dims.size() == 2 ? indices.dims[1] : 0;
    if (indices.dataDevice != fastllm::DataDevice::CUDA ||
        reference.dataDevice != fastllm::DataDevice::CUDA ||
        mask.dataDevice != fastllm::DataDevice::CUDA ||
        indices.cudaData == nullptr || reference.cudaData == nullptr ||
        mask.cudaData == nullptr ||
        indices.dataType != fastllm::DataType::INT32 ||
        !Qwen4CudaActivationType(reference.dataType) ||
        mask.dataType != reference.dataType ||
        indices.dims.size() != 2 || rows <= 0 || width <= 0 ||
        keyLength <= 0 ||
        mask.dims != std::vector<int>({1, rows, keyLength})) {
        return false;
    }
    constexpr int threads = 256;
    const uint64_t maskCount = (uint64_t)rows * keyLength;
    const int fillBlocks = std::min<uint64_t>(
        1024, (maskCount + threads - 1) / threads);
    const int scatterBlocks = std::min(
        1024, (rows * width + threads - 1) / threads);
    if (reference.dataType == fastllm::DataType::FLOAT32) {
        Qwen4QSAFillMaskKernel<<<
            fillBlocks, threads, 0, cudaStreamPerThread>>>(
            (float*)mask.cudaData, maskCount);
        Qwen4QSAScatterMaskKernel<<<
            scatterBlocks, threads, 0, cudaStreamPerThread>>>(
            (const int32_t*)indices.cudaData, (float*)mask.cudaData,
            rows, width, keyLength);
    } else if (reference.dataType == fastllm::DataType::FLOAT16) {
        Qwen4QSAFillMaskKernel<<<
            fillBlocks, threads, 0, cudaStreamPerThread>>>(
            (half*)mask.cudaData, maskCount);
        Qwen4QSAScatterMaskKernel<<<
            scatterBlocks, threads, 0, cudaStreamPerThread>>>(
            (const int32_t*)indices.cudaData, (half*)mask.cudaData,
            rows, width, keyLength);
    } else {
        Qwen4QSAFillMaskKernel<<<
            fillBlocks, threads, 0, cudaStreamPerThread>>>(
            (__nv_bfloat16*)mask.cudaData, maskCount);
        Qwen4QSAScatterMaskKernel<<<
            scatterBlocks, threads, 0, cudaStreamPerThread>>>(
            (const int32_t*)indices.cudaData,
            (__nv_bfloat16*)mask.cudaData,
            rows, width, keyLength);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}


bool FastllmCudaQwen4QSAAppendGraph(const fastllm::Data &key, const fastllm::Data &position,
        const int32_t *meta, int token, int ratio, fastllm::Data &tail, fastllm::Data &positions) {
    return FastllmCudaQwen4QSAAppendRaggedGraph(key, position, meta, token, ratio, tail, positions, nullptr);
}
bool FastllmCudaQwen4QSACommitGraph(const fastllm::Data &key, const int32_t *meta,
        int token, int ratio, fastllm::Data &blocks) {
    return FastllmCudaQwen4QSACommitRaggedGraph(key, meta, token, ratio, blocks, nullptr);
}
bool FastllmCudaQwen4QSAAppendCompress4Graph(const fastllm::Data &keys, const fastllm::Data &positions,
        const fastllm::Data &norm, float theta, const int32_t *meta, fastllm::Data &tail,
        fastllm::Data &tailPositions, fastllm::Data &blocks, float eps) {
    return FastllmCudaQwen4QSAAppendCompress4RaggedGraph(keys, positions, norm, theta, meta,
        tail, tailPositions, blocks, eps, nullptr);
}

