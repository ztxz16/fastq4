#include "models/qwen4_prefill_capture.h"
#include "qwen4-cache-address.cuh"
#include "qwen4-kvmem.cuh"
namespace {
    template <typename T>
    __global__ void Qwen4GatherKVKernel(
            const T *key, const T *value, const int32_t *indices,
            T *compactKey, T *compactValue, int keyHeads,
            int keyLength, int keyHeadStride, int valueHeadStride,
            int headDim, int width, const int32_t *decodeMeta, Qwen4CacheAddress address) {
        if (decodeMeta != nullptr) {
            keyLength = decodeMeta[0] + 1;
        }
        const uint64_t total =
            (uint64_t)keyHeads * width * headDim;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const int selected = (item / headDim) % width;
            const int head = item / ((uint64_t)width * headDim);
            const int sourceToken = indices[selected];
            if (sourceToken >= 0 && sourceToken < keyLength) {
                compactKey[item] = address.Load(false, key, head, sourceToken, keyHeadStride, column);
                compactValue[item] = address.Load(true, value, head, sourceToken, valueHeadStride, column);
            } else {
                compactKey[item] = Qwen4CudaFromFloat<T>(0.0f);
                compactValue[item] = Qwen4CudaFromFloat<T>(0.0f);
            }
        }
    }

    // All heads of the same token share the rotary angles. A warp owns one
    // head and reproduces the two 32-lane partial sums of the 64-thread kernel.
    struct Qwen4RopeFreqs32 {
        float inv[32];
    };

    static Qwen4RopeFreqs32 MakeQwen4RopeFreqs32(float theta) {
        Qwen4RopeFreqs32 f{};
        for (int j = 0; j < 32; ++j) {
            const float exponent = float(2 * j) / 64.0f;
            f.inv[j] = float(1.0 / std::pow(double(theta), double(exponent)));
        }
        return f;
    }

    template <bool Fp8KV = false, bool SkipGate = false>
    __global__ void Qwen4PreparePrefillHeads(const half *__restrict__ qGate, const half *__restrict__ key,
            const half *__restrict__ value, const float *__restrict__ qWeight, const float *__restrict__ kWeight,
            const float *__restrict__ positions, half *__restrict__ query, half *__restrict__ gate,
            void *__restrict__ keyCacheRaw, void *__restrict__ valueCacheRaw, int sequence, int qHeads, int kvHeads,
            int posStride, bool interleaved, int sectionH, int sectionW, float eps, float theta,
#if !defined(USE_ROCM) && CUDART_VERSION >= 12010 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
            __grid_constant__
#endif
            const Qwen4RopeFreqs32 freqs,
            int previous, uint64_t keyStride, uint64_t valueStride, Qwen4CacheAddress address) {
        const int row = blockIdx.x, token = row % sequence, batch = row / sequence;
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        __shared__ float sine[32], cosine[32];
        if (!warp) {
            const int axis = lane % 3 == 1 && lane < sectionH * 3 ? 1 :
                             lane % 3 == 2 && lane < sectionW * 3 ? 2 : 0;
            const float angle = interleaved ? positions[axis * posStride + token] / powf(theta, float(lane) / 32) :
                __fmul_rn(float(int(positions[batch * posStride + token])), freqs.inv[lane]);
            sincosf(angle, &sine[lane], &cosine[lane]);
        }
        __syncthreads();
        const int col = lane * 8;
        const float4 qw0 = *reinterpret_cast<const float4 *>(qWeight + col);
        const float4 qw1 = *reinterpret_cast<const float4 *>(qWeight + col + 4);
        const float4 kw0 = *reinterpret_cast<const float4 *>(kWeight + col);
        const float4 kw1 = *reinterpret_cast<const float4 *>(kWeight + col + 4);
        for (int head = warp; head < qHeads + kvHeads; head += blockDim.x >> 5) {
            const bool isQuery = head < qHeads;
            const int h = isQuery ? head : head - qHeads;
            const half *input = isQuery ? qGate + (uint64_t(row) * qHeads + h) * 512 :
                                          key + (uint64_t(row) * kvHeads + h) * 256;
            const uint4 rawIn = *reinterpret_cast<const uint4 *>(input + col);
            const half2 *hIn = reinterpret_cast<const half2 *>(&rawIn);
            const float2 x0 = __half22float2(hIn[0]);
            const float2 x1 = __half22float2(hIn[1]);
            const float2 x2 = __half22float2(hIn[2]);
            const float2 x3 = __half22float2(hIn[3]);
            float sum = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y,
                        fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, x3.y * x3.y)))))));
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            const float scale = rsqrtf(sum * (1.0f / 256.0f) + eps);
            const float4 w0 = isQuery ? qw0 : kw0;
            const float4 w1 = isQuery ? qw1 : kw1;
            half2 r[4];
            r[0] = __floats2half2_rn(x0.x * scale * w0.x, x0.y * scale * w0.y);
            r[1] = __floats2half2_rn(x1.x * scale * w0.z, x1.y * scale * w0.w);
            r[2] = __floats2half2_rn(x2.x * scale * w1.x, x2.y * scale * w1.y);
            r[3] = __floats2half2_rn(x3.x * scale * w1.z, x3.y * scale * w1.w);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 self = __half22float2(r[k]);
                const float2 peer = make_float2(__shfl_xor_sync(0xffffffffu, self.x, 4),
                                                __shfl_xor_sync(0xffffffffu, self.y, 4));
                if (lane < 8) {
                    const int j = (lane & 3) * 8 + 2 * k;
                    r[k] = (lane < 4)
                        ? __floats2half2_rn(self.x * cosine[j] - peer.x * sine[j], self.y * cosine[j + 1] - peer.y * sine[j + 1])
                        : __floats2half2_rn(peer.x * sine[j] + self.x * cosine[j], peer.y * sine[j + 1] + self.y * cosine[j + 1]);
                }
            }
            uint4 outVec;
            half2 *oH = reinterpret_cast<half2 *>(&outVec);
            oH[0] = r[0]; oH[1] = r[1]; oH[2] = r[2]; oH[3] = r[3];
            if (isQuery) {
                half *dstQ = query + ((uint64_t(batch * qHeads + h) * sequence + token) * 256);
                *reinterpret_cast<uint4 *>(dstQ + col) = outVec;
                if constexpr (!SkipGate) {
                    half *sideQ = gate + (uint64_t(row) * qHeads + h) * 256;
                    *reinterpret_cast<uint4 *>(sideQ + col) = *reinterpret_cast<const uint4 *>(input + 256 + col);
                }
            } else {
                const uint64_t cacheHead = batch * kvHeads + h;
                const uint4 vVec = *reinterpret_cast<const uint4 *>(value + (uint64_t(row) * kvHeads + h) * 256 + col);
                if constexpr (Fp8KV) {
                    if (address.fp4Blocks) {
                        const uint64_t kOff = address.Offset(false, cacheHead, previous + token, keyStride);
                        const uint64_t vOff = address.Offset(true, cacheHead, previous + token, valueStride);
                        address.StoreFp4Vector<8>(keyCacheRaw, kOff + col, reinterpret_cast<const half *>(&outVec));
                        address.StoreFp4Vector<8>(valueCacheRaw, vOff + col, reinterpret_cast<const half *>(&vVec));
                        continue;
                    }
                    const half2 *vH = reinterpret_cast<const half2 *>(&vVec);
                    uint16_t kPacked[4], vPacked[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2_raw rRaw = *reinterpret_cast<const __half2_raw *>(&r[k]);
                        const __half2_raw sRaw = *reinterpret_cast<const __half2_raw *>(&vH[k]);
                        kPacked[k] = __nv_cvt_halfraw2_to_fp8x2(rRaw, __NV_SATFINITE, __NV_E4M3);
                        vPacked[k] = __nv_cvt_halfraw2_to_fp8x2(sRaw, __NV_SATFINITE, __NV_E4M3);
                    }
                    uint2 kOut, vOut;
                    memcpy(&kOut, kPacked, 8);
                    memcpy(&vOut, vPacked, 8);
                    address.StorePrefillPack<uint8_t>(false, keyCacheRaw, cacheHead, previous + token, keyStride, col, kOut);
                    address.StorePrefillPack<uint8_t>(true, valueCacheRaw, cacheHead, previous + token, valueStride, col, vOut);
                } else {
                    address.StorePrefillPack<half>(false, keyCacheRaw, cacheHead, previous + token, keyStride, col, outVec);
                    address.StorePrefillPack<half>(true, valueCacheRaw, cacheHead, previous + token, valueStride, col, vVec);
                }
            }
        }
    }

    // Each block owns one Q or K head of one token. The 64-thread reduction
    // matches the public RMSNorm kernels for head widths below 512, including
    // their pair/quad grouping. Materialize the normalized activation in its
    // original dtype before applying RoPE, just as the unfused path does.
    template <typename T>
    __global__ void Qwen4AttentionPrepareKernel(
            const T *qGate, const T *key, const T *value,
            const float *qWeight, const float *kWeight,
            const float *positions, T *query, T *gate,
            T *keyCache, T *valueCache, int sequence,
            int qHeads, int kvHeads, int headDim, int rotaryDim,
            int positionStride, bool interleaved, int sectionH, int sectionW,
            float eps, float ropeTheta, int previousLength,
            uint64_t keyHeadStride, uint64_t valueHeadStride, Qwen4CacheAddress address) {
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        const int row = blockIdx.x / (qHeads + kvHeads);
        const int head = blockIdx.x % (qHeads + kvHeads);
        const bool isQuery = head < qHeads;
        const int h = isQuery ? head : head - qHeads;
        const int batch = row / sequence, token = row % sequence;
        const T *input = isQuery
            ? qGate + ((uint64_t)row * qHeads + h) * headDim * 2
            : key + ((uint64_t)row * kvHeads + h) * headDim;
        const float *weight = isQuery ? qWeight : kWeight;
        __shared__ float warpSums[2], scale, normalized[512];
        float sum = 0.0f;
        if constexpr (std::is_same<T, float>::value) {
            for (int i = tid * 4; i < headDim; i += 64 * 4) {
                const float x = input[i], y = input[i + 1];
                const float z = input[i + 2], w = input[i + 3];
                sum += x * x + y * y + z * z + w * w;
            }
        } else {
            for (int i = tid * 2; i < headDim; i += 64 * 2) {
                const float x = Qwen4CudaToFloat(input[i]);
                const float y = Qwen4CudaToFloat(input[i + 1]);
                sum += x * x + y * y;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0) warpSums[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < 2 ? warpSums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            if (lane == 0) scale = rsqrtf(total / headDim + eps);
        }
        __syncthreads();
        for (int d = tid; d < headDim; d += 64) {
            normalized[d] = Qwen4CudaToFloat(Qwen4CudaFromFloat<T>(
                Qwen4CudaToFloat(input[d]) * scale * weight[d]));
        }
        __syncthreads();
        auto storeKey = [&](int d, T v) {
            if (isQuery) query[((uint64_t)(batch * qHeads + h) * sequence + token) * headDim + d] = v;
            else if (address.fp4Blocks) normalized[d] = Qwen4CudaToFloat(v);
            else address.Store(false, keyCache, batch * kvHeads + h, previousLength + token,
                               keyHeadStride, d, v);
        };
        const int halfDim = rotaryDim / 2;
        for (int d = tid; d < halfDim; d += 64) {
            float angle;
            if (interleaved) {
                const int axis = d % 3 == 1 && d < sectionH * 3 ? 1 :
                                 d % 3 == 2 && d < sectionW * 3 ? 2 : 0;
                angle = positions[axis * positionStride + token] /
                        powf(ropeTheta, (float)(2 * d) / rotaryDim);
            } else {
                const float position = (float)(int)positions[batch * positionStride + token];
                angle = FastllmPreciseRopeAngle(position, d, rotaryDim, ropeTheta);
            }
            const float sn = sinf(angle), cs = cosf(angle);
            const float a = normalized[d], b = normalized[d + halfDim];
            storeKey(d, Qwen4CudaFromFloat<T>(a * cs - b * sn));
            storeKey(d + halfDim, Qwen4CudaFromFloat<T>(a * sn + b * cs));
        }
        for (int d = rotaryDim + tid; d < headDim; d += 64) {
            storeKey(d, Qwen4CudaFromFloat<T>(normalized[d]));
        }
        if (!isQuery && address.fp4Blocks) {
            __syncthreads();
            for (int col = 16 * tid; col < headDim; col += 16 * blockDim.x) {
                address.StoreBlock(false, keyCache, batch * kvHeads + h, previousLength + token, keyHeadStride,
                    col, normalized + col);
                address.StoreBlock(true, valueCache, batch * kvHeads + h, previousLength + token, valueHeadStride,
                    col, value + ((uint64_t)row * kvHeads + h) * headDim + col);
            }
            return;
        }
        for (int d = tid; d < headDim; d += 64) {
            if (isQuery) {
                gate[((uint64_t)row * qHeads + h) * headDim + d] = input[headDim + d];
            } else {
                address.Store(true, valueCache, batch * kvHeads + h, previousLength + token,
                    valueHeadStride, d, value[((uint64_t)row * kvHeads + h) * headDim + d]);
            }
        }
    }

    template <typename T, bool PackedGate = false>
    __global__ void Qwen4AttentionOutputKernel(
            const T *context, const T *gate, T *output,
            uint64_t count, int heads, int sequence, int headDim,
            uint64_t contextHeadStride) {
        for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < count; i += (uint64_t)blockDim.x * gridDim.x) {
            const int d = i % headDim, head = (i / headDim) % heads;
            const uint64_t row = i / (headDim * heads);
            const int token = row % sequence, batch = row / sequence;
            const uint64_t source = (batch * heads + head) * contextHeadStride +
                                    (uint64_t)token * headDim + d;
            const uint64_t gateIndex = PackedGate ? 2 * (i - d) + headDim + d : i;
            output[i] = Qwen4AttentionGate(context[source], gate[gateIndex]);
        }
    }

    template <typename T>
    __global__ void Qwen4KVAppendKernel(
            const T *key, const T *value, const int32_t *decodeMeta,
            T *keyCache, T *valueCache, int heads, int headDim,
            int sequence, int previousLength,
            int keyInputHeadStride, int valueInputHeadStride,
            int keyCacheHeadStride, int valueCacheHeadStride,
            int capacity, Qwen4CacheAddress address) {
        const int tokenBase = decodeMeta == nullptr
            ? previousLength : decodeMeta[0];
        if (tokenBase < 0 || tokenBase + sequence > capacity) {
            return;
        }
        const int count = heads * sequence * headDim;
        for (int item = blockIdx.x * blockDim.x + threadIdx.x;
             item < count; item += blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const int token = (item / headDim) % sequence;
            const int head = item / (sequence * headDim);
            if (address.fp4Blocks) {
                if (!(column & 15)) {
                    address.StoreBlock(false, keyCache, head, tokenBase + token, keyCacheHeadStride, column,
                        key + uint64_t(head) * keyInputHeadStride + uint64_t(token) * headDim + column);
                    address.StoreBlock(true, valueCache, head, tokenBase + token, valueCacheHeadStride, column,
                        value + uint64_t(head) * valueInputHeadStride + uint64_t(token) * headDim + column);
                }
                continue;
            }
            address.Store(false, keyCache, head, tokenBase + token, keyCacheHeadStride, column,
                key[(uint64_t)head * keyInputHeadStride + (uint64_t)token * headDim + column]);
            address.Store(true, valueCache, head, tokenBase + token, valueCacheHeadStride, column,
                value[(uint64_t)head * valueInputHeadStride + (uint64_t)token * headDim + column]);
        }
    }

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
#include "qwen4-sparse-prefill.cuh"
#include "qwen4-sparse-prefill-bulk.cuh"
#include "qwen4-sparse-prefill-sm75.cuh"
#include "qwen4-gated-sparse-prefill.cuh"
#endif

    template <typename T>
    __global__ void Qwen4PackSparseQueryKernel(
            const T *query, T *packedQuery, int queryHeads,
            int sequence, int headDim, int rowStart, int rows) {
        const uint64_t total = (uint64_t)rows * queryHeads * headDim;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const uint64_t rowHead = item / headDim;
            const int head = rowHead % queryHeads;
            const int row = rowHead / queryHeads;
            const uint64_t source =
                ((uint64_t)head * sequence + rowStart + row) * headDim +
                column;
            packedQuery[item] = query[source];
        }
    }

    template <typename T>
    __global__ void Qwen4GatherSparseBatchKVKernel(
            const T *key, const T *value, const int32_t *indices,
            T *compactKey, T *compactValue, T *paddingMask, int keyHeads,
            int keyLength, int keyHeadStride, int valueHeadStride,
            int headDim, int width,
            int rowStart, int rows, const int32_t *decodeMeta,
            int appendedSequence, Qwen4CacheAddress address) {
        if (decodeMeta != nullptr) {
            keyLength = decodeMeta[0] + appendedSequence;
        }
        const uint64_t total =
            (uint64_t)rows * keyHeads * width * headDim;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const uint64_t vector = item / headDim;
            const int selected = vector % width;
            const int head = (vector / width) % keyHeads;
            const int row = vector / ((uint64_t)width * keyHeads);
            const int sourceToken = indices[
                (uint64_t)(rowStart + row) * width + selected];
            // Dense graph indices include every allocated column. A verifier
            // row must not see later draft rows already appended to the KV.
            const int rowLength = decodeMeta != nullptr
                ? decodeMeta[0] + rowStart + row + 1 : keyLength;
            const bool valid = sourceToken >= 0 && sourceToken < rowLength;
            if (valid) {
                compactKey[item] = address.Load(false, key, head, sourceToken, keyHeadStride, column);
                compactValue[item] = address.Load(true, value, head, sourceToken, valueHeadStride, column);
            } else {
                compactKey[item] = Qwen4CudaFromFloat<T>(0.0f);
                compactValue[item] = Qwen4CudaFromFloat<T>(0.0f);
            }
            if (column == 0 && head == 0) {
                paddingMask[(uint64_t)row * width + selected] =
                    Qwen4CudaFromFloat<T>(valid ? 0.0f : 1.0f);
            }
        }
    }

    template<bool COPY_VALUE = true>
    __global__ void Qwen4GatherSparseBatchKVHalf8Kernel(
            const half *key, const half *value, const int32_t *indices,
            half *compactKey, half *compactValue, half *paddingMask,
            int keyHeads, int keyLength, int keyHeadStride,
            int valueHeadStride, int headDim, int width,
            int rowStart, int rows, const int32_t *decodeMeta,
            int appendedSequence, Qwen4CacheAddress address) {
        if (decodeMeta != nullptr) {
            keyLength = decodeMeta[0] + appendedSequence;
        }
        constexpr int valuesPerVector = sizeof(uint4) / sizeof(half);
        const int vectorsPerToken = headDim / valuesPerVector;
        const uint64_t total =
            (uint64_t)rows * keyHeads * width * vectorsPerToken;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int vectorColumn = item % vectorsPerToken;
            const uint64_t tokenVector = item / vectorsPerToken;
            const int selected = tokenVector % width;
            const int head = (tokenVector / width) % keyHeads;
            const int row = tokenVector / ((uint64_t)width * keyHeads);
            const int sourceToken = indices[
                (uint64_t)(rowStart + row) * width + selected];
            const int rowLength = decodeMeta != nullptr
                ? decodeMeta[0] + rowStart + row + 1 : keyLength;
            const bool valid = sourceToken >= 0 && sourceToken < rowLength;
            uint4 keyVector = make_uint4(0, 0, 0, 0);
            uint4 valueVector = make_uint4(0, 0, 0, 0);
            if (valid) {
                const int column = vectorColumn * valuesPerVector;
                keyVector = address.LoadHalf8(false, key, head, sourceToken, keyHeadStride, column);
                if (COPY_VALUE)
                    valueVector = address.LoadHalf8(true, value, head, sourceToken, valueHeadStride, column);
            }
            reinterpret_cast<uint4 *>(compactKey)[item] = keyVector;
            if (COPY_VALUE) reinterpret_cast<uint4 *>(compactValue)[item] = valueVector;
            if (vectorColumn == 0 && head == 0) {
                paddingMask[(uint64_t)row * width + selected] =
                    __float2half_rn(valid ? 0.0f : 1.0f);
            }
        }
    }

    template <typename T>
    __global__ void Qwen4UnpackSparseOutputKernel(
            const T *packedOutput, T *output, int queryHeads,
            int sequence, int headDim, int rowStart, int rows) {
        const uint64_t total = (uint64_t)rows * queryHeads * headDim;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const uint64_t rowHead = item / headDim;
            const int head = rowHead % queryHeads;
            const int row = rowHead / queryHeads;
            const uint64_t destination =
                ((uint64_t)head * sequence + rowStart + row) * headDim +
                column;
            output[destination] = packedOutput[item];
        }
    }

} // namespace

bool FastllmCudaQwen4AttentionPrepare(
        const fastllm::Data &qGate, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &qNorm,
        const fastllm::Data &kNorm, const fastllm::Data &positions,
        fastllm::Data &query, fastllm::Data &gate,
        fastllm::Data &keyCache, fastllm::Data &valueCache,
        int headDim, int rotaryDim, int sectionH, int sectionW,
        float eps, float ropeTheta, int previousLength,
        bool skipGateCopy) {
    const int device = FastllmCudaGetDevice();
    if (headDim <= 0 || headDim >= 512 || headDim % 4 ||
        rotaryDim <= 0 || rotaryDim > headDim || rotaryDim % 2 ||
        !std::isfinite(eps) || eps <= 0 || !std::isfinite(ropeTheta) || ropeTheta <= 0 ||
        !Qwen4CudaActivationType(qGate.dataType) ||
        qGate.dims.size() != 3 || key.dims.size() != 3 ||
        key.dataType != qGate.dataType || value.dataType != qGate.dataType ||
        value.dims != key.dims || qGate.dims[0] != key.dims[0] ||
        qGate.dims[1] != key.dims[1] || qGate.dims[0] <= 0 || qGate.dims[1] <= 0 ||
        qGate.dims[2] <= 0 || qGate.dims[2] % (headDim * 2) ||
        key.dims[2] <= 0 || key.dims[2] % headDim ||
        qNorm.dataType != fastllm::DataType::FLOAT32 || kNorm.dataType != qNorm.dataType ||
        qNorm.dims != std::vector<int>({headDim}) || kNorm.dims != qNorm.dims ||
        positions.dataType != fastllm::DataType::FLOAT32 || positions.dims.size() != 2) {
        return false;
    }
    const int batch = qGate.dims[0], sequence = qGate.dims[1];
    const int qHeads = qGate.dims[2] / (headDim * 2), kvHeads = key.dims[2] / headDim;
    const bool interleaved = positions.dims[0] == 3;
    if (positions.dims[1] < sequence || qHeads % kvHeads ||
        (interleaved ? (batch != 1 || sectionH < 0 || sectionW < 0 ||
                        sectionH + sectionW > rotaryDim / 2)
                     : positions.dims[0] != batch)) return false;
    for (const auto *data : {&qGate, &key, &value, &qNorm, &kNorm, &positions}) {
        if (!Qwen4AttentionCudaData(*data, device)) return false;
    }
    if (keyCache.dataType != valueCache.dataType) return false;
    for (const auto *cache : {&keyCache, &valueCache}) {
        const auto &capacity = cache->expansionDims.empty() ? cache->dims : cache->expansionDims;
        if (!Qwen4AttentionCudaData(*cache, device, false) ||
            (cache->dataType != qGate.dataType && !Qwen4IsQuantizedKV(cache->dataType)) || capacity.size() != 3 ||
            capacity[0] != batch * kvHeads || capacity[2] != headDim ||
            cache->strides.size() != 3 || cache->strides[2] != 1 ||
            cache->strides[1] != (uint64_t)headDim ||
            cache->strides[0] < (uint64_t)capacity[1] * headDim ||
            previousLength < 0 || (int64_t)previousLength + sequence > capacity[1]) return false;
    }
    Qwen4AttentionAllocate(query, qGate, {batch * qHeads, sequence, headDim}, false);
    const bool packedCache = Qwen4IsQuantizedKV(keyCache.dataType);
    const bool fastPrefillVec =
        (keyCache.dataType == fastllm::FLOAT16 || packedCache) && qGate.dataType == fastllm::FLOAT16 &&
        sequence >= 32 && headDim == 256 && rotaryDim == 64 &&
        (!keyCache.kvMemCache || keyCache.dataType != fastllm::FP4_E2M1) &&
        !(keyCache.strides[0] & 7) && !(valueCache.strides[0] & 7) &&
        !((uintptr_t(qGate.cudaData) | uintptr_t(key.cudaData) | uintptr_t(value.cudaData) | uintptr_t(query.cudaData)) & 15) &&
        !((uintptr_t(Qwen4CachePayload(keyCache)) | uintptr_t(Qwen4CachePayload(valueCache))) & (packedCache ? 7 : 15)) &&
        !((uintptr_t(qNorm.cudaData) | uintptr_t(kNorm.cudaData)) & 15);
    const bool doSkipGate = fastPrefillVec && skipGateCopy;
    if (!doSkipGate) {
        Qwen4AttentionAllocate(gate, qGate, {batch, sequence, qHeads * headDim}, false);
    }
    const bool canUseFast = fastPrefillVec && (doSkipGate || !(uintptr_t(gate.cudaData) & 15));
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        Qwen4AttentionPrepareKernel<T><<<batch * sequence * (qHeads + kvHeads), 64, 0, cudaStreamPerThread>>>(
            (const T*)qGate.cudaData, (const T*)key.cudaData, (const T*)value.cudaData,
            (const float*)qNorm.cudaData, (const float*)kNorm.cudaData,
            (const float*)positions.cudaData, (T*)query.cudaData, (T*)gate.cudaData,
            (T*)Qwen4CachePayload(keyCache), (T*)Qwen4CachePayload(valueCache), sequence, qHeads, kvHeads,
            headDim, rotaryDim, positions.dims[1], interleaved, sectionH, sectionW,
            eps, ropeTheta, previousLength, keyCache.strides[0], valueCache.strides[0], Qwen4GetCacheAddress(keyCache, valueCache));
    };
    if (canUseFast) {
        const Qwen4RopeFreqs32 freqs = MakeQwen4RopeFreqs32(ropeTheta);
        const int prepThreads = 256;
        auto runFast = [&](auto fp8Tag, auto skipTag) {
            Qwen4PreparePrefillHeads<decltype(fp8Tag)::value, decltype(skipTag)::value><<<batch * sequence, prepThreads, 0, cudaStreamPerThread>>>(
                (const half *)qGate.cudaData, (const half *)key.cudaData, (const half *)value.cudaData,
                (const float *)qNorm.cudaData, (const float *)kNorm.cudaData, (const float *)positions.cudaData,
                (half *)query.cudaData, doSkipGate ? nullptr : (half *)gate.cudaData, Qwen4CachePayload(keyCache),
                Qwen4CachePayload(valueCache), sequence, qHeads, kvHeads, positions.dims[1],
                interleaved, sectionH, sectionW, eps, ropeTheta, freqs, previousLength, keyCache.strides[0],
                valueCache.strides[0], Qwen4GetCacheAddress(keyCache, valueCache));
        };
        if (packedCache) {
            if (doSkipGate) runFast(std::true_type{}, std::true_type{});
            else runFast(std::true_type{}, std::false_type{});
        } else {
            if (doSkipGate) runFast(std::false_type{}, std::true_type{});
            else runFast(std::false_type{}, std::false_type{});
        }
    } else if (qGate.dataType == fastllm::DataType::FLOAT32) launch(float{});
    else if (qGate.dataType == fastllm::DataType::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    DeviceSync();
    fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                            "Qwen4 fused attention preparation failed.");
    return true;
}

bool FastllmCudaQwen4AttentionOutput(
        const fastllm::Data &context, const fastllm::Data &gate,
        fastllm::Data &output) {
    const int device = FastllmCudaGetDevice();
    if (context.dims.size() != 3 || gate.dims.size() != 3 ||
        !Qwen4CudaActivationType(context.dataType) || gate.dataType != context.dataType ||
        !Qwen4AttentionCudaData(context, device, false) ||
        !Qwen4AttentionCudaData(gate, device) || gate.dims[0] <= 0 ||
        context.dims[0] <= 0 || context.dims[0] % gate.dims[0] ||
        context.dims[1] <= 0 || context.dims[2] <= 0 ||
        context.dims[1] != gate.dims[1] ||
        context.strides[2] != 1 || context.strides[1] != (uint64_t)context.dims[2] ||
        context.strides[0] < (uint64_t)context.dims[1] * context.dims[2] ||
        &output == &context || &output == &gate) return false;
    const int heads = context.dims[0] / gate.dims[0];
    const int64_t width = int64_t(heads) * context.dims[2];
    const bool packed = gate.dims[2] == 2 * width &&
        (gate.dataType == fastllm::FLOAT16 || gate.dataType == fastllm::BFLOAT16);
    if (!packed && gate.dims[2] != width) return false;
    if (packed) Qwen4AttentionAllocate(output, gate, {gate.dims[0], gate.dims[1], int(width)}, false);
    else Qwen4AttentionAllocate(output, gate, gate.dims, false);
    const uint64_t count = output.Count(0);
    const int blocks = std::min<uint64_t>(65535, (count + 255) / 256);
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        Qwen4AttentionOutputKernel<T><<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const T*)context.cudaData, (const T*)gate.cudaData, (T*)output.cudaData,
            count, heads, context.dims[1], context.dims[2],
            context.strides[0]);
    };
    if (packed) {
        if (context.dataType == fastllm::DataType::BFLOAT16) {
            Qwen4AttentionOutputKernel<__nv_bfloat16, true><<<blocks, 256, 0, cudaStreamPerThread>>>(
                (const __nv_bfloat16*)context.cudaData, (const __nv_bfloat16*)gate.cudaData,
                (__nv_bfloat16*)output.cudaData, count, heads, context.dims[1], context.dims[2], context.strides[0]);
        } else {
            Qwen4AttentionOutputKernel<half, true><<<blocks, 256, 0, cudaStreamPerThread>>>(
                (const half*)context.cudaData, (const half*)gate.cudaData, (half*)output.cudaData,
                count, heads, context.dims[1], context.dims[2], context.strides[0]);
        }
    } else if (context.dataType == fastllm::DataType::FLOAT32) launch(float{});
    else if (context.dataType == fastllm::DataType::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    DeviceSync();
    fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                            "Qwen4 fused attention output failed.");
    return true;
}

static bool FastllmCudaQwen4KVAppendImpl(
        const fastllm::Data &key, const fastllm::Data &value,
        const int32_t *decodeMeta, int previousLength,
        fastllm::Data &keyCache, fastllm::Data &valueCache) {
    const int heads = key.dims.size() == 3 ? key.dims[0] : 0;
    const int sequence = key.dims.size() == 3 ? key.dims[1] : 0;
    const int headDim = key.dims.size() == 3 ? key.dims[2] : 0;
    const int keyCacheHeads = keyCache.dims.size() == 3
        ? keyCache.dims[0]
        : (keyCache.expansionDims.size() == 3
            ? keyCache.expansionDims[0] : 0);
    const int valueCacheHeads = valueCache.dims.size() == 3
        ? valueCache.dims[0]
        : (valueCache.expansionDims.size() == 3
            ? valueCache.expansionDims[0] : 0);
    const int keyCacheDim = keyCache.dims.size() == 3
        ? keyCache.dims[2]
        : (keyCache.expansionDims.size() == 3
            ? keyCache.expansionDims[2] : 0);
    const int valueCacheDim = valueCache.dims.size() == 3
        ? valueCache.dims[2]
        : (valueCache.expansionDims.size() == 3
            ? valueCache.expansionDims[2] : 0);
    const int keyCapacity = keyCache.expansionDims.size() == 3
        ? keyCache.expansionDims[1]
        : (keyCache.dims.size() == 3 ? keyCache.dims[1] : 0);
    const int valueCapacity = valueCache.expansionDims.size() == 3
        ? valueCache.expansionDims[1]
        : (valueCache.dims.size() == 3 ? valueCache.dims[1] : 0);
    if (key.dataDevice != fastllm::DataDevice::CUDA ||
        value.dataDevice != fastllm::DataDevice::CUDA ||
        keyCache.dataDevice != fastllm::DataDevice::CUDA ||
        valueCache.dataDevice != fastllm::DataDevice::CUDA ||
        key.cudaData == nullptr || value.cudaData == nullptr ||
        keyCache.cudaData == nullptr || valueCache.cudaData == nullptr ||
        !Qwen4CudaActivationType(key.dataType) ||
        value.dataType != key.dataType || valueCache.dataType != keyCache.dataType ||
        (keyCache.dataType != key.dataType && !Qwen4IsQuantizedKV(keyCache.dataType)) || key.dims.size() != 3 ||
        value.dims != key.dims || heads <= 0 || sequence <= 0 ||
        headDim <= 0 || keyCacheHeads != heads ||
        valueCacheHeads != heads || keyCacheDim != headDim ||
        valueCacheDim != headDim || keyCapacity <= 0 ||
        valueCapacity <= 0 || key.strides.size() != 3 ||
        value.strides.size() != 3 || keyCache.strides.size() != 3 ||
        valueCache.strides.size() != 3 ||
        key.strides[1] != (uint64_t)headDim ||
        value.strides[1] != (uint64_t)headDim ||
        keyCache.strides[1] != (uint64_t)headDim ||
        valueCache.strides[1] != (uint64_t)headDim ||
        (decodeMeta == nullptr &&
         (previousLength < 0 || previousLength + sequence > keyCapacity ||
          previousLength + sequence > valueCapacity)) ||
        (decodeMeta != nullptr &&
         (sequence > keyCapacity || sequence > valueCapacity))) {
        return false;
    }
    constexpr int threads = 256;
    const int blocks = std::min(
        1024, (heads * sequence * headDim + threads - 1) / threads);
    const auto address = Qwen4GetCacheAddress(keyCache, valueCache);
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        Qwen4KVAppendKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)key.cudaData, (const T*)value.cudaData,
            decodeMeta, (T*)Qwen4CachePayload(keyCache),
            (T*)Qwen4CachePayload(valueCache), heads, headDim,
            sequence, previousLength,
            (int)key.strides[0], (int)value.strides[0],
            (int)keyCache.strides[0], (int)valueCache.strides[0],
            std::min(keyCapacity, valueCapacity), address);
    };
    if (key.dataType == fastllm::DataType::FLOAT32) launch(float{});
    else if (key.dataType == fastllm::DataType::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4KVAppend(
        const fastllm::Data &key, const fastllm::Data &value,
        int previousLength,
        fastllm::Data &keyCache, fastllm::Data &valueCache) {
    return FastllmCudaQwen4KVAppendImpl(
        key, value, nullptr, previousLength, keyCache, valueCache);
}

bool FastllmCudaQwen4KVAppendGraph(
        const fastllm::Data &key, const fastllm::Data &value,
        const int32_t *decodeMeta,
        fastllm::Data &keyCache, fastllm::Data &valueCache) {
    if (decodeMeta == nullptr) {
        return false;
    }
    return FastllmCudaQwen4KVAppendImpl(
        key, value, decodeMeta, 0, keyCache, valueCache);
}

static bool FastllmCudaQwen4GatherKVImpl(
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const int32_t *decodeMeta,
        fastllm::Data &compactKey, fastllm::Data &compactValue) {
    const int keyHeads = key.dims.size() == 3 ? key.dims[0] : 0;
    const int keyLength = key.dims.size() == 3 ? key.dims[1] : 0;
    const int headDim = key.dims.size() == 3 ? key.dims[2] : 0;
    const int width = indices.dims.size() == 2 ? indices.dims[1] : 0;
    const std::vector<int> compactDims = {keyHeads, width, headDim};
    const bool graphMode = decodeMeta != nullptr;
    const int capacity = graphMode && key.expansionDims.size() == 3
        ? key.expansionDims[1] : keyLength;
    const int valueCapacity = value.expansionDims.size() == 3
        ? value.expansionDims[1]
        : (value.dims.size() == 3 ? value.dims[1] : 0);
    if (key.dataDevice != fastllm::DataDevice::CUDA ||
        value.dataDevice != fastllm::DataDevice::CUDA ||
        indices.dataDevice != fastllm::DataDevice::CUDA ||
        compactKey.dataDevice != fastllm::DataDevice::CUDA ||
        compactValue.dataDevice != fastllm::DataDevice::CUDA ||
        key.cudaData == nullptr || value.cudaData == nullptr ||
        indices.cudaData == nullptr || compactKey.cudaData == nullptr ||
        compactValue.cudaData == nullptr ||
        !Qwen4CudaActivationType(compactKey.dataType) || value.dataType != key.dataType ||
        (key.dataType != compactKey.dataType && !Qwen4IsQuantizedKV(key.dataType)) ||
        compactValue.dataType != compactKey.dataType ||
        indices.dataType != fastllm::DataType::INT32 ||
        key.dims.size() != 3 || value.dims != key.dims ||
        indices.dims.size() != 2 || indices.dims[0] != 1 ||
        keyHeads <= 0 || keyLength <= 0 || headDim <= 0 || width <= 0 ||
        capacity <= 0 ||
        compactKey.dims != compactDims || compactValue.dims != compactDims ||
        key.strides.size() != 3 || value.strides.size() != 3 ||
        indices.strides.size() != 2 ||
        key.strides[1] != (uint64_t)headDim ||
        value.strides[1] != (uint64_t)headDim ||
        indices.strides[0] != (uint64_t)width ||
        (graphMode &&
         (valueCapacity != capacity || compactKey.strides.size() != 3 ||
          compactValue.strides.size() != 3 ||
          compactKey.strides[0] != (uint64_t)width * headDim ||
          compactValue.strides[0] != (uint64_t)width * headDim))) {
        return false;
    }
    constexpr int threads = 256;
    const uint64_t count = (uint64_t)keyHeads * width * headDim;
    const int blocks = std::min<uint64_t>(
        1024, (count + threads - 1) / threads);
    if (auto *cache = fastllm::Qwen4GetKvMem(key))
        cache->Prepare(indices, 0, 1, keyLength, decodeMeta);
    const auto address = Qwen4GetCacheAddress(key, value);
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        Qwen4GatherKVKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)Qwen4CachePayload(key), (const T*)Qwen4CachePayload(value),
            (const int32_t*)indices.cudaData, (T*)compactKey.cudaData,
            (T*)compactValue.cudaData, keyHeads, capacity,
            (int)key.strides[0], (int)value.strides[0],
            headDim, width, decodeMeta, address);
    };
    if (compactKey.dataType == fastllm::DataType::FLOAT32) launch(float{});
    else if (compactKey.dataType == fastllm::DataType::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GatherKVGraph(
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const int32_t *decodeMeta,
        fastllm::Data &compactKey, fastllm::Data &compactValue) {
    if (decodeMeta == nullptr) {
        return false;
    }
    return FastllmCudaQwen4GatherKVImpl(
        key, value, indices, decodeMeta, compactKey, compactValue);
}

bool FastllmCudaQwen4GatherKV(
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, fastllm::Data &compactKey,
        fastllm::Data &compactValue) {
    return FastllmCudaQwen4GatherKVImpl(
        key, value, indices, nullptr, compactKey, compactValue);
}

static bool FastllmCudaQwen4PrepareSparseBatchImpl(
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        fastllm::Data &packedQuery, fastllm::Data &compactKey,
        fastllm::Data &compactValue, fastllm::Data &paddingMask,
        int rowStart, int rows, const int32_t *decodeMeta,
        int appendedSequence) {
    const int queryHeads = query.dims.size() == 3 ? query.dims[0] : 0;
    const int sequence = query.dims.size() == 3 ? query.dims[1] : 0;
    const int headDim = query.dims.size() == 3 ? query.dims[2] : 0;
    const int keyHeads = key.dims.size() == 3 ? key.dims[0] : 0;
    const int keyLength = key.dims.size() == 3 ? key.dims[1] : 0;
    const bool graphMode = decodeMeta != nullptr;
    const int keyCapacity = graphMode && key.expansionDims.size() == 3
        ? key.expansionDims[1] : keyLength;
    const int valueCapacity = graphMode && value.expansionDims.size() == 3
        ? value.expansionDims[1]
        : (value.dims.size() == 3 ? value.dims[1] : 0);
    const int width = indices.dims.size() == 2 ? indices.dims[1] : 0;
    const std::vector<int> packedQueryDims = {
        rows * queryHeads, 1, headDim};
    const std::vector<int> compactDims = {
        rows * keyHeads, width, headDim};
    const std::vector<int> maskDims = {rows, 1, width};
    if (query.dataDevice != fastllm::DataDevice::CUDA ||
        key.dataDevice != fastllm::DataDevice::CUDA ||
        value.dataDevice != fastllm::DataDevice::CUDA ||
        indices.dataDevice != fastllm::DataDevice::CUDA ||
        packedQuery.dataDevice != fastllm::DataDevice::CUDA ||
        compactKey.dataDevice != fastllm::DataDevice::CUDA ||
        compactValue.dataDevice != fastllm::DataDevice::CUDA ||
        paddingMask.dataDevice != fastllm::DataDevice::CUDA ||
        query.cudaData == nullptr || key.cudaData == nullptr ||
        value.cudaData == nullptr || indices.cudaData == nullptr ||
        packedQuery.cudaData == nullptr || compactKey.cudaData == nullptr ||
        compactValue.cudaData == nullptr || paddingMask.cudaData == nullptr ||
        !Qwen4CudaActivationType(query.dataType) ||
        (key.dataType != query.dataType && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        packedQuery.dataType != query.dataType ||
        compactKey.dataType != query.dataType ||
        compactValue.dataType != query.dataType ||
        paddingMask.dataType != query.dataType ||
        indices.dataType != fastllm::DataType::INT32 ||
        query.dims.size() != 3 || key.dims.size() != 3 ||
        value.dims != key.dims || indices.dims.size() != 2 ||
        indices.dims[0] != sequence || queryHeads <= 0 || keyHeads <= 0 ||
        keyLength <= 0 || keyCapacity <= 0 || headDim <= 0 ||
        key.dims[2] != headDim ||
        width <= 0 || rowStart < 0 || rows <= 0 ||
        rowStart + rows > sequence ||
        (graphMode &&
         (appendedSequence <= 0 || appendedSequence != sequence ||
          valueCapacity != keyCapacity)) ||
        packedQuery.dims != packedQueryDims ||
        compactKey.dims != compactDims || compactValue.dims != compactDims ||
        paddingMask.dims != maskDims ||
        key.strides.size() != 3 || value.strides.size() != 3 ||
        key.strides[1] != (uint64_t)headDim ||
        value.strides[1] != (uint64_t)headDim) {
        return false;
    }

    constexpr int threads = 256;
    const uint64_t queryCount =
        (uint64_t)rows * queryHeads * headDim;
    const uint64_t kvCount =
        (uint64_t)rows * keyHeads * width * headDim;
    const int queryBlocks = std::min<uint64_t>(
        1024, (queryCount + threads - 1) / threads);
    const int kvBlocks = std::min<uint64_t>(
        1024, (kvCount + threads - 1) / threads);
    const int32_t *indexData = (const int32_t*)indices.cudaData;
    if (auto *cache = fastllm::Qwen4GetKvMem(key))
        cache->Prepare(indices, rowStart, rows, keyLength, decodeMeta, appendedSequence);
    const auto address = Qwen4GetCacheAddress(key, value);
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        Qwen4PackSparseQueryKernel<<<queryBlocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)query.cudaData, (T*)packedQuery.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
        Qwen4GatherSparseBatchKVKernel<<<kvBlocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)Qwen4CachePayload(key), (const T*)Qwen4CachePayload(value),
            indexData, (T*)compactKey.cudaData,
            (T*)compactValue.cudaData, (T*)paddingMask.cudaData,
            keyHeads, keyCapacity,
            (int)key.strides[0], (int)value.strides[0], headDim,
            width, rowStart, rows, decodeMeta, appendedSequence, address);
    };
    if (query.dataType == fastllm::DataType::FLOAT32) {
        launch(float{});
    } else if (key.dataType == fastllm::FLOAT16 && query.dataType == fastllm::DataType::FLOAT16 &&
               headDim % (int)(sizeof(uint4) / sizeof(half)) == 0 &&
               ((uintptr_t)Qwen4CachePayload(key) % alignof(uint4)) == 0 &&
               ((uintptr_t)Qwen4CachePayload(value) % alignof(uint4)) == 0 &&
               ((uintptr_t)compactKey.cudaData % alignof(uint4)) == 0 &&
               ((uintptr_t)compactValue.cudaData % alignof(uint4)) == 0) {
        Qwen4PackSparseQueryKernel<<<queryBlocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)query.cudaData, (half*)packedQuery.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
        constexpr int valuesPerVector = sizeof(uint4) / sizeof(half);
        const uint64_t vectorCount = kvCount / valuesPerVector;
        const int vectorBlocks = std::min<uint64_t>(
            1024, (vectorCount + threads - 1) / threads);
        Qwen4GatherSparseBatchKVHalf8Kernel<<<
            vectorBlocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)Qwen4CachePayload(key), (const half*)Qwen4CachePayload(value),
            indexData, (half*)compactKey.cudaData,
            (half*)compactValue.cudaData, (half*)paddingMask.cudaData,
            keyHeads, keyCapacity,
            (int)key.strides[0], (int)value.strides[0], headDim,
            width, rowStart, rows, decodeMeta, appendedSequence, address);
    } else if (query.dataType == fastllm::DataType::FLOAT16) {
        launch(half{});
    } else {
        launch(__nv_bfloat16{});
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4PrepareSparseBatch(
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        fastllm::Data &packedQuery, fastllm::Data &compactKey,
        fastllm::Data &compactValue, fastllm::Data &paddingMask,
        int rowStart, int rows) {
    return FastllmCudaQwen4PrepareSparseBatchImpl(
        query, key, value, indices, packedQuery, compactKey,
        compactValue, paddingMask, rowStart, rows, nullptr, 0);
}

bool FastllmCudaQwen4PrepareSparseBatchGraph(
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        const int32_t *decodeMeta, int appendedSequence,
        fastllm::Data &packedQuery, fastllm::Data &compactKey,
        fastllm::Data &compactValue, fastllm::Data &paddingMask,
        int rowStart, int rows) {
    if (decodeMeta == nullptr) {
        return false;
    }
    return FastllmCudaQwen4PrepareSparseBatchImpl(
        query, key, value, indices, packedQuery, compactKey,
        compactValue, paddingMask, rowStart, rows,
        decodeMeta, appendedSequence);
}

bool FastllmCudaQwen4UnpackSparseBatch(
        const fastllm::Data &packedOutput, fastllm::Data &output,
        int rowStart, int rows) {
    const int queryHeads = output.dims.size() == 3 ? output.dims[0] : 0;
    const int sequence = output.dims.size() == 3 ? output.dims[1] : 0;
    const int headDim = output.dims.size() == 3 ? output.dims[2] : 0;
    const std::vector<int> packedDims = {
        rows * queryHeads, 1, headDim};
    if (packedOutput.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        packedOutput.cudaData == nullptr || output.cudaData == nullptr ||
        !Qwen4CudaActivationType(output.dataType) ||
        packedOutput.dataType != output.dataType ||
        output.dims.size() != 3 || packedOutput.dims != packedDims ||
        queryHeads <= 0 || sequence <= 0 || headDim <= 0 ||
        rowStart < 0 || rows <= 0 || rowStart + rows > sequence) {
        return false;
    }
    constexpr int threads = 256;
    const uint64_t count = (uint64_t)rows * queryHeads * headDim;
    const int blocks = std::min<uint64_t>(
        1024, (count + threads - 1) / threads);
    if (output.dataType == fastllm::DataType::FLOAT32) {
        Qwen4UnpackSparseOutputKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const float*)packedOutput.cudaData, (float*)output.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
    } else if (output.dataType == fastllm::DataType::FLOAT16) {
        Qwen4UnpackSparseOutputKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)packedOutput.cudaData, (half*)output.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
    } else {
        Qwen4UnpackSparseOutputKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)packedOutput.cudaData,
            (__nv_bfloat16*)output.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4CausalPrefill(const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        fastllm::Data &output, int groups, float scale, int previousLength,
        int denseContextLimit) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if (query.dataType != FLOAT16 || (key.dataType != FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        indices.dataType != INT32 || query.dims.size() != 3 || key.dims.size() != 3 ||
        value.dims != key.dims || indices.dims.size() != 2 || groups <= 0 ||
        query.dims[0] != key.dims[0] * groups || query.dims[2] != key.dims[2] ||
        query.dims[1] != indices.dims[0] || query.dims[2] <= 0 || query.dims[2] > 256 ||
        query.dims[2] % 16 || indices.dims[1] <= 0 || indices.dims[1] > 3072 ||
        query.dataDevice != CUDA || key.dataDevice != CUDA || value.dataDevice != CUDA ||
        indices.dataDevice != CUDA || !query.cudaData || !key.cudaData || !value.cudaData ||
        !indices.cudaData || previousLength < 0 || denseContextLimit <= previousLength ||
        denseContextLimit > 4096 || key.dims[1] != previousLength + query.dims[1] ||
        query.strides != std::vector<uint64_t>({uint64_t(query.dims[1]) * query.dims[2],
            uint64_t(query.dims[2]), 1}) ||
        indices.strides != std::vector<uint64_t>({uint64_t(indices.dims[1]), 1}) ||
        (!fastllm::FastQ4FixedPrefillCapture() && FastllmCudaGraphIsCapturingFast())) return false;
    const int prefix = denseContextLimit - previousLength, rows = query.dims[1];
    if (prefix < 32 || rows - prefix < 32) return false;
    const int heads = query.dims[0], dim = query.dims[2], width = indices.dims[1];
    const int device = FastllmCudaGetDevice();
    const auto stream = cudaStreamPerThread;
    auto allocate = [&](Data &data) {
        data.cudaWorkspace = query.cudaWorkspace;
        data.dataDevice = CUDA;
        data.dataDeviceIds = {device};
        data.Allocate(false);
    };
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.Resize(query.dims);
    output.dataDevice = CUDA;
    output.dataDeviceIds = {device};
    output.Allocate(false);
    for (int part = 0; part < 2; ++part) {
        const int start = part ? prefix : 0, n = part ? rows - prefix : prefix;
        Data q(FLOAT16, {heads, n, dim}), result(FLOAT16, {heads, n, dim});
        allocate(q); allocate(result);
        AssertInFastLLM(cudaMemcpy2DAsync(q.cudaData, size_t(n) * dim * 2,
            static_cast<const half *>(query.cudaData) + size_t(start) * dim,
            size_t(rows) * dim * 2, size_t(n) * dim * 2, heads,
            cudaMemcpyDeviceToDevice, stream) == cudaSuccess, "QSA query slice failed");
        Data selected(INT32, {n, width}, CUDA,
            static_cast<int32_t *>(indices.cudaData) + size_t(start) * width);
        selected.cudaDataBorrowed = true;
        selected.dataDeviceIds = {device};
        if (part == 0) {
            Data prefixIds(INT32, {1, denseContextLimit});
            allocate(prefixIds);
            Qwen4FillArangeKernel<<<(denseContextLimit + 255) / 256, 256, 0, stream>>>(
                static_cast<int32_t *>(prefixIds.cudaData), denseContextLimit);
            Data k(FLOAT16, {key.dims[0], denseContextLimit, dim}), v(FLOAT16, k.dims);
            Data mask(FLOAT16, {1, n, denseContextLimit});
            allocate(k); allocate(v); allocate(mask);
            // Gather logical KV rows: this also handles paged and host-tiered caches.
            if (!FastllmCudaQwen4GatherKV(key, value, prefixIds, k, v)) return false;
            AssertInFastLLM(FastllmCudaQwen4QSABuildMask(selected, q, mask, denseContextLimit),
                           "QSA prefix mask failed");
            if (!FastllmCudaHalfAttention(q, k, v, mask, result, groups, scale, 1)) return false;
        } else if (!FastllmCudaQwen4SparsePrefill(q, key, value, selected, result, groups, scale)) {
            return false;
        }
        AssertInFastLLM(cudaMemcpy2DAsync(static_cast<half *>(output.cudaData) + size_t(start) * dim,
            size_t(rows) * dim * 2, result.cudaData, size_t(n) * dim * 2,
            size_t(n) * dim * 2, heads, cudaMemcpyDeviceToDevice, stream) == cudaSuccess,
            "QSA output slice failed");

    }
    return true;
#endif
}

bool FastllmCudaQwen4GatedSparsePrefill(const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices, const fastllm::Data &gate,
        fastllm::Data &output, float scale) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    using namespace qwen4_prefill;
    const int device = FastllmCudaGetDevice();
    const int arch = FastllmCudaRuntimeArch();
    const bool isBf16 = (query.dataType == BFLOAT16);
    const bool validTypes = isBf16
        ? (gate.dataType == BFLOAT16 && key.dataType == BFLOAT16 && value.dataType == BFLOAT16)
        : (query.dataType == FLOAT16 && gate.dataType == FLOAT16 &&
           (key.dataType == FLOAT16 || Qwen4IsQuantizedKV(key.dataType)) && value.dataType == key.dataType);
    if (arch < 80 || (!fastllm::FastQ4FixedPrefillCapture() && FastllmCudaGraphIsCapturingFast()) ||
        query.dims.size() != 3 || key.dims.size() != 3 || value.dims != key.dims ||
        indices.dims.size() != 2 || !validTypes ||
        indices.dataType != INT32 ||
        !key.isPagedKVCache || !value.isPagedKVCache || key.kvMemCache || value.kvMemCache ||
        !key.pagedKVCacheData || !value.pagedKVCacheData || key.pageLen <= 0 || key.pageLen != value.pageLen ||
        !Qwen4AttentionCudaData(query, device) || !Qwen4AttentionCudaData(gate, device) ||
        !Qwen4AttentionCudaData(indices, device) || !Qwen4AttentionCudaData(key, device, false) ||
        !Qwen4AttentionCudaData(value, device, false)) return false;
    const int heads = query.dims[0], rows = query.dims[1], kvHeads = key.dims[0], width = indices.dims[1];
    if (kvHeads <= 0 || kvHeads > 65535) return false;
    const int groups = heads / kvHeads;
    if (query.dims[2] != Dim || key.dims[2] != Dim || rows < 16 || indices.dims[0] != rows ||
        width < 128 || width > 3072 || heads % kvHeads ||
        groups < 8 || groups > 16 || key.dims[1] <= 0 || heads > INT_MAX / Dim) return false;
    const bool packedQGate = (gate.dims == std::vector<int>({1, rows, heads * Dim * 2}));
    if (!packedQGate && gate.dims != std::vector<int>({1, rows, heads * Dim})) return false;
    const int gateHeadStride = packedQGate ? (Dim * 2) : Dim;
    const int gateHeadOffset = packedQGate ? Dim : 0;
    for (auto *pool : {key.pagedKVCacheData, value.pagedKVCacheData})
        if (pool->dataType != key.dataType || !pool->cudaData || (uintptr_t(pool->cudaData) & 15) ||
            pool->dims.size() != 4 || pool->dims[0] <= 0 || pool->dims[0] > INT_MAX / key.pageLen ||
            pool->dims[1] != key.pageLen || pool->dims[2] != kvHeads || pool->dims[3] != Dim) return false;
    if ((uintptr_t(query.cudaData) | uintptr_t(gate.cudaData)) & 15) return false;
    const bool packedKV = Qwen4IsQuantizedKV(key.dataType);
    const uint64_t keyStride = key.strides.empty() ? 0ULL : key.strides[0];
    const uint64_t valueStride = value.strides.empty() ? 0ULL : value.strides[0];
    const auto address = Qwen4GetCacheAddress(key, value);
    const void *keyData = Qwen4CachePayload(key);
    const void *valueData = Qwen4CachePayload(value);
    const float roundedScale = isBf16
        ? __bfloat162float(__float2bfloat16_rn(scale))
        : float(__float2half_rn(scale));

    static thread_local int lastUnionDev = -1;
    static thread_local bool unionReady = false;
    static thread_local int lastFallbackDev = -1, fallbackSmemLimit = 0;
    if (lastUnionDev != device) {
        cudaFuncAttributes attr{};
        unionReady = cudaFuncGetAttributes(&attr, UnionPage4Sm80<false, true>) == cudaSuccess && attr.ptxVersion >= 80;
        if (unionReady) {
            unionReady = cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
            cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);


            cudaFuncSetAttribute(UnionPage4Sm80<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4Sm80<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4Sm80<false, true, __nv_bfloat16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<false, true, false, __nv_bfloat16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
        }
        lastUnionDev = device;
    }

    const int pitch = (width + 15) / 16 * 16;
    const size_t fallbackShared = size_t(groups) * pitch * sizeof(half) + size_t(pitch) * sizeof(int);
    if (lastFallbackDev != device) {
        cudaFuncAttributes attr{};
        int limit = 0;
        if (cudaFuncGetAttributes(&attr, PagedGated<false, true>) == cudaSuccess && attr.ptxVersion >= 80 &&
            cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess) {
            const int dynLimit = std::min(limit - int(attr.sharedSizeBytes) - 1024, 96 * 1024);
            cudaFuncSetAttribute(PagedGated<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaFuncSetAttribute(PagedGated<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaFuncSetAttribute(PagedGated<false, true, false, __nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaGetLastError();
            fallbackSmemLimit = dynLimit;
        }
        lastFallbackDev = device;
    }
    if (fallbackShared > size_t(fallbackSmemLimit)) return false;

    output.dataType = query.dataType;
    output.UpdateUnitSize();
    output.Resize({1, rows, heads * Dim});
    output.dataDevice = CUDA;
    output.dataDeviceIds = {device};
    output.Allocate(false);
    if ((uintptr_t(output.cudaData) & 15) != 0) return false;

    const int numPages = (key.dims[1] + 3) / 4;
    if (unionReady && groups == 8 && rows >= 16 && numPages > 0 && ((keyStride | valueStride) & 255ULL) == 0ULL) {
        const int numGroups = (rows + 7) / 8;
        const int maxPlanPages = std::min(numPages, ((width + 3) / 4) * 8 + 16);
        const size_t pagesBytes = (size_t(numGroups) * maxPlanPages * sizeof(int32_t) + 255) & ~size_t(255);
        const size_t masksBytes = (size_t(numGroups) * maxPlanPages * sizeof(uint32_t) + 255) & ~size_t(255);
        const size_t countsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
        const size_t ovGroupsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
        const size_t ovCountBytes = 256;
        const size_t planNeed = pagesBytes + masksBytes + countsBytes + ovGroupsBytes + ovCountBytes;
        bool ownPlan = false;
        void *planScratch = Qwen4BorrowSparsePlan(value, planNeed, ownPlan);
        if (planScratch) {
            auto *base = static_cast<uint8_t *>(planScratch);
            auto *planPages = reinterpret_cast<int32_t *>(base);
            auto *planMasks = reinterpret_cast<uint32_t *>(base + pagesBytes);
            auto *planCounts = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes);
            auto *overflowGroups = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes);
            auto *overflowCount = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes + ovGroupsBytes);
            cudaMemsetAsync(overflowCount, 0, sizeof(int32_t), cudaStreamPerThread);
            const size_t planSmem = size_t(std::min(numPages, 16384)) * sizeof(uint32_t);
            Qwen4SparsePage4PlanSm70<<<numGroups, 256, planSmem, cudaStreamPerThread>>>(
                static_cast<const int32_t *>(indices.cudaData),
                planPages, planMasks, planCounts,
                rows, width, key.dims[1], numPages, maxPlanPages,
                overflowGroups, overflowCount);
            if (isBf16) {
                LaunchUnionPrefill<false, true, __nv_bfloat16>(
                    static_cast<const __nv_bfloat16 *>(query.cudaData), keyData, valueData,
                    static_cast<const int *>(indices.cudaData), static_cast<const __nv_bfloat16 *>(gate.cudaData),
                    static_cast<__nv_bfloat16 *>(output.cudaData),
                    planPages, planMasks, planCounts, rows, heads, kvHeads, groups, key.dims[1], width,
                    maxPlanPages, keyStride, valueStride, roundedScale, address, fallbackShared, gateHeadStride, gateHeadOffset,
                    overflowGroups, overflowCount);
            } else {
                auto launch = [&](auto fp8) {
                    LaunchUnionPrefill<decltype(fp8)::value, true, half>(
                        static_cast<const half *>(query.cudaData), keyData, valueData,
                        static_cast<const int *>(indices.cudaData), static_cast<const half *>(gate.cudaData), static_cast<half *>(output.cudaData),
                        planPages, planMasks, planCounts, rows, heads, kvHeads, groups, key.dims[1], width,
                        maxPlanPages, keyStride, valueStride, roundedScale, address, fallbackShared, gateHeadStride, gateHeadOffset,
                        overflowGroups, overflowCount);
                };
                if (packedKV) launch(std::true_type{});
                else launch(std::false_type{});
            }
            const auto err = cudaGetLastError();
            if (ownPlan && !FastllmCudaGraphIsCapturingFast()) FastllmCudaSyncCurrentThreadStream();
            FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
            AssertInFastLLM(err == cudaSuccess, std::string("QSA union gated prefill launch failed: ") + cudaGetErrorString(err));
            return true;
        }
    }

    if (isBf16) {
        PagedGated<false, true, false, __nv_bfloat16><<<dim3(rows, kvHeads), Warps * 32, fallbackShared, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(query.cudaData), keyData, valueData,
            static_cast<const int *>(indices.cudaData), static_cast<const __nv_bfloat16 *>(gate.cudaData),
            static_cast<__nv_bfloat16 *>(output.cudaData), rows, heads, groups, key.dims[1], width,
            keyStride, valueStride, roundedScale, address, nullptr, gateHeadStride, gateHeadOffset);
    } else if (packedKV) {
        PagedGated<true, true><<<dim3(rows, kvHeads), Warps * 32, fallbackShared, cudaStreamPerThread>>>(
            static_cast<const half *>(query.cudaData), keyData, valueData,
            static_cast<const int *>(indices.cudaData), static_cast<const half *>(gate.cudaData),
            static_cast<half *>(output.cudaData), rows, heads, groups, key.dims[1], width,
            keyStride, valueStride, roundedScale, address, nullptr, gateHeadStride, gateHeadOffset);
    } else {
        PagedGated<false, true><<<dim3(rows, kvHeads), Warps * 32, fallbackShared, cudaStreamPerThread>>>(
            static_cast<const half *>(query.cudaData), keyData, valueData,
            static_cast<const int *>(indices.cudaData), static_cast<const half *>(gate.cudaData),
            static_cast<half *>(output.cudaData), rows, heads, groups, key.dims[1], width,
            keyStride, valueStride, roundedScale, address, nullptr, gateHeadStride, gateHeadOffset);
    }
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "QSA gated prefill launch failed.");
    return true;
#endif
}

namespace fastllm::qwen4 {
bool TryGatedSparsePrefillOutProj(const Data &query, const Data &key, const Data &value,
                                  const Data &indices, const Data &gate, Data &oProjWeight,
                                  Data &output, float scale) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    (void)query; (void)key; (void)value; (void)indices; (void)gate; (void)oProjWeight; (void)output; (void)scale;
    return false;
#else
    using namespace qwen4_prefill;
    const int device = FastllmCudaGetDevice();
    const int arch = FastllmCudaRuntimeArch();
    if (arch < 89 || (!fastllm::FastQ4FixedPrefillCapture() && FastllmCudaGraphIsCapturingFast()) ||
        query.dims.size() != 3 || key.dims.size() != 3 || value.dims != key.dims ||
        indices.dims.size() != 2 || query.dataType != FLOAT16 || gate.dataType != FLOAT16 ||
        (key.dataType != FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        indices.dataType != INT32 ||
        !key.isPagedKVCache || !value.isPagedKVCache || key.kvMemCache || value.kvMemCache ||
        !key.pagedKVCacheData || !value.pagedKVCacheData || key.pageLen <= 0 || key.pageLen != value.pageLen ||
        !Qwen4AttentionCudaData(query, device) || !Qwen4AttentionCudaData(gate, device) ||
        !Qwen4AttentionCudaData(indices, device) || !Qwen4AttentionCudaData(key, device, false) ||
        !Qwen4AttentionCudaData(value, device, false)) return false;
    const int heads = query.dims[0], rows = query.dims[1], kvHeads = key.dims[0], width = indices.dims[1];
    if (kvHeads <= 0 || kvHeads > 65535) return false;
    const int groups = heads / kvHeads;
    if (query.dims[2] != Dim || key.dims[2] != Dim || rows < 16 || indices.dims[0] != rows ||
        width < 128 || width > 3072 || heads % kvHeads ||
        groups != 8 || key.dims[1] <= 0 || heads > INT_MAX / Dim) return false;
    const int hidden = heads * Dim;
    if (oProjWeight.dataDevice != CUDA || oProjWeight.dataDeviceIds != query.dataDeviceIds ||
        oProjWeight.dims.size() != 2 || oProjWeight.dims[1] != hidden) return false;
    const int outFeatures = oProjWeight.dims[0];
    if (!FastllmCudaCutlassCanLinearFP8E4M3Block128(oProjWeight, FLOAT16, rows, hidden, outFeatures)) return false;

    const bool packedQGate = (gate.dims == std::vector<int>({1, rows, hidden * 2}));
    if (!packedQGate && gate.dims != std::vector<int>({1, rows, hidden})) return false;
    const int gateHeadStride = packedQGate ? (Dim * 2) : Dim;
    const int gateHeadOffset = packedQGate ? Dim : 0;
    for (auto *pool : {key.pagedKVCacheData, value.pagedKVCacheData})
        if (pool->dataType != key.dataType || !pool->cudaData || (uintptr_t(pool->cudaData) & 15) ||
            pool->dims.size() != 4 || pool->dims[0] <= 0 || pool->dims[0] > INT_MAX / key.pageLen ||
            pool->dims[1] != key.pageLen || pool->dims[2] != kvHeads || pool->dims[3] != Dim) return false;
    if ((uintptr_t(query.cudaData) | uintptr_t(gate.cudaData)) & 15) return false;

    const uint64_t keyStride = key.strides.empty() ? 0ULL : key.strides[0];
    const uint64_t valueStride = value.strides.empty() ? 0ULL : value.strides[0];
    if (((keyStride | valueStride) & 255ULL) != 0ULL) return false;
    const auto address = Qwen4GetCacheAddress(key, value);
    if (address.residentSlots) return false;

    const int numPages = (key.dims[1] + 3) / 4;
    if (numPages <= 0) return false;

    static thread_local int lastQuantDev = -1;
    static thread_local bool quantReady = false;
    static thread_local int quantFallbackLimit = 0;
    if (lastQuantDev != device) {
        cudaFuncAttributes uAttr{}, pAttr{};
        int limit = 0;
        quantReady = cudaFuncGetAttributes(&uAttr, UnionPage4FullDSm80<false, true, true>) == cudaSuccess &&
                     uAttr.ptxVersion >= 89 &&
                     cudaFuncGetAttributes(&pAttr, PagedGated<false, true, true>) == cudaSuccess &&
                     pAttr.ptxVersion >= 89 &&
                     cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess;
        if (quantReady) {
            quantReady = cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
            cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            const int dynLimit = std::min(limit - int(pAttr.sharedSizeBytes) - 1024, 96 * 1024);
            cudaFuncSetAttribute(PagedGated<false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaFuncSetAttribute(PagedGated<true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaGetLastError();
            quantFallbackLimit = dynLimit;
        }
        lastQuantDev = device;
    }
    const int pitch = (width + 15) / 16 * 16;
    const size_t fallbackShared = size_t(groups) * pitch * sizeof(half) + size_t(pitch) * sizeof(int);
    if (!quantReady || fallbackShared > size_t(quantFallbackLimit)) return false;

    void *quantPtr = nullptr;
    float *scalesPtr = nullptr;
    if (!FastllmCudaCutlassAcquireFp8InputScratch(rows, hidden, &quantPtr, &scalesPtr)) return false;

    const int numGroups = (rows + 7) / 8;
    const int maxPlanPages = std::min(numPages, ((width + 3) / 4) * 8 + 16);
    const size_t pagesBytes = (size_t(numGroups) * maxPlanPages * sizeof(int32_t) + 255) & ~size_t(255);
    const size_t masksBytes = (size_t(numGroups) * maxPlanPages * sizeof(uint32_t) + 255) & ~size_t(255);
    const size_t countsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
    const size_t ovGroupsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
    const size_t ovCountBytes = 256;
    const size_t planNeed = pagesBytes + masksBytes + countsBytes + ovGroupsBytes + ovCountBytes;
    bool ownPlan = false;
    void *planScratch = Qwen4BorrowSparsePlan(value, planNeed, ownPlan);
    if (!planScratch) return false;

    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.Resize({1, rows, outFeatures});
    output.dataDevice = CUDA;
    output.dataDeviceIds = {device};
    output.Allocate(false);
    if (!output.cudaData) {
        FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
        return false;
    }

    const bool packedKV = Qwen4IsQuantizedKV(key.dataType);
    const void *keyData = Qwen4CachePayload(key);
    const void *valueData = Qwen4CachePayload(value);
    const float roundedScale = float(__float2half_rn(scale));
    auto *base = static_cast<uint8_t *>(planScratch);
    auto *planPages = reinterpret_cast<int32_t *>(base);
    auto *planMasks = reinterpret_cast<uint32_t *>(base + pagesBytes);
    auto *planCounts = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes);
    auto *overflowGroups = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes);
    auto *overflowCount = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes + ovGroupsBytes);
    cudaMemsetAsync(overflowCount, 0, sizeof(int32_t), cudaStreamPerThread);
    const size_t planSmem = size_t(std::min(numPages, 16384)) * sizeof(uint32_t);
    Qwen4SparsePage4PlanSm70<<<numGroups, 256, planSmem, cudaStreamPerThread>>>(
        static_cast<const int32_t *>(indices.cudaData),
        planPages, planMasks, planCounts,
        rows, width, key.dims[1], numPages, maxPlanPages,
        overflowGroups, overflowCount);
    auto launch = [&](auto fp8) {
        LaunchUnionPrefillQuantFp8<decltype(fp8)::value>(
            static_cast<const half *>(query.cudaData), keyData, valueData,
            static_cast<const int *>(indices.cudaData), static_cast<const half *>(gate.cudaData),
            static_cast<uint8_t *>(quantPtr), scalesPtr,
            planPages, planMasks, planCounts, rows, heads, kvHeads, groups, key.dims[1], width,
            maxPlanPages, keyStride, valueStride, roundedScale, address, fallbackShared,
            gateHeadStride, gateHeadOffset, overflowGroups, overflowCount);
    };
    if (packedKV) launch(std::true_type{});
    else launch(std::false_type{});
    const auto err = cudaGetLastError();
    if (ownPlan && !FastllmCudaGraphIsCapturingFast()) FastllmCudaSyncCurrentThreadStream();
    FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
    AssertInFastLLM(err == cudaSuccess, std::string("QSA union gated FP8-quant prefill launch failed: ") + cudaGetErrorString(err));

    return FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(
        quantPtr, scalesPtr, oProjWeight, output, rows, hidden, outFeatures);
#endif
}

} // namespace fastllm::qwen4
bool FastllmCudaQwen4SparsePrefill(const fastllm::Data &query, const fastllm::Data &key,
                                   const fastllm::Data &value, const fastllm::Data &indices,
                                   fastllm::Data &output, int groups, float scale) {
    return fastllm::Qwen4KvMem::SparsePrefill(query, key, value, indices, output, groups, scale, nullptr);
}

static int Qwen4PageShift(int pageLen) {
    if (pageLen <= 0 || (pageLen & (pageLen - 1))) return -1;
    int shift = 0;
    while (pageLen > 1) {
        ++shift;
        pageLen >>= 1;
    }
    return shift;
}

bool fastllm::Qwen4KvMem::SparsePrefill(const Data &query, const Data &key, const Data &value,
                                        const Data &indices, Data &output, int groups, float scale,
                                        Qwen4KvMem *tileSource) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if (query.dataType != FLOAT16 || (key.dataType != FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        output.dataType != FLOAT16 || indices.dataType != INT32 || query.dims.size() != 3 ||
        key.dims.size() != 3 || value.dims != key.dims || indices.dims.size() != 2 || groups <= 0 ||
        int64_t(query.dims[0]) != int64_t(key.dims[0]) * groups || query.dims[1] != indices.dims[0] ||
        query.dims[2] != key.dims[2] || query.dims[2] % 16 || query.dims[2] <= 0 ||
        query.dims[2] > 256 || key.dims[0] <= 0 || key.dims[1] <= 0 ||
        query.dims[1] < (tileSource && key.cudaData == tileSource->pageSlots ? 2 : 32) ||
        query.dims[1] > 65535 || indices.dims[1] <= 0 || indices.dims[1] > 3072 ||
        query.dataDevice != CUDA || key.dataDevice != CUDA || value.dataDevice != CUDA ||
        indices.dataDevice != CUDA || output.dataDevice != CUDA || !query.cudaData ||
        !key.cudaData || !value.cudaData || !indices.cudaData || (!fastllm::FastQ4FixedPrefillCapture() && FastllmCudaGraphIsCapturingFast()))
        return false;
    if (query.strides.size() != 3 || key.strides.size() != 3 || value.strides.size() != 3 ||
        indices.strides.size() != 2 || query.strides[2] != 1 || key.strides[2] != 1 ||
        value.strides[2] != 1 || indices.strides[0] != indices.dims[1] || indices.strides[1] != 1 ||
        query.strides[0] != uint64_t(query.dims[1]) * query.dims[2] ||
        query.strides[1] != query.dims[2] || key.strides[1] != key.dims[2] ||
        value.strides[1] != value.dims[2] || key.strides[0] % 8 || value.strides[0] % 8 ||
        (reinterpret_cast<uintptr_t>(query.cudaData) & 15))
        return false;
    const int device = FastllmCudaGetDevice();
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return false;
    const int arch = major * 10 + minor;
    if (arch < 75) {
        // Volta uses one WMMA head tile per KV head. Wider groups keep the
        // cuBLAS reference path. Pascal-targeted PTX lacks the WMMA body.
        cudaFuncAttributes image{};
        if (arch != 70 || groups > 16 ||
            cudaFuncGetAttributes(&image, Qwen4SparseQK<false, false>) != cudaSuccess ||
            image.ptxVersion < 70)
            return false;
    }
    const int rows = query.dims[1], heads = query.dims[0], dim = query.dims[2],
              width = indices.dims[1];
    const uint64_t headTiles = uint64_t(key.dims[0]) * ((uint64_t(groups) + 15) / 16);
    if (headTiles > 65535)
        return false;
    if ((key.pagedKVCacheData && key.pagedKVCacheData->dataType != key.dataType) ||
        (value.pagedKVCacheData && value.pagedKVCacheData->dataType != value.dataType))
        return false;
    const auto *tiered = Qwen4GetKvMem(key);
    int tileRows = std::min(rows, 512);
    const bool usesSlots = tileSource && key.cudaData == tileSource->pageSlots;
    if (tileSource) {
        if (tiered || !Qwen4IsPagedKV(key) || !Qwen4IsPagedKV(value) ||
            key.pageLen != (usesSlots ? Qwen4KvMem::pageTokens : 1) ||
            value.pageLen != key.pageLen || key.cudaData != value.cudaData ||
            key.dataType != tileSource->type || key.dataType == FP4_E2M1 ||
            key.dims[0] != tileSource->heads || dim != tileSource->dim ||
            key.dims[1] > tileSource->capacity || device != tileSource->device ||
            key.pagedKVCacheData->maxPages != value.pagedKVCacheData->maxPages)
            return false;
        if (!usesSlots) tileRows = std::min(tileRows, key.pagedKVCacheData->maxPages / width);
        if (tileRows <= 0) return false;
    }
    const auto address = Qwen4GetCacheAddress(key, value);
    const void *keyData = Qwen4CachePayload(key);
    const void *valueData = Qwen4CachePayload(value);
    if (!keyData || !valueData || (reinterpret_cast<uintptr_t>(keyData) & 15) ||
        (reinterpret_cast<uintptr_t>(valueData) & 15))
        return false;
    const bool stage = tiered && !tiered->HasResidentPrefix(key.dims[1]);
    Data stagedKey(key.dataType), stagedValue(value.dataType);
    if (stage) {
        // Prefill reuses one layer's staging area across all attention layers.
        // Stable capacity avoids accumulating differently sized free buffers
        // as prompt chunks grow. Only the active prefix is copied from host.
        for (Data *tensor : {&stagedKey, &stagedValue}) {
            tensor->Resize({key.dims[0], tiered->capacity, dim});
            tensor->dataDevice = CUDA;
            tensor->dataDeviceIds = {device};
            tensor->Allocate(false);
        }
        AssertInFastLLM(tiered->StagePrefix(stagedKey.cudaData, stagedValue.cudaData, key.dims[1]),
            "Qwen4 KVMem prefill staging failed.");
    }
    // A staged prefix and a fully resident prefix both have contiguous
    // token-major rows. Use the same attention math as device-only KV.
    auto layout = address;
    layout.residentSlots = nullptr;
    layout.contiguousTokenMajor = tiered != nullptr;
    const void *prefillKey = stage ? stagedKey.cudaData : keyData;
    const void *prefillValue = stage ? stagedValue.cudaData : valueData;
    if (!tileSource && arch >= 80 && dim == 256 && groups == 8 && rows >= 16 && width > 0 &&
        (!tiered || address.fp8 || address.fp4Blocks)) {
        using namespace qwen4_prefill;
        const int numPages = (key.dims[1] + 3) / 4;
        static thread_local int sp80Dev = -1;
        static thread_local bool sp80Ready = false;
        static thread_local int sp80FallbackSmem = 0;
        if (sp80Dev != device) {
            cudaFuncAttributes attr{};
            int limit = 0;
            sp80Ready = cudaFuncGetAttributes(&attr, UnionPage4Sm80<false, false>) == cudaSuccess &&
                        attr.ptxVersion >= 80 &&
                        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess;
            if (sp80Ready) {
                sp80Ready = cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
                cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);


                cudaFuncSetAttribute(UnionPage4Sm80<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(UnionPage4Sm80<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(UnionPage4FullDSm80<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(UnionPage4FullDSm80<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncAttributes fbAttr{};
                const int fbStatic = (cudaFuncGetAttributes(&fbAttr, PagedGated<false, false>) == cudaSuccess)
                    ? int(fbAttr.sharedSizeBytes) : 1024;
                const int dynLimit = std::min(limit - fbStatic - 1024, 96 * 1024);
                cudaFuncSetAttribute(PagedGated<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
                cudaFuncSetAttribute(PagedGated<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
                cudaGetLastError();
                sp80FallbackSmem = dynLimit;
            }
            sp80Dev = device;
        }
        const int pitch = (width + 15) / 16 * 16;
        const size_t fallbackShared = size_t(groups) * pitch * sizeof(half) + size_t(pitch) * sizeof(int);
        if (sp80Ready && numPages > 0 && fallbackShared <= size_t(sp80FallbackSmem) && ((key.strides.empty() ? 0ULL : key.strides[0]) & 255ULL) == 0ULL && ((value.strides.empty() ? 0ULL : value.strides[0]) & 255ULL) == 0ULL) {
            output.Resize(query.dims);
            output.Allocate(false);
            if ((uintptr_t(output.cudaData) & 15) == 0) {
                const int numGroups = (rows + 7) / 8;
                const int maxPlanPages = std::min(numPages, ((width + 3) / 4) * 8 + 16);
                const size_t pagesBytes = (size_t(numGroups) * maxPlanPages * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t masksBytes = (size_t(numGroups) * maxPlanPages * sizeof(uint32_t) + 255) & ~size_t(255);
                const size_t countsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t ovGroupsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t ovCountBytes = 256;
                const size_t planNeed = pagesBytes + masksBytes + countsBytes + ovGroupsBytes + ovCountBytes;
                bool ownPlan = false;
                void *planScratch = Qwen4BorrowSparsePlan(value, planNeed, ownPlan);
                if (planScratch) {
                    const float roundedScale = __half2float(__float2half_rn(scale));
                    const uint64_t keyStride = key.strides.empty() ? 0ULL : key.strides[0];
                    const uint64_t valueStride = value.strides.empty() ? 0ULL : value.strides[0];
                    auto *base = static_cast<uint8_t *>(planScratch);
                    auto *planPages = reinterpret_cast<int32_t *>(base);
                    auto *planMasks = reinterpret_cast<uint32_t *>(base + pagesBytes);
                    auto *planCounts = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes);
                    auto *overflowGroups = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes);
                    auto *overflowCount = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes + ovGroupsBytes);
                    cudaMemsetAsync(overflowCount, 0, sizeof(int32_t), cudaStreamPerThread);
                    const size_t planSmem = size_t(std::min(numPages, 16384)) * sizeof(uint32_t);
                    Qwen4SparsePage4PlanSm70<<<numGroups, 256, planSmem, cudaStreamPerThread>>>(
                        static_cast<const int32_t *>(indices.cudaData),
                        planPages, planMasks, planCounts,
                        rows, width, key.dims[1], numPages, maxPlanPages,
                        overflowGroups, overflowCount);
                    auto launch = [&](auto fp8) {
                        LaunchUnionPrefill<decltype(fp8)::value, false, half>(
                            static_cast<const half *>(query.cudaData),
                            prefillKey, prefillValue,
                            static_cast<const int *>(indices.cudaData), nullptr, static_cast<half *>(output.cudaData),
                            planPages, planMasks, planCounts, rows, heads, int(key.dims[0]), groups, key.dims[1], width,
                            maxPlanPages, keyStride, valueStride, roundedScale, layout, fallbackShared,
                            256, 0, overflowGroups, overflowCount);
                    };
                    if (address.fp8 || address.fp4Blocks) launch(std::true_type{});
                    else launch(std::false_type{});
                    const auto err = cudaGetLastError();
                    if (ownPlan && !FastllmCudaGraphIsCapturingFast()) FastllmCudaSyncCurrentThreadStream();
                    FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
                    AssertInFastLLM(err == cudaSuccess, std::string("Qwen4 SM80+ union page4 sparse prefill launch failed: ") + cudaGetErrorString(err));
                    return true;
                }
            }
        }
    }
    if (usesSlots && arch < 75) return false;
    if (arch == 70 && dim == 256 && groups <= 16 && width > 0) {
        static thread_local int spCarveoutDev = -1;
        if (spCarveoutDev != device) {
            cudaFuncSetAttribute(Qwen4SparseFlashSm70<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparseFlashSm70<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            cudaFuncSetAttribute(Qwen4SparseFlashPage4Sm70<false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparseFlashPage4Sm70<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparseFlashPage4Sm70<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            spCarveoutDev = device;
        }
        output.Resize(query.dims);
        output.Allocate(false);
        const float roundedScale = __half2float(__float2half_rn(scale));
        auto launchSm70 = [&](auto fp8Tag, auto groupTag) {
            constexpr int pageGroups = decltype(groupTag)::value;
            constexpr bool isFp8 = decltype(fp8Tag)::value;
            auto launchRows = [&](const int32_t *pagePlanCounts, int first, int count) {
                const auto *ids = static_cast<const int32_t *>(indices.cudaData) + size_t(first) * width;
                if (tileSource) tileSource->StageSelected(ids, count * width, key, value);
                // Slice the row pointers but keep the original stride between heads.
                const size_t offset = size_t(first) * dim;
                Qwen4SparseFlashSm70<isFp8><<<dim3(count, int(headTiles)), 256, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(query.cudaData) + offset, prefillKey, prefillValue,
                    ids, static_cast<half *>(output.cudaData) + offset,
                    rows, heads, groups, key.dims[1], width, key.strides[0], value.strides[0],
                    roundedScale, layout, pagePlanCounts);
            };
            // A shared one-token page table may be repopulated between query
            // tiles. Keep each row's reduction independent of tile boundaries.
            if (address.pageLen == 1 && key.cudaData == value.cudaData) {
                const int step = tileSource ? tileRows : rows;
                for (int first = 0; first < rows; first += step)
                    launchRows(nullptr, first, std::min(step, rows - first));
                AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 SM70 paged sparse prefill launch failed.");
                return;
            }
            const int numPages = (key.dims[1] + 3) / 4;
            if (groups == pageGroups && rows >= 16 && numPages > 0 && numPages <= 16384) {
                const int numGroups = (rows + 7) / 8;
                const size_t pagesBytes = (size_t(numGroups) * numPages * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t masksBytes = (size_t(numGroups) * numPages * sizeof(uint32_t) + 255) & ~size_t(255);
                const size_t countsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t planNeed = pagesBytes + masksBytes + countsBytes;
                bool ownPlan = false;
                void *planScratch = Qwen4BorrowSparsePlan(value, planNeed, ownPlan);
                if (planScratch) {
                    auto *base = static_cast<uint8_t *>(planScratch);
                    auto *planPages = reinterpret_cast<int32_t *>(base);
                    auto *planMasks = reinterpret_cast<uint32_t *>(base + pagesBytes);
                    auto *planCounts = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes);
                    Qwen4SparsePage4PlanSm70<<<numGroups, 256, size_t(numPages) * sizeof(uint32_t), cudaStreamPerThread>>>(
                        static_cast<const int32_t *>(indices.cudaData),
                        planPages, planMasks, planCounts,
                        rows, width, key.dims[1], numPages, numPages);
                    const int pageShift = Qwen4PageShift(address.pageLen);
                    const int pageMask = pageShift < 0 ? 0 : address.pageLen - 1;
                    const dim3 grid(numGroups, int(key.dims[0]));
                    Qwen4SparseFlashPage4Sm70<isFp8, pageGroups><<<grid, 256, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(query.cudaData), prefillKey, prefillValue,
                        planPages, planMasks, planCounts, static_cast<half *>(output.cudaData),
                        rows, heads, numPages, key.strides[0], value.strides[0],
                        roundedScale, layout, pageShift, pageMask);
                    launchRows(planCounts, 0, rows);
                    const auto err = cudaGetLastError();
                    if (ownPlan) DeviceSync();
                    FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
                    AssertInFastLLM(err == cudaSuccess, "Qwen4 SM70 page4 sparse prefill launch failed.");
                    return;
                }
            }
            launchRows(nullptr, 0, rows);
            AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 SM70 fused sparse prefill launch failed.");
        };
        if (address.fp8 || address.fp4Blocks) {
            launchSm70(std::true_type{}, std::integral_constant<int, 8>{});
        } else if (groups == 4 && !fastllm::qwen4::Sm70StrictReduction()) {
            launchSm70(std::false_type{}, std::integral_constant<int, 4>{});
        } else {
            launchSm70(std::false_type{}, std::integral_constant<int, 8>{});
        }
        return true;
    }

    // A live KVMem slot table is meaningful only after resolving and
    // refilling it. Use the same bulk path for short appended prompts;
    // otherwise the caller falls back to reading mapped K/V over PCIe.
    const bool bulkShape = !tiered && arch >= 75 && dim == 256 && width >= 512 &&
                           (rows >= 128 || usesSlots);
    // Older PTX can run on newer GPUs without containing the SM75 MMA body.
    static thread_local int bulkDevice = -1;
    static thread_local bool hasBulkImage = false;
    if (bulkShape && bulkDevice != device) {
        cudaFuncAttributes image{};
        hasBulkImage = cudaFuncGetAttributes(&image, Qwen4BulkQKAsync<true, false>) == cudaSuccess &&
                       image.ptxVersion >= 75;
        if (hasBulkImage && arch == 75) {
            auto preferShared = [](auto kernel) {
                if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess) cudaGetLastError();
            };
            preferShared(Qwen4BulkQKAsync<false, false>);
            preferShared(Qwen4BulkQKAsync<true, false>);
            preferShared(Qwen4BulkQKAsync<false, true>);
            preferShared(Qwen4BulkQKAsync<true, true>);
            preferShared(Qwen4PagedPrefillPVCoalesced<false>);
            preferShared(Qwen4PagedPrefillPVCoalesced<true>);
        }
        bulkDevice = device;
    }
    const bool bulk = bulkShape && hasBulkImage && (!address.fp4Blocks || address.keyPages);
    const bool resolvePages = bulk && address.keyPages && address.valuePages &&
        !key.pagedKVCacheData->dims.empty() && !value.pagedKVCacheData->dims.empty() &&
        std::max(key.pagedKVCacheData->dims[0], value.pagedKVCacheData->dims[0]) <= INT_MAX / address.pageLen;
    // At longer prefixes the eight queries share fewer pages. Bound the
    // length relative to the selection width and the bitmap to 32 KiB.
    if (arch == 75 && resolvePages && address.fp8 && groups == 8 && !tileSource &&
        address.pageLen >= 4 && (address.pageLen & (address.pageLen - 1)) == 0 &&
        key.dims[1] <= std::min(width * 16, 32768) && Qwen4HasKernelImage<qwen4_sm75::UnionPrefill, 75>()) {
        const int pages = (key.dims[1] + 3) / 4;
        const int blocks = (rows + 7) / 8;
        const size_t entries = size_t(blocks) * pages;
        const size_t bytes = entries * (sizeof(int32_t) + sizeof(uint32_t)) + size_t(blocks) * sizeof(int32_t);
        output.Resize(query.dims);
        output.Allocate(false);
        bool owned = false;
        auto *plan = static_cast<int32_t *>(Qwen4BorrowSparsePlan(value, bytes, owned));
        if (plan) {
            auto *masks = reinterpret_cast<uint32_t *>(plan + entries);
            auto *counts = plan + 2 * entries;
            const auto *ids = static_cast<const int32_t *>(indices.cudaData);
            const auto *q = static_cast<const half *>(query.cudaData);
            auto *out = static_cast<half *>(output.cudaData);
            const float roundedScale = __half2float(__float2half_rn(scale));
            Qwen4SparsePage4PlanSm70<<<blocks, 256, pages * sizeof(uint32_t), cudaStreamPerThread>>>(
                ids, plan, masks, counts, rows, width, key.dims[1], pages, pages);
            qwen4_sm75::UnionPrefill<<<dim3(blocks, address.heads), 128, 0, cudaStreamPerThread>>>(
                q, keyData, valueData, out, plan, masks, counts, rows, pages,
                Qwen4PageShift(address.pageLen), roundedScale, address);
            // Duplicate indices cannot be represented by a bitmap. The row kernel
            // processes only those groups the device planner marked as invalid.
            Qwen4SparseFlashSm70<true><<<dim3(rows, address.heads), 256, 0, cudaStreamPerThread>>>(
                q, keyData, valueData, ids, out, rows, heads, groups, key.dims[1], width,
                key.strides[0], value.strides[0], roundedScale, address, counts);
            const auto err = cudaGetLastError();
            if (owned && !FastllmCudaGraphIsCapturingFast()) FastllmCudaSyncCurrentThreadStream();
            FastllmReleaseCudaTempBuffer(plan, owned);
            AssertInFastLLM(err == cudaSuccess, "Qwen4 SM75 sparse prefill launch failed.");
            return true;
        }
    }
    // Reuse resident pages across query tiles, evicting only pages outside
    // the current selection. Keep the bounded gather for small KV caches.
    const bool refill = tileSource && resolvePages && tileSource->resident >= Qwen4KvMem::minPrefillResident;
    if (usesSlots && !refill) return false;
    auto pageAddress = address;
    if (refill) {
        pageAddress.keyPages = pageAddress.valuePages = tileSource->pageSlots;
        pageAddress.pageLen = Qwen4KvMem::pageTokens;
        keyData = tileSource->deviceKey;
        valueData = tileSource->deviceValue;
        tileRows = std::min(rows, 512);
    }
    // Round only the temporary score/page rows. Padded logits are -infinity
    // and padded values are zero, so they contribute nothing to softmax or PV.
    const int pitch = resolvePages ? (width + 15) / 16 * 16 : width;
    Data resolved(INT32);
    if (resolvePages) {
        resolved.Resize({2, tileRows, pitch});
        resolved.dataDevice = CUDA;
        resolved.dataDeviceIds = {device};
        resolved.Allocate(false);
    }
    Data scores(FLOAT16, {tileRows, heads, pitch});
    scores.dataDevice = CUDA;
    scores.dataDeviceIds = {device};
    scores.Allocate(false);
    output.Resize(query.dims);
    output.Allocate(false);
    const float roundedScale = __half2float(__float2half_rn(scale));
    // K and V share the exact same slot table on the refill path. Borrow
    // the second ID plane for a bounded look-ahead, including its counters.
    const int length = key.dims[1], pages = (length - 1) / Qwen4KvMem::pageTokens + 1;
    const size_t plane = size_t(tileRows) * pitch;
    auto *plan = refill && rows >= 512 && pages >= tileSource->residentPages + tileSource->residentPages / 2 &&
                 size_t(pages) + planGroups + planCounts + tileSource->residentPages <= plane
        ? static_cast<unsigned *>(resolved.cudaData) + plane : nullptr;
    const int groupRows = plan && length / tileSource->resident >= 3 ? 64 : 128;
    unsigned groupSizes[planGroups];
    int ready = 0, probeRows = rows;
    for (int start = 0; start < rows;) {
        if (refill && start == ready) {
            const auto *ids = static_cast<const int *>(indices.cudaData) + size_t(start) * width;
            const int group = start / groupRows % planGroups;
            if (plan && start % (planGroups * groupRows) == 0) {
                const int n = std::min(rows - start, planGroups * groupRows);
                Qwen4KvMemCheck(cudaMemsetAsync(plan, 0, sizeof(unsigned) * (pages + planGroups), cudaStreamPerThread));
                Qwen4KvMemPlan<<<dim3((width + 255) / 256, n), 256, 0, cudaStreamPerThread>>>(
                    ids, width, length, groupRows, plan, plan + pages);
                Qwen4KvMemCheck(cudaMemcpyAsync(groupSizes, plan + pages, sizeof(groupSizes),
                                               cudaMemcpyDeviceToHost, cudaStreamPerThread));
                Qwen4KvMemCheck(cudaStreamSynchronize(cudaStreamPerThread));
            }
            const int limit = plan ? std::min(rows - start, groupRows - start % groupRows) : rows - start;
            if (plan && groupSizes[group] <= unsigned(tileSource->residentPages)) {
                tileSource->RefillPages(plan, pages, group);
                ready = start + limit;
            } else {
                // On overflow retry a smaller range without evicting live
                // pages. Grow the probe cautiously between adjacent tiles.
                const int count = tileSource->PreparePrefill(ids, std::min(limit, probeRows), width, length);
                if (!count) return false;
                ready = start + count;
                probeRows = count + std::max(1, count / 4);
            }
        }
        const int n = std::min(tileRows, (refill ? ready : rows) - start);
        if (tileSource && !refill)
            tileSource->StageSelected(static_cast<const int *>(indices.cudaData) + size_t(start) * width,
                                      n * width, key, value);
        scores.Resize({n, heads, pitch});
        const dim3 qkGrid((width + 63) / 64, n, static_cast<unsigned int>(headTiles));
        auto attend = [&](auto staged, auto physical, auto fp8Tag) {
            constexpr bool resolvedPages = decltype(physical)::value;
            constexpr int packed = decltype(fp8Tag)::value;
            const auto *keyIds = static_cast<const int*>(indices.cudaData);
            const auto *valueIds = keyIds;
            if constexpr (resolvedPages) {
                auto *k = static_cast<int*>(resolved.cudaData);
                auto *v = plan ? k : k + plane;
                const int count = n * pitch;
                Qwen4ResolvePages<<<(count - 1) / 256 + 1, 256, 0, cudaStreamPerThread>>>(
                    keyIds + size_t(start) * width, k, v, count, key.dims[1], width, pitch, pageAddress);
                keyIds = k;
                valueIds = v;
            }
            constexpr bool stagedKv = decltype(staged)::value;
            const dim3 bulkGrid((pitch + 255) / 256, n, qkGrid.z);
            if constexpr (resolvedPages) {
                auto runQK = [&](auto compact) {
                    Qwen4BulkQKAsync<decltype(compact)::value, packed><<<bulkGrid, 128, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(query.cudaData), keyData, keyIds,
                        static_cast<half *>(scores.cudaData), rows, heads, groups, pitch,
                        start, roundedScale, address, width);
                };
                if (groups <= 8) runQK(std::true_type{});
                else runQK(std::false_type{});
            } else if (bulk && !address.fp4Blocks) {
                Qwen4BulkQK<packed == 1><<<bulkGrid, 128, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(query.cudaData), keyData, keyIds,
                    static_cast<half *>(scores.cudaData), rows, heads, groups, key.dims[1], width,
                    start, key.strides[0], roundedScale, address);
            } else {
                Qwen4SparseQK<false, stagedKv><<<qkGrid, 128,
                    (16 + 64) * (dim + 8) * sizeof(half) + 1024 * sizeof(float), cudaStreamPerThread>>>(
                    (const half *)query.cudaData, static_cast<const half *>(keyData),
                    (const int32_t *)indices.cudaData, (half *)scores.cudaData, rows, heads, groups,
                    key.dims[1], dim, width, start, key.strides[0], roundedScale, address,
                    nullptr, (const half *)stagedKey.cudaData);
            }
            FastllmCudaSoftmax(scores, scores, -1);
            if constexpr (resolvedPages) {
                Qwen4PagedPrefillPVCoalesced<packed><<<dim3(1, n, qkGrid.z), 128, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(scores.cudaData), valueData, valueIds,
                    static_cast<half *>(output.cudaData), rows, heads, groups, address.heads, pitch, start, address);
            } else {
                Qwen4SparsePV<false, half, stagedKv><<<dim3((dim + 63) / 64, n, qkGrid.z), 128,
                    0, cudaStreamPerThread>>>(
                    (const half *)scores.cudaData, static_cast<const half *>(valueData),
                    valueIds, (half *)output.cudaData, rows, heads, groups,
                    key.dims[1], dim, width, start, value.strides[0], address,
                    nullptr, (const half *)stagedValue.cudaData);
            }
        };
        auto dispatch = [&](auto fp8Tag) {
            if (resolvePages) attend(std::false_type{}, std::true_type{}, fp8Tag);
            else if (stage) attend(std::true_type{}, std::false_type{}, fp8Tag);
            else attend(std::false_type{}, std::false_type{}, fp8Tag);
        };
        if (address.fp4Blocks) dispatch(std::integral_constant<int, 2>{});
        else if (address.fp8) dispatch(std::true_type{});
        else dispatch(std::false_type{});
        start += n;
    }
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 sparse prefill launch failed.");

    return true;
#endif
}

// Single-query QSA keeps the same FP16 score/probability boundaries as the
// gather + attention path, including zero K/V for invalid selected positions.
// decodeMeta makes cache length dynamic during CUDA graph replay.
bool FastllmCudaQwen4SparseDecode(const fastllm::Data &query, const fastllm::Data &key,
                                 const fastllm::Data &value, const fastllm::Data &indices,
                                 fastllm::Data &output, int groups, float scale,
                                 const int32_t *decodeMeta) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if (query.dataType != FLOAT16 || (key.dataType != FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        indices.dataType != INT32 || query.dims.size() != 3 || key.dims.size() != 3 ||
        value.dims != key.dims || indices.dims.size() != 2 || groups <= 0 || groups > 32 ||
        int64_t(query.dims[0]) != int64_t(key.dims[0]) * groups || query.dims[1] != 1 ||
        indices.dims[0] != 1 || query.dims[2] != key.dims[2] || query.dims[2] <= 0 ||
        query.dims[2] > 256 || query.dims[2] % 16 || key.dims[0] <= 0 || key.dims[1] <= 0 ||
        indices.dims[1] < 128 || indices.dims[1] > 3072 ||
        query.dataDevice != CUDA || key.dataDevice != CUDA || value.dataDevice != CUDA ||
        indices.dataDevice != CUDA || !query.cudaData || !key.cudaData || !value.cudaData ||
        !indices.cudaData || query.strides.size() != 3 || key.strides.size() != 3 ||
        value.strides.size() != 3 || indices.strides.size() != 2 || query.strides[2] != 1 ||
        query.strides[0] != uint64_t(query.dims[2]) || query.strides[1] != query.strides[0] ||
        key.strides[2] != 1 || value.strides[2] != 1 || key.strides[1] != key.dims[2] ||
        value.strides[1] != value.dims[2] || key.strides[0] % 8 || value.strides[0] % 8 ||
        indices.strides[0] != indices.dims[1] || indices.strides[1] != 1 ||
        (reinterpret_cast<uintptr_t>(query.cudaData) & 15))
        return false;
    const int device = FastllmCudaGetDevice();
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major * 10 + minor < 75)
        return false;
    const int heads = query.dims[0], dim = query.dims[2], width = indices.dims[1];
    const uint64_t headTiles = uint64_t(key.dims[0]) * ((uint64_t(groups) + 15) / 16);
    if (headTiles > 65535 || uint64_t(heads) * dim > INT_MAX)
        return false;
    const auto address = Qwen4GetCacheAddress(key, value);
    const auto *keyData = static_cast<const half *>(Qwen4CachePayload(key));
    const auto *valueData = static_cast<const half *>(Qwen4CachePayload(value));
    if (!keyData || !valueData || (reinterpret_cast<uintptr_t>(keyData) & 15) ||
        (reinterpret_cast<uintptr_t>(valueData) & 15))
        return false;
    const int splits = (width + 127) / 128;
    Data scores(FLOAT16, {heads, width}), partials(FLOAT32, {splits, heads, dim});
    for (Data *tensor : {&scores, &partials}) {
        tensor->dataDevice = CUDA;
        tensor->dataDeviceIds = {device};
        tensor->Allocate(false);
    }
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.Resize(query.dims);
    output.ToDevice(CUDA, std::vector<int>{device}, false);
    output.Allocate(false);
    if (auto *cache = Qwen4GetKvMem(key)) cache->Prepare(indices, 0, 1, key.dims[1], decodeMeta);
    Qwen4SparseQK<true><<<dim3((width + 63) / 64, 1, headTiles), 128,
                         (16 + 64) * (dim + 8) * sizeof(half) + 1024 * sizeof(float),
                         cudaStreamPerThread>>>(
        (const half *)query.cudaData, keyData, (const int32_t *)indices.cudaData,
        (half *)scores.cudaData, 1, heads, groups, key.dims[1], dim, width, 0,
        key.strides[0], __half2float(__float2half_rn(scale)), address, decodeMeta);
    FastllmCudaSoftmax(scores, scores, -1);
    Qwen4SparsePV<true><<<dim3((dim + 63) / 64, splits, headTiles), 128, 0,
                         cudaStreamPerThread>>>(
        (const half *)scores.cudaData, valueData, (const int32_t *)indices.cudaData,
        (float *)partials.cudaData, 1, heads, groups, key.dims[1], dim, width, 0,
        value.strides[0], address, decodeMeta);
    Qwen4SparseDecodeReduce<<<(heads * dim + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        (const float *)partials.cudaData, (half *)output.cudaData, heads * dim, splits);
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 sparse decode launch failed.");
    DeviceSync();
    return true;
#endif
}

static bool Qwen4SparseBatchSupported(const fastllm::Data &query,const fastllm::Data &key,
        const fastllm::Data &value,const fastllm::Data &indices,int groups,const int32_t *decodeMeta) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if(query.dataType!=FLOAT16 || (key.dataType!=FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType!=key.dataType ||
       indices.dataType!=INT32 || query.dims.size()!=3 || key.dims.size()!=3 ||
       value.dims!=key.dims || indices.dims.size()!=2 || groups<=0 || groups>32 ||
       int64_t(query.dims[0])!=int64_t(key.dims[0])*groups || query.dims[1]<=0 ||
       indices.dims[0]!=query.dims[1] || query.dims[2]!=key.dims[2] ||
       query.dims[2]<=0 || query.dims[2]>256 || query.dims[2]%16 ||
       key.dims[0]<=0 || key.dims[1]<=0 || indices.dims[1]<128 || indices.dims[1]>3072 ||
       query.dataDevice!=CUDA || key.dataDevice!=CUDA || value.dataDevice!=CUDA || indices.dataDevice!=CUDA ||
       !query.cudaData || !key.cudaData || !value.cudaData || !indices.cudaData || !decodeMeta ||
       query.strides!=std::vector<uint64_t>({uint64_t(query.dims[1])*query.dims[2],uint64_t(query.dims[2]),1}) ||
       key.strides.size()!=3 || value.strides.size()!=3 || key.strides[2]!=1 || value.strides[2]!=1 ||
       key.strides[1]!=key.dims[2] || value.strides[1]!=value.dims[2] || key.strides[0]%8 || value.strides[0]%8 ||
       indices.strides!=std::vector<uint64_t>({uint64_t(indices.dims[1]),1}) ||
       (reinterpret_cast<uintptr_t>(query.cudaData)&15) || FastllmCudaRuntimeArch()<75)return false;
    const uint64_t headTiles=uint64_t(key.dims[0])*((groups+15)/16);
    if(headTiles>65535 || uint64_t(query.dims[0])*query.dims[2]>INT_MAX)return false;
    const auto *keyData=static_cast<const half *>(Qwen4CachePayload(key));
    const auto *valueData=static_cast<const half *>(Qwen4CachePayload(value));
    return keyData && valueData && !(reinterpret_cast<uintptr_t>(keyData)&15) && !(reinterpret_cast<uintptr_t>(valueData)&15);
#endif
}

// Multi-row verification uses indexed KV directly. FP16 score and probability
// boundaries are retained; split PV shares the established decode reduction.
static bool Qwen4SparseBatchDirect(const fastllm::Data &query,const fastllm::Data &key,
        const fastllm::Data &value,const fastllm::Data &indices,fastllm::Data &output,
        int groups,float scale,const int32_t *decodeMeta,bool cublasQK) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if(!Qwen4SparseBatchSupported(query,key,value,indices,groups,decodeMeta))return false;
    const int rows=query.dims[1],heads=query.dims[0],dim=query.dims[2],width=indices.dims[1];
    const uint64_t headTiles=uint64_t(key.dims[0])*((groups+15)/16);
    const auto address=Qwen4GetCacheAddress(key,value);
    const auto *keyData=static_cast<const half *>(Qwen4CachePayload(key));
    const auto *valueData=static_cast<const half *>(Qwen4CachePayload(value));
    const int splits=(width+127)/128,tileRows=std::min(rows,65535/splits),device=FastllmCudaGetDevice();
    Data scores(FLOAT16,{tileRows,heads,width}),partials(FLOAT32,{tileRows,splits,heads,dim});
    for(Data *v:{&scores,&partials}) {v->dataDevice=CUDA;v->dataDeviceIds={device};v->Allocate(false);}
    Data packedQuery(FLOAT16),compactKey(FLOAT16),mask(FLOAT16);
    if(cublasQK) {
        packedQuery.Resize({tileRows,heads,dim});compactKey.Resize({tileRows,key.dims[0],width,dim});mask.Resize({tileRows,1,width});
        for(Data *v:{&packedQuery,&compactKey,&mask}){v->dataDevice=CUDA;v->dataDeviceIds={device};v->Allocate(false);}
    }
    output.dataType=FLOAT16;output.UpdateUnitSize();output.Resize(query.dims);
    output.ToDevice(CUDA,std::vector<int>{device},false);output.Allocate(false);
    if(auto *cache=Qwen4GetKvMem(key))cache->Prepare(indices,0,rows,key.dims[1],decodeMeta,rows);
    const float roundedScale=__half2float(__float2half_rn(scale));
    for(int first=0;first<rows;first+=tileRows) {
        const int count=std::min(tileRows,rows-first);scores.Resize({count,heads,width});
        if(cublasQK) {
            // Preserve cuBLAS QK rounding for sharper real-model logits, but
            // gather only K. PV reads V directly from the indexed cache.
            Qwen4PackSparseQueryKernel<<<std::min<uint64_t>(1024,(uint64_t(count)*heads*dim+255)/256),256,0,cudaStreamPerThread>>>(
                (const half*)query.cudaData,(half*)packedQuery.cudaData,heads,rows,dim,first,count);
            Qwen4GatherSparseBatchKVHalf8Kernel<false><<<std::min<uint64_t>(1024,(uint64_t(count)*key.dims[0]*width*(dim/8)+255)/256),256,0,cudaStreamPerThread>>>(
                keyData,valueData,(const int32_t*)indices.cudaData,(half*)compactKey.cudaData,nullptr,(half*)mask.cudaData,
                key.dims[0],key.dims[1],key.strides[0],value.strides[0],dim,width,first,count,decodeMeta,rows,address);
            const half alpha=__float2half_rn(scale),beta=__float2half_rn(0);
            if(cublasHgemmStridedBatched(getFastllmCublasHandle(),CUBLAS_OP_T,CUBLAS_OP_N,width,groups,dim,&alpha,
                    (half*)compactKey.cudaData,dim,uint64_t(width)*dim,(half*)packedQuery.cudaData,dim,uint64_t(groups)*dim,
                    &beta,(half*)scores.cudaData,width,uint64_t(width)*groups,count*key.dims[0])!=CUBLAS_STATUS_SUCCESS)return false;
            mask.Resize({count,1,width});
            FastllmCudaAttentionMask(scores,mask,-10000.0f);
        } else {
        Qwen4SparseQK<false><<<dim3((width+63)/64,count,headTiles),128,
            (16+64)*(dim+8)*sizeof(half)+1024*sizeof(float),cudaStreamPerThread>>>(
            (const half*)query.cudaData,keyData,(const int32_t*)indices.cudaData,(half*)scores.cudaData,
            rows,heads,groups,key.dims[1],dim,width,first,key.strides[0],roundedScale,address,decodeMeta);
        }
        FastllmCudaSoftmax(scores,scores,-1);
        Qwen4SparsePV<false,float,false,true><<<dim3((dim+63)/64,count*splits,headTiles),128,0,cudaStreamPerThread>>>(
            (const half*)scores.cudaData,valueData,(const int32_t*)indices.cudaData,(float*)partials.cudaData,
            rows,heads,groups,key.dims[1],dim,width,first,value.strides[0],address,decodeMeta);
        const int blocks=std::min<uint64_t>(65535,(uint64_t(count)*heads*dim+255)/256);
        Qwen4SparseBatchReduce<<<blocks,256,0,cudaStreamPerThread>>>(
            (const float*)partials.cudaData,(half*)output.cudaData,heads*dim,splits,rows,count,first,dim);
    }
    AssertInFastLLM(cudaGetLastError()==cudaSuccess,"Qwen4 sparse batch graph launch failed.");
    DeviceSync();return true;
#endif
}

namespace {
const fastllm::kernels::Family sparseBatchFamily{8,"attention.indexed.fp16",__DATE__ " " __TIME__,{
    {"cuda.attention.indexed.gather",json11::Json::object{{"backend","cuda"},{"operation","masked gather + cuBLAS QK/PV"},{"rows","arbitrary"}}},
    {"cuda.attention.indexed.split_pv",json11::Json::object{{"backend","cuda"},{"sm_min",75},{"operation","direct indexed QK + softmax + split PV"},{"rows","arbitrary, physical launch chunking"},{"numeric","FP16 scores/probabilities; FP32 PV reduction"}}},
    {"cuda.attention.indexed.cublas_qk",json11::Json::object{{"backend","cuda"},{"sm_min",75},{"operation","gather K + cuBLAS QK + direct indexed split PV"},{"rows","arbitrary, physical launch chunking"},{"numeric","reference QK rounding; FP32 PV reduction"}}}
}};
const bool sparseBatchRegistered=[] {fastllm::kernels::Register(&sparseBatchFamily);return true;}();
struct SparseBatchCase {const fastllm::Data *q,*k,*v,*ids;fastllm::Data *out;int groups;float scale;const int32_t *meta;};
std::string SparseBatchUnsupported(void *,int){return "";}
bool RunSparseBatch(void *opaque,int impl) {
    auto &c=*static_cast<SparseBatchCase *>(opaque);
    if(impl)return Qwen4SparseBatchDirect(*c.q,*c.k,*c.v,*c.ids,*c.out,c.groups,c.scale,c.meta,impl==2);
    using namespace fastllm;
    const int rows=c.q->dims[1],heads=c.q->dims[0],kh=c.k->dims[0],dim=c.q->dims[2],width=c.ids->dims[1];
    Data q(FLOAT16,{rows*heads,1,dim}),k(FLOAT16,{rows*kh,width,dim}),v(FLOAT16,k.dims),
        mask(FLOAT16,{rows,1,width}),out(FLOAT16,q.dims);
    for(Data *x:{&q,&k,&v,&mask,&out}){x->dataDevice=CUDA;x->dataDeviceIds=c.q->dataDeviceIds;x->Allocate(false);}
    return FastllmCudaQwen4PrepareSparseBatchGraph(*c.q,*c.k,*c.v,*c.ids,c.meta,rows,q,k,v,mask,0,rows) &&
        FastllmCudaHalfAttention(q,k,v,mask,out,c.groups,c.scale,1) &&
        FastllmCudaQwen4UnpackSparseBatch(out,*c.out,0,rows);
}
}
bool FastllmCudaQwen4SparseBatchGraph(const fastllm::Data &query,const fastllm::Data &key,
        const fastllm::Data &value,const fastllm::Data &indices,fastllm::Data &output,
        int groups,float scale,const int32_t *decodeMeta) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if(!kernels::Enabled())return false;
    if(!Qwen4SparseBatchSupported(query,key,value,indices,groups,decodeMeta))return false;
    output.dataType=FLOAT16;output.UpdateUnitSize();output.Resize(query.dims);
    output.ToDevice(CUDA,query.dataDeviceIds,false);output.Allocate(false);
    SparseBatchCase operation{&query,&key,&value,&indices,&output,groups,scale,decodeMeta};
    uint32_t scaleBits;std::memcpy(&scaleBits,&scale,sizeof(scale));
    kernels::Signature sig{{8,FastllmCudaRuntimeArch(),FastllmCudaGetDevice(),query.dims[1],
        query.dims[2],indices.dims[1],groups,key.dims[0],(int64_t)key.strides[0],(int64_t)scaleBits,
        Qwen4GetKvMem(key)?1:key.isPagedKVCache?2:0,int(key.dataType)}};
    kernels::CudaOutputsCase c{{&operation,RunSparseBatch,SparseBatchUnsupported,nullptr,0,false},
        {{output.cudaData,output.Count(0),FLOAT16}}};
    const int selected = kernels::SelectCudaOutputs(sparseBatchFamily, sig, c, -1);
    return selected >= 0 && RunSparseBatch(&operation, selected);
#endif
}
