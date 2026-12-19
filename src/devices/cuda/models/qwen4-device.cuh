#pragma once
#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "fastllm-cuda.cuh"
#include "../moe/fastllm-moe-gguf-reduce.cuh"
#include "qwen4-kernel-image.cuh"
#include "qwen4-hc-repack-sm75.cuh"
#include "devices/cuda/fastllm-splitk-workspace.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-fusion-kernels.h"
#include "devices/cuda/attention/fastllm-fp4-kv.cuh"
#include "devices/cuda/qwen4-qsa-workspace.h"
#include "devices/cuda/fastllm-cuda-hybrid-dsa.h"
#include "fastllm-cuda-rope.cuh"
#include "utils.h"
#include "fastllm-kernel-benchmark.cuh"
#include "models/qwen4_kvmem.h"
#include <stdexcept>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
#include <mma.h>
#endif
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <condition_variable>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
    template <typename T>
    __device__ __forceinline__ float Qwen4CudaToFloat(T value) {
        return (float)value;
    }

    template <>
    __device__ __forceinline__ float Qwen4CudaToFloat<half>(half value) {
        return __half2float(value);
    }

    template <>
    __device__ __forceinline__ float Qwen4CudaToFloat<__nv_bfloat16>(
            __nv_bfloat16 value) {
        return __bfloat162float(value);
    }

    template <typename T>
    __device__ __forceinline__ T Qwen4CudaFromFloat(float value);

    template <>
    __device__ __forceinline__ float Qwen4CudaFromFloat<float>(float value) {
        return value;
    }

    template <>
    __device__ __forceinline__ half Qwen4CudaFromFloat<half>(float value) {
        return __float2half_rn(value);
    }

    template <>
    __device__ __forceinline__ __nv_bfloat16
    Qwen4CudaFromFloat<__nv_bfloat16>(float value) {
        return __float2bfloat16_rn(value);
    }

    // Match the public ToDataType conversion kernels. In particular,
    // FastllmCudaFloat2HalfKernel uses round-toward-zero, which is observable
    // when the converted activation feeds the recurrent GDN.
    template <typename T>
    __device__ __forceinline__ T Qwen4CudaCastFromFloat(float value);

    template <>
    __device__ __forceinline__ float Qwen4CudaCastFromFloat<float>(
            float value) {
        return value;
    }

    template <>
    __device__ __forceinline__ half Qwen4CudaCastFromFloat<half>(float value) {
        return __float2half_rz(value);
    }

    template <>
    __device__ __forceinline__ __nv_bfloat16
    Qwen4CudaCastFromFloat<__nv_bfloat16>(float value) {
        return __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void Qwen4CudaStoreCast(
            void *data, int type, uint64_t index, float value) {
        if (type == (int)fastllm::DataType::FLOAT32) {
            ((float*)data)[index] = value;
        } else if (type == (int)fastllm::DataType::FLOAT16) {
            ((half*)data)[index] =
                Qwen4CudaCastFromFloat<half>(value);
        } else {
            ((__nv_bfloat16*)data)[index] =
                Qwen4CudaCastFromFloat<__nv_bfloat16>(value);
        }
    }

    template <typename T>
    __device__ __forceinline__ float Qwen4CudaRound(float value) {
        return Qwen4CudaToFloat(Qwen4CudaFromFloat<T>(value));
    }

    __device__ __forceinline__ float Qwen4CudaSigmoid(float value) {
        return 1.0f / (1.0f + expf(-value));
    }

    template <typename T>
    __device__ __forceinline__ float Qwen4CudaSigmoidRounded(T value) {
        return Qwen4CudaRound<T>(Qwen4CudaSigmoid(
            Qwen4CudaToFloat(value)));
    }

    template <>
    __device__ __forceinline__ float Qwen4CudaSigmoidRounded<float>(
            float value) {
        return 1.0 / (1.0 + expf(-value));
    }

    template <>
    __device__ __forceinline__ float Qwen4CudaSigmoidRounded<half>(
            half value) {
#ifdef CUDA_NO_TENSOR_CORE
        return __half2float(__float2half_rn(
            1.0f / (1.0f + expf(-__half2float(value)))));
#else
        return __half2float(__hdiv(
            __float2half_rn(1.0f),
            __hadd(__float2half_rn(1.0f), hexp(-value))));
#endif
    }

    __device__ __forceinline__ float Qwen4CudaLoadActivation(
            const void *data, int type, uint64_t index) {
        if (type == (int)fastllm::DataType::FLOAT32) {
            return ((const float*)data)[index];
        }
        if (type == (int)fastllm::DataType::FLOAT16) {
            return __half2float(((const half*)data)[index]);
        }
        return __bfloat162float(((const __nv_bfloat16*)data)[index]);
    }

    template<class Block>
    __device__ __forceinline__ float4 Qwen4LoadBlock4(const Block *block, uint64_t index) {
        if constexpr (std::is_same_v<Block, float>) {
            return reinterpret_cast<const float4 *>(block)[index];
        } else {
            const ushort4 v = reinterpret_cast<const ushort4 *>(block)[index];
            if constexpr (std::is_same_v<Block, half>)
                return {__half2float(__ushort_as_half(v.x)), __half2float(__ushort_as_half(v.y)),
                        __half2float(__ushort_as_half(v.z)), __half2float(__ushort_as_half(v.w))};
            else
                return {__uint_as_float(unsigned(v.x) << 16), __uint_as_float(unsigned(v.y) << 16),
                        __uint_as_float(unsigned(v.z) << 16), __uint_as_float(unsigned(v.w) << 16)};
        }
    }

    bool Qwen4CudaActivationType(fastllm::DataType type) {
        return type == fastllm::DataType::FLOAT32 ||
               type == fastllm::DataType::FLOAT16 ||
               type == fastllm::DataType::BFLOAT16;
    }

} // namespace

static bool Qwen4AttentionCudaData(const fastllm::Data &data, int device,
                                  bool dense = true) {
    if (data.dataDevice != fastllm::DataDevice::CUDA || !data.cudaData ||
        data.multiDeviceData || (!data.dataDeviceIds.empty() &&
        data.dataDeviceIds[0] != device) ||
        (dense && data.strides.size() != data.dims.size())) {
        return false;
    }
    if (dense) {
        uint64_t stride = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; --i) {
            if (data.strides[i] != stride) return false;
            stride *= data.dims[i];
        }
    }
    return true;
}

static void Qwen4AttentionAllocate(fastllm::Data &data,
                                   const fastllm::Data &reference,
                                   const std::vector<int> &shape, bool initialize = true) {
    data.dataType = reference.dataType;
    data.UpdateUnitSize();
    data.Resize(shape);
    data.ToDevice(fastllm::DataDevice::CUDA, reference.dataDeviceIds, false);
    data.Allocate(initialize);
}

