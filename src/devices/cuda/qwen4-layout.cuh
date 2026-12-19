#pragma once
#include "fastllm-cuda.cuh"

bool FastllmCudaDataHasDenseStrides(const fastllm::Data &data);
bool FastllmCudaResolveDataDeviceId(const fastllm::Data &data, int &device);
bool FastllmCudaDataCanShareDevice(const fastllm::Data &reference, const fastllm::Data &other);

inline size_t FastllmCudaAlignBytes(size_t size, size_t align) {
    return ((size + align - 1) / align) * align;
}

#include <cuda_fp8.h>
__device__ __forceinline__ float FastllmCudaValueToFloat(float value) {
    return value;
}

__device__ __forceinline__ float FastllmCudaValueToFloat(half value) {
    return __half2float(value);
}

__device__ __forceinline__ float FastllmCudaValueToFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template<typename T>
__device__ __forceinline__ T FastllmCudaFloatToValue(float value);

template<>
__device__ __forceinline__ float FastllmCudaFloatToValue<float>(float value) {
    return value;
}

template<>
__device__ __forceinline__ half FastllmCudaFloatToValue<half>(float value) {
    return __float2half(value);
}

template<>
__device__ __forceinline__ __nv_bfloat16 FastllmCudaFloatToValue<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

template<>
__device__ __forceinline__ __nv_fp8_e4m3 FastllmCudaFloatToValue<__nv_fp8_e4m3>(float value) {
    return __nv_fp8_e4m3(value);
}
