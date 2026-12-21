#pragma once
#include "cuda_common.cuh"

bool Q4CudaDataHasDenseStrides(const q4core::Data &data);
bool Q4CudaResolveDataDeviceId(const q4core::Data &data, int &device);
bool Q4CudaDataCanShareDevice(const q4core::Data &reference, const q4core::Data &other);

inline size_t Q4CudaAlignBytes(size_t size, size_t align) {
    return ((size + align - 1) / align) * align;
}

#include <cuda_fp8.h>
__device__ __forceinline__ float Q4CudaValueToFloat(float value) {
    return value;
}

__device__ __forceinline__ float Q4CudaValueToFloat(half value) {
    return __half2float(value);
}

__device__ __forceinline__ float Q4CudaValueToFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template<typename T>
__device__ __forceinline__ T Q4CudaFloatToValue(float value);

template<>
__device__ __forceinline__ float Q4CudaFloatToValue<float>(float value) {
    return value;
}

template<>
__device__ __forceinline__ half Q4CudaFloatToValue<half>(float value) {
    return __float2half(value);
}

template<>
__device__ __forceinline__ __nv_bfloat16 Q4CudaFloatToValue<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

template<>
__device__ __forceinline__ __nv_fp8_e4m3 Q4CudaFloatToValue<__nv_fp8_e4m3>(float value) {
    return __nv_fp8_e4m3(value);
}
