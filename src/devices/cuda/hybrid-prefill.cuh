#pragma once
#include "cuda_common.cuh"
#include <cuda_bf16.h>
#include <stdexcept>

inline void Q4CudaHybridCheck(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Hybrid prefill CUDA: ") + cudaGetErrorString(status));
}

// False means the caller must recompute the complete output with its fallback.
bool Q4CudaHybridBf16Gemm(const __nv_bfloat16 *input,
        const __nv_bfloat16 *weight, __nv_bfloat16 *output,
        int rows, int columns, int width, int outputStride, void *handle,
        int inputStride = 0);
bool Q4CudaSm75PrefillAttention(const q4core::Data &query,
        const q4core::Data &latent, const q4core::Data &indices,
        float scale, q4core::Data &output, const q4core::Data *sink = nullptr);

bool Q4CudaHybridHcPost(const q4core::Data &input, const q4core::Data &residual,
        const float *post, const float *comb, q4core::Data &output,
        int tokens, int hcMult, int dim);
