#pragma once
#include "cuda_common.cuh"
#include "devices/cuda/moe_api.cuh"
#include <cuda_runtime.h>

bool Q4CudaMoeFP8CacheComputeLimited(
    const q4core::Data &input, q4core::Data &gateOutput, q4core::Data &output,
    const Q4CudaMoeFP8CacheView &view, const int32_t *slots, const float *scores,
    int topk, float *perExpert, const Q4CudaMoeStageEvents &events, float swigluLimit);

bool Q4CudaMoeFP8IndexedProjections(const float *input, float *gate, float *partial,
    const Q4CudaMoeFP8CacheView &view, const int32_t *slots, int rows, int topk,
    int hidden, int inter, float swigluLimit);

inline bool Q4MoeWaitDown(const Q4CudaMoeStageEvents &events) {
    if (events.gateDone && cudaEventRecord(static_cast<cudaEvent_t>(events.gateDone),
            cudaStreamPerThread) != cudaSuccess) return false;
    if (events.downReady && cudaStreamWaitEvent(cudaStreamPerThread,
            static_cast<cudaEvent_t>(events.downReady), 0) != cudaSuccess) return false;
    return !events.downStart || cudaEventRecord(static_cast<cudaEvent_t>(events.downStart),
        cudaStreamPerThread) == cudaSuccess;
}
