#pragma once
#include "core/tensor.h"

// Hybrid output helpers. Unsupported descriptors leave output intact.
bool Q4CudaHybridHcMeanNorm(const q4core::Data &input,
    const q4core::Data &weight, float eps, q4core::Data &output);
bool Q4CudaHybridTop1(const q4core::Data &input, q4core::Data &output);
// Preserve the BF16 expert sum and the original FP64 mHC residual update.
bool Q4CudaHybridMoeHcPost(const q4core::Data &shared, const q4core::Data &routed,
    const q4core::Data &residual, const q4core::Data &post,
    const q4core::Data &comb, q4core::Data &output);
