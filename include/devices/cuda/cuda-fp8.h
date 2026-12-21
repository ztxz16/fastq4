#pragma once

namespace q4core {
class Data;
}

// Prepare an already materialized FP8 Linear weight for repeated small-row
// SM70 GEMM calls. This uses the existing in-place layout/FP16-scale conversion.
// The caller must select the weight's CUDA device and ensure serving is idle.
// Returns false for ineligible weights/row counts or a deferred conversion,
// without changing the weight storage.
bool Q4CudaWarmupFp8E4M3Sm70(q4core::Data &weight, int rows);

// Marlin-packed FP8 -> FP16 with Marlin's rounded scales; cuBLAS alpha=1.
// Keeps the packed source intact for decode. Uses cudaStreamPerThread.
bool Q4CudaDequantFp8MarlinForCublas(q4core::Data &weight, void *destination);
