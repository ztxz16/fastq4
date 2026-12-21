#pragma once
#include "core/tensor.h"
bool Q4CudaHasNVFP4Sm70TurboMindLayout(const q4core::Data &weight);
namespace q4core {
bool Q4CudaTryNvfp4Swiglu(Data &input, Data &weight, const Data &bias, Data &output);
// Only already-prepared Marlin weights are admitted; this check never repacks or writes tensors.
bool Q4CudaNvfp4FusedCanRun(const Data &input, const Data &weight, const Data &bias, const Data &output,
                                 bool swiglu);
// Requires a successful CanRun check. Launch failures are errors, never post-write fallback.
void Q4CudaNvfp4Fused(Data &input, Data &weight, Data &output, bool swiglu);
// Plain decode GEMV for the same local down-projection shape. Non-residual
// TP ranks overwrite output; they must not add the replicated residual.
bool Q4CudaNvfp4ShapeGemvCanRun(const Data &input, const Data &weight, const Data &bias,
                                   const Data &output);
void Q4CudaNvfp4ShapeGemv(const Data &input, const Data &weight, Data &output);
// Complete blocks: fusion when admitted, otherwise the existing Linear + post-op path.
// Both branches finish the operation. The return value only reports whether fusion ran.
bool CudaNvfp4LinearSwigluBlock(Data &input, Data &weight, const Data &bias, Data &middle, Data &output);
bool CudaNvfp4LinearAddBlock(Data &input, Data &weight, const Data &bias, Data &middle, Data &output);
} // namespace q4core
