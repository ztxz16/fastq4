#pragma once
#include "core/tensor.h"
namespace q4core {
bool Q4CudaTryFp8DraftScores(const Data &input, Data &weight, const Data &bias, Data &scores);
// The packet contains row-quantized FP8 activations and their FP32 scales.
bool Q4CudaTryPackFp8DraftInput(const Data &input, const Data &head, Data &packet);
bool Q4CudaTryFp8DraftScoresFromPacket(const Data &packet, const std::vector<int> &inputShape,
                                           Data &weight, const Data &bias, Data &scores);
bool Q4CudaTryFp8VerifyLogits(const Data &input, Data &weight, const Data &bias, Data &logits);
size_t Q4CudaNativeFp8GraphScratchBytes(const Data &weight, int rows);
// Optional activation-quantized prefill, with complete Linear fallback.
bool Q4CudaNativeFp8FusedCanRun(const Data &, const Data &, const Data &, const Data &, bool);
bool Q4CudaNativeFp8Fused(Data &, Data &, Data &, bool);

bool Q4CudaNativeNvfp4FusedCanRun(const Data &, const Data &, const Data &, const Data &, bool);
bool Q4CudaNativeNvfp4Fused(Data &, Data &, Data &, bool);

bool Q4CudaTryCompactNvfp4LinearAdd(const Data &, const Data &, const Data &, Data &,
                                        int keyHeads, int valueHeads, int headDim);
bool Q4CudaTryCompactNvfp4NormLinear(const Data &input, const Data &normWeight, float eps,
                                         const Data &weight, const Data &bias, Data &normalized, Data &output);
bool Q4CudaTryCompactNvfp4LinearSwiglu(const Data &, const Data &, const Data &, Data &);
bool Q4CudaTryNativeNvfp4Linear(const Data &, Data &, const Data &, Data &, int, int, int);
bool Q4CudaNativeNvfp4LayoutFusedCanRun(const Data &, const Data &, const Data &, const Data &, bool);
bool Q4CudaNativeNvfp4LayoutFused(Data &, Data &, Data &, bool);
void Q4CudaRestoreNativeNvfp4(Data &);
} // namespace q4core
