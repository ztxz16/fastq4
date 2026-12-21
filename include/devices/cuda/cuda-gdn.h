#pragma once
#include "device.h"
namespace q4core {
// One decode token per independent request. Cache is [slots, channels, 4];
// slotIds is optional (identity mapping), and must name distinct valid slots.
// Common CUDA Block contract, also required by the unfused fallback. Dense
// input/cache/conv/slot tensors on one device; FP16/BF16 activation and history,
// FP32 convolution and biases; input/weight base pointers are 16-byte aligned.
// Outputs and scratch must not alias inputs/cache.
// Fusion supports SM75+ (software FP8 conversion below SM89). The build must
// include a compatible image; only SM120 performance has been measured.
bool Q4CudaGdnInputConvValidInputs(const Data &input, const Data &weight, const Data &bias,
                                        const Data &convWeight, const Data &convBias, const Data &cache,
                                        const Data *slotIds, int batch);
bool Q4CudaGdnInputConvCanRun(const Data &input, const Data &weight, const Data &bias,
                                   const Data &convWeight, const Data &convBias, const Data &cache,
                                   const Data *slotIds, int batch);
void Q4CudaGdnInputConv(Data &input, Data &weight, const Data &bias, const Data &convWeight,
                             const Data &convBias, Data &cache, const Data *slotIds, Data &convOutput,
                             Data &z, int batch);
void Q4CudaGdnProjectedConv(const Data &projected, const Data &convWeight, const Data &convBias,
                                 Data &cache, const Data *slotIds, Data &convOutput, Data &z, int batch);

class CudaGdnInputConvOp : public BaseOperator {
  public:
    bool CanRun(Op, const DataDict &, const FloatDict &, const IntDict &) override;
    void Reshape(Op, const DataDict &, const FloatDict &, const IntDict &) override;
    void Run(Op, const DataDict &, const FloatDict &, const IntDict &) override;
};
bool Q4CudaTryGdnRecurrentGate(const Data &conv, const Data &ba, const Data &norm, const Data &aLog,
                                  const Data &dt, const Data &z, const Data &gateWeight, Data &pool,
                                  const Data &slots, Data &output, int batch, int kh, int vh,
                                  int keyDim, int valueDim, float eps, float qScale);

// Returns whether fusion was selected. Both branches produce identical layouts
// and update cache exactly once. Scratch is only used by the fallback.
bool CudaGdnInputConvBlock(Data &input, Data &weight, const Data &bias, const Data &convWeight,
                           const Data &convBias, Data &cache, const Data *slotIds, Data &convOutput, Data &z,
                           Data &scratch, int batch);
} // namespace q4core

// Hopper BF16 decode fusions; unsupported shapes retain the caller fallback.
extern "C" {
bool Q4CudaRMSNormSiluMulBFloat16(
    const q4core::Data &input, q4core::Data &weight,
    const q4core::Data &gateInput, q4core::Data &output, float eps);
bool Q4RecurrentGatedDeltaRuleNormBaBFloat16(
    q4core::Data &q, q4core::Data &k, q4core::Data &v,
    q4core::Data &a, q4core::Data &b, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias, q4core::Data &state,
    q4core::Data &output, float eps, float qScale);
// BF16 graph state is [slots,Hv,K,V]. Slot IDs must be distinct and in range;
// the caller owns the pools and keeps their device addresses stable for replay.
bool Q4CudaBFloat16GdnGraphSupported();
bool Q4RecurrentGatedDeltaRuleBFloat16Slots(
    const q4core::Data &conv, const q4core::Data &ba,
    const q4core::Data &norm, const q4core::Data &aLog, const q4core::Data &dtBias,
    q4core::Data &statePool, const q4core::Data &slotIds, q4core::Data &output,
    int batch, int keyHeads, int valueHeads, float eps, float qScale);
bool Q4CudaBFloat16ConvSiluSlots(
    q4core::Data &pool, const q4core::Data &slots, const q4core::Data &input,
    const q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int batch);
}
