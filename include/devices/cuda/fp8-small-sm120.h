#pragma once

#include "core/tensor.h"
#include "devices/cuda/cuda_common.cuh"
#include "devices/cuda/gdn_api.cuh"
#include <vector>

namespace q4core {

bool TryQ4CudaSm120SmallFp8Linear(const Data &input, Data &weight, const Data &bias,
                                       Data &output, int n, int m, int k);

bool TryQ4CudaSm120SmallFp8MultiLinear(const Data &input, Data *const *weights,
                                            Data *const *outputs, int count);

bool TryQ4CudaSm120SmallFp8GdnFusedConvSeq(
    const Data &input, Data *const *weights, Data *const *outputs, int count,
    const Data &convWeight, const std::vector<Q4CudaGdnSeqConvItem> &items,
    Data &convOutput, const void *indirectSpec, int indirectCount);

} // namespace q4core
