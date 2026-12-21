#pragma once

#include "core/tensor.h"

// V100 等无 FlashInfer 时的原生分页注意力实现（gather + cublas / graph-capturable kernel）。
bool Q4CudaHalfPagedAttentionQ4Fallback(
    q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &output, int group, float scale);

bool Q4CudaHalfPagedAttentionBatchQ4Fallback(
    q4core::Data &q, q4core::Data &kCaches, q4core::Data &vCaches,
    q4core::Data &qSizes, q4core::Data &pageSizes, q4core::Data &pageIndexs,
    q4core::Data &lastPageLens, q4core::Data &output, int group, float scale);
