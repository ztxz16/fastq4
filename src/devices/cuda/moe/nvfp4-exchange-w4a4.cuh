#pragma once
#include "devices/cuda/nvfp4-tma-moe-sm120.h"
#include <cuda.h>
#include <cuda_runtime.h>

namespace flrt::moe { struct ExchangeTile; }
namespace q4core::cuda::nvfp4_tma_moe {
using flrt::moe::ExchangeTile;
// Views into the borrowed cache tail, valid until the last wave on the compute stream.
struct ExchangeW4A4 {
    CUtensorMap gate[4], down[4]; // activation codes, weight codes, activation scales, weight scales
    uint8_t *tokenCodes, *tokenScales, *inputCodes, *inputScales, *midCodes, *midScales;
    float *tokenScale, *rowScale;
    int capacity = 0, sms = 0;
};

bool PrepareExchangeW4A4(ExchangeW4A4 &v, int device, int hidden, int inter, int topk,
                         uint8_t *records, int slots, size_t stride, size_t downOffset,
                         uint8_t *scratch, size_t bytes, int tokens, int maxRoutes);
cudaError_t QuantizeExchangeInput(const ExchangeW4A4 &v, const float *input, int tokens, cudaStream_t stream);
// Tiles use absolute order indices, while the activation workspace starts at waveBase.
cudaError_t RunExchangeW4A4(const ExchangeW4A4 &v, const ExchangeTile *tiles, int tileCount,
                           const int *order, int waveBase, int routes, const float *scores,
                           const void *expertScales, size_t expertStride, float *out, cudaStream_t stream);
}
