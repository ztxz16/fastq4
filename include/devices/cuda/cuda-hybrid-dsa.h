#pragma once
#include "core/tensor.h"
#include <thread>

// Single-request GLM hybrid DSA. Position stores the current logical token
// index on the device, so graph replay can advance without host parameters.
bool Q4CudaHybridDsaSupported();
// Single-token FP32 projections retain the original 256-thread accumulation
// tree and BF16 boundaries, without intermediate activation conversions.
bool Q4CudaHybridDsaProjections(const q4core::Data &input, const q4core::Data &normalized,
    const q4core::Data &keyWeight, const q4core::Data &gateWeight,
    const q4core::Data &queryWeight, const q4core::Data &headWeight,
    const q4core::Data &gamma, const q4core::Data &beta,
    q4core::Data &key, q4core::Data &gate, q4core::Data &query, q4core::Data &head);
// Preserve the BF16 input/scale boundaries of the indexer's FP8 round trip.
bool Q4CudaHybridDsaQuantizeRotated(const q4core::Data &rotated, q4core::Data &output);
bool Q4CudaHybridDsaAppendPool(const q4core::Data &key, const q4core::Data &gate,
    const q4core::Data &ape, const q4core::Data &position,
    q4core::Data &tailKeys, q4core::Data &tailGates, q4core::Data &pooled);
bool Q4CudaHybridDsaStorePool(const q4core::Data &pooled,
    const q4core::Data &position, q4core::Data &keys);
bool Q4CudaHybridDsaAdvance(q4core::Data &position);
bool Q4CudaHybridDsaScore(const q4core::Data &query, const q4core::Data &weights,
    const q4core::Data &keys, const q4core::Data &position, q4core::Data &scores);
bool Q4CudaHybridDsaSelect(const q4core::Data &scores, const q4core::Data &position,
    const q4core::Data &pageTable, int pageLen, q4core::Data &indices);
