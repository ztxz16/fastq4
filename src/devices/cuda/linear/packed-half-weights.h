#pragma once

namespace q4core { class Data; }
namespace q4core::qwen4 { void ReleaseSm70DecodeTiles(const Data *weight); }
bool Q4CudaIsTiledProjection(const q4core::Data &weight);
void Q4CudaReleaseTiledProjection(q4core::Data &weight, bool restore);

// Return false for canonical weights. A null destination restores the owner
// in place before a move. Copies leave the source and its graph bindings intact.
bool Q4CudaUnpackWeight(const q4core::Data &weight, void *destination);
void Q4CudaReleasePackedHalfWeights(const q4core::Data *weight);

// Load-time only. All component weights must have exclusive device storage.
bool Q4CudaCoalesceHalfWeights(q4core::Data *const *weights, int count);
