#pragma once
#include "core/tensor.h"
#include <functional>
// Contiguous [groups, rows, width] times transposed [groups, columns, width],
// with BF16 inputs/output and FP32 accumulation and reduction.
bool Q4CudaBf16ProjectionGemm(const void *input, const void *weight, void *output,
                                   int rows, int width, int columns, int groups);
// Cache an unsplit, zero-workspace Lt algorithm at graph warmup.
bool Q4CudaBf16HeuristicGemm(const void *input, const void *weight, void *output,
                                   int rows, int width, int columns);
// Compact only finite FP32 weights that exactly represent BF16 checkpoint values.
bool Q4CudaTryCompactBFloat16Weight(const q4core::Data &source, q4core::Data &compact);
// BF16 operands, FP32 accumulation and FP32 logits (no output rounding to BF16).
bool Q4CudaBFloat16LinearFloat32(const q4core::Data &input, const q4core::Data &weight,
                                     q4core::Data &output);
// Combine adjacent 32-row BF16 projections using the same Lt algorithm and
// FP32 split-K reduction. Unsupported shapes/architectures retain the caller's
// ordinary Linear loop. Output must already own enough CUDA storage.
bool Q4CudaBFloat16LinearFixedRows(const q4core::Data &input,
    const q4core::Data &weight, q4core::Data &output);
struct Q4Bf16ProjectionFork;
// Overlap a warmed, workspace-free projection with independent projections
// while preserving its selected cuBLASLt algorithm and output rounding.
bool Q4CudaBf16ParallelProjection(const void *input, const void *weight, void *output,
        int rows, int width, int columns, std::shared_ptr<Q4Bf16ProjectionFork> &fork, const std::function<void()> &siblings);
// Selected once on the current CUDA device. A null backend or a declined
// shape leaves the caller on its ordinary Linear path.
struct Q4Bf16MmaProjections {
    using Project = bool (*)(const void *input, const void *weight, void *output, int rows, int width, int columns);
    Project attention;
    Project draftLogits;
    bool (*cappedLogits)(const void *input, const void *weight, float *output, int rows, int width, int vocab, float cap);
    bool (*segmentedAttention)(const void *const input[3], const void *weight, void *output,
                               int rows, int width, const int columns[3]);
};
const Q4Bf16MmaProjections *Q4CudaGetBf16MmaProjections();
// A one-row BF16 projection can stage its weights before its producer finishes.
// Returns nullptr when the compiled kernel cannot wait on a programmatic dependency.
Q4Bf16MmaProjections::Project Q4CudaGetPdlBf16Gemv();
Q4Bf16MmaProjections::Project Q4CudaGetPdlBf16FloatGemv();
// Positive cap requests FP32 logits after the reference BF16 result is rounded.
bool Q4CudaBf16PdlProjection(const void *q, const void *k, const void *v, const void *weights,
        void *out, int width, int qEnd, int kEnd, int columns, float cap);
void Q4CudaBf16ExactRows(const void *input, const void *weight, void *output,
                             int rows, int width, int columns);
// Preserve the singleton GEMV tree when the projection feeds recurrent state or routing.
bool Q4CudaBf16ExactBatchProjection(const void *input, const void *weight, void *output,
                                        int rows, int width, int columns);
// Dense output head with the same cuBLASLt reduction for decode and verification.
bool Q4CudaBf16DecodeProjection(const void *input, const void *weight, void *output,
                                    int rows, int width, int columns);
// Packed BF16 prefill with a batch-independent reduction order.
bool Q4CudaBFloat16PrefillLinear(const q4core::Data &input,
    const q4core::Data &weight, q4core::Data &output);
// Pack one or two immutable FP32 matrices only when every value is exactly BF16.
// Preparation is eager-only; the owned packed allocation must outlive captured graphs.
bool Q4CudaTryPackBFloat16Weights(const q4core::Data &first,
                                      const q4core::Data *second, q4core::Data &packed);
// One BF16 GEMM with FP32 output, split into two owned, non-aliasing feature tensors.
// FP32 accumulation order can differ from separate GEMVs; weights are not rounded.
bool Q4CudaBFloat16LinearPairFloat32(const q4core::Data &input,
    const q4core::Data &packed, int firstWidth, q4core::Data &first,
    q4core::Data &second, q4core::Data &scratch);

// Shared-input projections into separate row-major outputs. Unsupported layouts use standard Linear.
bool Q4CudaNVFP4SiblingProjections(const void *input, bool bf16, int rows, int width,
                                        const q4core::Data *const *weights, void *const *outputs, int count);
