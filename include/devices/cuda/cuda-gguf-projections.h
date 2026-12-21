#pragma once
#include <functional>
#include <cstddef>
#include <cstdint>

namespace q4core {
class Data;

// Verification packs several short sequences along the row axis. Keep
// per-row decode quantization even when their combined height exceeds MMVQ.
class GgufVerifyScope {
    inline static thread_local bool enabled = false;
    const bool previous = enabled;
public:
    explicit GgufVerifyScope(bool verify) { enabled = verify; }
    ~GgufVerifyScope() { enabled = previous; }
    GgufVerifyScope(const GgufVerifyScope &) = delete;
    GgufVerifyScope &operator=(const GgufVerifyScope &) = delete;
    static bool Active() { return enabled; }
};
}

// Project packed Q8_0 weights with float activations and caller-owned Q8_1
// scratch (rows * columns / 32 blocks). Scratch may be retained in a graph.
std::size_t Q4CudaQ8ProjectionScratchBytes(int rows, int columns);
void Q4CudaProjectQ8_0(const float *input, const void *weight, float *output, void *scratch,
                            int rows, int columns, int outputs);
// Only for callers that immediately round the intermediate to BF16. Uses the
// same caller-owned workspace as ProjectQ8_0. False leaves the output untouched.
bool Q4CudaTryQ8ProjectionForBF16(const float *input, const void *weight, float *output,
                                      void *scratch, int rows, int columns, int outputs);

// Compute FP16-rounded verification logits directly into the FP32 sampling buffer.
bool Q4CudaTryGGUFRoundedLogits(const q4core::Data &input, const q4core::Data &weight,
                                    const q4core::Data &bias, q4core::Data &output);

// Resident, bias-free FP16/BF16 projections of the same input.
// Any number of projections >= 2 may share the call-local Q8 workspace.
// Compatible same-format Q5/Q6/Q8/IQ4_NL jobs also share one MMVQ launch
// (up to 8 jobs per launch); specialized IQ/planar kernels keep their dispatch.
// Larger batches share the MMQ quantizer by activation layout and reuse its
// bounded workspace. Unsupported types/layouts return false before any writes.
bool Q4CudaGGUFLinearShared(const q4core::Data &input, q4core::Data *const *weights,
                                 q4core::Data *const *outputs, int count);

// Two Q8_0 or Q5_K matrices and a narrow pair of FP16 gates sharing the same activation.
bool Q4CudaGGUFWithGatePair(const q4core::Data &input, const q4core::Data *const *weights,
                                    q4core::Data *const *outputs);

// Call-local scheduling hooks. Incremental backends prepare shared activations
// before prepared() and retain them through all projected(index) callbacks.
// A backend may instead finish the whole group before notifying consumers.
// Each output is available to its callback. Callbacks must join their parallel
// consumers before the final notification returns, and must not change the
// input, weights or other outputs.
// Unsupported calls return false before callbacks or output writes.
struct Q4CudaGGUFProjectionHooks {
    std::function<void()> prepared;
    std::function<void(int)> projected;
    // Optional independent work after validation/scratch reservation and before
    // quantization. May start a branch joined by the final projected callback.
    // Non-incremental backends notify after computing the entire group.
    std::function<void()> preparing;
};
bool Q4CudaGGUFLinearShared(const q4core::Data &input, q4core::Data *const *weights,
                                 q4core::Data *const *outputs, int count,
                                 const Q4CudaGGUFProjectionHooks &hooks);
bool Q4CudaGGUFMixedGateUp(const q4core::Data &input, q4core::Data &gate, q4core::Data &up,
                                q4core::Data &output);

// Read [keyHeads, valueHeads/keyHeads, headDim] directly while producing Q8
// in [valueHeads/keyHeads, keyHeads, headDim] order for the output projection.
bool Q4CudaGGUFLinearAddPermuted(const q4core::Data &input, q4core::Data &weight,
                                      const q4core::Data &bias, q4core::Data &output, int keyHeads,
                                      int valueHeads, int headDim);

// Internal bridge: both GGUF MMVQ families use the same block_q8_1 layout.
bool Q4CudaGGUFExtendedFromQ8(const void *input, const void *weight, void *output, int type, int rows,
                                   int columns, int outputRows, int storeMode, void *stream);

// Small-batch grouped Q5_K WoA, with the ordinary four-warp GEMV reduction order.
bool Q4CudaGGUFGroupedGemv(const q4core::Data &input, q4core::Data &weight,
                              int groups, int rows, q4core::Data &output);

// Internal MMQ bridge; caller validates tensor layout, aliases and device ownership.
bool Q4CudaGGUFMMQShared(const q4core::Data &input, q4core::Data *const *weights,
                              q4core::Data *const *outputs, int count);
bool Q4CudaGGUFMMQShared(const q4core::Data &input, q4core::Data *const *weights,
                              q4core::Data *const *outputs, int count,
                              const Q4CudaGGUFProjectionHooks &hooks);

// Project each GPU route against its expert's contiguous GGUF matrix. Consecutive
// routes may share an input row. Negative expert IDs produce zero rows.
// Outer scales, when present, are per expert.
using Q4GGUFExpertProjection = void (*)(const void *weights, const float *outer, const int *experts,
        const float *input, float *output, int routes, int routesPerInput, int cols, int rows, size_t rowBytes);
Q4GGUFExpertProjection Q4CudaGetGGUFExpertProjection(int type);

// A cache slot contains packed GGUF rows followed by its expert's float scale.
// Negative slots belong to another execution branch and leave output untouched.
struct CUstream_st;
using Q4GGUFSlotProjection = void (*)(const uint8_t *base, size_t stride, const int *slots,
        const float *input, float *output, int routes, int copies, int cols, int rows, size_t rowBytes, CUstream_st *);
Q4GGUFSlotProjection Q4CudaGetGGUFSlotProjection(int type);

// One input shared by all top-k routes. Uses caller-owned Q8_1 scratch.
bool Q4CudaGGUFSingleExpertProjection(int type, const uint8_t *weights, const float *outer, const int *ids,
        const float *input, float *output, void *scratch, int topk, int cols, int width, size_t rowBytes);
bool Q4CudaGGUFSingleExpertProjection(int type, const uint8_t *weights, const float *outer, const int *ids,
        const float *input, float *output, void *scratch, int topk, int cols, int width, size_t rowBytes, int rows);

// Resident gate/up and optional down projection. The device pointer table has
// two slots per expert (repeat the gate pointer when down runs on another backend).
// The gate builds a route map that the down projection reuses in the same workspace.
// With null output, raw products stay in expert order; the consumer applies outer scales.
// The row limit bounds transient storage; longer requests can use consecutive slices.
int Q4CudaGGUFExpertMMQMaxRows(int gateType, int downType, int hidden, int inter, int experts, int topk);
size_t Q4CudaGGUFExpertMMQBytes(int rows, int hidden, int inter, int experts, int topk);
void Q4CudaGGUFExpertMMQ(bool gate, int type, const void *weights, const float *outer,
        const int *indices, const float *input, float *output, void *workspace,
        int rows, int hidden, int inter, int experts, int topk);

// Consume the preceding sorted gate/up products, with BF16 SiTU and route scores
// applied before Q8 activation packing. The quantized down stays in expert order.
void Q4CudaGGUFExpertSiTUDown(int type, const void *weights, const int *ids, const float *scores,
        const float *gateScales, float gateCap, float upCap, void *workspace,
        int rows, int hidden, int intermediate, int experts, int topk);

// A second projection can reuse the gate's device route order and activation scratch.
// Each expert is padded to tileRows. Offsets[experts] is the live padded row count.
// Scratch can hold capacity rows of packed activations up to columns (Q8 or smaller).
struct Q4CudaGGUFExpertGroups {
    static constexpr int tileRows = 16;
    static constexpr int wideTileRows = 64;
    static constexpr int wideBatchRows = 1024;
    static int gridRowLimit(int experts, int topk) {
        return (65535 / tileRows * tileRows - experts * (tileRows - 1)) / topk;
    }
    int capacity;
    const int *counts, *offsets, *tileExperts, *routes, *routeGroups;
    const float *products;
    void *activationScratch;
};
Q4CudaGGUFExpertGroups Q4CudaGGUFExpertGroupsView(void *workspace, int rows,
    int hidden, int intermediate, int experts, int topk);
// Sum sorted down products in the original top-k order, applying per-expert outer scales.
void Q4CudaGGUFSumExpertGroups(const Q4CudaGGUFExpertGroups &groups, const int *ids,
    const float *outer, float *output, int rows, int width, int topk);
