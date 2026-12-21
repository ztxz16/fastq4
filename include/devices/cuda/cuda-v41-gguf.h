#pragma once
#include "core/tensor.h"
#include <functional>
#include <future>

// Resident native V4.1 GGUF MoE. GPU routes and immutable weight pointers;
// indexed GEMV for <=32 rows, grouped MMQ for supported larger batches.
// Both preserve block-32 activation quantization and FP32 expert accumulation.
bool Q4CudaMergeMOEV41GGUFResident(
    const q4core::Data &input, q4core::Data &gate, q4core::Data &activation,
    q4core::Data &workspace, q4core::Data &output, q4core::Data **weights,
    int weightsBatch, const q4core::Data &indices, const q4core::Data &scores,
    float sharedScale, float swigluLimit, bool compactEpRoutes = false);

// Read-only admission for a previously warmed resident decode shape. The
// model owns and validates graph workspace addresses; weight retirement
// invalidates the resident pointer table and this readiness check together.
bool Q4CudaV41GGUFGraphReady(const q4core::Data *layerKey, int rows, int topk);

// Internal launcher; caller validates layouts and owns all scratch tensors.
bool Q4CudaRunV41GGUF(
    const q4core::Data &input, q4core::Data &gate, q4core::Data &activation,
    q4core::Data &workspace, q4core::Data &output, const void *weightPointers,
    const int32_t *indices, const float *scores, int gateType, int downType,
    int hidden, int inter, int experts, int topk, float swigluLimit,
    bool compactEpRoutes = false);

// Native CUDA activation semantics (Q8_1), distinct from NUMA's Q8_K path.
size_t Q4CudaV41GGUFGroupedWorkspaceBytes(
    int gateType, int downType, int rows, int hidden, int inter, int experts, int topk);
// Streamed projections bound padded routes independently of the outer prefill.
// Keep the resident workspace/launch limits above unchanged.
bool Q4CudaV41GGUFStreamedSupported(
    int gateType, int downType, int rows, int hidden, int inter, int experts, int topk);
bool Q4CudaV41GGUFGroupedProjection(
    bool gate, int type, const void *inputQ8, void *outputBF16,
    const void *weightPointers, const int32_t *indices, void *workspace,
    int rows, int hidden, int inter, int experts, int topk);

// Canonical packed records restored from NUMA shards, with per-layer slot offsets.
struct Q4CudaMoeGGUFCacheView;
// Canonical expert activation contract: BF16 -> block-32 FP8 -> BF16 -> Q8_1.
// Shared input is immutable until both resident/staged branches complete.
bool Q4CudaV41GGUFPrepareQ8Input(const q4core::Data &input, void *destination, size_t bytes);
bool Q4CudaMoeV41CanonicalGGUFCacheCompute(
    const q4core::Data &input,
    const Q4CudaMoeGGUFCacheView &view, const float *scores,
    int topk, float swigluLimit, float *perExpert);
size_t Q4CudaV41CanonicalGGUFCacheWorkspaceBytes(int hidden, int inter);
size_t Q4CudaV41CanonicalGGUFCacheWorkspaceBytes(int hidden, int inter, int rows, int topk);
bool Q4CudaV41GGUFSupported(int gateType, int downType);
bool Q4CudaV41GGUFNumaSupported(int gateType, int downType, int numaGateType, int numaDownType);

// Resident CUDA pointers remain live until return. Read jobs fill bounded,
// page-aligned pinned slots and return the canonical payload within each slot.
// The caller waits for DMA before reusing a host slot, and drains read jobs on
// failure before releasing their storage. Cache updates run on the caller.
struct Q4CudaV41DiskStaging {
    void *data = nullptr;
    size_t bytes = 0;
    ~Q4CudaV41DiskStaging();
};
struct Q4CudaV41DiskExperts {
    Q4CudaV41DiskStaging *staging = nullptr;
    std::vector<const void *> residents; // gate/down pairs, without shared slot
    std::vector<bool> releaseFirst; // consume cold RAM records before recycling their slots
    std::function<std::future<const uint8_t *>(int, int, uint8_t *, size_t)> read;
    std::function<void(int)> release;
};
bool Q4CudaMergeMOEV41GGUFDisk(const q4core::Data &input,
    q4core::Data &workspace, q4core::Data &output, q4core::Data **weights,
    int experts, const int32_t *indices, const float *scores, int topk,
    float swigluLimit, const Q4CudaV41DiskExperts &source);
// Ordinary canonical GGUF, FP32 activation/accumulation, same bounded disk
// transport. Unsupported types leave the caller on its existing expert path.
bool Q4CudaMergeMOEGGUFDisk(const q4core::Data &input,
    q4core::Data &workspace, q4core::Data &output, q4core::Data **weights,
    int experts, const int32_t *indices, const float *scores, int topk,
    const Q4CudaV41DiskExperts &source);

// SM75 fallback for canonical block-32 native FP4 resident experts.
bool Q4CudaMergeMOEV41NativeResident(
    const q4core::Data &input, q4core::Data &output, q4core::Data **weights, int weightsBatch,
    const q4core::Data &indices, const q4core::Data &scores, float swigluLimit);
