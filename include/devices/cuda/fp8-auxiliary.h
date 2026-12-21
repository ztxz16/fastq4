#pragma once
#include <cstddef>
#include <memory>
namespace q4core {
class Data;
}
// Owned block-32 BF16 FP8 layouts; all other quantization caches are untouched.
extern "C" void Q4CudaReleaseBFloat16FP8Auxiliary(q4core::Data &weight);

// Owned native FP8 output-channel slice. Cached with its source weight and
// released on source mutation/destruction; creation is forbidden in capture.
q4core::Data *Q4CudaFP8RowShard(q4core::Data &weight, int start, int count);
// Preserve complete block-32 groups; zero-pad each local intermediate width
// to 64. Paired rows select matching channels from the two matrix halves.
q4core::Data *Q4CudaFP8PairedRowShard(q4core::Data &weight, int start, int count);
q4core::Data *Q4CudaFP8ColumnShard(q4core::Data &weight, int start, int count);

// Check numerical eligibility without allocating or depending on warmup state.
extern "C" bool Q4CudaCanUseMarlinBFloat16FP8(const q4core::Data &weight,
    int rows, int inner, int columns);
// Prepare the immutable native MXFP8 layout before graph capture.
extern "C" bool Q4CudaPrepareMarlinBFloat16FP8(q4core::Data &weight,
    int rows, int inner, int columns);

// Immutable, exactly representable FP32 gate copy; source Data owns its lifetime.
q4core::Data *Q4CudaExactRouterBFloat16Weight(q4core::Data &weight);

// Two BF16 planes approximate immutable FP32 mHC projections on SM103.
q4core::Data *Q4CudaHcSplitWeight(q4core::Data &weight);

// Hopper W8A16 decode. Layouts/scratch are prepared only in synchronized model
// warmup; unsupported shapes, devices and unprepared workers use the generic path.
bool Q4CudaPerChannelW8A16(const void *input, q4core::Data &weight, void *output,
                              int rows, int inner, int channels);
void Q4CudaReleasePerChannelW8A16(q4core::Data &weight);
// Reserve the owned layout and one unbound worker scratch slot before KV sizing.
// Unsupported architectures/formats are a no-op and keep their generic fallback.
bool Q4CudaPreparePerChannelW8A16(q4core::Data &weight);

// Hopper native row-wise block32 W8A8, keeping original FP32 weight scales.
// Unsupported devices/alignment return false without writing output. Scratch
// reuses the existing bounded Linear lease, retained by captured graphs.
bool Q4CudaBlock32W8A8SM90(const void *input, const void *weight, const float *scales,
                              void *output, int rows, int inner, int channels);

// Blackwell uses the same BF16 Linear lease and original FP8 weight as GEMV.
bool Q4CudaMxfp8LinearSM103(const void *input, q4core::Data &weight, void *output,
                                 int rows, int inner, int channels);
void Q4CudaRegisterMxfp8Scales(q4core::Data &weight, void *allocation);
bool Q4CudaHasExactMxfp8Scales(const void *allocation, int device);

// Explicit activation-quantized projection with a 32x32 checkpoint scale grid.
bool Q4CudaTryBlock32Mxfp8Sm103(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, q4core::Data &workspace);
void *Q4CudaV41OutputPanels(q4core::Data &weight, int device);
const uint32_t *Q4CudaBlock32PackedScales(q4core::Data &weight, int device, bool capturing);

std::shared_ptr<q4core::Data> Q4CudaV41PackOutputWeight(q4core::Data &weight, bool headMajor);
std::shared_ptr<void> Q4CudaV41PlanOutput(const std::shared_ptr<q4core::Data> &weight,
        q4core::Data &outputWeight, q4core::Data &output, int rows, int pitch, void *codes, void *scales);
bool Q4CudaV41RunOutput(const std::shared_ptr<void> &plan);

constexpr size_t Q4CompactMxfp8Slot = 8; // Slots 0–7 hold legacy FP8 layouts.
const void *Q4CudaCompactMxfp8(const q4core::Data &weight);

// Graph-safe attention projection admission. Return borrowed K32 scales only when
// the unfused Linear would also use block-quantized activations on this worker.
const float *Q4CudaVerifyMxfp8Scales(const q4core::Data &weight, int channels, int inner, int device);

// Small-row SWA projection; false leaves the residual and scratch outputs untouched.
bool Q4CudaMxfp8SwaQkv(void *hidden, const void *branch, const float *gamma, float eps,
                            const q4core::Data &weight, const float *scales, void *output, int rows,
                            const float *positions, float theta, void *rotary);
bool Q4CudaMxfp8SwaQkv(void *hidden, const void *branch, const float *gamma, float eps,
                            const q4core::Data &weight, const float *scales, void *output, int rows,
                            const float *positions, float theta, void *rotary, bool afterExpertReduce);
