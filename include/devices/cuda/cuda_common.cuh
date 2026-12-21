#pragma once

#include "core/tensor.h"
#include <thread>
#include <unordered_set>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cuda_profiler_api.h>
#include <cuda.h>
#include <stdio.h>
#include <vector>
#include <chrono>
#include <map>
#include <memory>

#define checkCudaErrors(message, val) showError(val, message, __FILE__, __LINE__)
void showError(cudaError_t result, char const* const message, const char* const file, int const line);


// CUDA 13 adds edge metadata to the capture dependency APIs. These callers
// use ordinary full dependencies, so no edge metadata is needed.
#if CUDART_VERSION >= 11030
inline cudaError_t Q4CudaStreamGetCaptureDependencies(cudaStream_t stream,
        cudaStreamCaptureStatus *status, cudaGraph_t *graph,
        const cudaGraphNode_t **dependencies, size_t *count) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(stream, status, nullptr, graph, dependencies, nullptr, count);
#elif CUDART_VERSION >= 12000
    return cudaStreamGetCaptureInfo(stream, status, nullptr, graph, dependencies, count);
#else
    return cudaStreamGetCaptureInfo_v2(stream, status, nullptr, graph, dependencies, count);
#endif
}

inline cudaError_t Q4CudaStreamUpdateCaptureDependencies(cudaStream_t stream,
        cudaGraphNode_t *dependencies, size_t count, unsigned int flags) {
#if CUDART_VERSION >= 13000
    return cudaStreamUpdateCaptureDependencies(stream, dependencies, nullptr, count, flags);
#else
    return cudaStreamUpdateCaptureDependencies(stream, dependencies, count, flags);
#endif
}
#endif

#include "cuda-graph-api.cuh"

#define CUDA_MAX(a, b) ((a) > (b) ? (a) : (b))

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 // support tensor core
#include "mma.h"
using namespace nvcuda;
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 530
#define CUDA_NO_TENSOR_CORE
#endif

typedef union __align__(16) {
    uint2 in;
    uint8_t out[8];
} union_char8;

typedef union __align__(16) {
    uint32_t in;
    uint8_t out[4];
} union_char4;

typedef union __align__(16) _union_half_4 {
    uint2 in;
    half out[4];
    half2 out2[2];
    __device__ _union_half_4() {
      // Do nothing
    }
} union_half4;

typedef union __align__(16) _union_half_8 {
    uint4 in;
    half out[8];
    half2 out2[4];
    __device__ _union_half_8() {
      // Do nothing
    }
} union_half8;
#else
typedef void* cublasHandle_t;
#endif

std::vector <long long> Q4CudaGetFreeSizes();
long long Q4CudaGetFreeSize();
bool Q4CudaGetMemoryInfo(int device, uint64_t &freeBytes, uint64_t &totalBytes);
std::vector <long long> Q4CudaGetTotalSizes();

// One owner per serial graph family and GPU. The caller must serialize replay
// of graphs sharing this workspace; unrelated graph families remain isolated.
class Q4CudaLinearGraphScope {
public:
    explicit Q4CudaLinearGraphScope(std::shared_ptr<void> &workspace);
    ~Q4CudaLinearGraphScope();
    Q4CudaLinearGraphScope(const Q4CudaLinearGraphScope &) = delete;
    Q4CudaLinearGraphScope &operator=(const Q4CudaLinearGraphScope &) = delete;
private:
    std::shared_ptr<void> previous;
};

#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])
#define FETCH_FLOAT2(pointer) (reinterpret_cast<float2*>(&(pointer))[0])
extern "C" {
struct CudaInfos {
    int cudaArch;
    bool hasTensorCore;

    CudaInfos ();
};

const size_t ST128_FP16_COUNT = 8;

CudaInfos *getCudaInfos();

// FlashInfer attention requires compute capability >= 7.5 (Turing+).
bool Q4CudaFlashInferSupported();
// BF16 FlashInfer kernels additionally require SM80; FP16 remains available
// from SM75. Other compute types are rejected.
bool Q4CudaFlashInferDataTypeSupported(q4core::DataType dataType);

void *Q4CudaPrepareInput(const q4core::Data &input);
void *Q4CudaPrepareOutput(q4core::Data &output);
void Q4CudaFinishInput(const q4core::Data &input, void *data);
void Q4CudaFinishOutput(q4core::Data &output, void *data);
cublasHandle_t getQ4CublasHandle();
// Separate, immutable precision mode for BF16 output with FP32 reductions.
// Returns null if unsupported or first requested during graph capture.
cublasHandle_t getQ4CublasFp32ReductionHandle();

void Q4CudaPickInput(uint8_t *input, uint8_t *partInput, int rows, int cols, int *cudaIndex);
void Q4CudaPickOutputFloat(float *partOutput, float *output, int rows, int cols, int *index, float *scales);
void Q4CudaPickOutput(uint8_t *partOutput, uint8_t *output, int rows, int cols, int *index, float *scales, q4core::DataType dataType);
void Q4CudaFilterExpertParallelRoutes(int32_t *ids, int count, int rank, int worldSize);

void DeviceSync();
void ForceDeviceSync();
void Q4CudaSyncCurrentThreadStream();

void *Q4CudaStreamCreate(bool nonBlocking = true);
void *Q4CudaStreamCreateHighPriority(bool nonBlocking = true);
void Q4CudaStreamDestroy(void *stream);
void Q4CudaStreamSynchronize(void *stream);
// Acquire/release a pooled low-priority non-blocking stream for background
// KV/PD transfers so active decode/compute graphs retain SM scheduling priority.
void *Q4CudaAcquireLowPriorityStream(int device = -1);
void Q4CudaReleaseLowPriorityStream(int device, void *stream);

void *Q4CudaEventCreate();
void *Q4CudaEventCreateTiming();
void Q4CudaEventDestroy(void *event);
void Q4CudaEventRecord(void *event, void *stream = nullptr);
void Q4CudaEventRecordCurrentThread(void *event);
bool Q4CudaEventRecordExternalCurrentThread(void *event);
void Q4CudaEventSynchronize(void *event);
bool Q4CudaEventComplete(void *event);
float Q4CudaEventElapsedTime(void *start, void *end);
void Q4CudaStreamWaitEvent(void *stream, void *event);
void Q4CudaCurrentThreadStreamWaitEvent(void *event);

bool Q4CudaGraphBeginCapture();
// Register a stream joined to an existing capture by a cross-device event.
// Its temporary allocations must be retained by the same graph memory pool.
bool Q4CudaGraphJoinCapture();
// Resolve per-device process-lifetime graph sentinels before any stream in a
// multi-GPU capture has begun. Calling cudaMalloc after the first rank starts
// capture invalidates that rank even when the allocation targets another GPU.
bool Q4CudaGraphPrepareCaptureDevice();
bool Q4CudaGraphEndCapture(void **graph);
bool Q4CudaGraphInstantiate(void *graph, void **exec);
// Compose captured children in order, preserving their stream dependencies.
bool Q4CudaGraphCompose(const void *const *children, int count,
                             void **outGraph, void **outExec);
bool Q4CudaTensorParallelGreedyGatherGraphCreate(
        int rootDevice, int ranks,
        const void *const *ids, const void *const *scores,
        void *cudaGather, void *hostGather,
        size_t rankBytes, size_t scoreBase, size_t totalBytes,
        void **exec);
bool Q4CudaGraphLaunch(void *exec);
bool Q4CudaGraphLaunchOnStream(void *exec, void *stream);
void Q4CudaGraphDestroy(void *graph);
// 清掉当前线程粘着的 CUDA 运行时错误（捕获失败后回退到逐算子之前必须调用）
void Q4CudaClearLastError();
void Q4CudaGraphExecDestroy(void *exec);
const char *Q4CudaGraphLastError();
bool Q4CudaGraphIsCapturing();
// Hot-path query for fastq4-managed captures. When CUDA Graph is disabled
// and no capture has been observed on this thread, this avoids a CUDA runtime
// call. External capturers should call the exact query above once first.
bool Q4CudaGraphIsCapturingFast();
// For owned worker streams whose captures always use fastq4's begin/end
// wrappers. Returns the previous mode so callers can restore it on exit.
bool Q4CudaGraphSetManagedCaptureOnly(bool enabled);
bool Q4CudaGraphCaptureInvalidated();
// Register an existing pool allocation used directly by a managed capture.
void Q4CudaGraphRetainPoolBuffers(void *const *buffers, size_t count);
// Give pointer-batched kernels a stable, bounded set of device pointer tables
// while warming/capturing one whole-step graph. Scopes may be nested and must
// be balanced on the same host thread.
void Q4CudaGraphPointerTablesBegin(const void *owner);
void Q4CudaGraphPointerTablesEnd();

// MoE graph markers are emitted only while the per-thread stream is being
// captured. After capture, the optimizer rewires the sequential region into
// shared/routed expert branches and removes every marker node. CUDA does not
// allow node removal from graphs containing allocation/free nodes; in that
// case the optimizer leaves the graph untouched. The caller may retain that
// serial graph or capture again with markers disabled.
static constexpr int FASTQ4_CUDA_GRAPH_MOE_RECAPTURE_WITHOUT_MARKERS = -2;
static constexpr int FASTQ4_CUDA_GRAPH_RECAPTURE_WITHOUT_PARALLEL_MARKERS =
    FASTQ4_CUDA_GRAPH_MOE_RECAPTURE_WITHOUT_MARKERS;
bool Q4CudaGraphSetParallelMarkersEnabled(bool enabled);
void Q4CudaGraphMarkParallelFork(int layer);
void Q4CudaGraphMarkParallelFirstDone(int layer);
void Q4CudaGraphMarkParallelSecondBegin(int layer);
void Q4CudaGraphMarkParallelJoin(int layer);
// Returns the number of parallelized layers, the recapture status above, or
// -1 on an invalid graph/runtime error.
int Q4CudaGraphOptimizeParallelRegions(void *graph);

// Model-neutral aliases. The four markers describe two independent regions:
// fork -> first -> firstDone -> secondBegin -> second -> join. The optimizer
// removes the markers and makes both regions depend on the fork input, while
// the join depends on both region tails. Region ids only need to be unique in
// one captured graph.
// Callers must keep persistent branch buffers disjoint. Within a graph pool,
// temporary reuse and collectives in both branches retain serial dependencies.
// Begin an independent two-branch region in an owned capture pool. The
// negative id is unique in this capture; warmup records branch scratch needs.
// Zero means neither capture nor allocation recording is active.
// Unlike the conservative legacy markers, second-branch temporary allocations
// cannot reuse first-branch scratch until the join. Persistent inputs/outputs
// must still be disjoint; shared library workspaces retain serial dependencies.
int Q4CudaGraphBeginIndependentRegion();
void Q4CudaGraphRecordCollective();
void Q4CudaGraphRecordSharedResource(void *workspace);
// CUDA graph 捕获期间，算子内部仍会从 fastq4 内存池申请并归还临时块。
// 捕获结束后 Graph 会长期保存这些地址，因此需要把已归还、但被 Graph 引用的
// 内存池块保留到 Graph 销毁。Begin/End 之间允许正常复用，以保持逐层 workspace
// 的峰值而不是把整步所有临时张量累加起来。
bool Q4CudaGraphMemoryPoolBegin();
bool Q4CudaGraphMemoryPoolActive();
bool Q4CudaGraphMemoryPoolEnd(std::vector<void*> &reservedPointers);
void Q4CudaGraphMemoryPoolAbort();
void Q4CudaGraphMemoryPoolRelease(const std::vector<void*> &reservedPointers);
// Returns a valid device address only after an allocation failure in a managed
// whole-step capture. Kernels may retain this address while the failed capture
// is completed and discarded, but it must never be launched or freed by Data.
bool Q4CudaGraphGetAllocationFailurePlaceholder(void **ptr);

// 线程级 CUDA 错误标志：showError 报错时置位；graph 捕获路径用于错误熔断。
void Q4CudaClearThreadError();
void Q4CudaSetThreadError();
bool Q4CudaGetThreadError();
void Q4CudaClearGraphError();
bool Q4CudaGetGraphError();

// Best-effort warmup reserve allocation.  Returns the number of blocks added
// and preserves every existing pool entry when a later block cannot be
// allocated.  Capacity failures are reported to the caller without poisoning
// the CUDA thread/graph error flags, so the caller can restore its state and
// fail startup cleanly.
int Q4CudaTryMallocBigBuffers(size_t size, int count);
void Q4CudaMallocBigBuffer(size_t size);
void Q4CudaClearBigBuffer();
// Bounded workspace reuse for models that explicitly opt in between forwards.
void Q4CudaTrimBigBuffer();
void Q4CudaClearBigBufferCurrentDevice();
void Q4CudaClearBigBufferAll();
#ifdef __CUDACC__
cudaError_t Q4CudaCheckedMalloc(void **ret, size_t size, const char *file, int line);
cudaError_t Q4CudaCheckedFree(void *ret);
#endif
enum Q4CudaTryMallocResult {
    FASTQ4_CUDA_TRY_MALLOC_SUCCESS = 0,
    FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE = 1,
    FASTQ4_CUDA_TRY_MALLOC_ERROR = 2,
};
// Optional pooled/direct allocations for acceleration workspaces. A capacity
// failure (including a frozen allocator pool miss) leaves the CUDA thread and
// graph error flags unchanged so the caller can use a safe fallback. Other
// CUDA failures retain the ordinary allocator's error reporting.
Q4CudaTryMallocResult Q4CudaTryMalloc(void **ret, size_t size);
Q4CudaTryMallocResult Q4CudaTryDirectMalloc(void **ret, size_t size);
void *Q4CudaMalloc(size_t size);
void Q4CudaForceFree(void *ret);
// Return a pooled allocation after all work already submitted to stream has
// completed. The allocation is detached from its Data owner immediately but is
// not eligible for pool reuse until the recorded stream event is ready. Returns
// false for non-pooled allocations or while CUDA Graph capture owns the
// ordinary free path.
#ifdef __CUDACC__
bool Q4CudaFreeAfterStream(void *ret, cudaStream_t stream);
#endif
// Convenience wrapper for cudaStreamPerThread.
bool Q4CudaFreeAfterCurrentThreadStream(void *ret);
void Q4CudaFree(void *ret);
void DisableCudaMalloc();
// 由 multicuda 在 NCCL 初始化成功后置位；置位后真实 cudaMalloc 前会先排空在途 NCCL 集合通信，
// 规避 cudaMalloc 与 NCCL 主机 proxy 争用 CUDA 驱动锁导致的跨 rank 死锁。
void Q4CudaSetNcclActive(bool value);
// 控制 NCCL 集合通信是否「发射后立即同步」。默认 true（权重加载/warmup 阶段防死锁），
// warmup 成功结束后由 ModelRuntime 置 false 以恢复稳态解码吞吐。
void Q4CudaSetNcclForceSync(bool value);
bool Q4CudaGetNcclForceSync();
void Q4CudaSetWeightSlabBytes(size_t bytes);
size_t Q4CudaGetWeightSlabBytes();
void *Q4CudaMallocModelWeight(size_t size, const std::string &name);
void *Q4CudaMallocModelWeightGrouped(size_t size, const std::string &name,
    bool transientExpert, bool releasableSource = false);
bool Q4CudaIsWeightSlabPointer(const void *pointer);
void Q4CudaMemPoolStats();
void * Q4CudaDirectMalloc(size_t size);
void Q4CudaDirectFree(void *ret);
void Q4CudaMemset0(void *ret, size_t size);
void Q4CudaMemset0AsyncCurrentThread(void *ret, size_t size);

// Borrow a per-device temporary CUDA buffer for short-lived intermediate data.
// Reuses an existing FlashInfer float workspace when it fits. Otherwise eager
// calls share a growable buffer. Graph callers pass outOwn so warmup can reserve
// pool storage and registered capture can pin it for the lifetime of the graph.
// Pass the returned ownership flag to Release after the last use on the stream.
void *Q4BorrowCudaTempBuffer(size_t needBytes, size_t *outBytes, bool *outOwn);
void Q4ReleaseCudaTempBuffer(void *ptr, bool own);

// 借用 FlashInfer 的 d_float_workspace 作为临时 scratch（例如 INT4 反量化为 FP16 的临时缓冲）。
// 语义：
//   - 当前 device 的 workspace 指针 + 字节大小通过出参返回；
//   - 仅在两次 attention 调用之间使用是安全的，因为下一次 attention 会重新 plan 并覆盖里面的 tmp_v/tmp_s；
//   - 调用方需自行保证调用本身是串行的（同一个 stream），且不要在 attention kernel 还在跑时使用；
//   - 如果 workspace 还没有创建，会按默认大小（FT_FLOAT_WORKSPACE_SIZE 或 256MB）惰性分配。
// 注意：返回的指针只是借用，不需要 free。
void *Q4CudaGetFlashInferFloatWorkspace(size_t *outSize);
// Return an existing arena without allocating one.
void *Q4CudaTryGetFlashInferFloatWorkspace(size_t *outSize);

// 借/还 dequant 用的临时 scratch buffer。
// Q4BorrowDequantScratch:
//   - needBytes: 期望大小（字节）；如果为 0，按 workspace 大小返回。
//   - outBytes:  实际可用字节数（>= 1，可能小于 needBytes，表示需要分块）。
//   - outOwn:    将此标记传给配对的 Release；整图捕获可以使用图内存池。
void *Q4BorrowDequantScratch(size_t needBytes, size_t *outBytes, bool *outOwn);
// 与 Borrow 配对。
void Q4ReleaseDequantScratch(void *ptr, bool own);

void Q4CudaCopyFromHostToDevice(void *dst, void *src, size_t size);
bool Q4CudaUploadHostSnapshot(void *dst, const void *src, size_t size);
void Q4CudaCopyFromPinnedHostToDevice(void *dst, void *src, size_t size);
void Q4CudaCopyFromHostToDeviceAsync(void *dst, void *src, size_t size, void *stream);
void Q4CudaCopyFromPinnedHostToDeviceAsync(void *dst, void *src, size_t size, void *stream);
void Q4CudaCopyFromDeviceToHost(void *dst, void *src, size_t size);
bool Q4CudaCopyFromDeviceToPinnedHostAsync(
    void *dst, const void *src, size_t size, void *stream);
bool Q4CudaCopyFromDeviceToHostAsyncCurrentThread(
    void *dst, const void *src, size_t size);
bool Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
    void *dst, const void *src, size_t size);
void Q4CudaCopyFromDeviceToDevice(void *dst, void *src, size_t size);
bool Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
    void *dst, const void *src, size_t size);
bool Q4CudaMemcpy2DDeviceToDeviceAsyncCurrentThread(
    void *dst, size_t dstPitch, const void *src, size_t srcPitch,
    size_t widthBytes, size_t height);
// Explicit-stream variant; the caller owns source/destination lifetime and dependencies.
bool Q4CudaBatchCopyFromDeviceToDeviceAsync(
    void *const *dsts, const void *const *srcs,
    const size_t *sizes, int count, void *stream);
// Background DMA-first variant: uses hardware Copy Engine cudaMemcpyAsync for
// coarse non-overlapping segments (0 SM usage) and falls back to the batch copy
// kernel on the caller's stream for fragmented spans.
bool Q4CudaBatchCopyFromDeviceToDeviceDmaAsync(
    void *const *dsts, const void *const *srcs,
    const size_t *sizes, int count, void *stream);
bool Q4CudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
    void *const *dsts, const void *const *srcs, const size_t *sizes, int count);
bool Q4CudaBatchCopy2DAsync(
    void *const *dsts, const void *const *srcs, const size_t *dstPitch,
    const size_t *srcPitch, const size_t *widths, const size_t *heights, int count, void *stream);
bool Q4CudaBatchCopy2DAsyncCurrentThread(
    void *const *dsts, const void *const *srcs, const size_t *dstPitch,
    const size_t *srcPitch, const size_t *widths, const size_t *heights, int count);

// Gather vocabulary shards on the destination device, widening BF16 bits directly into FP32.
struct Q4CudaLogitShard { const uint16_t *src; int offset, columns; };
struct Q4CudaLogitRows { float *dst; int first, rows; };
bool Q4CudaGatherBf16Logits(const Q4CudaLogitShard *shards, int shardCount,
                                const Q4CudaLogitRows *requests, int count, int vocab);
bool Q4CudaGatherBf16LogitsRaw(const Q4CudaLogitShard *shards, int shardCount,
                                   const Q4CudaLogitRows *requests, int count, int vocab);
bool Q4CudaExpandStridedBf16RowsToFp32(float *logits, int rows, int vocab);

// Packed BF16 starts at the beginning of each disjoint FP32 destination slice.
struct Q4CudaPackedBf16Slice { float *base; int columns, rows; };
bool Q4CudaExpandPackedBf16Slices(const Q4CudaPackedBf16Slice *slices,
                                       int count, int rowStride);

void *Q4CudaHostMalloc(size_t size);
void *Q4CudaTryHostMalloc(size_t size);
void Q4CudaHostFree(void *ptr);
void Q4CudaHostFreeSafe(void *ptr);
bool Q4CudaHostRegister(void *ptr, size_t size);
void Q4CudaHostUnregister(void *ptr);

// 将 host 端数据拷到 GPU 临时缓冲区，按数据类型加到 dst（GPU）上，len 为元素个数
void Q4CudaAddHostToDevice(void *dst, void *hostSrc, int len, q4core::DataType dataType);
void Q4CudaMemcpyBetweenDevices(int dstId, void *dst, int srcId, void *src, size_t size);
// Synchronous handoff when both endpoints are exclusively owned or already
// ordered with the caller's stream on srcId or dstId.
void Q4CudaCopyOrderedPeer(int dstId, void *dst, int srcId, void *src, size_t size);
bool Q4CudaMemcpyPeerAsyncCurrentThread(
    int dstId, void *dst, int srcId, const void *src, size_t size);
// The caller orders the source and owns the destination's per-thread stream.
// Pitches and width are in bytes. A false result lets the caller stage the copy.
bool Q4CudaCopyPeerRowsAsync(int dstId, void *dst, size_t dstPitch,
                                  int srcId, const void *src, size_t srcPitch,
                                  size_t width, size_t rows);
void Q4CudaBeginPeerCopyCurrentThread();
bool Q4CudaMemcpyPeerAsyncPeerStream(
    int dstId, void *dst, int srcId, const void *src, size_t size);
void Q4CudaEndPeerCopyCurrentThread();
void Q4CudaWaitPeerCopyCurrentThread();

void Q4CudaMemcpy2DDeviceToDeviceAuto(void * 	dst, size_t 	dpitch, const void * 	src,
    size_t 	spitch, size_t 	width, size_t 	height, int dstDeviceId, int srcDeviceId);

void Q4CudaMemcpy2DDeviceToDevice(void * 	dst, size_t 	dpitch, const void * 	src,
                                       size_t 	spitch, size_t 	width, size_t 	height);
void Q4CudaMemcpy2DHostToDevice(void *dst, size_t dpitch,
                                    const void *src, size_t spitch,
                                    size_t width, size_t height);
void Q4CudaMemcpy2DDeviceToHost(void *dst, size_t dpitch,
                                    const void *src, size_t spitch,
                                    size_t width, size_t height);
void Q4CudaMemcpy2DDeviceToDeviceBatch(void ** 	dsts, size_t *	dpitchs, void ** 	srcs,
                                       size_t *	spitchs, size_t *widths, size_t *	heights,
                                       int batch);

void Q4CudaSetDevice(int gpu_id);
// Release only idle transient CUDA buffers; graph-pinned and busy buffers stay alive.
// Returns the aligned bytes reclaimed from idle, unpinned blocks.
size_t Q4CudaReleaseIdleCachedBuffers(int device = -1);
int Q4CudaGetDevice();
int Q4CudaRuntimeArch();
int GetPointerDeviceId(void *ptr);
bool Q4CudaValidatePointerRange(const void *ptr, size_t bytes,
                                     int expectedDevice);
int Q4CudaGetDeviceCount();
// Host NUMA node nearest this GPU, or -1 when PCI locality is unavailable.
int Q4CudaGetHostNumaNode(int device);
}

#ifdef __CUDACC__
/* CUDA kernel declarations (shared by linear/ggml/attention .cu files) */
extern __global__ void Q4CudaFloat2HalfKernel(float* a, half *b, int len);
extern __global__ void Q4CudaHalf2FloatKernel(half* a, float *b, int len);
extern __global__ void Q4AddToKernel(half* a, half *b, half alpha, int len);
extern __global__ void Q4CudaBF162FloatKernel(uint16_t* a, float *b, int len);
extern __global__ void Q4CudaBiasKernel(float *a, float *bias, int k);
extern __global__ void Q4CudaBiasKernel(half *a, half *bias, int k);
extern __global__ void Q4CudaFloat2Bf16Kernel(float* a, __nv_bfloat16* b, int len);
extern __global__ void Q4CudaBF162HalfKernel(uint16_t* a, half *b, int len);
extern __global__ void Q4CudaHalf2BF16Kernel(half* a, __nv_bfloat16 *b, int len);
extern __global__ void Q4CudaBiasKernel(__nv_bfloat16* a, __nv_bfloat16* bias, int k);

#ifndef FASTQ4_CUDA_NO_MALLOC_CHECK_MACRO
#define cudaMalloc(ptr, size) Q4CudaCheckedMalloc((void **)(ptr), (size), __FILE__, __LINE__)
#define cudaFree(ptr) Q4CudaCheckedFree((void *)(ptr))
#endif
#endif

// Device alias for mapped pinned storage, or nullptr when unavailable.
void *Q4CudaHostDevicePointer(void *pointer);
