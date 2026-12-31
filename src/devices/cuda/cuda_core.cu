#include "core/environment.h"
#include "devices/cuda/linear_policy.cuh"
#include "core/pages.h"
#include "core/operators.h"
#include "../../../app/memory.h"
#ifndef USE_ROCM
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-fusion-kernels.h"
#endif
#define FASTQ4_CUDA_NO_MALLOC_CHECK_MACRO
#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/sampling_api.cuh"
#include "devices/cuda/cuda-device-scope.h"
#include "devices/cuda/cuda-token-constraint.h"
#include "devices/cuda/cuda-v41-gguf.h"
#include "devices/cuda/cuda-graph-workspace.h"
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
#include "moe/moe-gguf-reduce.cuh"
#endif
#include "devices/cuda/cuda-event.h"
#include "devices/cuda/cuda-gdn.h"
#include "cuda-rope.cuh"
#include "cuda-activation.cuh"
#include "cuda-select-expert.cuh"
#include "bfloat16-silu.cuh"
#include "utils/bfloat16_silu.h"
#include "cuda-gdn-step.cuh"
#include "linear/gdn-batched-recurrence.cuh"
#include "devices/cuda/prefill-workspace.h"
#include "models/qwen4_prefill_capture.h"
#include "cuda-mtp.cuh"
#include <optional>
#ifndef USE_ROCM
#include <cooperative_groups.h>
#include "cuda-ordered-reduce.cuh"
#include "cuda-router-topk.cuh"
#include "devices/cuda/cuda-launch.cuh"
#include "devices/cuda/cuda-pdl.cuh"
#include "rmsnorm-decode.cuh"
#include "cuda-norm.cuh"
#endif
#include "core/runtime.h"
#include "utils/decode_graph.h"
#include "utils/dflash_sampling.h"
#include "utils/utils.h"

#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
#include <cuda_fp8.h>
#include "attention/fp4-kv.cuh"
#include "attention/packed-page-table.cuh"
#include <math_constants.h>

const float *Q4CudaBFloat16SiluTable() {
    const int device = Q4CudaGetDevice();
    static thread_local std::map<int, const float *> local;
    auto found = local.find(device);
    if (found != local.end()) return found->second;
    static std::mutex mutex;
    static std::map<int, const float *> tables;
    std::lock_guard<std::mutex> guard(mutex);
    auto shared = tables.find(device);
    if (shared != tables.end()) return local.emplace(device, shared->second).first->second;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return nullptr;
    const auto &host = q4core::GetBFloat16SiluLookup();
    float *table = nullptr;
    if (cudaMalloc(&table, sizeof(host)) != cudaSuccess) return nullptr;
    if (cudaMemcpyAsync(table, host.data(), sizeof(host), cudaMemcpyHostToDevice,
                        cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaFree(table);
        return nullptr;
    }
    // Graphs retain this address; immutable tables live for the CUDA context.
    tables.emplace(device, table);
    local.emplace(device, table);
    return table;
}

extern "C" bool Q4NcclGraphPeerCopy(int dstDevice, void *dst,
                                          int srcDevice, const void *src,
                                          size_t bytes);

#include "devices/cuda/dflash-graph.h"
#include "qwen4-layout.cuh"
#if defined(__linux__) || defined(__APPLE__)
#include <execinfo.h>
#endif

// 线程级 CUDA 错误标志：showError 报错时置位。CUDA graph 捕获路径在捕获体前清零、
// 捕获体后检查，任何算子报错都能被感知并中止捕获，避免带着坏状态继续运行。
static thread_local bool q4CudaThreadErrorFlag = false;
// Whole-step capture spans the scheduler thread plus one persistent worker per
// GPU.  A thread-local flag alone loses failures raised by worker-side cuBLAS,
// NCCL, or custom kernels, so retain a capture-epoch aggregate as well.
static std::atomic<bool> q4CudaGraphErrorFlag(false);

namespace {
    // A pool miss must not unwind one tensor-parallel rank while its peers are
    // still recording NCCL collectives. CUDA capture records kernel arguments
    // without executing them, so a small, process-lifetime address can carry the
    // failed rank to the common post-body abort barrier. Managed whole-step
    // callers check the graph error flag before instantiation, guaranteeing
    // that a graph containing this address is never launched.
    static std::mutex q4CudaGraphAllocationFailurePlaceholderMutex;
    static std::map<int, void*>
        q4CudaGraphAllocationFailurePlaceholders;

    static cudaError_t Q4CudaGraphPrepareAllocationFailurePlaceholder() {
        int device = -1;
        cudaError_t state = cudaGetDevice(&device);
        if (state != cudaSuccess) {
            return state;
        }
        std::lock_guard<std::mutex> guard(
            q4CudaGraphAllocationFailurePlaceholderMutex);
        if (q4CudaGraphAllocationFailurePlaceholders.find(device) !=
                q4CudaGraphAllocationFailurePlaceholders.end()) {
            return cudaSuccess;
        }
        // Keep one tiny process-lifetime allocation per device. It is resolved
        // before stream capture and intentionally stays outside fastq4's
        // reusable pool, so a failed Data owner can mark it borrowed without
        // affecting allocator ownership. This also works on the ROCm build,
        // where runtime symbol-address lookup is unavailable.
        void *ptr = nullptr;
        state = Q4CudaCheckedMalloc(&ptr, 256, __FILE__, __LINE__);
        if (state == cudaSuccess && ptr != nullptr) {
            q4CudaGraphAllocationFailurePlaceholders[device] = ptr;
        }
        return state;
    }
}

void Q4CudaClearThreadError() {
    q4CudaThreadErrorFlag = false;
}

void Q4CudaSetThreadError() {
    q4CudaThreadErrorFlag = true;
    q4CudaGraphErrorFlag.store(true, std::memory_order_release);
}

bool Q4CudaGetThreadError() {
    return q4CudaThreadErrorFlag;
}

void Q4CudaClearGraphError() {
    q4CudaGraphErrorFlag.store(false, std::memory_order_release);
}

bool Q4CudaGetGraphError() {
    return q4CudaGraphErrorFlag.load(std::memory_order_acquire);
}

void showError(cudaError_t result, char const* const message, const char* const file,
           int const line) {
    if (cudaSuccess != result) {
        q4CudaThreadErrorFlag = true;
        q4CudaGraphErrorFlag.store(true, std::memory_order_release);
        fprintf(stderr, "%s\n  CUDA error = %d, %s at %s:%d\n  '%s'\n",
            message, result, cudaGetErrorName(result), file, line, cudaGetErrorString(result));
        fflush(stderr);
        // A device illegal address invalidates the context. Do not let peer
        // ranks keep submitting work or bury the first error under retries.
        if (result == cudaErrorIllegalAddress) {
            std::_Exit(EXIT_FAILURE);
        }
    }
}

static std::atomic<bool> q4CudaMallocDisabled(false);
static std::atomic<int> q4CudaMallocRejectLogCount(0);
static std::mutex q4CudaMallocCheckMutex;

// A graph keeps raw kernel arguments after host-side Data temporaries have been
// destroyed. Track pool pointers returned by streams participating in the
// whole-step capture. External allocator threads must not reuse those pointers
// while capture finalization is deciding which idle blocks the graph owns.
enum Q4CudaGraphPoolPhase {
    FASTQ4_CUDA_GRAPH_POOL_IDLE = 0,
    FASTQ4_CUDA_GRAPH_POOL_CAPTURING = 1,
    FASTQ4_CUDA_GRAPH_POOL_FINALIZING = 2,
};

struct Q4CudaGraphCaptureIdentity {
    int device = -1;
    unsigned long long id = 0;
    bool valid = false;
};

static std::mutex q4CudaGraphPoolMutex;
static std::atomic<int> q4CudaGraphPoolPhase(
    FASTQ4_CUDA_GRAPH_POOL_IDLE);
static std::set<void*> q4CudaGraphPoolTouchedDuringCapture;
static std::set<std::pair<int, unsigned long long>>
    q4CudaGraphPoolCaptureIds;

// Serial capture can reuse a temporary across branches. Such a region must
// retain its serial edge when markers are removed; pinning the allocation
// until graph destruction alone does not make concurrent reuse safe.
struct Q4CudaGraphParallelResources {
    bool second = false, serial = false, collective = false, cublas = false, isolateTemporaries = false;
    std::set<void*> firstPointers;
};
static std::map<std::pair<int, unsigned long long>,
    std::map<int, Q4CudaGraphParallelResources>> q4CudaGraphParallelResources;

static void Q4CudaGraphRecordPoolResourceLocked(
        void *ptr, const Q4CudaGraphCaptureIdentity &identity) {
    auto it = q4CudaGraphParallelResources.find({identity.device, identity.id});
    if (it == q4CudaGraphParallelResources.end()) return;
    for (auto &entry : it->second) {
        auto &region = entry.second;
        if (!region.second) region.firstPointers.insert(ptr);
        else if (region.firstPointers.count(ptr)) region.serial = true;
    }
}

static Q4CudaGraphCaptureIdentity
Q4CudaGraphCurrentCaptureIdentity() {
    Q4CudaGraphCaptureIdentity identity;
    if (q4CudaGraphPoolPhase.load(std::memory_order_acquire) !=
            FASTQ4_CUDA_GRAPH_POOL_CAPTURING) {
        return identity;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long captureId = 0;
    cudaError_t state = cudaStreamGetCaptureInfo(
        cudaStreamPerThread, &status, &captureId);
    if (state != cudaSuccess) {
        cudaGetLastError();
        Q4CudaSetThreadError();
        return identity;
    }
    if (status == cudaStreamCaptureStatusNone ||
        status == cudaStreamCaptureStatusInvalidated ||
        cudaGetDevice(&identity.device) != cudaSuccess) {
        return identity;
    }
    identity.id = captureId;
    identity.valid = true;
    return identity;
}

static void Q4CudaGraphRegisterCurrentCapture() {
    Q4CudaGraphCaptureIdentity identity =
        Q4CudaGraphCurrentCaptureIdentity();
    if (!identity.valid) {
        Q4CudaSetThreadError();
        return;
    }
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    if (q4CudaGraphPoolPhase.load(std::memory_order_relaxed) ==
            FASTQ4_CUDA_GRAPH_POOL_CAPTURING) {
        q4CudaGraphPoolCaptureIds.insert(
            std::make_pair(identity.device, identity.id));
    }
}

static bool Q4CudaGraphCaptureIdentityRegisteredLocked(
        const Q4CudaGraphCaptureIdentity &identity) {
    return identity.valid &&
        q4CudaGraphPoolCaptureIds.find(
            std::make_pair(identity.device, identity.id)) !=
        q4CudaGraphPoolCaptureIds.end();
}

bool Q4CudaGraphPoolTracksCurrentCapture() {
    const auto identity = Q4CudaGraphCurrentCaptureIdentity();
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    return Q4CudaGraphCaptureIdentityRegisteredLocked(identity);
}

// Called while the owning device-pool lock is held. All pool transitions use
// the same pool -> graph lock order, so finalization cannot race an allocation
// or free of the pointer being classified.
static thread_local bool q4CudaGraphPreparation = false;
bool Q4CudaGraphPreparationActive() { return q4CudaGraphPreparation; }
bool Q4CudaSetGraphPreparation(bool active) {
    const bool previous = q4CudaGraphPreparation;
    q4CudaGraphPreparation = active;
    return previous;
}
static thread_local bool q4CudaGraphWorkspaceReserving = false;
static thread_local const void *q4CudaGraphScratchGroup = nullptr;
const void *Q4CudaSetGraphScratchGroup(const void *group) {
    const void *previous = q4CudaGraphScratchGroup;
    q4CudaGraphScratchGroup = group;
    return previous;
}
static bool Q4CudaGraphPoolPointerReusableLocked(
        void *ptr, const Q4CudaGraphCaptureIdentity &identity) {
    int phase = q4CudaGraphPoolPhase.load(std::memory_order_acquire);
    if (phase == FASTQ4_CUDA_GRAPH_POOL_IDLE) {
        return true;
    }
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    const auto regions = q4CudaGraphParallelResources.find({identity.device, identity.id});
    if (regions != q4CudaGraphParallelResources.end()) {
        for (const auto &entry : regions->second) {
            const auto &region = entry.second;
            if (region.isolateTemporaries && region.second && region.firstPointers.count(ptr))
                return false;
        }
    }
    if (q4CudaGraphPoolTouchedDuringCapture.find(ptr) ==
            q4CudaGraphPoolTouchedDuringCapture.end()) {
        return true;
    }
    return q4CudaGraphPoolPhase.load(std::memory_order_relaxed) ==
               FASTQ4_CUDA_GRAPH_POOL_CAPTURING &&
           (q4CudaGraphWorkspaceReserving ||
            Q4CudaGraphCaptureIdentityRegisteredLocked(identity));
}

static bool Q4CudaGraphPoolPointerProtectedLocked(void *ptr) {
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    return q4CudaGraphPoolPhase.load(std::memory_order_relaxed) !=
               FASTQ4_CUDA_GRAPH_POOL_IDLE &&
           q4CudaGraphPoolTouchedDuringCapture.find(ptr) !=
               q4CudaGraphPoolTouchedDuringCapture.end();
}

static bool Q4CudaGraphPoolBeforeFreeLocked(
        void *ptr, const Q4CudaGraphCaptureIdentity &identity) {
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    if (q4CudaGraphPoolPhase.load(std::memory_order_relaxed) ==
            FASTQ4_CUDA_GRAPH_POOL_CAPTURING &&
        Q4CudaGraphCaptureIdentityRegisteredLocked(identity)) {
        q4CudaGraphPoolTouchedDuringCapture.insert(ptr);
        Q4CudaGraphRecordPoolResourceLocked(ptr, identity);
    }
    return true;
}

static void Q4CudaGraphPoolAfterAllocLocked(
        void *ptr, const Q4CudaGraphCaptureIdentity &identity) {
    if (q4CudaGraphPoolPhase.load(std::memory_order_acquire) !=
            FASTQ4_CUDA_GRAPH_POOL_CAPTURING) {
        return;
    }
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    if (q4CudaGraphPoolPhase.load(std::memory_order_relaxed) ==
            FASTQ4_CUDA_GRAPH_POOL_CAPTURING &&
        Q4CudaGraphCaptureIdentityRegisteredLocked(identity)) {
        q4CudaGraphPoolTouchedDuringCapture.insert(ptr);
        Q4CudaGraphRecordPoolResourceLocked(ptr, identity);
    }
}

void Q4CudaGraphRetainPoolBuffers(void *const *buffers, size_t count) {
    if (q4CudaGraphPoolPhase.load(std::memory_order_acquire) != FASTQ4_CUDA_GRAPH_POOL_CAPTURING) return;
    const auto identity = Q4CudaGraphCurrentCaptureIdentity();
    if (!identity.valid) return;
    for (size_t i = 0; i < count; ++i)
        if (buffers[i]) Q4CudaGraphPoolAfterAllocLocked(buffers[i], identity);
}

// All ranks keep collective ordering even when buffers happen to be disjoint:
// custom collectives also share counters and NCCL has communicator ordering.
void Q4CudaGraphRecordCollective() {
    const auto identity = Q4CudaGraphCurrentCaptureIdentity();
    if (!identity.valid) return;
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    auto it = q4CudaGraphParallelResources.find({identity.device, identity.id});
    if (it == q4CudaGraphParallelResources.end()) return;
    for (auto &entry : it->second) {
        auto &region = entry.second;
        if (!region.second) region.collective = true;
        else if (region.collective) region.serial = true;
    }
}

static void Q4CudaGraphMarkParallelCublas() {
    if (q4CudaGraphPoolPhase.load(std::memory_order_acquire) != FASTQ4_CUDA_GRAPH_POOL_CAPTURING) return;
    const auto identity = Q4CudaGraphCurrentCaptureIdentity();
    if (!identity.valid) return;
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    auto it = q4CudaGraphParallelResources.find({identity.device, identity.id});
    if (it == q4CudaGraphParallelResources.end()) return;
    for (auto &entry : it->second) {
        auto &region = entry.second;
        if (!region.second) region.cublas = true;
        else if (region.cublas) region.serial = true;
    }
}

static int Q4CudaRecordedParallelRegion();
static void Q4CudaRecordParallelStage(int region, int stage);

// If warmup underestimates a branch's scratch, retain a correct serial graph
// instead of requiring another allocation inside capture.
static bool Q4CudaGraphRelaxParallelScratch(const Q4CudaGraphCaptureIdentity &identity) {
    if (!identity.valid) return false;
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    const auto found = q4CudaGraphParallelResources.find({identity.device, identity.id});
    if (found == q4CudaGraphParallelResources.end()) return false;
    bool changed = false;
    for (auto &entry : found->second) {
        auto &region = entry.second;
        if (region.second && region.isolateTemporaries) {
            region.serial = true; region.isolateTemporaries = false; changed = true;
        }
    }
    return changed;
}

static bool Q4CudaGraphParallelStage(int region, int stage) {
    const auto identity = Q4CudaGraphCurrentCaptureIdentity();
    if (!identity.valid) return false;
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    auto &regions = q4CudaGraphParallelResources[{identity.device, identity.id}];
    if (stage == 0) {
        regions[region] = {};
        if (region >= 0) {
            regions[region].isolateTemporaries = true;
        }
    }
    else if (stage == 1) regions[region].second = true;
    else {
        const bool serial = regions[region].serial;
        regions.erase(region);
        if (regions.empty()) q4CudaGraphParallelResources.erase({identity.device, identity.id});
        return serial;
    }
    return false;
}

bool Q4CudaV41MoeGraphReady(const q4core::Data *key, int rows, int topk,
        const q4core::Data *prequantizedInput) {
#ifndef USE_ROCM
    if (!key || rows <= 0 || topk <= 0) return false;
    return Q4CudaV41GGUFGraphReady(key, rows, topk) ||
        Q4CudaExl3MoeGraphReady(key, rows, topk) ||
        (topk <= 16 && Q4CudaV41MarlinGraphReady(key, rows, prequantizedInput));
#else
    return false;
#endif
}

// 张量并行下 NCCL 集合通信异步发射在 cudaStreamPerThread 上且不立即同步。此时执行真实 cudaMalloc
// 会持有 CUDA 驱动分配锁并隐式同步设备，与 NCCL 主机 proxy 线程争用驱动锁，形成跨 rank 死锁。
// 该标志由 multicuda 在 NCCL 初始化成功后置位；置位后真实 cudaMalloc 前会先排空在途集合通信，
// 使分配发生在任何在途 NCCL 之外。仅在冷池真实分配时触发，热池命中无影响。
std::atomic<bool> q4CudaNcclActive(false);
void Q4CudaSetNcclActive(bool value) {
    q4CudaNcclActive.store(value, std::memory_order_relaxed);
}

// 是否要求 NCCL 集合通信「发射后立即同步」。默认 true（安全）：权重加载与 warmup 阶段几乎每次都会
// 发生真实 cudaMalloc，与在途集合通信争用 CUDA 驱动锁会导致跨 rank 死锁，故全程同步发射。
// warmup 成功结束后由 ModelRuntime 置为 false：此时内存池已热、稳态前向基本不再有真实 cudaMalloc，
// 异步发射安全且能恢复通信/计算重叠带来的吞吐。malloc 护栏继续作为稳态兜底。
std::atomic<bool> q4CudaNcclForceSync(true);
void Q4CudaSetNcclForceSync(bool value) {
    q4CudaNcclForceSync.store(value, std::memory_order_relaxed);
}
bool Q4CudaGetNcclForceSync() {
    return q4CudaNcclForceSync.load(std::memory_order_relaxed);
}

static void Q4CudaPrintMallocStack(size_t size, const char *file, int line, bool rejected) {
    std::lock_guard<std::mutex> lock(q4CudaMallocCheckMutex);
    fprintf(stderr,
            "[FASTQ4_CUDA_MEM_CHECK] cudaMalloc %s size=%zu bytes (%.2f MB) at %s:%d\n",
            rejected ? "rejected" : "called",
            size,
            (double)size / (1024.0 * 1024.0),
            file == nullptr ? "<unknown>" : file,
            line);
#if defined(__linux__) || defined(__APPLE__)
    const int maxFrames = 64;
    void *frames[maxFrames];
    int numFrames = backtrace(frames, maxFrames);
    char **symbols = backtrace_symbols(frames, numFrames);
    if (symbols != nullptr) {
        int skip = 2;
        int end = std::min(numFrames, skip + 32);
        for (int i = skip; i < end; i++) {
            fprintf(stderr, "  #%d %s\n", i - skip, symbols[i]);
        }
        free(symbols);
    }
#else
    fprintf(stderr, "  call stack is not available on this platform.\n");
#endif
    fflush(stderr);
}

// Reservations back both direct allocations and ordinary cached blocks. Only
// physical releases come here; pool busy/graph pins/event handling stays intact.
cudaError_t Q4CudaCheckedFree(void *pointer) {
    if (!q4core::IsCudaReservationPointer(pointer)) return cudaFree(pointer);
    cudaPointerAttributes attr{};
    cudaError_t state = cudaPointerGetAttributes(&attr, pointer);
    if (state != cudaSuccess) return state;
    int original = 0;
    cudaGetDevice(&original);
    state = cudaSetDevice(attr.device);
    if (state == cudaSuccess) state = cudaDeviceSynchronize();
    if (state == cudaSuccess) q4core::TryFreeCudaReservation(pointer);
    cudaError_t restored = cudaSetDevice(original);
    return state == cudaSuccess ? restored : state;
}

// Pool internals already hold their device lock and perform their own recovery.
static cudaError_t Q4CudaCheckedMallocRaw(void **ret, size_t size, const char *file, int line) {
    if (fastq4::memory::strict()) fastq4::memory::denied("Q4CudaCheckedMallocRaw", size);
    if (ret == nullptr) return cudaErrorInvalidValue;
    *ret = nullptr;
    if (size == 0) return cudaSuccess;
    int device = -1;
    cudaError_t deviceState = cudaGetDevice(&device);
    if (deviceState != cudaSuccess) return deviceState;
    if (Q4CudaGraphIsCapturingFast()) return cudaErrorStreamCaptureUnsupported;
    if (q4core::TryAllocateCudaReservation(device, size, ret))
        return *ret ? cudaSuccess : cudaErrorMemoryAllocation;
    bool rejected = q4CudaMallocDisabled.load(std::memory_order_relaxed);
    int rejectLogIndex = rejected ?
        q4CudaMallocRejectLogCount.fetch_add(1, std::memory_order_relaxed) : -1;
    // A rejected post-startup allocation is always actionable.  Print the first
    // few call stacks even when the verbose startup allocation audit is off, so
    // a frozen server can identify the missing warmup path without flooding the
    // log after the first failure cascades through concurrent requests.
    if (q4core::GetBackendOptions().cudaMemCheck ||
        (rejected && rejectLogIndex < 4)) {
        Q4CudaPrintMallocStack(size, file, line, rejected);
    }
    // The serving frontend arms this freeze only when
    // FASTQ4_CUDA_MEM_CHECK is enabled.
    if (rejected) {
        if (ret != nullptr) {
            *ret = nullptr;
        }
        return cudaErrorMemoryAllocation;
    }
    if (q4CudaNcclActive.load(std::memory_order_relaxed)) {
        // 真实 cudaMalloc 前排空在途 NCCL 集合通信，避免与 cudaMalloc 争用 CUDA 驱动锁导致跨 rank 死锁。
        cudaError_t syncState = cudaDeviceSynchronize();
        if (syncState != cudaSuccess) {
            return syncState;
        }
    }
    return cudaMalloc(ret, size);
}

void DisableCudaMalloc() {
    if (!q4core::GetBackendOptions().cudaMemCheck) {
        return;
    }
    bool wasDisabled = q4CudaMallocDisabled.exchange(
        true, std::memory_order_acq_rel);
    if (!wasDisabled) {
        fprintf(stderr,
                "[fastq4] CUDA allocation frozen; future pool misses will be rejected.\n");
        fflush(stderr);
    }
}

/*
size_t totalMalloc = 0;
std::map <void*, size_t> mallocMap;
std::map <size_t, int> mallocCnt;

template <typename T>
cudaError_t CCMalloc(T **ret, size_t size) {
printf("malloc %f m\n", (double)size / 1e6);
totalMalloc += size;
printf("total malloc %f m\n", (double)totalMalloc / 1e6);
    cudaError_t sta = cudaMalloc(ret, size);
mallocMap[ret[0]] = size;
mallocCnt[size]++;
    return sta;
}

template <typename T>
cudaError_t CCFree(T *ret) {
printf("free %f m\n", (double)mallocMap[ret] / 1e6);
totalMalloc -= mallocMap[ret];
mallocCnt[mallocMap[ret]]--;
printf("total malloc %f m\n", (double)totalMalloc / 1e6);
for (auto &it : mallocCnt) {
    if (it.second > 0) printf("(%f: %d) ", (double)it.first / 1e6, it.second);
}
printf("\n");
    cudaError_t sta = cudaFree(ret);
    return sta;
}
*/

// CUDA Graph capture cannot rely on cuBLAS lazily allocating its default
// workspace. Keep one process-lifetime workspace next to each process-lifetime
// handle when graphs are enabled. The size is configurable for memory-tight
// deployments, while 32 MiB covers the default workspace used by recent
// architectures (including Blackwell).
struct Q4CublasState {
    std::mutex mutex;
    cublasHandle_t handle = nullptr;
    void *workspace = nullptr;
};
// Precision modes use distinct handles/workspaces; never mutate a handle
// another operator or graph family may be using.
static std::map<std::pair<int, bool>, std::unique_ptr<Q4CublasState>> s_q4CublasHandleMap;
static std::mutex s_q4CublasHandleMapMutex;
static void PrepareQ4CublasGraphWorkspace(Q4CublasState *state, int id) {
    if (state->workspace || !q4core::GetBackendOptions().cudaGraph) return;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return;
    // Graphs can be enabled after an eager warmup created this handle.
    // Bind before capture so cuBLAS emits no allocation nodes in child graphs.
    static const size_t graphWorkspaceBytes = []() {
        const char *env = ::q4core::Environment("FASTQ4_CUBLAS_GRAPH_WORKSPACE_MB");
        int workspaceMb = env == nullptr || env[0] == '\0' ?
            32 : std::max(0, std::min(256, std::atoi(env)));
        return (size_t)workspaceMb * 1024 * 1024;
    }();
    if (graphWorkspaceBytes == 0) return;
    void *workspace = Q4CudaDirectMalloc(graphWorkspaceBytes);
    if (workspace == nullptr) return;
    const auto stat = cublasSetWorkspace(state->handle, workspace, graphWorkspaceBytes);
    if (stat == CUBLAS_STATUS_SUCCESS) {
        state->workspace = workspace;
    } else {
        Q4CudaDirectFree(workspace);
        std::fprintf(stderr,
            "Warning: failed to configure the CUDA Graph cuBLAS workspace on device %d "
            "(state %d); graph callers will use their eager fallback.\n", id, stat);
        std::fflush(stderr);
    }
}

// Keep graph branches ordered when they write the same external workspace.
void Q4CudaGraphRecordSharedResource(void *resource) {
    if (!resource) return;
    const auto identity = Q4CudaGraphCurrentCaptureIdentity();
    if (!identity.valid) return;
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    Q4CudaGraphRecordPoolResourceLocked(resource, identity);
}

static cublasHandle_t GetQ4CublasHandle(bool fp32Reduction) {
    int id = -1;
    cudaGetDevice(&id);
    Q4CublasState *state;
    {
        // Only protect the registry here. CUDA initialization/allocation may
        // wait for this rank's pending NCCL work; holding a cross-device lock
        // would prevent another rank from reaching the matching collective.
        std::lock_guard<std::mutex> guard(s_q4CublasHandleMapMutex);
        auto &entry = s_q4CublasHandleMap[{id, fp32Reduction}];
        if (!entry) entry = std::make_unique<Q4CublasState>();
        state = entry.get();
    }
    std::lock_guard<std::mutex> guard(state->mutex);
    Q4CudaGraphRecordSharedResource(state);
    if (state->handle != nullptr) {
        PrepareQ4CublasGraphWorkspace(state, id);
        // Every fastq4 CUDA operator uses the per-thread default stream, and
        // the symbolic cudaStreamPerThread handle remains valid when the
        // cublas handle is subsequently used by a persistent worker thread.
        // Rebinding on every GEMM is redundant; more importantly,
        // cublasSetStream resets cuBLAS workspace state and is not safe inside
        // an already active CUDA Graph capture. Keep the handle's stream
        // stable after creation so warmed GEMMs can be captured and replayed.
        Q4CudaGraphMarkParallelCublas();
        return state->handle;
    }
    if (fp32Reduction) {
        // Warmed handles are capture-safe. A first-use capture must take the
        // caller's allocation-free fallback instead of initializing cuBLAS.
        cudaStreamCaptureStatus capture;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
            capture != cudaStreamCaptureStatusNone) return nullptr;
    }
    cublasHandle_t handler = nullptr;
    auto stat = cublasCreate(&handler);

    if (stat != CUBLAS_STATUS_SUCCESS) {
        printf ("Error: CUBLAS initialization failed. state %d.\n", stat);
        exit(0);
    } else {
        stat = cublasSetStream(handler, cudaStreamPerThread);
        if (stat != CUBLAS_STATUS_SUCCESS) {
            printf("Error: CUBLAS stream initialization failed. state %d.\n", stat);
            cublasDestroy(handler);
            exit(0);
        }
#if !defined(USE_ROCM) && CUBLAS_VERSION >= 11000
        if (fp32Reduction && cublasSetMathMode(handler,
                static_cast<cublasMath_t>(CUBLAS_DEFAULT_MATH |
                    CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handler);
            return nullptr;
        }
#endif
        state->handle = handler;
        PrepareQ4CublasGraphWorkspace(state, id);
    }

    Q4CudaGraphMarkParallelCublas();
    return handler;
}

cublasHandle_t getQ4CublasHandle() {
    return GetQ4CublasHandle(false);
}

cublasHandle_t getQ4CublasFp32ReductionHandle() {
#if !defined(USE_ROCM) && CUBLAS_VERSION >= 11000
    return GetQ4CublasHandle(true);
#else
    return nullptr;
#endif
}

std::vector <long long> Q4CudaGetFreeSizes() {
    int deviceCount;
    auto error = cudaGetDeviceCount(&deviceCount);
    if (error != cudaSuccess) {
        printf("cudaGetDeviceCount returned %d\n-> %s\n", (int)error, cudaGetErrorString(error));
        return {};
    }
    std::vector <long long> ret;
    
    // 遍历所有设备  
    int id = -1;
    cudaGetDevice(&id);

    for (int i = 0; i < deviceCount; ++i) {
        cudaDeviceProp prop;
        error = cudaGetDeviceProperties(&prop, i);
        if (error == cudaSuccess) {
            // printf("Device %d: \"%s\"\n", i, prop.name);
            // printf("  Compute capability: %d.%d\n", prop.major, prop.minor);
            // printf("  Total global memory: %zu bytes\n", prop.totalGlobalMem);
            
            // 获取当前设备的显存使用情况  
            cudaSetDevice(i);
            size_t free = 0, total = 0;
            cudaMemGetInfo(&free, &total);
            ret.push_back(free);
            // printf("  Free memory: %zu bytes\n", free);
            // printf("  Remaining memory: %zu bytes\n", total - free);
        } else {
            printf("cudaGetDeviceProperties returned %d\n-> %s\n", (int)error, cudaGetErrorString(error));
        }
    }
    cudaSetDevice(id);
    return ret;
}

long long Q4CudaGetFreeSize() {
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    const cudaError_t error = cudaMemGetInfo(&freeBytes, &totalBytes);
    return error == cudaSuccess ? (long long)freeBytes : 0;
}

bool Q4CudaGetMemoryInfo(int device, uint64_t &freeBytes, uint64_t &totalBytes) {
    int previous = -1;
    if (device < 0 || cudaGetDevice(&previous) != cudaSuccess) return false;
    if (cudaSetDevice(device) != cudaSuccess) return false;
    size_t free = 0, total = 0;
    const auto error = cudaMemGetInfo(&free, &total);
    const auto restored = cudaSetDevice(previous);
    if (error != cudaSuccess || restored != cudaSuccess) return false;
    freeBytes = free;
    totalBytes = total;
    return total > 0 && free <= total;
}

std::vector <long long> Q4CudaGetTotalSizes() {
    int deviceCount;
    auto error = cudaGetDeviceCount(&deviceCount);
    if (error != cudaSuccess) {
        printf("cudaGetDeviceCount returned %d\n-> %s\n", (int)error, cudaGetErrorString(error));
        return {};
    }
    std::vector <long long> ret;

    int id = -1;
    cudaGetDevice(&id);

    for (int i = 0; i < deviceCount; ++i) {
        cudaSetDevice(i);
        size_t free = 0, total = 0;
        cudaMemGetInfo(&free, &total);
        ret.push_back(total);
    }
    cudaSetDevice(id);
    return ret;
}

__global__ void GetCudaInfoKernel(int *infos) {
#if defined(__CUDA_ARCH__)
    infos[0] = __CUDA_ARCH__;
#else
    infos[0] = 0; // cuda arch
#endif
}

CudaInfos::CudaInfos() {
    int infoLen = 10;
    int *infos;
    cudaError_t state = Q4CudaCheckedMalloc((void **)&infos, infoLen * sizeof(int), __FILE__, __LINE__);
    if (cudaSuccess != state) {
        cudaArch = 0;
        hasTensorCore = false;
        checkCudaErrors("Error: CUDA error when allocating cuda info buffer!", state);
        return;
    }
    GetCudaInfoKernel <<<1, 1>>> (infos);
    int *infosInCpu = new int[infoLen];
    cudaMemcpy(infosInCpu, infos, infoLen * sizeof(int), cudaMemcpyDeviceToHost);

    cudaArch = infosInCpu[0];
    hasTensorCore = cudaArch >= 700;

    Q4CudaCheckedFree(infos);
    delete[] infosInCpu;

    printf("CUDA_ARCH: %d\n", cudaArch);
    printf("USE_TENSOR_CORE: %d\n", hasTensorCore);
}

CudaInfos *cudaInfos = nullptr;

CudaInfos *getCudaInfos() {
    if (cudaInfos == nullptr) {
        cudaInfos = new CudaInfos();
    }
    return cudaInfos;
}

static bool Q4CudaEnvFlagEnabled(const char *name) {
    const char *v = ::q4core::Environment(name);
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    return std::strcmp(v, "0") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
           std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0 &&
           std::strcmp(v, "disable") != 0 && std::strcmp(v, "DISABLE") != 0;
}

bool Q4CudaFlashInferSupported() {
    static thread_local std::map<int, bool> supportedByDevice;
    static thread_local std::map<int, bool> loggedByDevice;
    static thread_local std::map<int, bool> forceNativeLoggedByDevice;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        supportedByDevice[dev] = false;
        return false;
    }
    if (Q4CudaEnvFlagEnabled("FASTQ4_FORCE_NATIVE_ATTN")) {
        if (forceNativeLoggedByDevice.find(dev) == forceNativeLoggedByDevice.end()) {
            printf("[fastq4] FlashInfer attention disabled by FASTQ4_FORCE_NATIVE_ATTN on GPU %d (CC %d.%d), using native attention.\n",
                   dev, major, minor);
            forceNativeLoggedByDevice[dev] = true;
        }
        return false;
    }
    auto it = supportedByDevice.find(dev);
    if (it != supportedByDevice.end()) {
        return it->second;
    }
    bool supported = major * 10 + minor >= 75;
    supportedByDevice[dev] = supported;
    if (!supported && loggedByDevice.find(dev) == loggedByDevice.end()) {
        printf("[fastq4] FlashInfer attention disabled on GPU %d (CC %d.%d), using native attention.\n",
               dev, major, minor);
        loggedByDevice[dev] = true;
    }
    return supported;
}

bool Q4CudaFlashInferDataTypeSupported(q4core::DataType dataType) {
    if (!Q4CudaFlashInferSupported()) {
        return false;
    }
    if (dataType == q4core::DataType::FLOAT16) {
        return true;
    }
    if (dataType != q4core::DataType::BFLOAT16) {
        return false;
    }

    return Q4CudaRuntimeArch() >= 80;
}

void DeviceSync() {
    if (q4core::GetBackendOptions().cudaSync) {
        cudaDeviceSynchronize();
    }
}

// 定义在 Q4CudaGraphSetError 之后（它是本文件的 static）
static bool Q4CudaSwallowCaptureError(const char *stage, cudaError_t state);

void ForceDeviceSync() {
    cudaError_t state = cudaDeviceSynchronize();
    if (Q4CudaSwallowCaptureError("cudaDeviceSynchronize", state)) {
        return;
    }
    checkCudaErrors("Error: CUDA error when synchronizing device!", state);
}

void Q4CudaSyncCurrentThreadStream() {
    cudaError_t state = cudaStreamSynchronize(cudaStreamPerThread);
    if (Q4CudaSwallowCaptureError("cudaStreamSynchronize", state)) {
        return;
    }
    checkCudaErrors("Error: CUDA error when synchronizing the per-thread stream!", state);
}

void *Q4CudaStreamCreateHighPriority(bool nonBlocking) {

    int leastPriority = 0, greatestPriority = 0;
    if (cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority) != cudaSuccess) {
        cudaGetLastError();
        return Q4CudaStreamCreate(nonBlocking);
    }
    cudaStream_t stream = nullptr;
    unsigned int flags = nonBlocking ? cudaStreamNonBlocking : cudaStreamDefault;
    cudaError_t state = cudaStreamCreateWithPriority(&stream, flags, greatestPriority);
    if (state != cudaSuccess) {
        cudaGetLastError();
        return Q4CudaStreamCreate(nonBlocking);
    }
    return stream;
}

void *Q4CudaStreamCreate(bool nonBlocking) {
    cudaStream_t stream = nullptr;
    unsigned int flags = nonBlocking ? cudaStreamNonBlocking : cudaStreamDefault;
    cudaError_t state = cudaStreamCreateWithFlags(&stream, flags);
    // Hybrid PP can change its staging device after large prefill temporaries
    // entered the idle pool. Stream metadata needs driver memory too; recover
    // from the same pool pressure as tensor allocations, outside graph capture.
    if (state == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) == cudaSuccess &&
                capture == cudaStreamCaptureStatusNone) {
            Q4CudaClearBigBufferCurrentDevice();
            state = cudaStreamCreateWithFlags(&stream, flags);
        }
    }
    checkCudaErrors("Error: CUDA error when creating stream!", state);
    return (void*)stream;
}

void Q4CudaStreamDestroy(void *stream) {
    cudaError_t state = cudaStreamDestroy((cudaStream_t)stream);
    checkCudaErrors("Error: CUDA error when destroying stream!", state);
}

void Q4CudaStreamSynchronize(void *stream) {
    cudaError_t state = cudaStreamSynchronize((cudaStream_t)stream);
    checkCudaErrors("Error: CUDA error when synchronizing stream!", state);
}

namespace {
struct LowPriorityStreamPool {
    std::mutex mutex;
    std::map<int, std::vector<cudaStream_t>> idle;
};
LowPriorityStreamPool &GetLowPriorityStreamPool() {
    static auto *pool = new LowPriorityStreamPool();
    return *pool;
}
} // namespace

void *Q4CudaAcquireLowPriorityStream(int device) {
    int prevDevice = -1;
    if (cudaGetDevice(&prevDevice) != cudaSuccess) {
        return nullptr;
    }
    if (device < 0) {
        device = prevDevice;
    }
    auto &pool = GetLowPriorityStreamPool();
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        auto &list = pool.idle[device];
        if (!list.empty()) {
            cudaStream_t s = list.back();
            list.pop_back();
            return (void *)s;
        }
    }
    bool switched = (device != prevDevice);
    if (switched && cudaSetDevice(device) != cudaSuccess) {
        return nullptr;
    }
    cudaStream_t stream = nullptr;
    int leastPriority = 0, greatestPriority = 0;
    cudaError_t state = cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
    if (state == cudaSuccess) {
        state = cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, leastPriority);
    }
    if (state != cudaSuccess || stream == nullptr) {
        cudaGetLastError();
        state = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    }
    if (switched) {
        cudaSetDevice(prevDevice);
    }
    if (state != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return (void *)stream;
}

void Q4CudaReleaseLowPriorityStream(int device, void *stream) {
    if (stream == nullptr) {
        return;
    }
    if (device < 0 && cudaGetDevice(&device) != cudaSuccess) {
        cudaStreamDestroy((cudaStream_t)stream);
        return;
    }
    auto &pool = GetLowPriorityStreamPool();
    bool destroy = false;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        auto &list = pool.idle[device];
        if (list.size() < 16) {
            list.push_back((cudaStream_t)stream);
        } else {
            destroy = true;
        }
    }
    if (destroy) {
        cudaStreamDestroy((cudaStream_t)stream);
    }
}

void *Q4CudaEventCreate() {
    cudaEvent_t event;
    cudaError_t state = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    checkCudaErrors("Error: CUDA error when creating event!", state);
    return (void*)event;
}

void *Q4CudaEventCreateTiming() {
    cudaEvent_t event;
    cudaError_t state = cudaEventCreate(&event);
    checkCudaErrors("Error: CUDA error when creating timing event!", state);
    return (void*)event;
}

void Q4CudaEventDestroy(void *event) {
    cudaError_t state = cudaEventDestroy((cudaEvent_t)event);
    checkCudaErrors("Error: CUDA error when destroying event!", state);
}

void Q4CudaEventRecord(void *event, void *stream) {
    cudaError_t state = cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream);
    checkCudaErrors("Error: CUDA error when recording event!", state);
}

void Q4CudaEventRecordCurrentThread(void *event) {
    cudaError_t state = cudaEventRecord((cudaEvent_t)event, cudaStreamPerThread);
    checkCudaErrors("Error: CUDA error when recording event on the per-thread stream!", state);
}

bool Q4CudaEventRecordExternalCurrentThread(void *event) {
    if (!event) return false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 11010
    const unsigned int flags = Q4CudaGraphIsCapturingFast()
        ? cudaEventRecordExternal : cudaEventRecordDefault;
    return cudaEventRecordWithFlags((cudaEvent_t)event, cudaStreamPerThread, flags) == cudaSuccess;
#else
    return false;
#endif
}

// Materialize the dependency on the explicit stream. An event-only relay can
// retain the original PTDS dependency and still hit the cross-device wait crash
// reproduced on drivers 580/595 when new producer threads acquire PTDS streams.
// No delay or host/device synchronization is needed; the launch itself provides
// stream-local work for the published event to follow.
static __global__ void Q4CudaEventRelayKernel() {}

void Q4CudaEventRecordForPeer(void *event, void *sourceEvent, void *relayStream) {
    Q4CudaEventRecordCurrentThread(sourceEvent);
    Q4CudaStreamWaitEvent(relayStream, sourceEvent);
    Q4CudaEventRelayKernel<<<1, 1, 0, (cudaStream_t)relayStream>>>();
    checkCudaErrors("Error: CUDA error when launching peer event relay!", cudaGetLastError());
    Q4CudaEventRecord(event, relayStream);
}

void Q4CudaEventSynchronize(void *event) {
    cudaError_t state = cudaEventSynchronize((cudaEvent_t)event);
    checkCudaErrors("Error: CUDA error when synchronizing event!", state);
}

bool Q4CudaEventComplete(void *event) {
    const cudaError_t state = cudaEventQuery((cudaEvent_t)event);
    if (state == cudaErrorNotReady) return false;
    checkCudaErrors("Error: CUDA error when querying event!", state);
    return state == cudaSuccess;
}

void Q4CudaRetirementEvents::Reserve(size_t count) {
    std::lock_guard<std::mutex> lock(mutex);
    events.reserve(count);
    while (events.size() < count)
        events.emplace_back(Q4CudaEventCreate(), Q4CudaEventDestroy);
}

std::shared_ptr<void> Q4CudaRetirementEvents::Record(void *stream, void *lastUse) {
    std::shared_ptr<void> fence;
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto &event : events) {
            if (event.use_count() == 1 && Q4CudaEventComplete(event.get())) {
                fence = event;
                break;
            }
        }
        if (!fence) {
            fence.reset(Q4CudaEventCreate(), Q4CudaEventDestroy);
            events.push_back(fence);
        }
    }
    Q4CudaStreamWaitEvent(stream, lastUse);
    Q4CudaEventRecord(fence.get(), stream);
    return fence;
}

float Q4CudaEventElapsedTime(void *start, void *end) {
    float elapsedMs = 0.0f;
    cudaError_t state = cudaEventElapsedTime(
        &elapsedMs, (cudaEvent_t)start, (cudaEvent_t)end);
    checkCudaErrors("Error: CUDA error when measuring event time!", state);
    return elapsedMs;
}

void Q4CudaStreamWaitEvent(void *stream, void *event) {
    cudaError_t state = cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, 0);
    checkCudaErrors("Error: CUDA error when stream waiting event!", state);
}

void Q4CudaCurrentThreadStreamWaitEvent(void *event) {
    cudaError_t state = cudaStreamWaitEvent(cudaStreamPerThread, (cudaEvent_t)event, 0);
    checkCudaErrors("Error: CUDA error when the per-thread stream is waiting for event!", state);
}

static thread_local std::string q4CudaGraphLastError;
// fastq4-owned captures enter and leave through the wrappers below. Remember
// that state on the calling thread so eager execution can avoid thousands of
// cudaStreamIsCapturing runtime queries when CUDA Graph is disabled. The exact
// public query also latches captures started externally. Do not clear the latch
// on a negative query: tensor-parallel code can temporarily inspect a different
// device's per-thread stream while the original stream is active.
static thread_local bool q4CudaGraphCaptureMayBeActive = false;
static thread_local bool q4CudaGraphManagedCaptureOnly = false;

bool Q4CudaGraphSetManagedCaptureOnly(bool enabled) {
    const bool previous = q4CudaGraphManagedCaptureOnly;
    q4CudaGraphManagedCaptureOnly = enabled;
    return previous;
}

static bool Q4CudaGraphCaptureQueryRequired() {
    return q4CudaGraphCaptureMayBeActive ||
           (!q4CudaGraphManagedCaptureOnly && q4core::GetBackendOptions().cudaGraph);
}

static bool Q4CudaGraphSetError(const char *stage, cudaError_t err) {
    if (err == cudaSuccess) {
        q4CudaGraphLastError.clear();
        return true;
    }
    q4CudaGraphLastError = std::string(stage) + ": " + cudaGetErrorString(err);
    return false;
}
// 捕获期间调用同步 CUDA API（cudaMemcpy / cudaMemset / cudaDeviceSynchronize 等）
// 会返回 cudaErrorStreamCaptureUnsupported。这时**不能**走 checkCudaErrors：它会
// Q4Error -> exit()，把整个进程带走。捕获本来就是可以放弃的，记下线程错误
// 让捕获方自己结束捕获、丢掉图、退回逐算子即可。返回 true 表示已经吞掉。
static bool Q4CudaSwallowCaptureError(const char *stage, cudaError_t state) {
    if (state != cudaErrorStreamCaptureUnsupported &&
        state != cudaErrorStreamCaptureInvalidated &&
        state != cudaErrorStreamCaptureImplicit &&
        state != cudaErrorStreamCaptureIsolation &&
        state != cudaErrorStreamCaptureMerge &&
        state != cudaErrorStreamCaptureWrongThread) {
        return false;
    }
    cudaGetLastError();
    Q4CudaGraphSetError(stage, state);
    Q4CudaSetThreadError();
    return true;
}

bool Q4CudaGraphBeginCapture() {
    if (!q4core::GraphCaptureScope::Allowed()) return false;
    cudaError_t state = cudaSuccess;
    if (q4CudaGraphPoolPhase.load(std::memory_order_acquire) ==
            FASTQ4_CUDA_GRAPH_POOL_CAPTURING) {
        // Allocate the process-lifetime failure address before capture; even a
        // tiny cudaMalloc is forbidden once stream capture has begun.
        state = Q4CudaGraphPrepareAllocationFailurePlaceholder();
        if (state != cudaSuccess) {
            return Q4CudaGraphSetError(
                "prepare allocation-failure placeholder", state);
        }
    }
    state = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
    bool ok = Q4CudaGraphSetError("cudaStreamBeginCapture", state);
    if (ok) {
        q4CudaGraphCaptureMayBeActive = true;
    }
    if (ok && q4CudaGraphPoolPhase.load(std::memory_order_acquire) ==
                  FASTQ4_CUDA_GRAPH_POOL_CAPTURING) {
        Q4CudaGraphRegisterCurrentCapture();
    }
    return ok;
}

bool Q4CudaGraphJoinCapture() {
    if (!Q4CudaGraphIsCapturing()) return false;
    if (q4CudaGraphPoolPhase.load(std::memory_order_acquire) ==
            FASTQ4_CUDA_GRAPH_POOL_CAPTURING)
        Q4CudaGraphRegisterCurrentCapture();
    return !Q4CudaGetThreadError();
}

bool Q4CudaGraphPrepareCaptureDevice() {
    return Q4CudaGraphSetError(
        "prepare allocation-failure placeholder",
        Q4CudaGraphPrepareAllocationFailurePlaceholder());
}

// 检查当前线程的捕获是否已被 invalidate（捕获体内任何算子报错都会导致失效）。
// 不通过 showError 上报的错误路径（如 FlashInfer、独立 kernel 封装内的 printf）
// 也会 invalidate 捕获，因此该检查是错误标志之外的兜底。
bool Q4CudaGraphCaptureInvalidated() {
    if (!Q4CudaGraphCaptureQueryRequired()) {
        return false;
    }
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    cudaError_t state = cudaStreamIsCapturing(cudaStreamPerThread, &captureStatus);
    if (state != cudaSuccess) {
        cudaGetLastError();
        return true;
    }
    return captureStatus == cudaStreamCaptureStatusInvalidated;
}

bool Q4CudaGraphIsCapturing() {
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    cudaError_t state = cudaStreamIsCapturing(cudaStreamPerThread, &captureStatus);
    if (state != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const bool capturing = captureStatus != cudaStreamCaptureStatusNone;
    q4CudaGraphCaptureMayBeActive |= capturing;
    return capturing;
}

bool Q4CudaGraphIsCapturingFast() {
    if (!Q4CudaGraphCaptureQueryRequired()) {
        return false;
    }
    return Q4CudaGraphIsCapturing();
}

bool Q4CudaGraphGetAllocationFailurePlaceholder(void **ptr) {
    if (ptr == nullptr) {
        return false;
    }
    *ptr = nullptr;
    if (q4CudaGraphPoolPhase.load(std::memory_order_acquire) !=
            FASTQ4_CUDA_GRAPH_POOL_CAPTURING ||
        !Q4CudaGetThreadError() || !Q4CudaGraphIsCapturingFast()) {
        return false;
    }
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> guard(
        q4CudaGraphAllocationFailurePlaceholderMutex);
    auto it = q4CudaGraphAllocationFailurePlaceholders.find(device);
    if (it == q4CudaGraphAllocationFailurePlaceholders.end()) {
        return false;
    }
    *ptr = it->second;
    return *ptr != nullptr;
}

namespace {
    static thread_local bool q4CudaGraphParallelMarkersEnabled = true;

    __global__ void Q4CudaParallelMoeForkMarkerKernel(int layer) {
        (void)layer;
    }

    __global__ void Q4CudaParallelMoeSharedDoneMarkerKernel(int layer) {
        (void)layer;
    }

    __global__ void Q4CudaParallelMoeRoutedBeginMarkerKernel(int layer) {
        (void)layer;
    }

    __global__ void Q4CudaParallelMoeJoinMarkerKernel(int layer, bool serial) {
        (void)layer;
        (void)serial;
    }

    static bool Q4CudaGraphIsCapturingCurrentThread() {
        if (!Q4CudaGraphCaptureQueryRequired()) {
            return false;
        }
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        return cudaStreamIsCapturing(cudaStreamPerThread, &status) == cudaSuccess &&
               status == cudaStreamCaptureStatusActive;
    }

    static bool Q4CudaGraphGetAdjacentNodes(cudaGraphNode_t node, bool dependents,
                                                 std::vector<cudaGraphNode_t> &result) {
        size_t count = 0;
        cudaError_t state;
        // CUDA 12.3-12.x exposes edge-data queries as *_v2; CUDA 13 promotes
        // those signatures to the unversioned runtime APIs.
#if CUDART_VERSION >= 13000
        state = dependents
            ? cudaGraphNodeGetDependentNodes(node, nullptr, nullptr, &count)
            : cudaGraphNodeGetDependencies(node, nullptr, nullptr, &count);
#elif CUDART_VERSION >= 12030
        state = dependents
            ? cudaGraphNodeGetDependentNodes_v2(node, nullptr, nullptr, &count)
            : cudaGraphNodeGetDependencies_v2(node, nullptr, nullptr, &count);
#else
        state = dependents
            ? cudaGraphNodeGetDependentNodes(node, nullptr, &count)
            : cudaGraphNodeGetDependencies(node, nullptr, &count);
#endif
        if (state != cudaSuccess) {
            Q4CudaGraphSetError(dependents ? "cudaGraphNodeGetDependentNodes(count)"
                                                : "cudaGraphNodeGetDependencies(count)", state);
            return false;
        }
        result.resize(count);
        if (count == 0) {
            return true;
        }
#if CUDART_VERSION >= 12030
        std::vector<cudaGraphEdgeData> edgeData(count);
#if CUDART_VERSION >= 13000
        state = dependents
            ? cudaGraphNodeGetDependentNodes(node, result.data(), edgeData.data(), &count)
            : cudaGraphNodeGetDependencies(node, result.data(), edgeData.data(), &count);
#else
        state = dependents
            ? cudaGraphNodeGetDependentNodes_v2(node, result.data(), edgeData.data(), &count)
            : cudaGraphNodeGetDependencies_v2(node, result.data(), edgeData.data(), &count);
#endif
#else
        state = dependents
            ? cudaGraphNodeGetDependentNodes(node, result.data(), &count)
            : cudaGraphNodeGetDependencies(node, result.data(), &count);
#endif
        if (state != cudaSuccess) {
            Q4CudaGraphSetError(dependents ? "cudaGraphNodeGetDependentNodes"
                                                : "cudaGraphNodeGetDependencies", state);
            return false;
        }
        result.resize(count);
        return true;
    }

    static cudaError_t Q4CudaGraphAddDefaultDependencies(
            cudaGraph_t graph, const std::vector<cudaGraphNode_t> &from,
            const std::vector<cudaGraphNode_t> &to) {
        if (from.empty()) {
            return cudaSuccess;
        }
#if CUDART_VERSION >= 13000
        return cudaGraphAddDependencies(graph, from.data(), to.data(), nullptr, from.size());
#elif CUDART_VERSION >= 12030
        return cudaGraphAddDependencies_v2(graph, from.data(), to.data(), nullptr, from.size());
#else
        return cudaGraphAddDependencies(graph, from.data(), to.data(), from.size());
#endif
    }

    struct Q4CudaParallelMoeMarkerNodes {
        cudaGraphNode_t fork = nullptr;
        cudaGraphNode_t sharedDone = nullptr;
        cudaGraphNode_t routedBegin = nullptr;
        cudaGraphNode_t join = nullptr;
        bool serial = false;
    };
}

bool Q4CudaGraphSetParallelMarkersEnabled(bool enabled) {
    bool previous = q4CudaGraphParallelMarkersEnabled;
    q4CudaGraphParallelMarkersEnabled = enabled;
    return previous;
}

void Q4CudaGraphMarkParallelFork(int layer) {
    Q4CudaRecordParallelStage(layer, 0);
    if (q4CudaGraphParallelMarkersEnabled &&
        Q4CudaGraphIsCapturingCurrentThread()) {
        Q4CudaGraphParallelStage(layer, 0);
        Q4CudaParallelMoeForkMarkerKernel<<<1, 1, 0, cudaStreamPerThread>>>(layer);
    }
}

void Q4CudaGraphMarkParallelFirstDone(int layer) {
    if (q4CudaGraphParallelMarkersEnabled &&
        Q4CudaGraphIsCapturingCurrentThread()) {
        Q4CudaParallelMoeSharedDoneMarkerKernel<<<1, 1, 0, cudaStreamPerThread>>>(layer);
    }
}

void Q4CudaGraphMarkParallelSecondBegin(int layer) {
    Q4CudaRecordParallelStage(layer, 1);
    if (q4CudaGraphParallelMarkersEnabled &&
        Q4CudaGraphIsCapturingCurrentThread()) {
        Q4CudaGraphParallelStage(layer, 1);
        Q4CudaParallelMoeRoutedBeginMarkerKernel<<<1, 1, 0, cudaStreamPerThread>>>(layer);
    }
}

void Q4CudaGraphMarkParallelJoin(int layer) {
    Q4CudaRecordParallelStage(layer, 2);
    if (q4CudaGraphParallelMarkersEnabled &&
        Q4CudaGraphIsCapturingCurrentThread()) {
        const bool serial = Q4CudaGraphParallelStage(layer, 2);
        Q4CudaParallelMoeJoinMarkerKernel<<<1, 1, 0, cudaStreamPerThread>>>(layer, serial);
    }
}

int Q4CudaGraphBeginIndependentRegion() {
    if (!q4CudaGraphParallelMarkersEnabled) return 0;
    const auto identity = Q4CudaGraphCurrentCaptureIdentity();
    if (!identity.valid) {
        const int region = Q4CudaRecordedParallelRegion();
        if (region) Q4CudaGraphMarkParallelFork(region);
        return region;
    }
    static thread_local unsigned long long captureId = 0;
    static thread_local int captureDevice = -1, next = -1;
    if (captureId != identity.id || captureDevice != identity.device) {
        captureId = identity.id; captureDevice = identity.device; next = -1;
    }
    if (next == std::numeric_limits<int>::min()) return 0;
    const int region = next--;
    Q4CudaGraphMarkParallelFork(region);
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    q4CudaGraphParallelResources[{identity.device, identity.id}][region].isolateTemporaries = true;
    return region;
}

int Q4CudaGraphOptimizeParallelRegions(void *graph) {
    if (graph == nullptr) {
        q4CudaGraphLastError = "MoE graph optimizer received a null graph";
        return -1;
    }
    cudaGraph_t cudaGraph = (cudaGraph_t)graph;
    size_t nodeCount = 0;
    cudaError_t state = cudaGraphGetNodes(cudaGraph, nullptr, &nodeCount);
    if (!Q4CudaGraphSetError("cudaGraphGetNodes(count)", state)) {
        return -1;
    }
    std::vector<cudaGraphNode_t> nodes(nodeCount);
    state = cudaGraphGetNodes(cudaGraph, nodes.data(), &nodeCount);
    if (!Q4CudaGraphSetError("cudaGraphGetNodes", state)) {
        return -1;
    }
    nodes.resize(nodeCount);

    // CUDA forbids destroying nodes in a graph containing allocation/free
    // nodes. Detect that structural restriction before adding dependencies so
    // the caller can retain this serial graph or recapture without markers.
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        state = cudaGraphNodeGetType(node, &type);
        if (!Q4CudaGraphSetError("cudaGraphNodeGetType(memory preflight)", state)) {
            return -1;
        }
#if CUDART_VERSION >= 11040
        if (type == cudaGraphNodeTypeMemAlloc ||
            type == cudaGraphNodeTypeMemFree) {
            q4CudaGraphLastError.clear();
            return FASTQ4_CUDA_GRAPH_MOE_RECAPTURE_WITHOUT_MARKERS;
        }
#endif
    }

    std::map<int, Q4CudaParallelMoeMarkerNodes> markers;
    size_t markerCount = 0;
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        state = cudaGraphNodeGetType(node, &type);
        if (!Q4CudaGraphSetError("cudaGraphNodeGetType", state)) {
            return -1;
        }
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaKernelNodeParams params = {};
        state = cudaGraphKernelNodeGetParams(node, &params);
        // NCCL and runtime-loaded module kernels can be captured into the same
        // graph, but CUDA 13 does not always expose their function handles to
        // cudaGraphKernelNodeGetParams.  They cannot be one of our statically
        // linked marker kernels, so skip just those opaque nodes and clear the
        // runtime's sticky error before inspecting the remaining graph.
        if (state == cudaErrorInvalidDeviceFunction) {
            cudaGetLastError();
            continue;
        }
        if (!Q4CudaGraphSetError("cudaGraphKernelNodeGetParams", state)) {
            return -1;
        }
        cudaGraphNode_t Q4CudaParallelMoeMarkerNodes::*slot = nullptr;
        if (params.func == (void*)Q4CudaParallelMoeForkMarkerKernel) {
            slot = &Q4CudaParallelMoeMarkerNodes::fork;
        } else if (params.func == (void*)Q4CudaParallelMoeSharedDoneMarkerKernel) {
            slot = &Q4CudaParallelMoeMarkerNodes::sharedDone;
        } else if (params.func == (void*)Q4CudaParallelMoeRoutedBeginMarkerKernel) {
            slot = &Q4CudaParallelMoeMarkerNodes::routedBegin;
        } else if (params.func == (void*)Q4CudaParallelMoeJoinMarkerKernel) {
            slot = &Q4CudaParallelMoeMarkerNodes::join;
        }
        if (slot == nullptr) {
            continue;
        }
        if (params.kernelParams == nullptr || params.kernelParams[0] == nullptr) {
            q4CudaGraphLastError = "MoE graph marker has no layer argument";
            return -1;
        }
        int layer = *(int*)params.kernelParams[0];
        auto &layerMarkers = markers[layer];
        if (layerMarkers.*slot != nullptr) {
            q4CudaGraphLastError = "MoE graph contains duplicate markers for layer " +
                                        std::to_string(layer);
            return -1;
        }
        layerMarkers.*slot = node;
        if (slot == &Q4CudaParallelMoeMarkerNodes::join) {
            layerMarkers.serial = *(bool*)params.kernelParams[1];
        }
        markerCount++;
    }

    if (markerCount == 0) {
        q4CudaGraphLastError.clear();
        return 0;
    }
    if (markerCount != markers.size() * 4) {
        q4CudaGraphLastError = "MoE graph has an incomplete marker set";
        return -1;
    }

    // Build the dependency graph before removing markers. Nested independent
    // regions (and adjacent regions with no intervening kernel) must retain
    // transitive dependencies through other markers.
    std::map<cudaGraphNode_t, std::vector<cudaGraphNode_t>> adjacency;
    for (auto node : nodes) {
        if (!Q4CudaGraphGetAdjacentNodes(node, true, adjacency[node])) return -1;
    }
    std::set<cudaGraphNode_t> markerSet;
    int parallelRegions = 0;
    for (auto &entry : markers) {
        const auto &m = entry.second;
        if (!m.fork || !m.sharedDone || !m.routedBegin || !m.join) {
            q4CudaGraphLastError = "Incomplete parallel graph region";
            return -1;
        }
        // The API places these boundary markers consecutively. Unexpected
        // external work between them requires the safe unmodified recapture.
        if (adjacency[m.sharedDone] != std::vector<cudaGraphNode_t>{m.routedBegin})
            return FASTQ4_CUDA_GRAPH_MOE_RECAPTURE_WITHOUT_MARKERS;
        markerSet.insert({m.fork, m.sharedDone, m.routedBegin, m.join});
        if (!m.serial) {
            adjacency[m.sharedDone] = {m.join};
            adjacency[m.fork].push_back(m.routedBegin);
            ++parallelRegions;
        }
    }
    std::set<std::pair<cudaGraphNode_t, cudaGraphNode_t>> desiredEdges;
    for (auto source : nodes) {
        if (markerSet.count(source)) continue;
        const auto &direct = adjacency[source];
        std::vector<cudaGraphNode_t> pending;
        for (auto target : direct) if (markerSet.count(target)) pending.push_back(target);
        std::set<cudaGraphNode_t> visited;
        while (!pending.empty()) {
            auto marker = pending.back(); pending.pop_back();
            if (!visited.insert(marker).second) continue;
            for (auto target : adjacency[marker]) {
                if (markerSet.count(target)) pending.push_back(target);
                else if (std::find(direct.begin(), direct.end(), target) == direct.end())
                    desiredEdges.insert({source, target});
            }
        }
    }
    std::vector<cudaGraphNode_t> markerNodes(markerSet.begin(), markerSet.end());

    std::vector<cudaGraphNode_t> from;
    std::vector<cudaGraphNode_t> to;
    from.reserve(desiredEdges.size());
    to.reserve(desiredEdges.size());
    for (auto &edge : desiredEdges) {
        from.push_back(edge.first);
        to.push_back(edge.second);
    }
    state = Q4CudaGraphAddDefaultDependencies(cudaGraph, from, to);
    if (!Q4CudaGraphSetError("cudaGraphAddDependencies(Qwen4 MoE)", state)) {
        return -1;
    }
    for (cudaGraphNode_t marker : markerNodes) {
        state = cudaGraphDestroyNode(marker);
        if (!Q4CudaGraphSetError("cudaGraphDestroyNode(Qwen4 MoE marker)", state)) {
            return -1;
        }
    }
    q4CudaGraphLastError.clear();
    return parallelRegions;
}

bool Q4CudaGraphEndCapture(void **graph) {
    cudaGraph_t cudaGraph = nullptr;
    cudaError_t state = cudaStreamEndCapture(cudaStreamPerThread, &cudaGraph);
    q4CudaGraphCaptureMayBeActive = false;
    if (graph != nullptr) {
        *graph = (void*)cudaGraph;
    }
    if (state != cudaSuccess) {
        // 捕获被判废之后，运行时的 last-error 会一直粘着（后续任何 kernel 的
        // cudaGetLastError 都会拿到 "operation failed due to a previous error
        // during capture"），必须在这里清掉，否则回退到逐算子的第一个算子就会
        // 误判为 kernel 失败。
        cudaGetLastError();
    }
    return Q4CudaGraphSetError("cudaStreamEndCapture", state);
}

bool Q4CudaGraphInstantiate(void *graph, void **exec) {
    cudaGraphExec_t cudaExec = nullptr;
    cudaError_t state = cudaGraphInstantiate(&cudaExec, (cudaGraph_t)graph, nullptr, nullptr, 0);
    if (state == cudaErrorMemoryAllocation && !Q4CudaGraphIsCapturingFast()) {
        // Driver-owned graph storage cannot reuse our idle tensor blocks.
        // Reclaim only unpinned, completed allocations on this device; live
        // tensors and addresses retained by any captured graph stay intact.
        cudaGetLastError();
        Q4CudaReleaseIdleCachedBuffers(Q4CudaGetDevice());
        if (!Q4CudaGetThreadError()) {
            state = cudaGraphInstantiate(&cudaExec, (cudaGraph_t)graph, nullptr, nullptr, 0);
        }
    }
    if (exec != nullptr) {
        *exec = (void*)cudaExec;
    }
    // Instantiation is optional. Its caller owns graph cleanup and eager
    // fallback; a stale OOM must not poison the parallel runtime's next check
    // and enter communicator abort while these graphs still retain NCCL refs.
    if (state == cudaErrorMemoryAllocation) cudaGetLastError();
    return Q4CudaGraphSetError("cudaGraphInstantiate", state);
}

bool Q4CudaTensorParallelGreedyGatherGraphCreate(
        int rootDevice, int ranks,
        const void *const *ids, const void *const *scores,
        void *cudaGather, void *hostGather,
        size_t rankBytes, size_t scoreBase, size_t totalBytes,
        void **exec) {
    if (exec != nullptr) {
        *exec = nullptr;
    }
    if (rootDevice < 0 || ranks <= 0 || ids == nullptr || scores == nullptr ||
        cudaGather == nullptr || hostGather == nullptr || rankBytes == 0 ||
        totalBytes == 0 || exec == nullptr) {
        return Q4CudaGraphSetError(
            "greedy gather graph arguments", cudaErrorInvalidValue);
    }

    cudaError_t state = cudaSetDevice(rootDevice);
    if (state != cudaSuccess) {
        return Q4CudaGraphSetError(
            "greedy gather graph cudaSetDevice", state);
    }

    cudaGraph_t graph = nullptr;
    state = cudaGraphCreate(&graph, 0);
    if (state != cudaSuccess) {
        return Q4CudaGraphSetError(
            "greedy gather graph cudaGraphCreate", state);
    }

    std::vector<cudaGraphNode_t> copyNodes;
    copyNodes.reserve((size_t)2 * ranks);
    for (int rank = 0; rank < ranks && state == cudaSuccess; ++rank) {
        if (ids[rank] == nullptr || scores[rank] == nullptr) {
            state = cudaErrorInvalidValue;
            break;
        }
        cudaGraphNode_t idNode = nullptr;
        state = cudaGraphAddMemcpyNode1D(
            &idNode, graph, nullptr, 0,
            (uint8_t*)cudaGather + (size_t)rank * rankBytes,
            ids[rank], rankBytes, cudaMemcpyDefault);
        if (state == cudaSuccess) {
            copyNodes.push_back(idNode);
        }
        cudaGraphNode_t scoreNode = nullptr;
        if (state == cudaSuccess) {
            state = cudaGraphAddMemcpyNode1D(
                &scoreNode, graph, nullptr, 0,
                (uint8_t*)cudaGather + scoreBase +
                    (size_t)rank * rankBytes,
                scores[rank], rankBytes, cudaMemcpyDefault);
        }
        if (state == cudaSuccess) {
            copyNodes.push_back(scoreNode);
        }
    }
    if (state != cudaSuccess) {
        cudaGraphDestroy(graph);
        return Q4CudaGraphSetError(
            "greedy gather graph cudaGraphAddMemcpyNode1D(peer)", state);
    }

    cudaGraphNode_t hostNode = nullptr;
    state = cudaGraphAddMemcpyNode1D(
        &hostNode, graph, copyNodes.data(), copyNodes.size(),
        hostGather, cudaGather, totalBytes, cudaMemcpyDefault);
    if (state != cudaSuccess) {
        cudaGraphDestroy(graph);
        return Q4CudaGraphSetError(
            "greedy gather graph cudaGraphAddMemcpyNode1D(host)", state);
    }

    cudaGraphExec_t cudaExec = nullptr;
    state = cudaGraphInstantiate(&cudaExec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (state != cudaSuccess) {
        return Q4CudaGraphSetError(
            "greedy gather graph cudaGraphInstantiate", state);
    }
    *exec = (void*)cudaExec;
    return Q4CudaGraphSetError(
        "greedy gather graph create", cudaSuccess);
}

bool Q4CudaGraphLaunch(void *exec) {
    return Q4CudaGraphLaunchOnStream(exec, cudaStreamPerThread);
}

bool Q4CudaGraphLaunchOnStream(void *exec, void *stream) {
    return Q4CudaGraphSetError("cudaGraphLaunch",
        cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream));
}

// 清掉当前线程/上下文粘着的 CUDA 运行时错误。捕获失败后回退到逐算子之前必须调用，
// 否则第一个算子的 cudaGetLastError 会拿到捕获阶段留下的错误。
void Q4CudaClearLastError() {
    cudaGetLastError();
}

void Q4CudaGraphDestroy(void *graph) {
    if (graph != nullptr) {
        cudaGraphDestroy((cudaGraph_t)graph);
    }
}

void Q4CudaGraphExecDestroy(void *exec) {
    if (exec != nullptr) {
        cudaGraphExecDestroy((cudaGraphExec_t)exec);
    }
}

const char *Q4CudaGraphLastError() {
    return q4CudaGraphLastError.c_str();
}

double GetSpan(std::chrono::system_clock::time_point time1, std::chrono::system_clock::time_point time2) {
    auto duration = std::chrono::duration_cast<std::chrono::nanoseconds> (time2 - time1);
    return double(duration.count()) * std::chrono::nanoseconds::period::num / std::chrono::nanoseconds::period::den;
};

template <int THREAD_PER_BLOCK, typename T>
__global__ void Q4CudaFloatEmbeddingKernel(float *input, T *weight, T *output, int embSize) {
    input += blockIdx.x;
    output += (int64_t)blockIdx.x * embSize;
    int token = (int)(input[0] + 1e-5);
    weight += (int64_t)token * embSize;
    for (int i = threadIdx.x; i < embSize; i+= THREAD_PER_BLOCK) {
        output[i] = weight[i];
    }
}

template <int THREAD_PER_BLOCK>
__global__ void Q4CudaFloatEmbeddingVectorKernel(
        const float *input, const uint4 *weight, uint4 *output,
        int vectorsPerRow) {
    int row = blockIdx.x;
    int token = (int)(input[row] + 1e-5f);
    const uint4 *src = weight + (int64_t)token * vectorsPerRow;
    uint4 *dst = output + (int64_t)row * vectorsPerRow;
    int vector = blockIdx.y * THREAD_PER_BLOCK + threadIdx.x;
    int stride = gridDim.y * THREAD_PER_BLOCK;
    for (; vector < vectorsPerRow; vector += stride) {
        dst[vector] = src[vector];
    }
}

template <typename T>
static bool Q4LaunchFloatEmbeddingVector(
        const float *input, const T *weight, T *output,
        uint64_t inputLen, int embSize) {
    size_t rowBytes = (size_t)embSize * sizeof(T);
    if (inputLen == 0 || rowBytes == 0 ||
        rowBytes % sizeof(uint4) != 0 ||
        ((uintptr_t)weight % alignof(uint4)) != 0 ||
        ((uintptr_t)output % alignof(uint4)) != 0) {
        return false;
    }
    int vectorsPerRow = (int)(rowBytes / sizeof(uint4));
    int blocksPerRow = std::min(
        8, (vectorsPerRow + 128 - 1) / 128);
    dim3 grid((unsigned int)inputLen, (unsigned int)blocksPerRow);
    Q4CudaFloatEmbeddingVectorKernel<128><<<grid, 128>>>(
        input, (const uint4*)weight, (uint4*)output, vectorsPerRow);
    return true;
}

template <int THREAD_PER_BLOCK, typename T>
__global__ void Q4CudaEmbeddingToFloatKernel(
        const float *input, const T *weight, float *output,
        int embSize) {
    int token = (int)(input[blockIdx.x] + 1e-5f);
    weight += (int64_t)token * embSize;
    output += (int64_t)blockIdx.x * embSize;
    for (int i = threadIdx.x; i < embSize; i += THREAD_PER_BLOCK) {
        if constexpr (std::is_same_v<T, half>) {
            output[i] = __half2float(weight[i]);
        } else {
            output[i] = __bfloat162float(weight[i]);
        }
    }
}

__global__ void Q4CudaFloat2HalfKernel(float* a, half *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        b[idx] = __float2half_rz(a[idx]);
    }
}

__global__ void Q4CudaHalf2FloatKernel(half* a, float *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        b[idx] = __half2float(a[idx]);
    }
}

__global__ void Q4CudaFloat2HalfVec8Kernel(const float4 * __restrict__ a, uint4 * __restrict__ b, int vecs) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < vecs) {
        const float4 f0 = a[idx * 2 + 0];
        const float4 f1 = a[idx * 2 + 1];
        uint4 u;
        half2 *h = reinterpret_cast<half2 *>(&u);
        h[0] = __halves2half2(__float2half_rz(f0.x), __float2half_rz(f0.y));
        h[1] = __halves2half2(__float2half_rz(f0.z), __float2half_rz(f0.w));
        h[2] = __halves2half2(__float2half_rz(f1.x), __float2half_rz(f1.y));
        h[3] = __halves2half2(__float2half_rz(f1.z), __float2half_rz(f1.w));
        b[idx] = u;
    }
}

__global__ void Q4CudaHalf2FloatVec8Kernel(const uint4 * __restrict__ a, float4 * __restrict__ b, int vecs) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < vecs) {
        const uint4 u = a[idx];
        const half2 *h = reinterpret_cast<const half2 *>(&u);
        const float2 p0 = __half22float2(h[0]), p1 = __half22float2(h[1]);
        const float2 p2 = __half22float2(h[2]), p3 = __half22float2(h[3]);
        b[idx * 2 + 0] = make_float4(p0.x, p0.y, p1.x, p1.y);
        b[idx * 2 + 1] = make_float4(p2.x, p2.y, p3.x, p3.y);
    }
}

__global__ void Q4CudaBF162FloatKernel(uint16_t* a, float *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        ((uint32_t*)b)[idx] = a[idx] << 16;
    }
}

__global__ void Q4CudaBF162FloatVec8Kernel(const uint4 *a, uint4 *b, int vecs) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < vecs) {
        uint4 v = a[idx];
        uint4 lo, hi;
        lo.x = (v.x & 0xffffu) << 16;
        lo.y = (v.x & 0xffff0000u);
        lo.z = (v.y & 0xffffu) << 16;
        lo.w = (v.y & 0xffff0000u);
        hi.x = (v.z & 0xffffu) << 16;
        hi.y = (v.z & 0xffff0000u);
        hi.z = (v.w & 0xffffu) << 16;
        hi.w = (v.w & 0xffff0000u);
        b[idx * 2] = lo;
        b[idx * 2 + 1] = hi;
    }
}

__global__ void Q4CudaFloat2Bf16Kernel(float* a, __nv_bfloat16* b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        b[idx] = __float2bfloat16_rn(a[idx]);
    }
}

__global__ void Q4CudaBF162HalfKernel(uint16_t* a, half *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        uint32_t val = (uint32_t)a[idx] << 16;
        float f = __uint_as_float(val);
        b[idx] = __float2half_rz(f);
    }
}

__global__ void Q4CudaHalf2BF16Kernel(half* a, __nv_bfloat16 *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        b[idx] = __float2bfloat16_rn(__half2float(a[idx]));
    }
}

__global__ void Q4CudaBiasKernel(__nv_bfloat16* a, __nv_bfloat16* bias, int k) {
    __nv_bfloat16* now = a + blockIdx.x * k;
    int stride = blockDim.x;
    for (int i = threadIdx.x; i < k; i += stride) {
        now[i] = __float2bfloat16_rn(__bfloat162float(now[i]) + __bfloat162float(bias[i]));
    }
}

__global__ void Q4CudaBiasKernel(float *a, float *bias, int k) {
    float *now = a + blockIdx.x * k;
    int stride = blockDim.x;
    for (int i = threadIdx.x; i < k; i += stride) {
        now[i] += bias[i];
    }
}

__global__ void Q4CudaBiasKernel(half *a, half *bias, int k) {
    half *now = a + blockIdx.x * k;
    int stride = blockDim.x;
    for (int i = threadIdx.x; i < k; i += stride) {
#ifdef CUDA_NO_TENSOR_CORE
        now[i] = __float2half(__half2float(now[i]) + __half2float(bias[i]));
#else
        now[i] = __hadd(now[i], bias[i]);
#endif
    }
}

__global__ void Q4ReluKernel(float* a, float *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = a[idx];
        b[idx] = x > 0 ? x : 0;
    }
}

__global__ void Q4ExpKernel(float* a, float *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = a[idx];
        b[idx] = exp((double)x);
    }
}

__global__ void Q4ExpKernel(half* a, half *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = __half2float(a[idx]);
        b[idx] = __float2half(exp((double)x));
    }
}

__global__ void Q4GeluKernel(float* a, float *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = a[idx];
        b[idx] = x * 0.5f * (1.0f + erff(x / 1.41421));
    }
}

__global__ void Q4GeluKernel(half* a, half *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = __half2float(a[idx]);
        b[idx] = __float2half(x * 0.5f * (1.0f + erff(x / 1.41421)));
    }
}

__global__ void Q4GeluNewKernel(float* a, float *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = a[idx];
        b[idx] = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
    }
}

__global__ void Q4GeluNewKernel(half* a, half *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = __half2float(a[idx]);
        b[idx] = __float2half(0.5f * x * (1.0f + tanhf(0.7978845608028654f * x *
                                                    (1.0f + 0.044715f * x * x))));
    }
}

__global__ void Q4SiluKernel(float* a, float *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = a[idx];
        b[idx] = x / (1.0 + expf(-x));
    }
}

__global__ void Q4SiluKernel(half* a, half *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
#ifdef CUDA_NO_TENSOR_CORE
        float x = __half2float(a[idx]);
        b[idx] = __float2half((x / (1.0 + expf(-x))));
#else
        half x = a[idx];
        b[idx] = __hdiv(x, __hadd(__float2half(1.0), hexp(-x)));
#endif
    }
}

__global__ void Q4SiluKernel(__nv_bfloat16 *a, __nv_bfloat16 *b,
                                  int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = __bfloat162float(a[idx]);
        b[idx] = __float2bfloat16_rn(x / (1.0f + expf(-x)));
    }
}

__global__ void Q4ExpKernel(__nv_bfloat16* a, __nv_bfloat16* b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        b[idx] = __float2bfloat16_rn(expf(__bfloat162float(a[idx])));
    }
}

__global__ void Q4SigmoidKernel(float* a, float *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = a[idx];
        b[idx] = 1.0 / (1.0 + expf(-x));
    }
}

__global__ void Q4SigmoidKernel(half* a, half *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
#ifdef CUDA_NO_TENSOR_CORE
        float x = __half2float(a[idx]);
        b[idx] = __float2half(1.0 / (1.0 + expf(-x)));
#else
        half x = a[idx];
        b[idx] = __hdiv(1.0, __hadd(__float2half(1.0), hexp(-x)));
#endif
    }
}

__global__ void Q4SigmoidKernel(__nv_bfloat16* a,
                                     __nv_bfloat16 *b, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float x = __bfloat162float(a[idx]);
        b[idx] = __float2bfloat16_rn(1.0f / (1.0f + expf(-x)));
    }
}

template <typename T>
__device__ __forceinline__ float Q4SigmoidMulToFloat(T value);

template <>
__device__ __forceinline__ float Q4SigmoidMulToFloat<float>(
        float value) {
    return value;
}

template <>
__device__ __forceinline__ float Q4SigmoidMulToFloat<half>(
        half value) {
    return __half2float(value);
}

template <>
__device__ __forceinline__ float Q4SigmoidMulToFloat<__nv_bfloat16>(
        __nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T Q4SigmoidMulToFromFloat(float value);

template <>
__device__ __forceinline__ float Q4SigmoidMulToFromFloat<float>(
        float value) {
    return value;
}

template <>
__device__ __forceinline__ half Q4SigmoidMulToFromFloat<half>(
        float value) {
    return __float2half_rn(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16
Q4SigmoidMulToFromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

template <typename T>
__device__ __forceinline__ T Q4SigmoidMulToProbability(T value);

template <>
__device__ __forceinline__ float Q4SigmoidMulToProbability<float>(
        float value) {
    // Match Q4SigmoidKernel(float), including its literal types.
    return 1.0 / (1.0 + expf(-value));
}

template <>
__device__ __forceinline__ half Q4SigmoidMulToProbability<half>(
        half value) {
#ifdef CUDA_NO_TENSOR_CORE
    const float x = __half2float(value);
    return __float2half_rn(1.0 / (1.0 + expf(-x)));
#else
    return __hdiv(__float2half(1.0f),
                  __hadd(__float2half(1.0f), hexp(-value)));
#endif
}

template <>
__device__ __forceinline__ __nv_bfloat16
Q4SigmoidMulToProbability<__nv_bfloat16>(__nv_bfloat16 value) {
    const float x = __bfloat162float(value);
    return __float2bfloat16_rn(1.0f / (1.0f + expf(-x)));
}

template <typename T>
__device__ __forceinline__ T Q4SigmoidMulToProduct(T value,
                                                        T probability);

template <>
__device__ __forceinline__ float Q4SigmoidMulToProduct<float>(
        float value, float probability) {
    return value * probability;
}

template <>
__device__ __forceinline__ half Q4SigmoidMulToProduct<half>(
        half value, half probability) {
#ifdef CUDA_NO_TENSOR_CORE
    return __float2half_rn(
        __half2float(value) * __half2float(probability));
#else
    return __hmul(value, probability);
#endif
}

template <>
__device__ __forceinline__ __nv_bfloat16
Q4SigmoidMulToProduct<__nv_bfloat16>(
        __nv_bfloat16 value, __nv_bfloat16 probability) {
    return __float2bfloat16_rn(
        __bfloat162float(value) * __bfloat162float(probability));
}

template <typename InputT, typename GateT>
__global__ void Q4SigmoidMulToKernel(
        InputT *input, const GateT *gate, int len, int gateLen,
        int channelLen) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        const int gateIndex = gateLen == 1 ? 0 :
            (gateLen == len ? idx : idx / channelLen);
        const GateT gateProbability =
            Q4SigmoidMulToProbability(gate[gateIndex]);
        const InputT inputProbability =
            Q4SigmoidMulToFromFloat<InputT>(
                Q4SigmoidMulToFloat(gateProbability));
        input[idx] = Q4SigmoidMulToProduct(
            input[idx], inputProbability);
    }
}

// Broadcast one FP32 gate over a contiguous row. Only the gate owner
// evaluates the promoted sigmoid; the vector products retain FP32 rounding.
__global__ void Q4SigmoidMulRowsKernel(float4 *input, const float *gate, int vectors) {
    const int row = blockIdx.x;
    __shared__ float probability;
    if (threadIdx.x == 0) probability = Q4SigmoidMulToProbability(gate[row]);
    __syncthreads();
    float4 *values = input + size_t(row) * vectors;
    for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
        const float4 v = values[i];
        values[i] = {v.x * probability, v.y * probability, v.z * probability, v.w * probability};
    }
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)

// Aligned BF16 vectors preserve the scalar rounding points for residuals and gates.
template<bool SIGMOID>
__global__ void Q4BFloat16ElementwisePackedKernel(
        __nv_bfloat16 *input, const __nv_bfloat16 *other, int len, __nv_bfloat16 alpha) {
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (index >= len) return;
    union Packed { uint2 raw; __nv_bfloat16 values[4]; } a, b, y;
    a.raw = *reinterpret_cast<const uint2 *>(input + index);
    b.raw = *reinterpret_cast<const uint2 *>(other + index);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (SIGMOID) {
            y.values[i] = Q4SigmoidMulToProduct(
                a.values[i], Q4SigmoidMulToProbability(b.values[i]));
        } else {
            y.values[i] = __float2bfloat16_rn(__bfloat162float(a.values[i]) +
                __bfloat162float(b.values[i]) * __bfloat162float(alpha));
        }
    }
    *reinterpret_cast<uint2 *>(input + index) = y.raw;
}
#endif

__device__ __forceinline__ float softplus_fast(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return __expf(x);
    }
    return __logf(1.0f + __expf(x));
}

__global__ void Q4MambaSoftplusKernel(float* inputData, float *outputData, float *aLog, float *dtBias, int channels, float outputScale) {
    int o = blockIdx.x;
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        outputData[o * channels + i] = outputScale * -expf((double)aLog[i]) * Q4Softplus(inputData[o * channels + i] + dtBias[i]);
    }
}

__global__ void Q4MambaSoftplusKernel(half* inputData, half *outputData, float *aLog, float *dtBias, int channels, float outputScale) {
    int o = blockIdx.x;
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        outputData[o * channels + i] = __float2half(outputScale * -exp((double)aLog[i]) * Q4Softplus(__half2float(inputData[o * channels + i]) + dtBias[i]));
    }
}

__global__ void Q4MambaSoftplusKernel(__nv_bfloat16* inputData, __nv_bfloat16* outputData,
                                         float* aLog, float* dtBias, int channels, float outputScale) {
    int o = blockIdx.x;
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        int idx = o * channels + i;
        outputData[idx] = __float2bfloat16_rn(outputScale * -expf(aLog[i]) *
            Q4Softplus(__bfloat162float(inputData[idx]) + dtBias[i]));
    }
}

__global__ void Q4SigmoidMambaSoftplusKernel(float *sigmoidData, const float *softplusInputData, float *softplusOutputData,
                                                  const float *aLog, const float *dtBias, int channels) {
    int o = blockIdx.x;
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        int idx = o * channels + i;
        float x = sigmoidData[idx];
        sigmoidData[idx] = 1.0f / (1.0f + expf(-x));
        softplusOutputData[idx] = -expf((double)aLog[i]) * Q4Softplus(softplusInputData[idx] + dtBias[i]);
    }
}

__global__ void Q4SigmoidMambaSoftplusKernel(half *sigmoidData, const half *softplusInputData, half *softplusOutputData,
                                                  const float *aLog, const float *dtBias, int channels) {
    int o = blockIdx.x;
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        int idx = o * channels + i;
#ifdef CUDA_NO_TENSOR_CORE
        float x = __half2float(sigmoidData[idx]);
        sigmoidData[idx] = __float2half(1.0f / (1.0f + expf(-x)));
#else
        half x = sigmoidData[idx];
        sigmoidData[idx] = __hdiv(__float2half(1.0f), __hadd(__float2half(1.0f), hexp(-x)));
#endif
        softplusOutputData[idx] = __float2half(-exp((double)aLog[i]) * Q4Softplus(__half2float(softplusInputData[idx]) + dtBias[i]));
    }
}

__global__ void Q4SigmoidMambaSoftplusKernel(
        __nv_bfloat16* sigmoidData, const __nv_bfloat16* softplusInputData,
        __nv_bfloat16* softplusOutputData, const float* aLog, const float* dtBias, int channels) {
    int o = blockIdx.x;
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        int idx = o * channels + i;
        float x = __bfloat162float(sigmoidData[idx]);
        sigmoidData[idx] = __float2bfloat16_rn(1.0f / (1.0f + expf(-x)));
        softplusOutputData[idx] = __float2bfloat16_rn(-expf(aLog[i]) *
            Q4Softplus(__bfloat162float(softplusInputData[idx]) + dtBias[i]));
    }
}

__global__ void Q4SigmoidMambaSoftplusCombinedHalfKernel(
        const half *inputData, half *sigmoidOutputData,
        half *softplusOutputData, const float *aLog,
        const float *dtBias, int inputChannels,
        int baOffset, int channels) {
    int o = blockIdx.x;
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        int inputIdx = o * inputChannels + baOffset + i;
        int outputIdx = o * channels + i;
#ifdef CUDA_NO_TENSOR_CORE
        float x = __half2float(inputData[inputIdx]);
        sigmoidOutputData[outputIdx] =
            __float2half(1.0f / (1.0f + expf(-x)));
#else
        half x = inputData[inputIdx];
        sigmoidOutputData[outputIdx] =
            __hdiv(__float2half(1.0f),
                   __hadd(__float2half(1.0f), hexp(-x)));
#endif
        softplusOutputData[outputIdx] = __float2half(
            -exp((double)aLog[i]) *
            Q4Softplus(__half2float(inputData[inputIdx + channels]) +
                     dtBias[i]));
    }
}

__global__ void Q4SwigluKernel(float* __restrict__ a, float* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int id = idx / mid * spatial + idx % mid;
        float x = a[id], y = a[id + mid];
        b[idx] = (x / (1.0f + expf(-x))) * y;
    }
}

__global__ void Q4SwigluKernel(half* __restrict__ a, half* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int id = idx / mid * spatial + idx % mid;
#ifdef CUDA_NO_TENSOR_CORE
        float x = __half2float(a[id]), y = __half2float(a[id + mid]);
        b[idx] = __float2half((x / (1.0 + expf(-x))) * y);
#else
        half x = a[id], y = a[id + mid];
        b[idx] = __hmul(__hdiv(x, __hadd(__float2half(1.0), hexp(-x))), y);
#endif
    }
}

#if !defined(CUDA_NO_TENSOR_CORE) && !defined(USE_ROCM)
struct alignas(16) Q4SwigluHalf8 {
    half2 pair[4];
};

// One CTA owns a complete row, so the two inputs and the output are all
// contiguous. Match the scalar FP16 rounding at every operation.
static __global__ void Q4SwigluPrefillHalf8(const Q4SwigluHalf8 *input,
                                                  Q4SwigluHalf8 *output, int width) {
    const size_t row = size_t(blockIdx.x) * width;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        const auto gate = input[2 * row + col];
        auto up = input[2 * row + width + col];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const half2 denom = __hadd2(__float2half2_rn(1.f), h2exp(__hneg2(gate.pair[i])));
            up.pair[i] = __hmul2(__h2div(gate.pair[i], denom), up.pair[i]);
        }
        output[row + col] = up;
    }
}
#endif

__global__ void Q4SwigluKernel(__nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int id = idx / mid * spatial + idx % mid;
        float x = __bfloat162float(a[id]), y = __bfloat162float(a[id + mid]);
        b[idx] = __float2bfloat16((x / (1.0f + expf(-x))) * y);
    }
}

// Four adjacent outputs share address arithmetic and use aligned vector loads.
__global__ void Q4SwigluBFloat16PackedKernel(
        const __nv_bfloat16 *input, __nv_bfloat16 *output, int len, int spatial, int mid) {
    const int index=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    if (index>=len) return;
    const int source=index/mid*spatial+index%mid;
    union Packed { uint2 raw; __nv_bfloat16 values[4]; } a, b, result;
    a.raw=*reinterpret_cast<const uint2 *>(input+source);
    b.raw=*reinterpret_cast<const uint2 *>(input+source+mid);
#pragma unroll
    for (int i=0;i<4;++i) {
        float x=__bfloat162float(a.values[i]), y=__bfloat162float(b.values[i]);
        result.values[i]=__float2bfloat16_rn((x/(1.0f+expf(-x)))*y);
    }
    *reinterpret_cast<uint2 *>(output+index)=result.raw;
}

__global__ void Q4GegluKernel(float* __restrict__ a, float* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int id = idx / mid * spatial + idx % mid;
        float gate = a[id], up = a[id + mid];
        b[idx] = gate * 0.5f * (1.0f + erff(gate / 1.41421356237f)) * up;
    }
}

__global__ void Q4GegluKernel(half* __restrict__ a, half* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int id = idx / mid * spatial + idx % mid;
        float gate = __half2float(a[id]), up = __half2float(a[id + mid]);
        b[idx] = __float2half(gate * 0.5f * (1.0f + erff(gate / 1.41421356237f)) * up);
    }
}

__global__ void Q4GegluKernel(__nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int id = idx / mid * spatial + idx % mid;
        float gate = __bfloat162float(a[id]), up = __bfloat162float(a[id + mid]);
        b[idx] = __float2bfloat16(gate * 0.5f * (1.0f + erff(gate / 1.41421356237f)) * up);
    }
}

// CrossSwiglu: 交替存储格式, y[i] = x[i*2+1] * silu(x[i*2])
__global__ void Q4CrossSwigluKernel(float* __restrict__ a, float* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int outer = idx / mid;
        int inner = idx % mid;
        int id = outer * spatial + inner * 2;
        float x = a[id], y = a[id + 1];
        b[idx] = (x / (1.0f + expf(-x))) * y;
    }
}

__global__ void Q4CrossSwigluKernel(half* __restrict__ a, half* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int outer = idx / mid;
        int inner = idx % mid;
        int id = outer * spatial + inner * 2;
#ifdef CUDA_NO_TENSOR_CORE
        float x = __half2float(a[id]), y = __half2float(a[id + 1]);
        b[idx] = __float2half((x / (1.0 + expf(-x))) * y);
#else
        half x = a[id], y = a[id + 1];
        b[idx] = __hmul(__hdiv(x, __hadd(__float2half(1.0), hexp(-x))), y);
#endif
    }
}

__global__ void Q4CrossSwigluKernel(__nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b, int len, int spatial, int mid) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        int outer = idx / mid;
        int inner = idx % mid;
        int id = outer * spatial + inner * 2;
        float x = __bfloat162float(a[id]), y = __bfloat162float(a[id + 1]);
        b[idx] = __float2bfloat16((x / (1.0f + expf(-x))) * y);
    }
}

__global__ void Q4AddKernel(float* a, float *b, float v, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        b[idx] = a[idx] + v;
    }
}

__global__ void Q4AddKernel(half* a, half *b, half v, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
#ifdef CUDA_NO_TENSOR_CORE
        b[idx] = __float2half(__half2float(a[idx]) + __half2float(v));
#else
        b[idx] = __hadd(a[idx], v);
#endif
    }
}

template <typename T>
__global__ void Q4CopyKernel(const T *src, T *dst, uint64_t count) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride)
        dst[i] = src[i];
}

__global__ void Q4MulKernel(float* a, float *b, float v, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        b[idx] = a[idx] * v;
    }
}

#ifndef USE_ROCM
void Q4CudaV41IndexWeightKernels(void *&convert, void *&multiply) {
    convert = (void *)Q4CudaBF162FloatKernel;
    multiply = (void *)static_cast<void (*)(float *, float *, float, int)>(Q4MulKernel);
}
#endif

__global__ void Q4MulKernel(half* a, half *b, half v, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
#ifdef CUDA_NO_TENSOR_CORE
        b[idx] = __float2half(__half2float(a[idx]) * __half2float(v));
#else
        b[idx] = __hmul(a[idx], v);
#endif
    }
}

__global__ void Q4MulKernel(__nv_bfloat16 *a, __nv_bfloat16 *b,
                                 __nv_bfloat16 v, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        b[idx] = __float2bfloat16_rn(
            __bfloat162float(a[idx]) * __bfloat162float(v));
    }
}

template <int THREAD_PER_BLOCK>
__global__ void Q4MulBatchKernel(float** pointer, int batch, float v) {
    float *input = pointer[blockIdx.x];
    float *output = pointer[blockIdx.x + batch];
    int len = (int)((unsigned long long)pointer[blockIdx.x + batch * 2]);
    for (int i = threadIdx.x; i < len; i += THREAD_PER_BLOCK) {
        output[i] = input[i] * v;
    }
}


__global__ void Q4ReduceKernel(float *output, float* input, int len, int threadNum) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        output[idx] = 0;
        for (int i = 0; i < threadNum; i++) {
            output[idx] += input[idx + i * len];
        }
    }
}

__global__ void Q4ReduceKernel(half *output, half* input, int len, int threadNum) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        output[idx] = (half)0;
        for (int i = 0; i < threadNum; i++) {
            output[idx] = __hadd(output[idx], input[idx + i * len]);
        }
    }
}

__global__ void Q4ReduceKernel(__nv_bfloat16 *output, __nv_bfloat16 *input, int len, int threadNum) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float value = 0.0f;
        for (int i = 0; i < threadNum; i++) {
            value += __bfloat162float(input[idx + i * len]);
        }
        output[idx] = __float2bfloat16_rn(value);
    }
}

__global__ void Q4AddToKernel(float* a, float *b, float alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        a[idx] += b[idx] * alpha;
    }
}

__global__ void Q4AddToKernel(half* a, half *b, half alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
#ifdef CUDA_NO_TENSOR_CORE
        a[idx] = __float2half(__half2float(a[idx]) + __half2float(b[idx]) * __half2float(alpha));
#else
        a[idx] = __hadd(a[idx], __hmul(b[idx], alpha));
#endif
    }
}

#ifndef CUDA_NO_TENSOR_CORE
template <bool UnitAlpha>
__global__ void Q4AddToHalfVec8Kernel(uint4 *__restrict__ a, const uint4 *__restrict__ b, half alpha, int len8) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len8) {
        uint4 va = a[idx];
        const uint4 vb = b[idx];
        half2 *ha = reinterpret_cast<half2 *>(&va);
        const half2 *hb = reinterpret_cast<const half2 *>(&vb);
        if constexpr (UnitAlpha) {
            ha[0] = __hadd2(ha[0], hb[0]);
            ha[1] = __hadd2(ha[1], hb[1]);
            ha[2] = __hadd2(ha[2], hb[2]);
            ha[3] = __hadd2(ha[3], hb[3]);
        } else {
            const half2 a2 = __half2half2(alpha);
            ha[0] = __hadd2(ha[0], __hmul2(hb[0], a2));
            ha[1] = __hadd2(ha[1], __hmul2(hb[1], a2));
            ha[2] = __hadd2(ha[2], __hmul2(hb[2], a2));
            ha[3] = __hadd2(ha[3], __hmul2(hb[3], a2));
        }
        a[idx] = va;
    }
}
#endif

__global__ void Q4AddToKernel(__nv_bfloat16* a, __nv_bfloat16 *b, __nv_bfloat16 alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        a[idx] = __float2bfloat16_rn(__bfloat162float(a[idx]) + __bfloat162float(b[idx]) * __bfloat162float(alpha));
    }
}

__global__ void Q4RepeatAddToKernel(
        float *output, const float *input, float alpha, int len,
        int outputStride, int inputStride) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        const int source =
            (idx / outputStride) * inputStride + idx % inputStride;
        output[idx] += input[source] * alpha;
    }
}

__global__ void Q4RepeatAddToKernel(
        half *output, const half *input, half alpha, int len,
        int outputStride, int inputStride) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        const int source =
            (idx / outputStride) * inputStride + idx % inputStride;
#ifdef CUDA_NO_TENSOR_CORE
        output[idx] = __float2half(
            __half2float(output[idx]) +
            __half2float(input[source]) * __half2float(alpha));
#else
        output[idx] = __hadd(output[idx], __hmul(input[source], alpha));
#endif
    }
}

__global__ void Q4RepeatAddToKernel(
        __nv_bfloat16 *output, const __nv_bfloat16 *input,
        __nv_bfloat16 alpha, int len,
        int outputStride, int inputStride) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        const int source =
            (idx / outputStride) * inputStride + idx % inputStride;
        output[idx] = __float2bfloat16_rn(
            __bfloat162float(output[idx]) +
            __bfloat162float(input[source]) * __bfloat162float(alpha));
    }
}

__global__ void Q4MulToKernel(float* a, float *b, float alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        a[idx] *= b[idx] * alpha;
    }
}

__global__ void Q4MulToKernel(half* a, half *b, float alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
#ifdef CUDA_NO_TENSOR_CORE
        a[idx] = __float2half(__half2float(b[idx]) * alpha * __half2float(a[idx]));
#else
        a[idx] *= (half)((float)b[idx] * alpha);
#endif
    }
}

__global__ void Q4MulToKernel(__nv_bfloat16* a,
                                   __nv_bfloat16 *b,
                                   float alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        a[idx] = __float2bfloat16_rn(
            __bfloat162float(a[idx]) * __bfloat162float(b[idx]) * alpha);
    }
}

__global__ void Q4MulSingleToKernel(float* a, float *b, float alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        a[idx] *= b[0] * alpha;
    }
}

__global__ void Q4MulSingleToKernel(half* a, half *b, float alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
#ifdef CUDA_NO_TENSOR_CORE
        a[idx] = __float2half(__half2float(b[0]) * alpha * __half2float(a[idx]));
#else
        a[idx] *= (half)((float)b[0] * alpha);
#endif
    }
}

__global__ void Q4MulSingleToKernel(__nv_bfloat16* a,
                                         __nv_bfloat16 *b,
                                         float alpha, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        a[idx] = __float2bfloat16_rn(
            __bfloat162float(a[idx]) * __bfloat162float(b[0]) * alpha);
    }
}

__global__ void Q4ChannelMulToKernel(float* a, float *b, float alpha, int len, int channelLen) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        a[idx] *= b[idx / channelLen] * alpha;
    }
}

__global__ void Q4ChannelMulToKernel(half* a, half *b, float alpha, int len, int channelLen) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
#ifdef CUDA_NO_TENSOR_CORE
        a[idx] = __float2half(__half2float(b[idx / channelLen]) * alpha * __half2float(a[idx]));
#else
        a[idx] *= (half)((float)b[idx / channelLen] * alpha);
#endif
    }
}

__global__ void Q4ChannelMulToKernel(__nv_bfloat16* a,
                                          __nv_bfloat16 *b,
                                          float alpha, int len,
                                          int channelLen) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        a[idx] = __float2bfloat16_rn(
            __bfloat162float(a[idx]) *
            __bfloat162float(b[idx / channelLen]) * alpha);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RepeatPenaltyKernel(float* input, float *penalty, float *penaltyScaleData, int tokens, int vocabs) {
    unsigned int bid = blockIdx.x;
    input += bid * vocabs;
    penalty += bid * tokens;
    float scale = penaltyScaleData[bid];
    for (int i = threadIdx.x; i < tokens; i += THREAD_PER_BLOCK) {
        int token = (int)(penalty[i] + 1e-6);
        if (token >= 0) {
            input[token] = input[token] < 0 ? input[token] * scale : input[token] / scale;
        }
    }
}

template <int THREAD_PER_BLOCK>
__global__ void Q4TransposeByRowKernel(uint8_t *dst, uint8_t *ori, int n, int m, int k) {
    int row = blockIdx.x / m, col = blockIdx.x % m;
    uint8_t *curInput = ori + (row * m + col) * k;
    uint8_t *curOutput = dst + (col * n + row) * k;
    for (int i = threadIdx.x; i < k; i += THREAD_PER_BLOCK) {
        curOutput[i] = curInput[i];
    }
}

template <int THREAD_PER_BLOCK, typename Pack = uint8_t>
__global__ void Q4TransposeLastTwoByBatchKernel(
        uint8_t *dst, const uint8_t *ori, int batch, int n, int m, int k) {
    int batchIndex = blockIdx.x / (n * m);
    int inner = blockIdx.x % (n * m);
    int row = inner / m;
    int col = inner % m;
    const uint8_t *curInput = ori +
        ((size_t(batchIndex) * n + row) * m + col) * k;
    uint8_t *curOutput = dst +
        ((size_t(batchIndex) * m + col) * n + row) * k;
    for (size_t i = size_t(blockIdx.y) * THREAD_PER_BLOCK + threadIdx.x;
         i < size_t(k) / sizeof(Pack); i += size_t(gridDim.y) * THREAD_PER_BLOCK) {
        ((Pack*)curOutput)[i] = ((const Pack*)curInput)[i];
    }
}

static void Q4LaunchBlockTranspose(void *dst, const void *src,
                                      int batch, int n, int m, int rowBytes) {
    // Wide contiguous blocks need multiple CTAs per row. Preserve the byte
    // fallback for short rows and unaligned tensor views of any data type.
    if (rowBytes >= 4096 && rowBytes % 16 == 0 &&
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15) == 0) {
        const unsigned tiles = std::min<size_t>((size_t(rowBytes) + 4095) / 4096, 65535);
        Q4TransposeLastTwoByBatchKernel<256, uint4>
            <<<dim3(batch * n * m, tiles), 256, 0, cudaStreamPerThread>>>(
                (uint8_t*)dst, (const uint8_t*)src, batch, n, m, rowBytes);
    } else {
        Q4TransposeLastTwoByBatchKernel<256>
            <<<batch * n * m, 256, 0, cudaStreamPerThread>>>(
                (uint8_t*)dst, (const uint8_t*)src, batch, n, m, rowBytes);
    }
}

// The Qwen3.5 MTP verify path transposes [1, 4, channels] to
// [1, channels, 4], then performs the inverse transpose after conv1d.  Moving
// four 16-bit values per thread keeps both the strided side and the packed side
// coalesced without launching one CUDA block per scalar element.
__global__ void Q4TransposeN4HalfKernel(
        uint16_t *dst, const uint16_t *ori, int batch, int m) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * m;
    if (index >= total) {
        return;
    }
    int batchIndex = index / m;
    int col = index - batchIndex * m;
    const uint16_t *input = ori + batchIndex * 4 * m + col;
    uint2 value;
    value.x = (uint32_t)input[0] | ((uint32_t)input[m] << 16);
    value.y = (uint32_t)input[2 * m] | ((uint32_t)input[3 * m] << 16);
    ((uint2*)dst)[index] = value;
}

__global__ void Q4TransposeM4HalfKernel(
        uint16_t *dst, const uint16_t *ori, int batch, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * n;
    if (index >= total) {
        return;
    }
    int batchIndex = index / n;
    int row = index - batchIndex * n;
    uint2 value = ((const uint2*)ori)[index];
    uint16_t value0 = (uint16_t)value.x;
    uint16_t value1 = (uint16_t)(value.x >> 16);
    uint16_t value2 = (uint16_t)value.y;
    uint16_t value3 = (uint16_t)(value.y >> 16);
    uint16_t *output = dst + batchIndex * 4 * n + row;
    output[0] = value0;
    output[n] = value1;
    output[2 * n] = value2;
    output[3 * n] = value3;
}

template <typename T>
__global__ void Q4TransposeLastTwoElementKernel(
        T *dst, const T *ori, int n, int m, int len) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= len) {
        return;
    }
    int batchIndex = index / (n * m);
    int inner = index - batchIndex * n * m;
    int row = inner / m;
    int col = inner - row * m;
    dst[(batchIndex * m + col) * n + row] = ori[index];
}

static bool Q4LaunchTransposeLastTwo(
        void *dst, const void *ori, int batch, int n, int m,
        int unitSize, cudaStream_t stream) {
    int len = batch * n * m;
    int blocks = (len + 255) / 256;
    if (unitSize == 2 && n == 4) {
        int packedBlocks = (batch * m + 255) / 256;
        Q4TransposeN4HalfKernel<<<packedBlocks, 256, 0, stream>>>(
            (uint16_t*)dst, (const uint16_t*)ori, batch, m);
    } else if (unitSize == 2 && m == 4) {
        int packedBlocks = (batch * n + 255) / 256;
        Q4TransposeM4HalfKernel<<<packedBlocks, 256, 0, stream>>>(
            (uint16_t*)dst, (const uint16_t*)ori, batch, n);
    } else if (unitSize == 4) {
        Q4TransposeLastTwoElementKernel<uint32_t>
            <<<blocks, 256, 0, stream>>>(
                (uint32_t*)dst, (const uint32_t*)ori, n, m, len);
    } else if (unitSize == 2) {
        Q4TransposeLastTwoElementKernel<uint16_t>
            <<<blocks, 256, 0, stream>>>(
                (uint16_t*)dst, (const uint16_t*)ori, n, m, len);
    } else if (unitSize == 1) {
        Q4TransposeLastTwoElementKernel<uint8_t>
            <<<blocks, 256, 0, stream>>>(
                (uint8_t*)dst, (const uint8_t*)ori, n, m, len);
    } else {
        return false;
    }
    return true;
}

template <typename T>
__global__ void Q4PermuteKernel(T *dst, T *ori, int *temp, int axisLen, int len) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < len) {
        int old = 0;
        int idx = i;
        for (int j = 0; j < axisLen; ++j) {
            int order = temp[j];
            old += (idx / temp[j + 2 * axisLen]) * temp[order + 1 * axisLen];
            idx %= temp[j + 2 * axisLen];
        }
        dst[i] = ori[old];
    }
}

__global__ void Q4LlamaRotatePosition2DKernel(float *data, float *positionIds, float *sin, float *cos,
                                                   int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int rotateDim) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int b = o / len;
    int j = threadIdx.x;
    int index = (int) (positionIds[b * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    float *d = (float *) data + o * spatial + j;
    int i = blockIdx.x % n;
    float va = d[i * m], vb = d[i * m + m / 2];
    d[i * m] = va * curCos - vb * curSin;
    d[i * m + m / 2] = va * curSin + vb * curCos;
}

__global__ void Q4LlamaRotatePosition2DKernel(half *data, float *positionIds, float *sin, float *cos,
                                                   int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int rotateDim) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int b = o / len;
    int j = threadIdx.x;
    int index = (int) (positionIds[b * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    half *d = (half *) data + o * spatial + j;
    int i = blockIdx.x % n;
    float va = __half2float(d[i * m]), vb = __half2float(d[i * m + m / 2]);
    d[i * m] = __float2half(va * curCos - vb * curSin);
    d[i * m + m / 2] = __float2half(va * curSin + vb * curCos);
}

__global__ void Q4LlamaRotatePosition2DKernel(__nv_bfloat16 *data, float *positionIds, float *sin, float *cos,
                                                   int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int rotateDim) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int b = o / len;
    int j = threadIdx.x;
    int index = (int) (positionIds[b * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    __nv_bfloat16 *d = (__nv_bfloat16 *) data + o * spatial + j;
    int i = blockIdx.x % n;
    float va = __bfloat162float(d[i * m]), vb = __bfloat162float(d[i * m + m / 2]);
    d[i * m] = __float2bfloat16(va * curCos - vb * curSin);
    d[i * m + m / 2] = __float2bfloat16(va * curSin + vb * curCos);
}

template<class T>
__global__ void Q4RopeEncodingKernel(T *data, float *positionIds,
                                                   int len, int bs, int spatial, int n, int m, int partStride, int rotateDim,
                                                   float ropeTheta, float ropeScale, bool preciseFreq) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int b = o / len;
    int j = threadIdx.x;
    int halfDim = rotateDim / 2;
    int index = (int) (positionIds[b * partStride + l]);
    float position = (float)index / ropeScale;
    float freq = preciseFreq ? Q4PreciseRopeAngle(position, j, rotateDim, ropeTheta)
                             : position / powf(ropeTheta, (float)(2 * j) / rotateDim);
    float curSin = sinf(freq);
    float curCos = cosf(freq);
    T *d = data + o * spatial + j;
    int i = blockIdx.x % n;
    Q4RopePair(d[i * m], d[i * m + halfDim], curCos, curSin,
                   d[i * m], d[i * m + halfDim]);
}


__global__ void Q4InterleavedRopeKernel(float *data, float *positionIds,
                                                   int len, int spatial, int n, int m, int positionStride, int rotateDim,
                                                   int sectionH, int sectionW, float ropeTheta, float ropeScale) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int j = threadIdx.x;
    int half = rotateDim / 2;
    int row = 0;
    if (j % 3 == 1 && j < sectionH * 3) {
        row = 1;
    } else if (j % 3 == 2 && j < sectionW * 3) {
        row = 2;
    }
    float position = positionIds[row * positionStride + l] / ropeScale;
    float freq = position / powf(ropeTheta, (float)(2 * j) / rotateDim);
    float curSin = sinf(freq);
    float curCos = cosf(freq);
    float *d = (float *) data + o * spatial + j;
    int i = blockIdx.x % n;
    float va = d[i * m], vb = d[i * m + half];
    d[i * m] = va * curCos - vb * curSin;
    d[i * m + half] = va * curSin + vb * curCos;
}

__global__ void Q4InterleavedRopeKernel(half *data, float *positionIds,
                                                   int len, int spatial, int n, int m, int positionStride, int rotateDim,
                                                   int sectionH, int sectionW, float ropeTheta, float ropeScale) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int j = threadIdx.x;
    int half_dim = rotateDim / 2;
    int row = 0;
    if (j % 3 == 1 && j < sectionH * 3) {
        row = 1;
    } else if (j % 3 == 2 && j < sectionW * 3) {
        row = 2;
    }
    float position = positionIds[row * positionStride + l] / ropeScale;
    float freq = position / powf(ropeTheta, (float)(2 * j) / rotateDim);
    float curSin = sinf(freq);
    float curCos = cosf(freq);
    half *d = (half *) data + o * spatial + j;
    int i = blockIdx.x % n;
    float va = __half2float(d[i * m]), vb = __half2float(d[i * m + half_dim]);
    d[i * m] = __float2half(va * curCos - vb * curSin);
    d[i * m + half_dim] = __float2half(va * curSin + vb * curCos);
}

__global__ void Q4InterleavedRopeKernel(__nv_bfloat16 *data, float *positionIds,
                                                   int len, int spatial, int n, int m, int positionStride, int rotateDim,
                                                   int sectionH, int sectionW, float ropeTheta, float ropeScale) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int j = threadIdx.x;
    int half_dim = rotateDim / 2;
    int row = 0;
    if (j % 3 == 1 && j < sectionH * 3) {
        row = 1;
    } else if (j % 3 == 2 && j < sectionW * 3) {
        row = 2;
    }
    float position = positionIds[row * positionStride + l] / ropeScale;
    float freq = position / powf(ropeTheta, (float)(2 * j) / rotateDim);
    float curSin = sinf(freq);
    float curCos = cosf(freq);
    __nv_bfloat16 *d = (__nv_bfloat16 *) data + o * spatial + j;
    int i = blockIdx.x % n;
    float va = __bfloat162float(d[i * m]), vb = __bfloat162float(d[i * m + half_dim]);
    d[i * m] = __float2bfloat16(va * curCos - vb * curSin);
    d[i * m + half_dim] = __float2bfloat16(va * curSin + vb * curCos);
}

__global__ void Q4LlamaRotatePosition2DPartKernel(float *data, float *positionIds, float *sin, float *cos,
                                                   int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int part) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int b = o / len;
    int j = threadIdx.x;
    int index = (int) (positionIds[b * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    float *d = (float *) data + o * spatial + j;
    int i = blockIdx.x % n;
    float va = d[i * m], vb = d[i * m + part / 2];
    d[i * m] = va * curCos - vb * curSin;
    d[i * m + part / 2] = va * curSin + vb * curCos;
}

__global__ void Q4LlamaRotatePosition2DPartKernel(half *data, float *positionIds, float *sin, float *cos,
                                                   int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int part) {
    int o = (blockIdx.x / n);
    int l = o % len;
    int b = o / len;
    int j = threadIdx.x;
    int index = (int) (positionIds[b * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    half *d = (half *) data + o * spatial + j;
    int i = blockIdx.x % n;
    float va = __half2float(d[i * m]), vb = __half2float(d[i * m + part / 2]);
    d[i * m] = __float2half(va * curCos - vb * curSin);
    d[i * m + part / 2] = __float2half(va * curSin + vb * curCos);
}


__global__ void Q4NearlyRotatePosition2DKernel(float *data, float *positionIds, float *sin, float *cos,
                                                    int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int rotateDim) {
    int o = (blockIdx.x / n);
    int l = o / bs;
    int b = o % bs;
    int j = threadIdx.x;
    int index = (int) (positionIds[b * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    float *d = (float *) data + o * spatial + j * 2;
    int i = blockIdx.x % n;
    float va = d[i * m], vb = d[i * m + 1];
    d[i * m] = va * curCos - vb * curSin;
    d[i * m + 1] = va * curSin + vb * curCos;
}

__global__ void Q4NearlyRotatePosition2DKernel(half *data, float *positionIds, float *sin, float *cos,
                                                    int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int rotateDim) {
    int o = (blockIdx.x / n);
    int l = o / bs;
    int b = o % bs;
    int j = threadIdx.x;
    int index = (int) (positionIds[b * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    half *d = (half *) data + o * spatial + j * 2;
    int i = blockIdx.x % n;
    float va = __half2float(d[i * m]), vb = __half2float(d[i * m + 1]);
    d[i * m] = __float2half(va * curCos - vb * curSin);
    d[i * m + 1] = __float2half(va * curSin + vb * curCos);
}

__global__ void Q4NearlyRotatePosition2DKernel(__nv_bfloat16 *data, float *positionIds, float *sin, float *cos,
                                                    int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int rotateDim) {
    int o = (blockIdx.x / n);
    int l = o / bs;
    int b = o % bs;
    int j = threadIdx.x;
    int index = (int) (positionIds[b * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    __nv_bfloat16 *d = data + o * spatial + j * 2;
    int i = blockIdx.x % n;
    float va = __bfloat162float(d[i * m]);
    float vb = __bfloat162float(d[i * m + 1]);
    float ac = __bfloat162float(__float2bfloat16_rn(va * curCos));
    float pairSin = __bfloat162float(__float2bfloat16_rn(vb * curSin));
    float as = __bfloat162float(__float2bfloat16_rn(va * curSin));
    float pairCos = __bfloat162float(__float2bfloat16_rn(vb * curCos));
    d[i * m] = __float2bfloat16_rn(ac - pairSin);
    d[i * m + 1] = __float2bfloat16_rn(as + pairCos);
}

__global__ void Q4RotatePosition2DKernel(float *data, float *positionIds, float *sin, float *cos,
                                              int len, int bs, int spatial, int n, int m, int partStride, int sinCosStride, int rotateDim) {
    int o = (blockIdx.x / n) / 2;
    int l = o / bs;
    int b = o % bs;
    int part = (blockIdx.x / n) % 2;
    int j = threadIdx.x;
    int index = (int) (positionIds[(b * 2 + part) * partStride + l]);

    float curSin = sin[index * sinCosStride + j];
    float curCos = cos[index * sinCosStride + j];
    float *d = (float *) data + o * spatial + part * m / 2 + j;
    int i = blockIdx.x % n;
    float va = d[i * m], vb = d[i * m + m / 4];
    d[i * m] = va * curCos - vb * curSin;
    d[i * m + m / 4] = va * curSin + vb * curCos;
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RMSNormKernelInner1(float *input, float *weight, float *output, int outer, int channels, float eps) {
    int o = blockIdx.x;
    input = input + o * channels;
    output = output + o * channels;

    constexpr int WARP_SIZE = 32;
    constexpr int NUM_WARPS = THREAD_PER_BLOCK / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS > 0 ? NUM_WARPS : 1];
    __shared__ float scale;

    unsigned int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    // 1. 向量化加载 (float4)，每个线程累加平方和
    int f4_channels = channels / 4;
    const float4 *input_f4 = reinterpret_cast<const float4 *>(input);
    float sum2 = 0.0f;
    for (int i = tid; i < f4_channels; i += THREAD_PER_BLOCK) {
        float4 v = input_f4[i];
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    // 处理尾部元素
    int tail_start = f4_channels * 4;
    for (int i = tail_start + tid; i < channels; i += THREAD_PER_BLOCK) {
        float x = input[i];
        sum2 += x * x;
    }

    // 2. Warp shuffle reduction
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    if (THREAD_PER_BLOCK > WARP_SIZE) {
        if (lane_id == 0) {
            warp_sums[warp_id] = sum2;
        }
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
            if (lane_id == 0) {
                scale = rsqrtf(val / channels + eps);
            }
        }
        __syncthreads();
    } else {
        // 只有一个 warp 的情况
        if (tid == 0) {
            scale = rsqrtf(sum2 / channels + eps);
        }
        __syncthreads();
    }

    // 3. 向量化写出
    float s = scale;
    float4 *output_f4 = reinterpret_cast<float4 *>(output);
    const float4 *weight_f4 = reinterpret_cast<const float4 *>(weight);
    for (int i = tid; i < f4_channels; i += THREAD_PER_BLOCK) {
        float4 v = input_f4[i];
        float4 w = weight_f4[i];
        float4 out_v;
        out_v.x = v.x * s * w.x;
        out_v.y = v.y * s * w.y;
        out_v.z = v.z * s * w.z;
        out_v.w = v.w * s * w.w;
        output_f4[i] = out_v;
    }
    for (int i = tail_start + tid; i < channels; i += THREAD_PER_BLOCK) {
        output[i] = input[i] * s * __ldg(&weight[i]);
    }
}

// Preserve the ordinary FP16 RMSNorm reduction and intermediate rounding,
// then apply the same RoPE helper without writing the normalized row to DRAM.
// One CTA owns a complete head; request/sequence counts only affect the grid.
struct Q4RopeFrequencies {
    float inverse[256]{};
};

// A captured kernel owns this small value argument. Frequencies depend only
// on the rotary shape/base, so no device allocation, position table or replay
// update is needed. Preserve the FP32 exponent and inverse rounding used by
// Q4PreciseRopeAngle and by the original host table.
static const Q4RopeFrequencies &Q4PreciseRopeFrequencies(int rotaryDim, float theta) {
    uint32_t thetaBits;
    std::memcpy(&thetaBits, &theta, sizeof(thetaBits));
    static thread_local std::map<std::pair<int, uint32_t>, Q4RopeFrequencies> cache;
    const auto key = std::make_pair(rotaryDim, thetaBits);
    auto found = cache.find(key);
    if (found != cache.end()) return found->second;
    Q4RopeFrequencies frequencies;
    for (int j = 0; j < rotaryDim / 2; ++j) {
        const float exponent = float(2 * j) / rotaryDim;
        frequencies.inverse[j] = float(1.0 / std::pow(double(theta), double(exponent)));
    }
    return cache.emplace(key, frequencies).first->second;
}

__global__ void Q4RMSNormRopeHalfKernel(
        half *data, const float *weight, const float *positions,
        int channels, int heads, int sequence, int positionStride,
        int rotateDim, float eps, float theta, float ropeScale,
        bool preciseFreq, Q4RopeFrequencies frequencies) {
    __shared__ float warpSums[2];
    const int tid = threadIdx.x, lane = tid & 31;
    half *row = data + size_t(blockIdx.x) * channels;
    const half2 *pairs = reinterpret_cast<const half2 *>(row);
    float sum = 0;
    for (int i = tid; i < channels / 2; i += 64) {
        const float2 v = __half22float2(pairs[i]);
        sum += v.x * v.x + v.y * v.y;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) warpSums[tid / 32] = sum;
    __syncthreads();
    const float scale = rsqrtf((warpSums[0] + warpSums[1]) / channels + eps);
    // Keep each rotation pair in registers. The preceding barrier completes
    // every reduction read before any lane overwrites its disjoint pair.
    const int token = blockIdx.x / heads;
    const int position = int(positions[(token / sequence) * positionStride + token % sequence]);
    const float scaledPosition = float(position) / ropeScale;
    for (int j = tid; j < rotateDim / 2; j += 64) {
        const float angle = preciseFreq
            ? __fmul_rn(scaledPosition, frequencies.inverse[j])
            : scaledPosition / powf(theta, float(2 * j) / rotateDim);
        const int other = j + rotateDim / 2;
        const half left = __float2half_rn(__half2float(row[j]) * scale * __ldg(weight + j));
        const half right = __float2half_rn(__half2float(row[other]) * scale * __ldg(weight + other));
        Q4RopePair(left, right, cosf(angle), sinf(angle), row[j], row[other]);
    }
    for (int j = rotateDim + tid; j < channels; j += 64)
        row[j] = __float2half_rn(__half2float(row[j]) * scale * __ldg(weight + j));
}

bool Q4CudaRMSNormRope(q4core::Data &input, q4core::Data &weight,
        const q4core::Data &positions, float eps, int rotateDim,
        float theta, float ropeScale, bool preciseFreq) {
    using namespace q4core;
    if (input.dims.size() != 4 || input.dataType != DataType::FLOAT16 ||
        weight.dataType != DataType::FLOAT32 || positions.dataType != DataType::FLOAT32 ||
        positions.dims.size() != 2 || input.dims.back() >= 512 ||
        (input.dims.back() & 1) || input.dims.back() < 2 ||
        rotateDim <= 0 || (rotateDim & 1) || rotateDim > input.dims.back() ||
        positions.dims[0] < input.dims[0] || positions.dims[1] < input.dims[1] ||
        weight.Count(0) != input.dims.back()) return false;
    const Data *operands[] = {&input, &weight, &positions};
    for (const Data *v : operands) {
        if (v->dataDevice != DataDevice::CUDA || !v->cudaData ||
            v->multiDeviceData || v->dataDeviceIds != input.dataDeviceIds ||
            v->strides.size() != v->dims.size()) return false;
        uint64_t stride = 1;
        for (int i = int(v->dims.size()) - 1; i >= 0; --i) {
            if (v->dims[i] <= 0 || v->strides[i] != stride) return false;
            stride *= v->dims[i];
        }
    }
    if (reinterpret_cast<uintptr_t>(input.cudaData) % alignof(half2)) return false;
    const uint64_t rows = input.Count(0) / input.dims.back();
    if (rows > 2147483647u) return false;
    Q4RMSNormRopeHalfKernel<<<rows, 64>>>(
        (half *)input.cudaData, (const float *)weight.cudaData,
        (const float *)positions.cudaData, input.dims[3], input.dims[2],
        input.dims[1], positions.dims[1], rotateDim, eps, theta, ropeScale, preciseFreq,
        preciseFreq ? Q4PreciseRopeFrequencies(rotateDim, theta) : Q4RopeFrequencies{});
    return true;
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RMSNormKernelInner1(half *input, float *weight, half *output, int outer, int channels, float eps) {
    int o = blockIdx.x;
    input = input + o * channels;
    output = output + o * channels;

    // 使用 warp shuffle reduction，仅需少量 shared memory 给跨 warp 汇总
    constexpr int WARP_SIZE = 32;
    constexpr int NUM_WARPS = THREAD_PER_BLOCK / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS];
    __shared__ float scale;

    unsigned int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    // 1. 向量化加载 (half2)，每个线程累加平方和
    int half2_channels = channels / 2;
    const half2 *input_h2 = reinterpret_cast<const half2 *>(input);
    float sum2 = 0.0f;
    for (int i = tid; i < half2_channels; i += THREAD_PER_BLOCK) {
        half2 v = input_h2[i];
        float2 fv = __half22float2(v);
        sum2 += fv.x * fv.x + fv.y * fv.y;
    }
    // 处理 channels 为奇数的尾部元素
    if (channels & 1) {
        int last = channels - 1;
        if (tid == 0) {
            float x = __half2float(input[last]);
            sum2 += x * x;
        }
    }

    // 2. Warp shuffle reduction
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    if (lane_id == 0) {
        warp_sums[warp_id] = sum2;
    }
    __syncthreads();

    // 跨 warp 汇总（由第一个 warp 完成）
    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            scale = rsqrtf(val / channels + eps);
        }
    }
    __syncthreads();

    // 3. 向量化写出
    float s = scale;
    half2 *output_h2 = reinterpret_cast<half2 *>(output);
    for (int i = tid; i < half2_channels; i += THREAD_PER_BLOCK) {
        half2 v = input_h2[i];
        float2 fv = __half22float2(v);
        float w0 = __ldg(&weight[i * 2]);
        float w1 = __ldg(&weight[i * 2 + 1]);
        float2 out_f;
        out_f.x = fv.x * s * w0;
        out_f.y = fv.y * s * w1;
        output_h2[i] = __float22half2_rn(out_f);
    }
    // 处理 channels 为奇数的尾部元素
    if ((channels & 1) && tid == 0) {
        int last = channels - 1;
        output[last] = __float2half(__half2float(input[last]) * s * __ldg(&weight[last]));
    }
}

// Preserve the reduction order of the 1024-thread RMSNorm kernel while using
// 512 physical threads. Each thread evaluates the work of virtual threads tid
// and tid + 512 independently; their 32 warp sums are then reduced in the same
// order as the original launch. This permits more resident blocks without
// changing the floating-point grouping.
__global__ __launch_bounds__(512)
void Q4RMSNormHalfVirtual1024Kernel(
        half *input, float *weight, half *output,
        int channels, float eps) {
    constexpr int PHYSICAL_THREADS = 512;
    constexpr int VIRTUAL_THREADS = 1024;
    constexpr int PHYSICAL_WARPS = PHYSICAL_THREADS / 32;
    __shared__ float warpSums[VIRTUAL_THREADS / 32];
    __shared__ float scale;

    int row = blockIdx.x;
    input += (size_t)row * channels;
    output += (size_t)row * channels;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int half2Channels = channels / 2;
    const half2 *input2 = reinterpret_cast<const half2 *>(input);

    float sum0 = 0.0f;
    for (int i = tid; i < half2Channels; i += VIRTUAL_THREADS) {
        float2 value = __half22float2(input2[i]);
        sum0 += value.x * value.x + value.y * value.y;
    }
    float sum1 = 0.0f;
    for (int i = tid + PHYSICAL_THREADS;
         i < half2Channels; i += VIRTUAL_THREADS) {
        float2 value = __half22float2(input2[i]);
        sum1 += value.x * value.x + value.y * value.y;
    }
    if ((channels & 1) && tid == 0) {
        float value = __half2float(input[channels - 1]);
        sum0 += value * value;
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    if (lane == 0) {
        warpSums[warp] = sum0;
        warpSums[warp + PHYSICAL_WARPS] = sum1;
    }
    __syncthreads();

    if (warp == 0) {
        float value = warpSums[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) {
            scale = rsqrtf(value / channels + eps);
        }
    }
    __syncthreads();

    half2 *output2 = reinterpret_cast<half2 *>(output);
    float rowScale = scale;
    for (int i = tid; i < half2Channels; i += VIRTUAL_THREADS) {
        float2 value = __half22float2(input2[i]);
        float2 normalized;
        normalized.x =
            value.x * rowScale * __ldg(weight + i * 2);
        normalized.y =
            value.y * rowScale * __ldg(weight + i * 2 + 1);
        output2[i] = __float22half2_rn(normalized);
    }
    for (int i = tid + PHYSICAL_THREADS;
         i < half2Channels; i += VIRTUAL_THREADS) {
        float2 value = __half22float2(input2[i]);
        float2 normalized;
        normalized.x =
            value.x * rowScale * __ldg(weight + i * 2);
        normalized.y =
            value.y * rowScale * __ldg(weight + i * 2 + 1);
        output2[i] = __float22half2_rn(normalized);
    }
    if ((channels & 1) && tid == 0) {
        int last = channels - 1;
        output[last] = __float2half(
            __half2float(input[last]) * rowScale * __ldg(weight + last));
    }
}

union Q4RMSNormHalf8 {
    uint4 packed;
    half2 values[4];
};

__global__ __launch_bounds__(512)
void Q4RMSNormHalf4096Kernel(
        const half *__restrict__ input, const float *__restrict__ weight,
        half *__restrict__ output, float eps) {
    constexpr int CHANNELS = 4096;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int WARP_COUNT = 16;
    int tid = threadIdx.x;
    int row = blockIdx.x;
    int offset = tid * VALUES_PER_THREAD;
    input += (int64_t)row * CHANNELS;
    output += (int64_t)row * CHANNELS;

    Q4RMSNormHalf8 inputPack;
    inputPack.packed = *(const uint4*)(input + offset);
    float2 inputValues[4];
    float sum2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        inputValues[i] = __half22float2(inputPack.values[i]);
        sum2 += inputValues[i].x * inputValues[i].x +
                inputValues[i].y * inputValues[i].y;
    }

#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, shift);
    }
    __shared__ float warpSums[WARP_COUNT];
    __shared__ float scale;
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        warpSums[warp] = sum2;
    }
    __syncthreads();
    if (warp == 0) {
        float value = lane < WARP_COUNT ? warpSums[lane] : 0.0f;
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, shift);
        }
        if (lane == 0) {
            scale = rsqrtf(value / (float)CHANNELS + eps);
        }
    }
    __syncthreads();

    const float4 *weight4 = (const float4*)(weight + offset);
    float4 weightLo = weight4[0];
    float4 weightHi = weight4[1];
    float weights[8] = {
        weightLo.x, weightLo.y, weightLo.z, weightLo.w,
        weightHi.x, weightHi.y, weightHi.z, weightHi.w
    };
    Q4RMSNormHalf8 outputPack;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        outputPack.values[i] = __floats2half2_rn(
            inputValues[i].x * scale * weights[i * 2],
            inputValues[i].y * scale * weights[i * 2 + 1]);
    }
    *(uint4*)(output + offset) = outputPack.packed;
}

// The legacy hidden=128 launch uses two warps.  One physical warp can evaluate
// both reductions independently and combine the two old warp sums in the exact
// same final addition, avoiding block-wide shared-memory barriers.
template<bool PackedIndexer = false>
__global__ __launch_bounds__(32) void Q4RMSNormHalf128ExactKernel(
        const half *input, const float *weight, half *output, float eps,
        half *rawKey = nullptr, const float *positions = nullptr, int sequence = 0, int posStride = 0,
        int heads = 0, int rotary = 0, float theta = 0.f) {
    constexpr int CHANNELS = 128;
    int row = blockIdx.x;
    int lane = threadIdx.x;
    input += (size_t)row * CHANNELS;
    int token = 0;
    if constexpr (PackedIndexer) {
        token = row / (heads + 1);
        const int head = row % (heads + 1);
        if (head == heads) {
            for (int col = lane; col < CHANNELS; col += 32)
                rawKey[size_t(token) * CHANNELS + col] = input[col];
            return;
        }
        output += (size_t(token) * heads + head) * CHANNELS;
    } else {
        output += (size_t)row * CHANNELS;
    }
    const half2 *input2 = reinterpret_cast<const half2 *>(input);

    float2 value0 = __half22float2(input2[lane]);
    float2 value1 = __half22float2(input2[lane + 32]);
    float sum0 = value0.x * value0.x + value0.y * value0.y;
    float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    float scale = 0.0f;
    if (lane == 0) {
        scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
    }
    scale = __shfl_sync(0xffffffffu, scale, 0);

    half2 *output2 = reinterpret_cast<half2 *>(output);
    float2 normalized0, normalized1;
    normalized0.x = value0.x * scale * __ldg(weight + lane * 2);
    normalized0.y = value0.y * scale * __ldg(weight + lane * 2 + 1);
    normalized1.x = value1.x * scale * __ldg(weight + (lane + 32) * 2);
    normalized1.y = value1.y * scale * __ldg(weight + (lane + 32) * 2 + 1);
    if constexpr (PackedIndexer) {
        __shared__ half normalized[CHANNELS];
        auto *pairs = reinterpret_cast<half2 *>(normalized);
        pairs[lane] = __float22half2_rn(normalized0);
        pairs[lane + 32] = __float22half2_rn(normalized1);
        __syncwarp();
        const float position = float(int(positions[token / sequence * posStride + token % sequence]));
        for (int col = lane; col < rotary / 2; col += 32) {
            const float angle = Q4PreciseRopeAngle(position, col, rotary, theta);
            // Match eager FP16 RoPE: round both products of the high half
            // before fusing the low half into the corresponding component.
            const float x = __half2float(normalized[col]), y = __half2float(normalized[col + rotary / 2]);
            const float c = cosf(angle), sn = sinf(angle);
            output[col] = __float2half_rn(__fmaf_rn(x, c, -__fmul_rn(y, sn)));
            output[col + rotary / 2] = __float2half_rn(__fmaf_rn(x, sn, __fmul_rn(y, c)));
        }
        for (int col = rotary + lane; col < CHANNELS; col += 32) output[col] = normalized[col];
    } else {
        output2[lane] = __float22half2_rn(normalized0);
        output2[lane + 32] = __float22half2_rn(normalized1);
    }
}

#ifndef USE_ROCM
struct Q4RopeFreqs32 {
    float inverse[32];
};

// Token-level fused Qwen4 indexer preparation for channels==128, rotary==64.
// Computes RoPE sin/cos once per token from precomputed inverse frequencies,
// copies rawKey via vectorized uint4 stores, and keeps the exact reduction
// order and FP16 rounding of Q4RMSNormHalf128ExactKernel<true>.
__global__ __launch_bounds__(256) void Q4Qwen4PrepareIndexer64Kernel(
        const half * __restrict__ packed, const float * __restrict__ weight,
        half * __restrict__ query, float eps, half * __restrict__ rawKey,
        const float * __restrict__ positions, int sequence, int posStride,
        int heads, Q4RopeFreqs32 freqs) {
    constexpr int CHANNELS = 128;
    const int token = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float shCos[32], shSin[32];
    const half *tokenPacked = packed + size_t(token) * (heads + 1) * CHANNELS;
    if (warp == 0) {
        const float position = float(int(positions[(token / sequence) * posStride + (token % sequence)]));
        const float angle = __fmul_rn(position, freqs.inverse[lane]);
        sincosf(angle, &shSin[lane], &shCos[lane]);
        if (lane < 16) {
            reinterpret_cast<uint4 *>(rawKey + size_t(token) * CHANNELS)[lane] =
                reinterpret_cast<const uint4 *>(tokenPacked + size_t(heads) * CHANNELS)[lane];
        }
    }
    __syncthreads();

    const float2 w0 = *reinterpret_cast<const float2 *>(weight + lane * 2);
    const float2 w1 = *reinterpret_cast<const float2 *>(weight + (lane + 32) * 2);
    const int halfLane = lane & 15;
    const float c0 = shCos[halfLane * 2];
    const float s0 = shSin[halfLane * 2];
    const float c1 = shCos[halfLane * 2 + 1];
    const float s1 = shSin[halfLane * 2 + 1];
    const bool isLow = (lane < 16);
    const int numWarps = blockDim.x >> 5;

    for (int head = warp; head < heads; head += numWarps) {
        const half2 *input2 = reinterpret_cast<const half2 *>(tokenPacked + size_t(head) * CHANNELS);
        half2 *output2 = reinterpret_cast<half2 *>(query + (size_t(token) * heads + head) * CHANNELS);

        float2 value0 = __half22float2(input2[lane]);
        float2 value1 = __half22float2(input2[lane + 32]);
        float sum0 = value0.x * value0.x + value0.y * value0.y;
        float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
            sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
        }
        float scale = 0.0f;
        if (lane == 0) {
            scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
        }
        scale = __shfl_sync(0xffffffffu, scale, 0);

        const half2 h0 = __floats2half2_rn(value0.x * scale * w0.x, value0.y * scale * w0.y);
        const half2 h1 = __floats2half2_rn(value1.x * scale * w1.x, value1.y * scale * w1.y);
        output2[lane + 32] = h1;

        const float2 self = __half22float2(h0);
        const float peerX = __shfl_xor_sync(0xffffffffu, self.x, 16);
        const float peerY = __shfl_xor_sync(0xffffffffu, self.y, 16);
        float rx, ry;
        if (isLow) {
            rx = __fmaf_rn(self.x, c0, -__fmul_rn(peerX, s0));
            ry = __fmaf_rn(self.y, c1, -__fmul_rn(peerY, s1));
        } else {
            rx = __fmaf_rn(peerX, s0, __fmul_rn(self.x, c0));
            ry = __fmaf_rn(peerY, s1, __fmul_rn(self.y, c1));
        }
        output2[lane] = __floats2half2_rn(rx, ry);
    }
}

bool q4core::qwen4::TryPrepareIndexer(const Data &packed, const Data &weight, const Data &positions,
        int heads, int channels, int rotary, float eps, float theta, Data &query, Data &key) {
    const auto &devices = packed.dataDeviceIds;
    if (devices.size() != 1 || packed.dims.size() != 3 || packed.dims[1] < 2 ||
        heads < 1 || channels != 128 || rotary <= 0 ||
        rotary % 2 || rotary > channels || packed.dims.back() != (int64_t(heads) + 1) * channels ||
        packed.dataType != FLOAT16 || weight.dataType != FLOAT32 || positions.dataType != FLOAT32 ||
        positions.dims.size() != 2 || positions.dims[0] == 3 || positions.dims[0] != packed.dims[0] ||
        positions.dims[1] < packed.dims[1] || weight.dims != std::vector<int>{channels} ||
        !DenseOn(packed, devices) || !DenseOn(weight, devices) || !DenseOn(positions, devices) ||
        uintptr_t(packed.cudaData) % alignof(half2)) return false;
    const uint64_t blocks = packed.Count(0) / channels;
    if (blocks > INT_MAX) return false;
    const int batch = packed.dims[0], sequence = packed.dims[1];
    if (!PrepareOutput(query, FLOAT16, {batch, sequence, heads, channels}, devices[0]) ||
        !PrepareOutput(key, FLOAT16, {batch, sequence, channels}, devices[0])) return false;
    const uint64_t tokens = uint64_t(batch) * sequence;
    if (rotary == 64 && heads <= 16 && tokens <= INT_MAX &&
        ((uintptr_t(packed.cudaData) | uintptr_t(query.cudaData) | uintptr_t(key.cudaData)) & 15u) == 0u &&
        (uintptr_t(weight.cudaData) & 7u) == 0u) {
        const auto &fullFreqs = Q4PreciseRopeFrequencies(rotary, theta);
        Q4RopeFreqs32 freqs32;
        std::memcpy(freqs32.inverse, fullFreqs.inverse, sizeof(freqs32.inverse));
        const int threads = 32 * std::min(heads, 8);
        Q4Qwen4PrepareIndexer64Kernel<<<(int)tokens, threads>>>(
            (const half *)packed.cudaData, (const float *)weight.cudaData, (half *)query.cudaData, eps,
            (half *)key.cudaData, (const float *)positions.cudaData, sequence, positions.dims[1], heads, freqs32);
    } else {
        Q4RMSNormHalf128ExactKernel<true><<<blocks, 32>>>(
            (const half *)packed.cudaData, (const float *)weight.cudaData, (half *)query.cudaData, eps,
            (half *)key.cudaData, (const float *)positions.cudaData, sequence, positions.dims[1], heads, rotary, theta);
    }
    checkCudaErrors("Qwen4 indexer preparation", cudaGetLastError());
    return true;
}
#endif

// Normalize Q and K directly from the token-major combined convolution
// output. Each Q/K row uses the same lane mapping, reduction order, rsqrt,
// weight application, and fp16 rounding as Q4RMSNormHalf128ExactKernel.
__global__ __launch_bounds__(32) void Q4RMSNormCombinedQKHalf128ExactKernel(
        const half *qkvInput, const float *weight,
        half *qOutput, half *kOutput,
        int keyHeads, int valueHeads, float eps) {
    constexpr int CHANNELS = 128;
    int rowHead = blockIdx.x;
    int row = rowHead / keyHeads;
    int head = rowHead - row * keyHeads;
    int lane = threadIdx.x;
    size_t inputStride =
        (size_t)(keyHeads * 2 + valueHeads) * CHANNELS;
    const half *qInput =
        qkvInput + (size_t)row * inputStride + head * CHANNELS;
    const half *kInput =
        qkvInput + (size_t)row * inputStride +
        (keyHeads + head) * CHANNELS;
    qOutput += (size_t)rowHead * CHANNELS;
    kOutput += (size_t)rowHead * CHANNELS;

    const half2 *qInput2 = reinterpret_cast<const half2 *>(qInput);
    const half2 *kInput2 = reinterpret_cast<const half2 *>(kInput);
    float2 qValue0 = __half22float2(qInput2[lane]);
    float2 qValue1 = __half22float2(qInput2[lane + 32]);
    float2 kValue0 = __half22float2(kInput2[lane]);
    float2 kValue1 = __half22float2(kInput2[lane + 32]);
    float qSum0 = qValue0.x * qValue0.x + qValue0.y * qValue0.y;
    float qSum1 = qValue1.x * qValue1.x + qValue1.y * qValue1.y;
    float kSum0 = kValue0.x * kValue0.x + kValue0.y * kValue0.y;
    float kSum1 = kValue1.x * kValue1.x + kValue1.y * kValue1.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        qSum0 += __shfl_down_sync(0xffffffffu, qSum0, offset);
        qSum1 += __shfl_down_sync(0xffffffffu, qSum1, offset);
        kSum0 += __shfl_down_sync(0xffffffffu, kSum0, offset);
        kSum1 += __shfl_down_sync(0xffffffffu, kSum1, offset);
    }
    float qScale = 0.0f;
    float kScale = 0.0f;
    if (lane == 0) {
        qScale = rsqrtf((qSum0 + qSum1) / CHANNELS + eps);
        kScale = rsqrtf((kSum0 + kSum1) / CHANNELS + eps);
    }
    qScale = __shfl_sync(0xffffffffu, qScale, 0);
    kScale = __shfl_sync(0xffffffffu, kScale, 0);

    float weights[4] = {
        __ldg(weight + lane * 2),
        __ldg(weight + lane * 2 + 1),
        __ldg(weight + (lane + 32) * 2),
        __ldg(weight + (lane + 32) * 2 + 1)
    };
    float2 qNormalized0, qNormalized1;
    float2 kNormalized0, kNormalized1;
    qNormalized0.x = qValue0.x * qScale * weights[0];
    qNormalized0.y = qValue0.y * qScale * weights[1];
    qNormalized1.x = qValue1.x * qScale * weights[2];
    qNormalized1.y = qValue1.y * qScale * weights[3];
    kNormalized0.x = kValue0.x * kScale * weights[0];
    kNormalized0.y = kValue0.y * kScale * weights[1];
    kNormalized1.x = kValue1.x * kScale * weights[2];
    kNormalized1.y = kValue1.y * kScale * weights[3];

    half2 *qOutput2 = reinterpret_cast<half2 *>(qOutput);
    half2 *kOutput2 = reinterpret_cast<half2 *>(kOutput);
    qOutput2[lane] = __float22half2_rn(qNormalized0);
    qOutput2[lane + 32] = __float22half2_rn(qNormalized1);
    kOutput2[lane] = __float22half2_rn(kNormalized0);
    kOutput2[lane + 32] = __float22half2_rn(kNormalized1);
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RMSNormKernelInner1(__nv_bfloat16 *input, float *weight, __nv_bfloat16 *output, int outer, int channels, float eps) {
    int o = blockIdx.x;
    input = input + o * channels;
    output = output + o * channels;

    constexpr int WARP_SIZE = 32;
    constexpr int NUM_WARPS = THREAD_PER_BLOCK / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS];
    __shared__ float scale;

    unsigned int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    // 1. 向量化加载 (nv_bfloat162)，每个线程累加平方和
    int bf2_channels = channels / 2;
    const __nv_bfloat162 *input_bf2 = reinterpret_cast<const __nv_bfloat162 *>(input);
    float sum2 = 0.0f;
    for (int i = tid; i < bf2_channels; i += THREAD_PER_BLOCK) {
        __nv_bfloat162 v = input_bf2[i];
        float lo = __bfloat162float(v.x);
        float hi = __bfloat162float(v.y);
        sum2 += lo * lo + hi * hi;
    }
    if (channels & 1) {
        int last = channels - 1;
        if (tid == 0) {
            float x = __bfloat162float(input[last]);
            sum2 += x * x;
        }
    }

    // 2. Warp shuffle reduction
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    if (lane_id == 0) {
        warp_sums[warp_id] = sum2;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            scale = rsqrtf(val / channels + eps);
        }
    }
    __syncthreads();

    // 3. 向量化写出
    float s = scale;
    __nv_bfloat162 *output_bf2 = reinterpret_cast<__nv_bfloat162 *>(output);
    for (int i = tid; i < bf2_channels; i += THREAD_PER_BLOCK) {
        __nv_bfloat162 v = input_bf2[i];
        float lo = __bfloat162float(v.x);
        float hi = __bfloat162float(v.y);
        float w0 = __ldg(&weight[i * 2]);
        float w1 = __ldg(&weight[i * 2 + 1]);
        __nv_bfloat162 out_val;
        out_val.x = __float2bfloat16_rn(lo * s * w0);
        out_val.y = __float2bfloat16_rn(hi * s * w1);
        output_bf2[i] = out_val;
    }
    if ((channels & 1) && tid == 0) {
        int last = channels - 1;
        output[last] = __float2bfloat16_rn(__bfloat162float(input[last]) * s * __ldg(&weight[last]));
    }
}

#ifndef USE_ROCM
// Emulate the original 1024 lanes with fewer physical threads. Independent
// virtual-lane sums are interleaved to hide shuffle latency; inputs stay in
// registers until the scale is ready. The reduction tree is unchanged.
template <int THREADS>
__global__ __launch_bounds__(THREADS) void Q4RMSNormBFloat16Decode5120Kernel(
        const __nv_bfloat16 *input, const float *weight, __nv_bfloat16 *output, float eps) {
    constexpr int channels = 5120, groups = 1024 / THREADS;
    input += (uint64_t)blockIdx.x * channels;
    output += (uint64_t)blockIdx.x * channels;
    const auto *pairs = reinterpret_cast<const __nv_bfloat162*>(input);
    __shared__ float warpSums[32];
    __shared__ float scale;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float sums[groups];
    __nv_bfloat162 values[groups][3];
#pragma unroll
    for (int g = 0; g < groups; ++g) {
        sums[g] = 0.0f;
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int i = tid + g * THREADS + step * 1024;
            if (i < channels / 2) {
                values[g][step] = pairs[i];
                float lo = __bfloat162float(values[g][step].x), hi = __bfloat162float(values[g][step].y);
                sums[g] += lo * lo + hi * hi;
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
#pragma unroll
        for (int g = 0; g < groups; ++g) sums[g] += __shfl_down_sync(0xffffffff, sums[g], offset);
    }
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < groups; ++g) warpSums[g * (THREADS / 32) + warp] = sums[g];
    }
    __syncthreads();
    if (warp == 0) {
        float sum = warpSums[lane];
#pragma unroll
        for (int offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) scale = rsqrtf(sum / channels + eps);
    }
    __syncthreads();
    auto *out = reinterpret_cast<__nv_bfloat162*>(output);
#pragma unroll
    for (int g = 0; g < groups; ++g) {
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int i = tid + g * THREADS + step * 1024;
            if (i < channels / 2) {
                __nv_bfloat162 result;
                result.x = __float2bfloat16_rn(__bfloat162float(values[g][step].x) * scale * __ldg(weight + 2 * i));
                result.y = __float2bfloat16_rn(__bfloat162float(values[g][step].y) * scale * __ldg(weight + 2 * i + 1));
                out[i] = result;
            }
        }
    }
}

// hidden=3072 uses three bfloat162 values per thread in the legacy 512-thread
// kernel.  A physical thread evaluates two independent legacy thread lanes and
// keeps all six packed values in registers until the scale is available.  The
// two warp reductions are stored in the same 16 slots and combined in the same
// order as the legacy kernel, so this removes the second input read without
// changing the reduction tree.
__global__ __launch_bounds__(256) void Q4RMSNormBFloat16Hidden3072ExactKernel(
        const __nv_bfloat16 *input, const float *weight,
        __nv_bfloat16 *output, float eps) {
    constexpr int CHANNELS = 3072;
    constexpr int BF16_PAIRS = CHANNELS / 2;
    constexpr int LEGACY_THREADS = 512;
    constexpr int PHYSICAL_THREADS = 256;
    constexpr int PHYSICAL_WARPS = PHYSICAL_THREADS / 32;
    constexpr int LEGACY_WARPS = LEGACY_THREADS / 32;
    constexpr int PAIRS_PER_LEGACY_THREAD = BF16_PAIRS / LEGACY_THREADS;
    static_assert(LEGACY_THREADS == PHYSICAL_THREADS * 2,
                  "each physical thread must emulate two legacy threads");
    static_assert(BF16_PAIRS % LEGACY_THREADS == 0,
                  "BF16 pairs must divide evenly across legacy threads");

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    input += (size_t)row * CHANNELS;
    output += (size_t)row * CHANNELS;

    const __nv_bfloat162 *input2 =
        reinterpret_cast<const __nv_bfloat162 *>(input);
    __nv_bfloat162 values0[PAIRS_PER_LEGACY_THREAD];
    __nv_bfloat162 values1[PAIRS_PER_LEGACY_THREAD];
    float sum0 = 0.0f;
    float sum1 = 0.0f;
#pragma unroll
    for (int i = 0; i < PAIRS_PER_LEGACY_THREAD; i++) {
        int pair0 = tid + i * LEGACY_THREADS;
        int pair1 = pair0 + PHYSICAL_THREADS;
        values0[i] = input2[pair0];
        values1[i] = input2[pair1];
        float lo0 = __bfloat162float(values0[i].x);
        float hi0 = __bfloat162float(values0[i].y);
        float lo1 = __bfloat162float(values1[i].x);
        float hi1 = __bfloat162float(values1[i].y);
        sum0 += lo0 * lo0 + hi0 * hi0;
        sum1 += lo1 * lo1 + hi1 * hi1;
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }

    __shared__ float warpSums[LEGACY_WARPS];
    __shared__ float scale;
    if (lane == 0) {
        warpSums[warp] = sum0;
        warpSums[warp + PHYSICAL_WARPS] = sum1;
    }
    __syncthreads();

    if (warp == 0) {
        float total = lane < LEGACY_WARPS ? warpSums[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) {
            scale = rsqrtf(total / CHANNELS + eps);
        }
    }
    __syncthreads();

    __nv_bfloat162 *output2 = reinterpret_cast<__nv_bfloat162 *>(output);
    float rowScale = scale;
#pragma unroll
    for (int i = 0; i < PAIRS_PER_LEGACY_THREAD; i++) {
        int pair0 = tid + i * LEGACY_THREADS;
        int pair1 = pair0 + PHYSICAL_THREADS;
        float lo0 = __bfloat162float(values0[i].x);
        float hi0 = __bfloat162float(values0[i].y);
        float lo1 = __bfloat162float(values1[i].x);
        float hi1 = __bfloat162float(values1[i].y);
        __nv_bfloat162 normalized0;
        __nv_bfloat162 normalized1;
        normalized0.x = __float2bfloat16_rn(
            lo0 * rowScale * __ldg(weight + pair0 * 2));
        normalized0.y = __float2bfloat16_rn(
            hi0 * rowScale * __ldg(weight + pair0 * 2 + 1));
        normalized1.x = __float2bfloat16_rn(
            lo1 * rowScale * __ldg(weight + pair1 * 2));
        normalized1.y = __float2bfloat16_rn(
            hi1 * rowScale * __ldg(weight + pair1 * 2 + 1));
        output2[pair0] = normalized0;
        output2[pair1] = normalized1;
    }
}
#endif

template <int THREAD_PER_BLOCK>
__global__ void Q4LayerNormKernelInner1(float *input, float *gamma, float *beta, float *output, int outer, int channels, double epsilon = 1e-10) {
    int o = blockIdx.x;
    input = input + o * channels;
    output = output + o * channels;

    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float sdata2[THREAD_PER_BLOCK];
    __shared__ float mean;
    __shared__ float var;

    // 1. 每个线程计算一部分
    unsigned int tid = threadIdx.x;
    float sum = 0.0, sum2 = 0.0;
    for (int i = tid; i < channels; i += THREAD_PER_BLOCK) {
        float x = input[i];
        sum += x;
        sum2 += x * x;
    }
    sdata[tid] = sum;
    sdata2[tid] = sum2;
    __syncthreads();

    // 2. 求和
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
            sdata2[tid] += sdata2[tid + s];
        }
        __syncthreads();
    }

    // 3. 计算参数
    if (tid == 0) {
        mean = sdata[0] / channels;
        var = sdata2[0] + mean * mean * channels - 2 * mean * channels * mean;
        var = sqrt(var / channels + epsilon);
    }
    __syncthreads();

    for (int i = tid; i < channels; i += THREAD_PER_BLOCK) {
        output[i] = (input[i] - mean) / var * gamma[i] + beta[i];
    }
}

template <int THREAD_PER_BLOCK>
__global__ void Q4LayerNormKernelInner1(half *input, float *gamma, float *beta, half *output, int outer, int channels) {
    int o = blockIdx.x;
    input = input + o * channels;
    output = output + o * channels;

    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float sdata2[THREAD_PER_BLOCK];
    __shared__ float mean;
    __shared__ float var;

    // 1. 每个线程计算一部分
    unsigned int tid = threadIdx.x;
    float sum = 0.0, sum2 = 0.0;
    for (int i = tid; i < channels; i += THREAD_PER_BLOCK) {
        float x = __half2float(input[i]);
        sum += x;
        sum2 += x * x;
    }
    sdata[tid] = sum;
    sdata2[tid] = sum2;
    __syncthreads();

    // 2. 求和
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
            sdata2[tid] += sdata2[tid + s];
        }
        __syncthreads();
    }

    // 3. 计算参数
    if (tid == 0) {
        mean = sdata[0] / channels;
        var = sdata2[0] + mean * mean * channels - 2 * mean * channels * mean;
        var = sqrt(var / channels + 1e-10);
    }
    __syncthreads();

    for (int i = tid; i < channels; i += THREAD_PER_BLOCK) {
        output[i] = __float2half((__half2float(input[i]) - mean) / var * gamma[i] + beta[i]);
    }
}


template <int THREAD_PER_BLOCK>
__global__ void Q4LayerNormKernelTop1(float *input, float *output, int channels) {
    __shared__ float idData[THREAD_PER_BLOCK];
    __shared__ float maxData[THREAD_PER_BLOCK];
    float *inputData = input + blockIdx.x * channels;
    float *outputData = output + blockIdx.x * 2;
    int tid = threadIdx.x;
    idData[tid] = tid;
    maxData[tid] = -1e100;
    for (int j = tid; j < channels; j += THREAD_PER_BLOCK) {
        if (inputData[j] > maxData[tid]) {
            maxData[tid] = inputData[j];
            idData[tid] = j;
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (maxData[tid] < maxData[tid + s]) {
                maxData[tid] = maxData[tid + s];
                idData[tid] = idData[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        outputData[0] = idData[0];
        outputData[1] = maxData[0];
    }
}

template <int THREAD_PER_BLOCK, int MAXK>
__global__ void Q4LayerNormKernelTopK(float *input, float *output, int K, int channels) {
    __shared__ float idData[THREAD_PER_BLOCK][MAXK];
    __shared__ float maxData[THREAD_PER_BLOCK][MAXK];
    float *inputData = input + blockIdx.x * channels;
    float *outputData = output + blockIdx.x * 2 * K;
    int tid = threadIdx.x;
    idData[tid][0] = tid;
    for (int i = 0; i < K; i++) {
        maxData[tid][i] = -1e100;
    }
    for (int j = tid; j < channels; j += THREAD_PER_BLOCK) {
        float cur = inputData[j];
        for (int l = 0; l < K; l++) {
            if (cur > maxData[tid][l]) {
                for (int x = K - 1; x > l; x--) {
                    maxData[tid][x] = maxData[tid][x - 1];
                    idData[tid][x] = idData[tid][x - 1];
                }
                maxData[tid][l] = cur;
                idData[tid][l] = j;
                break;
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int pos0 = 0, pos1 = 0;
            while (pos0 + pos1 < K) {
                if (maxData[tid][pos0] > maxData[tid + s][pos1]) {
                    pos0++;
                } else {
                    pos1++;
                }
            }
            pos0--;
            pos1--;
            int pos = K - 1;
            while (pos >= 0) {
                if (pos1 < 0 || (pos0 >= 0 && maxData[tid][pos0] < maxData[tid + s][pos1])) {
                    maxData[tid][pos] = maxData[tid][pos0];
                    idData[tid][pos] = idData[tid][pos0];
                    pos0--;
                } else {
                    maxData[tid][pos] = maxData[tid + s][pos1];
                    idData[tid][pos] = idData[tid + s][pos1];
                    pos1--;
                }
                pos--;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int i = 0; i < K; i++) {
            outputData[i * 2] = idData[0][i];
            outputData[i * 2 + 1] = maxData[0][i];
        }
    }
}

static uint64_t Q4CudaHostTransferBytes(const q4core::Data &data) {
    // Match Data::ToDevice: a scratch tensor may retain a prefill-sized
    // allocation while only one decode row is live. Persistent/expanded
    // storage keeps its full-copy semantics.
    return data.expansionDims.empty() && !data.isModelWeight && !data.isKVCache
        ? std::min(data.GetBytes(), data.expansionBytes)
        : data.expansionBytes;
}

void *Q4CudaPrepareInput(const q4core::Data &input) {
    void *ret;
    if (input.dataDevice == q4core::DataDevice::CUDA) {
        ret = (void*)input.cudaData;
    } else {
        const uint64_t bytes = Q4CudaHostTransferBytes(input);
        ret = Q4CudaMalloc(bytes);
        if (ret == nullptr) {
            return nullptr;
        }
        auto state = cudaMemcpy(ret, input.cpuData, bytes, cudaMemcpyHostToDevice);
        if (cudaSuccess != state) {
            checkCudaErrors("Error: CUDA error when copy from memory to GPU!", state);
            Q4CudaFree(ret);
            return nullptr;
        }
    }
    return ret;
}

void Q4CudaFinishInput(const q4core::Data &input, void *data) {
    if (input.dataDevice != q4core::DataDevice::CUDA) {
        Q4CudaFree(data);
    }
}

void *Q4CudaPrepareOutput(q4core::Data &output) {
    void *ret;
    if (output.dataDevice == q4core::DataDevice::CUDA) {
        ret = (float*)output.cudaData;
    } else {
        ret = (float*)Q4CudaMalloc(Q4CudaHostTransferBytes(output));
    }
    return ret;
}

void Q4CudaFinishOutput(q4core::Data &output, void *data) {
    if (output.dataDevice != q4core::DataDevice::CUDA) {
        auto state = cudaMemcpy(output.cpuData, data,
                                Q4CudaHostTransferBytes(output), cudaMemcpyDeviceToHost);
        checkCudaErrors("Error: CUDA error when copy from GPU to memory!", state);
        Q4CudaFree(data);
    }

    DeviceSync();
}

struct CudaMemoryBuffer {
    void *data;
    size_t size;
    bool busy;
    int graphPins;
    const void *graphScratchGroup = nullptr;
    cudaEvent_t reuseReadyEvent;
    bool reusePending;

    CudaMemoryBuffer () : data(nullptr), size(0), busy(false), graphPins(0),
            reuseReadyEvent(nullptr), reusePending(false) {}

    CudaMemoryBuffer (void *data, size_t size, bool busy) :
            data(data), size(size), busy(busy), graphPins(0),
            reuseReadyEvent(nullptr), reusePending(false) {}
};

static bool Q4CudaGraphScratchReusable(const CudaMemoryBuffer &buffer) {
    return buffer.graphPins == 0 ||
        (q4CudaGraphScratchGroup && buffer.graphScratchGroup == q4CudaGraphScratchGroup &&
         (q4CudaGraphWorkspaceReserving ||
          q4CudaGraphPoolPhase.load(std::memory_order_relaxed) == FASTQ4_CUDA_GRAPH_POOL_CAPTURING));
}
static void Q4CudaPinGraphBuffer(CudaMemoryBuffer &buffer) {
    if (buffer.graphPins && buffer.graphScratchGroup && buffer.busy &&
        buffer.graphScratchGroup == q4CudaGraphScratchGroup) {
        // Publishing borrowed scratch as persistent Data would let a later
        // graph overwrite live state. This is a caller contract violation.
        std::fprintf(stderr, "fastq4 graph scratch escaped capture; prepare persistent storage before sharing scratch.\n");
        std::abort();
    }
    if (buffer.graphPins == 0)
        buffer.graphScratchGroup = buffer.busy ? nullptr : q4CudaGraphScratchGroup;
    else if (buffer.graphScratchGroup != q4CudaGraphScratchGroup)
        buffer.graphScratchGroup = nullptr;
    ++buffer.graphPins;
}

static bool Q4CudaBufferReadyForReuseLocked(
        CudaMemoryBuffer &buffer, bool synchronizedGraphCapture = false, bool waitForRelease = false) {
    if (!buffer.reusePending) {
        return true;
    }
    // Whole-step graph capture synchronizes every participating device before
    // entering the registered graph-pool phase. Deferred events that predate
    // capture are therefore complete. cudaEventQuery is forbidden inside
    // stream capture, so consume the already-satisfied host-side marker here.
    // Buffers released by the captured PTDS itself are ordered by graph nodes
    // and Q4CudaFree does not attach a new deferred event to them.
    if (synchronizedGraphCapture) {
        buffer.reusePending = false;
        return true;
    }
    // A bounded backing pool cannot rely on a driver allocation's implicit
    // synchronization. On pressure, wait only for already-retired storage;
    // ordinary allocation scans remain nonblocking.
    cudaError_t state = waitForRelease && q4core::IsCudaReservationPointer(buffer.data)
        ? cudaEventSynchronize(buffer.reuseReadyEvent) : cudaEventQuery(buffer.reuseReadyEvent);
    if (state == cudaSuccess) {
        buffer.reusePending = false;
        return true;
    }
    if (state == cudaErrorNotReady) {
        return false;
    }
    checkCudaErrors("Error: CUDA error when checking deferred pool reuse!", state);
    return false;
}

static void Q4CudaDestroyReuseEventLocked(CudaMemoryBuffer &buffer) {
    if (buffer.reuseReadyEvent == nullptr) {
        return;
    }
    cudaError_t state = cudaEventDestroy(buffer.reuseReadyEvent);
    buffer.reuseReadyEvent = nullptr;
    buffer.reusePending = false;
    checkCudaErrors("Error: CUDA error when destroying deferred pool event!", state);
}
std::map<int, std::vector <CudaMemoryBuffer>> cudaBuffersMap;
std::map<int, int> cudaBuffersMinId; // 最小的空闲id
std::map<int, size_t> noBusyCnt;
std::map<int, std::vector <CudaMemoryBuffer>> bigBuffersMap;

// q4CudaMemPoolMetaMutex 仅保护上面这些 map 结构本身（查找/插入新设备条目），
// 持锁期间绝不调用任何 CUDA API，避免跨设备线程互相阻塞。
static std::mutex q4CudaMemPoolMetaMutex;
// 每个设备一把锁：内存池的 cudaMalloc/cudaFree（会隐式同步本设备）只在对应设备锁内进行，
// 不会阻塞其它设备线程。这是张量并行下避免死锁的关键：
// 否则一个 rank 持有跨设备全局锁时执行 cudaMalloc/cudaFree（隐式同步本设备），
// 而本设备 stream 上挂着需要其它 rank 共同完成的 NCCL 集合通信，
// 其它 rank 又卡在等待这把全局锁，从而形成跨 rank 死锁
// （典型现象：单卡 100%、其余 0%，且卡住的卡不固定）。
static std::map<int, std::unique_ptr<std::mutex>> q4CudaMemPoolDeviceLocks;

// 某个设备的内存池视图：均为指向全局 map 内元素的稳定指针。
// std::map 保证元素引用/指针在其它 key 插入或删除时仍然有效，
// 因此在元锁下取得这些指针后，可在设备锁（而非元锁）下安全地修改其内容。
struct Q4CudaMemPoolView {
    std::mutex *lock = nullptr;
    std::vector<CudaMemoryBuffer> *bigBuffers = nullptr;
    std::vector<CudaMemoryBuffer> *smallBuffers = nullptr;
    int *minId = nullptr;
    size_t *noBusy = nullptr;
    int device = -1;
};

// 在元锁下创建/获取指定设备的池视图与设备锁。
static Q4CudaMemPoolView Q4GetCudaMemPoolView(int id) {
    std::lock_guard<std::mutex> meta(q4CudaMemPoolMetaMutex);
    Q4CudaMemPoolView view;
    view.device = id;
    view.bigBuffers = &bigBuffersMap[id];
    view.smallBuffers = &cudaBuffersMap[id];
    view.minId = &cudaBuffersMinId[id];
    view.noBusy = &noBusyCnt[id];
    auto &lk = q4CudaMemPoolDeviceLocks[id];
    if (lk == nullptr) {
        lk = std::unique_ptr<std::mutex>(new std::mutex());
    }
    view.lock = lk.get();
    return view;
}

// 在元锁下对当前所有设备做一次快照（仅复制稳定指针），
// 用于需要跨设备查找/清理的场景（Q4CudaFree / Q4CudaClearBigBuffer）。
// 拿到快照后即释放元锁，再逐设备各自加锁处理，绝不同时持有两把设备锁去调用 CUDA。
static std::vector<Q4CudaMemPoolView> Q4SnapshotCudaMemPoolViews() {
    std::lock_guard<std::mutex> meta(q4CudaMemPoolMetaMutex);
    std::vector<Q4CudaMemPoolView> views;
    for (auto &it : bigBuffersMap) {
        int id = it.first;
        Q4CudaMemPoolView view;
        view.device = id;
        view.bigBuffers = &it.second;
        view.smallBuffers = &cudaBuffersMap[id];
        view.minId = &cudaBuffersMinId[id];
        view.noBusy = &noBusyCnt[id];
        auto &lk = q4CudaMemPoolDeviceLocks[id];
        if (lk == nullptr) {
            lk = std::unique_ptr<std::mutex>(new std::mutex());
        }
        view.lock = lk.get();
        views.push_back(view);
    }
    for (auto &it : cudaBuffersMap) {
        int id = it.first;
        if (bigBuffersMap.find(id) != bigBuffersMap.end()) {
            continue;
        }
        Q4CudaMemPoolView view;
        view.device = id;
        view.bigBuffers = &bigBuffersMap[id];
        view.smallBuffers = &it.second;
        view.minId = &cudaBuffersMinId[id];
        view.noBusy = &noBusyCnt[id];
        auto &lk = q4CudaMemPoolDeviceLocks[id];
        if (lk == nullptr) {
            lk = std::unique_ptr<std::mutex>(new std::mutex());
        }
        view.lock = lk.get();
        views.push_back(view);
    }
    return views;
}

static size_t Q4CudaReleaseIdleBigBuffersLocked(int id, std::vector<CudaMemoryBuffer> &bigBuffers) {
    size_t released = 0;
    std::vector<CudaMemoryBuffer> keep;
    keep.reserve(bigBuffers.size());
    cudaError_t state = cudaSetDevice(id);
    if (cudaSuccess != state) {
        checkCudaErrors("Error: CUDA error when set device before release idle memory!", state);
        return 0;
    }
    if (q4CudaNcclActive.load(std::memory_order_relaxed)) {
        cudaDeviceSynchronize();
    }
    for (auto &buffer : bigBuffers) {
        if (buffer.busy || buffer.graphPins > 0 ||
            !Q4CudaBufferReadyForReuseLocked(buffer, false, true) ||
            Q4CudaGraphPoolPointerProtectedLocked(buffer.data)) {
            keep.push_back(buffer);
            continue;
        }
        Q4CudaDestroyReuseEventLocked(buffer);
        state = Q4CudaCheckedFree(buffer.data);
        if (cudaSuccess == state) {
            released += buffer.size;
        } else {
            printf("Error: CUDA error when release idle pooled memory on device %d!", id);
            checkCudaErrors("", state);
            keep.push_back(buffer);
        }
    }
    bigBuffers.swap(keep);
    return released;
}

// A sealed arena may still split/reclaim its own backing when the process
// audits driver allocations. Devices without an arena keep the frozen cache.
static bool Q4CudaPoolFrozen(int device) {
    return q4CudaMallocDisabled.load(std::memory_order_relaxed) &&
           !q4core::HasCudaReservation(device);
}

static cudaError_t Q4CudaCheckedMallocWithIdlePoolRetry(
        void **ret, size_t size, int id, Q4CudaMemPoolView &view, const char *file, int line) {
    if (ret != nullptr) {
        *ret = nullptr;
    }
    cudaError_t state = Q4CudaCheckedMallocRaw(ret, size, file, line);
    if (cudaSuccess == state || state != cudaErrorMemoryAllocation ||
        Q4CudaPoolFrozen(id)) {
        return state;
    }
    cudaGetLastError();
    size_t released = Q4CudaReleaseIdleBigBuffersLocked(id, *view.bigBuffers);
    if (released == 0) {
        return state;
    }
    return Q4CudaCheckedMallocRaw(ret, size, file, line);
}

static size_t Q4CudaReleaseIdleCachedBuffersForDevice(int device);
cudaError_t Q4CudaCheckedMalloc(void **ret, size_t size, const char *file, int line) {
    if (fastq4::memory::strict()) fastq4::memory::denied("Q4CudaCheckedMalloc", size);
    // Direct operator allocations must be able to reclaim eager scratch too.
    // Keep the common successful allocation free of pool locks, and never
    // release graph-owned memory or attempt cudaFree during capture.
    cudaError_t state = Q4CudaCheckedMallocRaw(ret, size, file, line);
    if (state != cudaErrorMemoryAllocation || Q4CudaGraphIsCapturingFast() ||
        Q4CudaGraphMemoryPoolActive()) return state;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || Q4CudaPoolFrozen(device)) return state;
    auto view = Q4GetCudaMemPoolView(device);
    std::lock_guard<std::mutex> lock(*view.lock);
    cudaGetLastError();
    Q4CudaReleaseIdleCachedBuffersForDevice(device);
    return Q4CudaCheckedMallocRaw(ret, size, file, line);
}

static size_t q4CudaMemPoolAllocated = 0;
static size_t q4CudaMemPoolPeak = 0;

struct Q4CudaWeightSlab {
    void *base = nullptr;
    size_t size = 0;
    size_t used = 0;
    int activeBlocks = 0;
    std::string group;
};

struct Q4CudaWeightSlabPtr {
    int device = -1;
    void *base = nullptr;
};

static std::mutex q4CudaWeightSlabMutex;
static std::atomic<size_t> q4CudaWeightSlabBytes(0);
static std::atomic<size_t> q4CudaWeightSlabPtrCount(0);
static std::map<int, std::vector<Q4CudaWeightSlab> > q4CudaWeightSlabs;
static std::map<void*, Q4CudaWeightSlabPtr> q4CudaWeightSlabPtrs;

void Q4CudaSetWeightSlabBytes(size_t bytes) {
    q4CudaWeightSlabBytes.store(bytes, std::memory_order_relaxed);
}

size_t Q4CudaGetWeightSlabBytes() {
    return q4CudaWeightSlabBytes.load(std::memory_order_relaxed);
}

static std::string Q4CudaWeightSlabGroup(const std::string &name, bool transientExpert) {
    // Expert-parallel source tensors are consolidated and released one layer
    // at a time during the first ForwardGPU call.  Do not mix different layers
    // in the same slab, otherwise one live tensor from a later layer pins all
    // already-consumed blocks and makes the repack peak grow every layer.
    const char *markers[] = {".moe.experts.", ".ffn.experts."};
    for (const char *marker : markers) {
        size_t pos = name.find(marker);
        if (pos != std::string::npos) {
            return name.substr(0, pos + std::strlen(marker));
        }
    }
    if (transientExpert) {
        size_t pos = name.find(".mlp.experts.");
        if (pos != std::string::npos) return name.substr(0, pos + std::strlen(".mlp.experts."));
    }
    return "";
}

void *Q4CudaMallocModelWeight(size_t size, const std::string &name) {
    return Q4CudaMallocModelWeightGrouped(size, name, false);
}

void *Q4CudaMallocModelWeightGrouped(size_t size, const std::string &name,
                                        bool transientExpert, bool releasableSource) {
    if (fastq4::memory::strict()) fastq4::memory::denied("weight slab", size);
    // A repack source must be independently reclaimable even when the ordinary
    // model-weight slab option is disabled. Reuse the existing refcounted slab
    // allocator, with bounded groups instead of one cudaMalloc per TP expert.
    constexpr size_t repackSlabBytes = 64ULL * 1024ULL * 1024ULL;
    size_t slabBytes = releasableSource
        ? std::max(repackSlabBytes, Q4CudaAlignBytes(size * 2, repackSlabBytes))
        : Q4CudaGetWeightSlabBytes();
    if (slabBytes == 0 || size == 0 || size > slabBytes / 2) {
        return Q4CudaMalloc(size);
    }

    int id = -1;
    cudaError_t state = cudaGetDevice(&id);
    checkCudaErrors("Error: CUDA error when find device!", state);

    const size_t align = 256;
    size_t aligned = Q4CudaAlignBytes(size, align);
    std::string group = Q4CudaWeightSlabGroup(name, transientExpert);
    if (releasableSource) group = "repack:" + group;
    std::lock_guard<std::mutex> lock(q4CudaWeightSlabMutex);

    auto &slabs = q4CudaWeightSlabs[id];
    int slabId = -1;
    for (int i = 0; i < slabs.size(); i++) {
        if (slabs[i].group == group && slabs[i].size >= slabs[i].used &&
            slabs[i].size - slabs[i].used >= aligned) {
            slabId = i;
            break;
        }
    }

    if (slabId < 0) {
        void *base = nullptr;
        // Weight preparation can run after temporary CUDA buffers have already
        // warmed the regular allocator pool.  Near the capacity limit (for
        // example, Laguna FP8 on four 32 GB GPUs), those idle buffers can make
        // a new weight slab fail even though they are immediately reclaimable.
        // Match the retry policy used by ordinary and direct CUDA allocations
        // before reporting a real model-weight OOM.
        Q4CudaMemPoolView poolView = Q4GetCudaMemPoolView(id);
        {
            std::lock_guard<std::mutex> poolLock(*poolView.lock);
            state = Q4CudaCheckedMallocWithIdlePoolRetry(
                &base, slabBytes, id, poolView, __FILE__, __LINE__);
        }
        if (cudaSuccess != state) {
            printf("Error: CUDA error when allocating model weight slab %zu MB memory! maybe there's no enough memory left on device.",
                   slabBytes >> 20);
            checkCudaErrors("", state);
            return nullptr;
        }
        Q4CudaWeightSlab slab;
        slab.base = base;
        slab.size = slabBytes;
        slab.used = 0;
        slab.activeBlocks = 0;
        slab.group = group;
        slabs.push_back(slab);
        slabId = (int)slabs.size() - 1;
    }

    Q4CudaWeightSlab &slab = slabs[slabId];
    void *ret = (void*)((uint8_t*)slab.base + slab.used);
    slab.used += aligned;
    slab.activeBlocks++;
    q4CudaWeightSlabPtrs[ret] = {id, slab.base};
    q4CudaWeightSlabPtrCount.fetch_add(1, std::memory_order_relaxed);
    return ret;
}

bool Q4CudaIsWeightSlabPointer(const void *pointer) {
    if (!pointer || q4CudaWeightSlabPtrCount.load(std::memory_order_relaxed) == 0) return false;
    std::lock_guard<std::mutex> lock(q4CudaWeightSlabMutex);
    return q4CudaWeightSlabPtrs.count(const_cast<void *>(pointer)) != 0;
}

static bool Q4CudaTryFreeWeightSlabPtr(void *ret) {
    if (ret == nullptr) {
        return false;
    }
    if (q4CudaWeightSlabPtrCount.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(q4CudaWeightSlabMutex);
    auto it = q4CudaWeightSlabPtrs.find(ret);
    if (it == q4CudaWeightSlabPtrs.end()) {
        return false;
    }

    int id = it->second.device;
    void *base = it->second.base;
    q4CudaWeightSlabPtrs.erase(it);
    q4CudaWeightSlabPtrCount.fetch_sub(1, std::memory_order_relaxed);

    auto slabsIt = q4CudaWeightSlabs.find(id);
    if (slabsIt != q4CudaWeightSlabs.end()) {
        auto &slabs = slabsIt->second;
        for (int i = 0; i < slabs.size(); i++) {
            if (slabs[i].base == base) {
                slabs[i].activeBlocks--;
                if (slabs[i].activeBlocks <= 0) {
                    int oriId = -1;
                    cudaGetDevice(&oriId);
                    cudaSetDevice(id);
                    cudaError_t state = Q4CudaCheckedFree(slabs[i].base);
                    if (oriId >= 0 && oriId != id) {
                        cudaSetDevice(oriId);
                    }
                    slabs.erase(slabs.begin() + i);
                    checkCudaErrors("CUDA error when release model weight slab!", state);
                }
                return true;
            }
        }
    }
    return true;
}

#ifdef CUDA_MEM_DEBUG
#include <execinfo.h>
#include <cxxabi.h>
#include <mutex>
#include <thread>
#include <chrono>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <sys/stat.h>
#include <algorithm>

struct CudaMemDebugInfo {
    size_t size;
    std::string callstack;
};

static std::mutex cudaMemDebugMutex;
static std::map<void*, CudaMemDebugInfo> cudaMemDebugMap;
static bool cudaMemDebugThreadStarted = false;
static size_t cudaMemDebugPeakUsed = 0;

static std::string CudaMemDebugGetCallStack() {
    const int maxFrames = 128;
    void *frames[maxFrames];
    int numFrames = backtrace(frames, maxFrames);
    char **symbols = backtrace_symbols(frames, numFrames);
    std::string result;
    if (symbols) {
        int skip = 0;
        int end = std::min(numFrames, skip + 16);
        for (int i = skip; i < end; i++) {
            result += "  #" + std::to_string(i - skip) + " " + symbols[i] + "\n";
        }
        free(symbols);
    }
    return result;
}

// caller must hold cudaMemDebugMutex; suffix is appended to filename (e.g. "" or "_peak_12345MB")
static void CudaMemDebugWriteReport(const std::string &suffix) {
    mkdir("Debug", 0755);

    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    std::tm tm_buf;
    localtime_r(&t, &tm_buf);

    std::ostringstream fnss;
    fnss << "Debug/"
         << std::put_time(&tm_buf, "%Y%m%d_%H%M%S")
         << "_" << std::setfill('0') << std::setw(3) << ms.count()
         << suffix << ".txt";
    std::string filename = fnss.str();

    size_t totalSize = 0;
    size_t totalCount = cudaMemDebugMap.size();
    std::map<size_t, size_t> sizeDistribution;
    for (auto &it : cudaMemDebugMap) {
        totalSize += it.second.size;
        sizeDistribution[it.second.size]++;
    }

    size_t bigPoolTotal = 0, bigPoolBusy = 0, bigPoolFreeCount = 0, bigPoolBusyCount = 0;
    size_t smallPoolTotal = 0, smallPoolBusy = 0, smallPoolFreeCount = 0, smallPoolBusyCount = 0;
    for (auto &dev : bigBuffersMap) {
        for (auto &b : dev.second) {
            bigPoolTotal += b.size;
            if (b.busy) { bigPoolBusy += b.size; bigPoolBusyCount++; }
            else { bigPoolFreeCount++; }
        }
    }
    for (auto &dev : cudaBuffersMap) {
        for (auto &b : dev.second) {
            smallPoolTotal += b.size;
            if (b.busy) { smallPoolBusy += b.size; smallPoolBusyCount++; }
            else { smallPoolFreeCount++; }
        }
    }

    size_t freeMem = 0, totalMem = 0;
    cudaMemGetInfo(&freeMem, &totalMem);
    size_t usedMem = totalMem - freeMem;

    std::ofstream ofs(filename);
    if (!ofs.is_open()) return;

    ofs << "========== CUDA Memory Debug Report ==========\n";
    ofs << "Time: " << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S") << "." << std::setfill('0') << std::setw(3) << ms.count() << "\n";
    if (!suffix.empty()) ofs << "Trigger: PEAK memory\n";
    ofs << "\n";

    ofs << "--- Summary ---\n";
    ofs << "GPU Memory: used " << (usedMem >> 20) << " MB, free " << (freeMem >> 20) << " MB / total " << (totalMem >> 20) << " MB\n";
    ofs << "Tracked allocations: " << totalCount << " pointers, total " << std::fixed << std::setprecision(2) << (double)totalSize / (1024.0 * 1024.0) << " MB\n\n";

    ofs << "Big buffer pool:   total " << (bigPoolTotal >> 20) << " MB, busy " << (bigPoolBusy >> 20) << " MB"
        << " (busy " << bigPoolBusyCount << ", free " << bigPoolFreeCount << ")\n";
    ofs << "Small buffer pool: total " << (smallPoolTotal >> 20) << " MB, busy " << (smallPoolBusy >> 20) << " MB"
        << " (busy " << smallPoolBusyCount << ", free " << smallPoolFreeCount << ")\n";
    ofs << "Pool allocated total: " << (q4CudaMemPoolAllocated >> 20) << " MB, peak: " << (q4CudaMemPoolPeak >> 20) << " MB\n\n";

    ofs << "--- Size Distribution (tracked) ---\n";
    std::vector<std::pair<size_t, size_t>> sortedDist(sizeDistribution.begin(), sizeDistribution.end());
    std::sort(sortedDist.begin(), sortedDist.end(), [](const auto &a, const auto &b) {
        return a.first > b.first;
    });
    for (auto &p : sortedDist) {
        double sizeMB = (double)p.first / (1024.0 * 1024.0);
        if (sizeMB >= 1.0)
            ofs << "  " << std::fixed << std::setprecision(2) << sizeMB << " MB : " << p.second << " blocks\n";
        else
            ofs << "  " << (p.first / 1024) << " KB : " << p.second << " blocks\n";
    }

    ofs << "\n--- Free Buffers in Pool ---\n";
    for (auto &dev : bigBuffersMap) {
        size_t devFreeSize = 0, devFreeCount = 0;
        for (auto &b : dev.second) {
            if (!b.busy) { devFreeSize += b.size; devFreeCount++; }
        }
        if (devFreeCount == 0) continue;
        ofs << "  [Big Pool] Device " << dev.first << ": " << devFreeCount << " free blocks, "
            << std::fixed << std::setprecision(2) << (double)devFreeSize / (1024.0 * 1024.0) << " MB\n";
        for (auto &b : dev.second) {
            if (!b.busy) {
                ofs << "    ptr=" << b.data << ", size=" << std::fixed << std::setprecision(2)
                    << (double)b.size / (1024.0 * 1024.0) << " MB (" << b.size << " bytes)\n";
            }
        }
    }
    for (auto &dev : cudaBuffersMap) {
        size_t devFreeSize = 0, devFreeCount = 0;
        for (auto &b : dev.second) {
            if (!b.busy) { devFreeSize += b.size; devFreeCount++; }
        }
        if (devFreeCount == 0) continue;
        ofs << "  [Small Pool] Device " << dev.first << ": " << devFreeCount << " free blocks, "
            << std::fixed << std::setprecision(2) << (double)devFreeSize / (1024.0 * 1024.0) << " MB\n";
        for (auto &b : dev.second) {
            if (!b.busy) {
                ofs << "    ptr=" << b.data << ", size=" << std::fixed << std::setprecision(2)
                    << (double)b.size / (1024.0 * 1024.0) << " MB (" << b.size << " bytes)\n";
            }
        }
    }

    ofs << "\n--- Unreleased Blocks Detail (" << totalCount << " blocks) ---\n";
    for (auto &it : cudaMemDebugMap) {
        double sizeMB = (double)it.second.size / (1024.0 * 1024.0);
        ofs << "ptr=" << it.first << ", size=" << std::fixed << std::setprecision(2) << sizeMB << " MB (" << it.second.size << " bytes)\n";
        ofs << "  callstack:\n" << it.second.callstack << "\n";
    }

    ofs << "========== End of Report ==========\n";
    ofs.close();

    printf("[CUDA_MEM_DEBUG] Report saved to %s (%zu pointers, %.2f MB tracked, GPU used %zu MB)\n",
           filename.c_str(), totalCount, (double)totalSize / (1024.0 * 1024.0), usedMem >> 20);
    fflush(stdout);
}

static void CudaMemDebugReportThread() {
    while (true) {
        std::this_thread::sleep_for(std::chrono::seconds(20));
        std::lock_guard<std::mutex> lock(cudaMemDebugMutex);
        CudaMemDebugWriteReport("");
    }
}

static void CudaMemDebugEnsureThread() {
    if (!cudaMemDebugThreadStarted) {
        cudaMemDebugThreadStarted = true;
        std::thread(CudaMemDebugReportThread).detach();
    }
}

static void CudaMemDebugRecord(void *ptr, size_t size) {
    std::lock_guard<std::mutex> lock(cudaMemDebugMutex);
    CudaMemDebugEnsureThread();
    cudaMemDebugMap[ptr] = {size, CudaMemDebugGetCallStack()};

    size_t freeMem = 0, totalMem = 0;
    cudaMemGetInfo(&freeMem, &totalMem);
    size_t usedMem = totalMem - freeMem;
    if (usedMem > cudaMemDebugPeakUsed) {
        cudaMemDebugPeakUsed = usedMem;
        std::string suffix = "_peak_" + std::to_string(usedMem >> 20) + "MB";
        CudaMemDebugWriteReport(suffix);
    }
}

static void CudaMemDebugRemove(void *ptr) {
    std::lock_guard<std::mutex> lock(cudaMemDebugMutex);
    cudaMemDebugMap.erase(ptr);
}
#endif // CUDA_MEM_DEBUG

void * Q4CudaDirectMalloc(size_t size) {
    if (fastq4::memory::strict()) fastq4::memory::denied("Q4CudaDirectMalloc", size);
    if (Q4CudaGraphIsCapturingFast()) {
        Q4CudaSetThreadError();
        return nullptr;
    }
    void * ret = nullptr;
    int id = -1;
    cudaError_t state = cudaGetDevice(&id);
    checkCudaErrors("Error: CUDA error when find device!", state);
    Q4CudaMemPoolView view = Q4GetCudaMemPoolView(id);
    std::lock_guard<std::mutex> lock(*view.lock);
    state = Q4CudaCheckedMallocWithIdlePoolRetry(&ret, size, id, view, __FILE__, __LINE__);
    if (cudaSuccess != state) {
        fprintf(stderr, "Error: CUDA error when allocating %zu KB memory on device %d!", size >> 10, id);
        checkCudaErrors("", state);
        return nullptr;
    }
#ifdef CUDA_MEM_DEBUG
    CudaMemDebugRecord(ret, size);
#endif
    return ret;
}

Q4CudaTryMallocResult Q4CudaTryDirectMalloc(
        void **ret, size_t size) {
    if (fastq4::memory::strict()) fastq4::memory::denied("Q4CudaTryDirectMalloc", size);
    if (ret == nullptr) {
        return FASTQ4_CUDA_TRY_MALLOC_ERROR;
    }
    *ret = nullptr;
    if (Q4CudaGetThreadError()) {
        return FASTQ4_CUDA_TRY_MALLOC_ERROR;
    }
    if (Q4CudaGraphIsCapturing()) {
        return FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
    }
    int id = -1;
    cudaError_t state = cudaGetDevice(&id);
    if (state != cudaSuccess || id < 0) {
        checkCudaErrors(
            "Error: CUDA error when finding device for optional allocation!",
            state);
        if (state == cudaSuccess) {
            Q4CudaSetThreadError();
        }
        return FASTQ4_CUDA_TRY_MALLOC_ERROR;
    }
    if (Q4CudaPoolFrozen(id)) return FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
    Q4CudaMemPoolView view = Q4GetCudaMemPoolView(id);
    std::lock_guard<std::mutex> lock(*view.lock);
    state = Q4CudaCheckedMallocWithIdlePoolRetry(
        ret, size, id, view, __FILE__, __LINE__);
    if (state == cudaSuccess && *ret != nullptr &&
        !Q4CudaGetThreadError()) {
#ifdef CUDA_MEM_DEBUG
        CudaMemDebugRecord(*ret, size);
#endif
        return FASTQ4_CUDA_TRY_MALLOC_SUCCESS;
    }
    if (state == cudaErrorMemoryAllocation &&
        !Q4CudaGetThreadError()) {
        // A real cudaMalloc OOM occupies the runtime last-error slot. The
        // synthetic allocation-freeze failure above never reaches this call.
        cudaGetLastError();
        return FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
    }
    if (*ret != nullptr) {
        Q4CudaCheckedFree(*ret);
        *ret = nullptr;
    }
    if (state == cudaSuccess && !Q4CudaGetThreadError()) {
        Q4CudaSetThreadError();
    } else if (!Q4CudaGetThreadError()) {
        checkCudaErrors(
            "Error: unexpected CUDA failure during optional allocation!",
            state);
    }
    return FASTQ4_CUDA_TRY_MALLOC_ERROR;
}

void Q4CudaDirectFree(void *ret) {
    if (q4core::TryFreeCudaWorkspace(ret)) return;
#ifdef CUDA_MEM_DEBUG
    CudaMemDebugRemove(ret);
#endif
    cudaError_t state = Q4CudaCheckedFree(ret);
    //checkCudaErrors("Error: CUDA error when release memory!", state);
}

void Q4CudaMemset0AsyncCurrentThread(void *ret, size_t size) {
    if (!ret || size == 0) return;
    cudaError_t state = cudaMemsetAsync(ret, 0, size, cudaStreamPerThread);
    checkCudaErrors("Error: CUDA error when async memset0 on current thread stream!", state);
}

void Q4CudaMemset0(void *ret, size_t size) {
    cudaError_t state = cudaSuccess;
    if (Q4CudaGraphIsCapturingFast()) {
        // cudaMemset is a synchronous runtime API and invalidates stream
        // capture. Keep zero-initialization ordered with the captured kernels
        // on the same per-thread stream without changing eager semantics.
        state = cudaMemsetAsync(ret, 0, size, cudaStreamPerThread);
    } else {
        state = cudaMemset(ret, 0, size);
    }
    if (Q4CudaSwallowCaptureError("cudaMemset", state)) {
        return;
    }
    checkCudaErrors("Error: CUDA error when clearing device memory!", state);
}

void Q4CudaMemPoolStats() {
    int id = -1;
    cudaGetDevice(&id);
    Q4CudaMemPoolView view = Q4GetCudaMemPoolView(id);
    std::lock_guard<std::mutex> lock(*view.lock);
    size_t bigTotal = 0, bigBusy = 0;
    size_t smallTotal = 0, smallBusy = 0;
    auto &bigBuffers = *view.bigBuffers;
    for (auto &b : bigBuffers) {
        bigTotal += b.size;
        if (b.busy) bigBusy += b.size;
    }
    auto &cudaBuffers = *view.smallBuffers;
    for (auto &b : cudaBuffers) {
        smallTotal += b.size;
        if (b.busy) smallBusy += b.size;
    }
    size_t freeMem = 0, totalMem = 0;
    cudaMemGetInfo(&freeMem, &totalMem);
    printf("[CUDA_MEM_POOL] dev=%d bigPool: %zu/%zu MB (%zu bufs), smallPool: %zu/%zu MB (%zu bufs), "
           "poolTotal: %zu MB, peak: %zu MB, gpuFree: %zu MB / %zu MB\n",
           id,
           bigBusy >> 20, bigTotal >> 20, bigBuffers.size(),
           smallBusy >> 20, smallTotal >> 20, cudaBuffers.size(),
           q4CudaMemPoolAllocated >> 20, q4CudaMemPoolPeak >> 20,
           freeMem >> 20, totalMem >> 20);
}

static bool Q4CudaCanReusePooledBigBuffer(size_t bufferSize, size_t requestSize) {
    if (bufferSize < requestSize) {
        return false;
    }
    size_t maxWaste = 16 * 1024 * 1024;
    if (requestSize >= 64 * 1024 * 1024) {
        return bufferSize <= requestSize * 3;
    }
    if (requestSize >= 32 * 1024 * 1024) {
        return bufferSize <= requestSize * 4;
    }
    if (requestSize >= 8 * 1024 * 1024) {
        return bufferSize <= requestSize * 5;
    }
    return bufferSize <= requestSize * 2 || bufferSize - requestSize < maxWaste;
}

static void Q4CudaPrintPoolRejectStateLocked(int id, size_t requestSize,
                                                  std::vector<CudaMemoryBuffer> *bigBuffersPtr,
                                                  std::vector<CudaMemoryBuffer> *smallBuffersPtr) {
    if (!q4core::GetBackendOptions().cudaMemCheck &&
        (!q4CudaMallocDisabled.load(std::memory_order_relaxed) ||
         q4CudaMallocRejectLogCount.load(std::memory_order_relaxed) >= 4)) {
        return;
    }
    fprintf(stderr, "[FASTQ4_CUDA_MEM_CHECK] pooled buffers on device %d before rejecting %.2f MB:\n",
            id, requestSize / 1048576.0);
    if (bigBuffersPtr == nullptr || bigBuffersPtr->empty()) {
        fprintf(stderr, "  bigPool: empty\n");
    } else {
        int printed = 0;
        for (int i = 0; i < (int)bigBuffersPtr->size(); i++) {
            auto &b = (*bigBuffersPtr)[i];
            if (b.size < 1024 * 1024 && printed >= 16) {
                continue;
            }
            fprintf(stderr, "  big[%d]: %.2f MB %s %s\n", i, b.size / 1048576.0,
                    b.busy ? "busy" : "free",
                    Q4CudaCanReusePooledBigBuffer(b.size, requestSize) ? "fits" : "skip");
            printed++;
        }
    }
    if (smallBuffersPtr == nullptr || smallBuffersPtr->empty()) {
        fprintf(stderr, "  smallPool: empty\n");
    } else {
        size_t smallFree = 0, smallBusy = 0;
        int freeCount = 0, busyCount = 0;
        for (auto &b : *smallBuffersPtr) {
            if (b.busy) {
                smallBusy += b.size;
                busyCount++;
            } else {
                smallFree += b.size;
                freeCount++;
            }
        }
        fprintf(stderr, "  smallPool: free %.2f MB (%d), busy %.2f MB (%d)\n",
                smallFree / 1048576.0, freeCount, smallBusy / 1048576.0, busyCount);
    }
    fflush(stderr);
}

static size_t Q4CudaReleaseIdleCachedBuffersForDevice(int id) {
    size_t released = 0;
    cudaError_t state = cudaSetDevice(id);
    checkCudaErrors("Error: CUDA error when switching device to release cached memory!", state);

    auto bigIt = bigBuffersMap.find(id);
    if (bigIt != bigBuffersMap.end()) {
        auto &bigBuffers = bigIt->second;
        std::vector<CudaMemoryBuffer> busyBuffers;
        busyBuffers.reserve(bigBuffers.size());
        for (auto &buffer : bigBuffers) {
            if (buffer.busy || buffer.graphPins > 0 ||
                !Q4CudaBufferReadyForReuseLocked(buffer, false, true) ||
                Q4CudaGraphPoolPointerProtectedLocked(buffer.data)) {
                busyBuffers.push_back(buffer);
            } else {
                Q4CudaDestroyReuseEventLocked(buffer);
                state = Q4CudaCheckedFree(buffer.data);
                if (state == cudaSuccess) released += (buffer.size + 255) / 256 * 256;
                if (cudaSuccess != state) {
                    printf("Error: CUDA error when releasing idle big buffer on device %d!", id);
                    checkCudaErrors("", state);
                }
            }
        }
        bigBuffers.swap(busyBuffers);
    }

    auto smallIt = cudaBuffersMap.find(id);
    if (smallIt != cudaBuffersMap.end()) {
        auto &cudaBuffers = smallIt->second;
        std::vector<CudaMemoryBuffer> busyBuffers;
        busyBuffers.reserve(cudaBuffers.size());
        for (auto &buffer : cudaBuffers) {
            if (buffer.busy || buffer.graphPins > 0 ||
                !Q4CudaBufferReadyForReuseLocked(buffer, false, true) ||
                Q4CudaGraphPoolPointerProtectedLocked(buffer.data)) {
                busyBuffers.push_back(buffer);
            } else {
                Q4CudaDestroyReuseEventLocked(buffer);
                state = Q4CudaCheckedFree(buffer.data);
                if (state == cudaSuccess) released += (buffer.size + 255) / 256 * 256;
                if (cudaSuccess != state) {
                    printf("Error: CUDA error when releasing idle buffer on device %d!", id);
                    checkCudaErrors("", state);
                }
            }
        }
        cudaBuffers.swap(busyBuffers);
        noBusyCnt[id] = 0;
        cudaBuffersMinId[id] = (int)cudaBuffers.size();
    }
    return released;
}

std::shared_ptr<q4core::CudaWorkspace> q4core::BorrowIdleCudaWorkspace(int device, size_t bytes) {
    if (device < 0 || !bytes || Q4CudaGraphIsCapturingFast() || Q4CudaGraphMemoryPoolActive() ||
        Q4CudaPoolFrozen(device) || HasCudaReservation(device)) return {};
    CudaDeviceScope scope({device});
    auto view = Q4GetCudaMemPoolView(device);
    std::vector<CudaWorkspace::Region> regions;
    {
        std::lock_guard<std::mutex> lock(*view.lock);
        std::vector<CudaMemoryBuffer *> available, selected;
        for (auto &block : *view.bigBuffers) {
            // Avoid pinning a much larger prefill buffer for a small checkpoint.
            if (block.size > bytes && block.size - bytes > bytes) continue;
            if (!block.busy && !block.graphPins && !block.graphScratchGroup &&
                !IsCudaReservationPointer(block.data) && !Q4CudaGraphPoolPointerProtectedLocked(block.data) &&
                Q4CudaBufferReadyForReuseLocked(block)) {
                available.push_back(&block);
            }
        }
        std::sort(available.begin(), available.end(),
            [](auto *a, auto *b) { return a->size < b->size; });
        size_t needed = bytes;
        while (needed && !available.empty()) {
            auto it = std::lower_bound(available.begin(), available.end(), needed,
                [](auto *block, size_t size) { return block->size / 256 * 256 < size; });
            if (it == available.end()) --it;
            auto *block = *it;
            const size_t capacity = block->size / 256 * 256;
            selected.push_back(block);
            regions.push_back({block->data, capacity});
            needed -= std::min(needed, capacity);
            available.erase(it);
        }
        if (needed) return {};
        for (auto *block : selected) block->busy = true;
    }
    auto release = [device](const std::vector<CudaWorkspace::Region> &blocks) {
        CudaDeviceScope scope({device});
        // Eviction can run on a different thread after a partially failed restore.
        ForceDeviceSync();
        for (const auto &region : blocks) Q4CudaFree(region.data);
    };
    try {
        // Ordinary eager frees may lack a release event. All previous producers
        // must finish before a different thread starts using the leased blocks.
        ForceDeviceSync();
        return std::make_shared<CudaWorkspace>(device, regions, [release, regions]() { release(regions); });
    } catch (...) {
        release(regions);
        throw;
    }
}

std::shared_ptr<q4core::CudaWorkspace> q4core::TakeIdleCudaPrefillWorkspace(size_t continuationBytes) {
    const int device = Q4CudaGetDevice();
    if (HasCudaReservation(device) || Q4CudaGraphMemoryPoolActive() ||
        Q4CudaGraphIsCapturingFast()) return {};
    auto view = Q4GetCudaMemPoolView(device);
    size_t bytes = 0;
    {
        std::lock_guard<std::mutex> lock(*view.lock);
        auto &blocks = *view.bigBuffers;
        auto kept = blocks.begin();
        for (auto &buffer : blocks) {
            if (buffer.busy || buffer.graphPins || IsCudaReservationPointer(buffer.data) ||
                Q4CudaGraphPoolPointerProtectedLocked(buffer.data) ||
                !Q4CudaBufferReadyForReuseLocked(buffer, false, true)) {
                if (&*kept != &buffer) *kept = buffer;
                ++kept;
                continue;
            }
            Q4CudaDestroyReuseEventLocked(buffer);
            checkCudaErrors("CUDA prefill workspace release failed", cudaFree(buffer.data));
            bytes += buffer.size / 256 * 256;
        }
        blocks.erase(kept, blocks.end());
    }
    // Consolidate only already-warmed storage, before serving. Individual
    // cudaMalloc blocks cannot be coalesced when a differently sized chunk
    // needs a contiguous tensor. Leave the small eager and graph pools intact.
    if (!bytes) return {};
    void *base = nullptr;
    continuationBytes -= continuationBytes % 256;
    if (continuationBytes && continuationBytes <= SIZE_MAX - bytes &&
        Q4CudaTryDirectMalloc(&base, bytes + continuationBytes) == FASTQ4_CUDA_TRY_MALLOC_SUCCESS)
        bytes += continuationBytes;
    if (!base && Q4CudaTryDirectMalloc(&base, bytes) != FASTQ4_CUDA_TRY_MALLOC_SUCCESS) return {};
    try {
        std::vector<CudaWorkspace::Region> region{{base, bytes}};
        return std::make_shared<CudaWorkspace>(device, std::move(region),
            [base]() { Q4CudaDirectFree(base); });
    } catch (...) {
        Q4CudaDirectFree(base);
        throw;
    }
}

// A scratch group identifies the transient buffers of mutually exclusive
// graphs. No eager blocks or persistent inputs are eligible. The caller
// retains the graphs and stops borrowing before submitting the next graph.
std::vector<void *> FastQ4SerialScratch(const void *group, size_t stride, std::vector<void *> &bases) {
    std::vector<void *> slots;
    if (!group || !stride || Q4CudaGraphMemoryPoolActive()) return slots;
    auto view = Q4GetCudaMemPoolView(Q4CudaGetDevice());
    std::lock_guard<std::mutex> lock(*view.lock);
    for (const auto &b : *view.bigBuffers) {
        if (b.busy || !b.graphPins || b.graphScratchGroup != group) continue;
        for (size_t i = 0; i < b.size / stride; ++i) {
            bases.push_back(b.data);
            slots.push_back(static_cast<unsigned char *>(b.data) + i * stride);
        }
    }
    return slots;
}

size_t Q4CudaReleaseIdleCachedBuffers(int device) {
    size_t released = 0;
    const int previous = Q4CudaGetDevice();
    auto release = [&](int id) {
        auto view = Q4GetCudaMemPoolView(id);
        std::lock_guard<std::mutex> lock(*view.lock);
        released += Q4CudaReleaseIdleCachedBuffersForDevice(id);
    };
    if (device >= 0) release(device);
    else for (auto &view : Q4SnapshotCudaMemPoolViews()) release(view.device);
    Q4CudaSetDevice(previous);
    return released;
}

static bool Q4CudaRetryMallocAfterReleasingIdle(
        size_t size, void **ret, int id, const char *file, int line,
        cudaError_t *failureState) {
    // cudaFree is forbidden while a stream is being captured. A capture-time
    // pool miss must be reported to the graph path instead of trying the
    // ordinary OOM recovery, which would invalidate every participating rank.
    if (Q4CudaGraphIsCapturingFast()) {
        Q4CudaSetThreadError();
        return false;
    }
    // Once serving has frozen allocations, idle blocks are the reserve that
    // future requests must reuse.  Releasing them cannot make a forbidden
    // allocation succeed and would only destroy the warmed pool.
    if (Q4CudaPoolFrozen(id)) {
        return false;
    }
    cudaGetLastError();
    Q4CudaReleaseIdleCachedBuffersForDevice(id);
    cudaError_t state = Q4CudaCheckedMallocRaw(ret, size, file, line);
    if (failureState != nullptr) {
        *failureState = state;
    }
    return state == cudaSuccess;
}

bool Q4CudaGraphMemoryPoolActive() {
    return q4CudaGraphPoolPhase.load(std::memory_order_acquire) != FASTQ4_CUDA_GRAPH_POOL_IDLE;
}

bool Q4CudaGraphMemoryPoolBegin() {
    Q4CudaClearGraphError();
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    if (q4CudaGraphPoolPhase.load(std::memory_order_relaxed) !=
            FASTQ4_CUDA_GRAPH_POOL_IDLE) {
        return false;
    }
    q4CudaGraphPoolTouchedDuringCapture.clear();
    q4CudaGraphPoolCaptureIds.clear();
    q4CudaGraphParallelResources.clear();
    q4CudaGraphPoolPhase.store(
        FASTQ4_CUDA_GRAPH_POOL_CAPTURING, std::memory_order_release);
    return true;
}

bool Q4CudaGraphMemoryPoolEnd(std::vector<void*> &reservedPointers) {
    reservedPointers.clear();
    std::set<void*> remaining;
    {
        std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
        if (q4CudaGraphPoolPhase.load(std::memory_order_relaxed) !=
                FASTQ4_CUDA_GRAPH_POOL_CAPTURING) {
            return false;
        }
        q4CudaGraphPoolPhase.store(
            FASTQ4_CUDA_GRAPH_POOL_FINALIZING, std::memory_order_release);
        remaining = q4CudaGraphPoolTouchedDuringCapture;
    }

    // Pin every captured pool address while holding the same device-pool lock
    // used by malloc/free. A block may simultaneously be busy on behalf of a
    // persistent Data/workspace; graphPins is an independent ownership count,
    // so either owner may release first without exposing the address early.
    std::vector<Q4CudaMemPoolView> views = Q4SnapshotCudaMemPoolViews();
    for (auto &view : views) {
        std::lock_guard<std::mutex> lock(*view.lock);
        for (auto &buffer : *view.smallBuffers) {
            auto it = remaining.find(buffer.data);
            if (it == remaining.end()) {
                continue;
            }
            remaining.erase(it);
            Q4CudaPinGraphBuffer(buffer);
            reservedPointers.push_back(buffer.data);
        }
        for (auto &buffer : *view.bigBuffers) {
            auto it = remaining.find(buffer.data);
            if (it == remaining.end()) {
                continue;
            }
            remaining.erase(it);
            Q4CudaPinGraphBuffer(buffer);
            reservedPointers.push_back(buffer.data);
        }
        *view.noBusy = 0;
        *view.minId = (int)view.smallBuffers->size();
        for (int i = 0; i < (int)view.smallBuffers->size(); ++i) {
            const CudaMemoryBuffer &buffer = (*view.smallBuffers)[i];
            if (!buffer.busy && buffer.graphPins == 0) {
                *view.noBusy += buffer.size;
                *view.minId = std::min(*view.minId, i);
            }
        }
    }

    bool ok = remaining.empty();
    {
        std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
        q4CudaGraphPoolTouchedDuringCapture.clear();
        q4CudaGraphPoolCaptureIds.clear();
        q4CudaGraphParallelResources.clear();
        q4CudaGraphPoolPhase.store(
            FASTQ4_CUDA_GRAPH_POOL_IDLE, std::memory_order_release);
    }
    if (!ok) {
        std::vector<void*> rollback = reservedPointers;
        reservedPointers.clear();
        Q4CudaGraphMemoryPoolRelease(rollback);
    }
    return ok;
}

void Q4CudaGraphMemoryPoolAbort() {
    std::lock_guard<std::mutex> guard(q4CudaGraphPoolMutex);
    q4CudaGraphPoolTouchedDuringCapture.clear();
    q4CudaGraphPoolCaptureIds.clear();
    q4CudaGraphParallelResources.clear();
    q4CudaGraphPoolPhase.store(
        FASTQ4_CUDA_GRAPH_POOL_IDLE, std::memory_order_release);
}

void Q4CudaGraphMemoryPoolRelease(const std::vector<void*> &reservedPointers) {
    std::set<void*> remaining(reservedPointers.begin(), reservedPointers.end());
    std::vector<Q4CudaMemPoolView> views = Q4SnapshotCudaMemPoolViews();
    for (auto &view : views) {
        std::lock_guard<std::mutex> lock(*view.lock);
        for (int i = 0; i < (int)view.smallBuffers->size(); ++i) {
            CudaMemoryBuffer &buffer = (*view.smallBuffers)[i];
            auto it = remaining.find(buffer.data);
            if (it == remaining.end()) {
                continue;
            }
            if (buffer.graphPins > 0) {
                buffer.graphPins--;
                if (!buffer.graphPins) buffer.graphScratchGroup = nullptr;
                if (buffer.graphPins == 0 && !buffer.busy) {
                    *view.minId = std::min(*view.minId, i);
                }
            } else {
                Q4CudaSetThreadError();
            }
            remaining.erase(it);
        }
        for (auto &buffer : *view.bigBuffers) {
            auto it = remaining.find(buffer.data);
            if (it == remaining.end()) {
                continue;
            }
            if (buffer.graphPins > 0) {
                buffer.graphPins--;
                if (!buffer.graphPins) buffer.graphScratchGroup = nullptr;
            } else {
                Q4CudaSetThreadError();
            }
            remaining.erase(it);
        }
        *view.noBusy = 0;
        *view.minId = (int)view.smallBuffers->size();
        for (int i = 0; i < (int)view.smallBuffers->size(); ++i) {
            const CudaMemoryBuffer &buffer = (*view.smallBuffers)[i];
            if (!buffer.busy && buffer.graphPins == 0) {
                *view.noBusy += buffer.size;
                *view.minId = std::min(*view.minId, i);
            }
        }
    }
    if (!remaining.empty()) {
        Q4CudaSetThreadError();
    }
}

struct Q4CudaAllocationRecording {
    std::vector<size_t> *requests;
    Q4CudaAllocationRecording *previous;
    std::map<std::pair<void*, std::vector<int>>, size_t> blocks;
    std::vector<std::pair<int, int>> branches;
    int nextRegion = -1;
};
static thread_local Q4CudaAllocationRecording *q4CudaUniqueAllocationRecorder = nullptr;

static int Q4CudaRecordedParallelRegion() {
    auto *r = q4CudaUniqueAllocationRecorder;
    return r && r->requests && r->nextRegion > std::numeric_limits<int>::min() ? r->nextRegion-- : 0;
}
static void Q4CudaRecordParallelStage(int region, int stage) {
    auto *r = q4CudaUniqueAllocationRecorder;
    if (!r || !r->requests) return;
    if (stage == 0) r->branches.emplace_back(region, 0);
    else if (!r->branches.empty() && r->branches.back().first == region) {
        if (stage == 1) r->branches.back().second = 1;
        else r->branches.pop_back();
    }
}

void *Q4CudaBeginAllocationRecording(std::vector<size_t> *requests) {
    auto *recording = new Q4CudaAllocationRecording{
        requests, q4CudaUniqueAllocationRecorder, {}};
    q4CudaUniqueAllocationRecorder = recording;
    return recording;
}

void Q4CudaEndAllocationRecording(void *context) {
    auto *recording = static_cast<Q4CudaAllocationRecording*>(context);
    q4CudaUniqueAllocationRecorder = recording->previous;
    delete recording;
}

static void Q4CudaRecordAllocation(void *pointer, size_t size) {
    auto *recording = q4CudaUniqueAllocationRecorder;
    if (!recording || !recording->requests || !pointer || !size) return;
    auto *requests = recording->requests;
    // Distinguish concurrent branch lifetimes, not sequential region ids.
    // Repeated layers still reserve their peak reusable scratch, rather than
    // adding every layer's temporaries to the graph memory budget.
    std::vector<int> branch;
    for (const auto &entry : recording->branches) branch.push_back(entry.second);
    while (!branch.empty() && branch.back() == 0) branch.pop_back();
    const auto entry = recording->blocks.emplace(std::make_pair(pointer, branch), requests->size());
    if (entry.second) requests->push_back(size);
    else (*requests)[entry.first->second] = std::max((*requests)[entry.first->second], size);
}

static void *Q4CudaMallocImpl(
        size_t size, Q4CudaTryMallocResult *tryResult) {
    if (fastq4::memory::strict()) fastq4::memory::denied("Q4CudaMalloc", size);
    if (tryResult != nullptr) {
        *tryResult = FASTQ4_CUDA_TRY_MALLOC_ERROR;
    }
    auto allocationSucceeded = [&](void *ret) {
        Q4CudaRecordAllocation(ret, size);
        if (tryResult != nullptr) {
            *tryResult = FASTQ4_CUDA_TRY_MALLOC_SUCCESS;
        }
        return ret;
    };
    int id = -1;
    cudaError_t state = cudaSuccess;
    state = cudaGetDevice(&id);
    checkCudaErrors("Error: CUDA error when find device!", state);
    if (state != cudaSuccess || id < 0) {
        return nullptr;
    }
    Q4CudaMemPoolView view = Q4GetCudaMemPoolView(id);
    Q4CudaGraphCaptureIdentity captureIdentity =
        Q4CudaGraphCurrentCaptureIdentity();
    const bool capturePoolOnly = captureIdentity.valid ||
        Q4CudaGraphIsCapturingFast();
    void *workspacePointer = nullptr;
    if (q4core::TryAllocateCudaWorkspace(id, size, &workspacePointer)) {
        // Arena suballocations have eager stream lifetimes; graph replay must
        // continue to use the existing graph-owned allocation mechanism.
        if (capturePoolOnly) {
            if (workspacePointer) q4core::TryFreeCudaWorkspace(workspacePointer);
            Q4CudaSetThreadError();
            return nullptr;
        }
        if (workspacePointer) return allocationSucceeded(workspacePointer);
        if (tryResult) *tryResult = FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
        else Q4CudaSetThreadError();
        return nullptr;
    }
    const bool frozen = Q4CudaPoolFrozen(id);
    const bool graphRequest = capturePoolOnly || q4CudaGraphWorkspaceReserving;
    const bool sharingScratch = q4CudaGraphScratchGroup && graphRequest;
    const bool useAnyFittingPooledBuffer = capturePoolOnly || sharingScratch || frozen;
    // Preflight can still allocate a matching block. Pinning an oversized
    // eager block here can strand the next prefill's entire working set.
    // Captures and frozen pools must retain the unrestricted fallback.
    const bool sizingGraph = sharingScratch && !capturePoolOnly && !frozen;
    const bool large = size > 1024 * 1024;
    auto &bigBuffers = *view.bigBuffers;
    auto &smallBuffers = *view.smallBuffers;
    std::lock_guard<std::mutex> lock(*view.lock);
    auto useBigBlock = [&](int index) {
        auto &buffer = bigBuffers[index];
        buffer.busy = true;
        Q4CudaGraphPoolAfterAllocLocked(buffer.data, captureIdentity);
#ifdef CUDA_MEM_DEBUG
        CudaMemDebugRecord(buffer.data, size);
#endif
        return allocationSucceeded(buffer.data);
    };
retryPoolAllocation:
    if (large) {
        int selId = -1;
        for (int i = 0; i < bigBuffers.size(); i++) {
            if (!bigBuffers[i].busy && Q4CudaGraphScratchReusable(bigBuffers[i]) &&
                Q4CudaBufferReadyForReuseLocked(
                    bigBuffers[i], captureIdentity.valid) &&
                Q4CudaGraphPoolPointerReusableLocked(
                    bigBuffers[i].data, captureIdentity) &&
                Q4CudaCanReusePooledBigBuffer(bigBuffers[i].size, size) &&
                (!sizingGraph || bigBuffers[i].graphPins || bigBuffers[i].size - size <= size / 2)) {
                // Prefer a reusable block already pinned by this graph family.
                // A closer-fitting eager block would stay pinned at every new shape.
                const bool pinned = sharingScratch && bigBuffers[i].graphPins;
                const bool bestPinned = selId >= 0 && sharingScratch && bigBuffers[selId].graphPins;
                if (selId == -1 || (pinned != bestPinned ? pinned : bigBuffers[i].size < bigBuffers[selId].size)) {
                    selId = i;
                }
            }
        }
        // During Volta prefill, a smaller GDN temporary can otherwise occupy
        // the only block large enough for the next expert projection until
        // its release event completes. Try the stream-ordered arena first.
        if (selId >= 0 && !frozen && !graphRequest && size <= bigBuffers[selId].size / 2 &&
            !Q4CudaGraphMemoryPoolActive() && Q4CudaRuntimeArch() == 70) {
            if (void *slice = q4core::TryAllocatePrefillTemporary(id, size)) return allocationSucceeded(slice);
        }
        if (selId != -1) return useBigBlock(selId);
    } else {
        int selectedSmall = -1;
        for (int i = q4CudaGraphScratchGroup ? 0 : *view.minId; i < smallBuffers.size(); i++) {
            if (smallBuffers[i].size >= size && !smallBuffers[i].busy &&
                Q4CudaGraphScratchReusable(smallBuffers[i]) &&
                Q4CudaBufferReadyForReuseLocked(
                    smallBuffers[i], captureIdentity.valid) &&
                Q4CudaGraphPoolPointerReusableLocked(
                    smallBuffers[i].data, captureIdentity)) {
                if (selectedSmall < 0 || smallBuffers[i].size < smallBuffers[selectedSmall].size) {
                    selectedSmall = i;
                }
                // Preflight and capture need the same best fit. Keep first fit for eager requests.
                if (!graphRequest || smallBuffers[i].size == size) break;
            }
        }
        if (selectedSmall >= 0) {
            auto &buffer = smallBuffers[selectedSmall];
            buffer.busy = true;
            Q4CudaGraphPoolAfterAllocLocked(buffer.data, captureIdentity);
            if (buffer.graphPins == 0) *view.noBusy -= buffer.size;
            while (*view.minId < smallBuffers.size() &&
                   (smallBuffers[*view.minId].busy || smallBuffers[*view.minId].graphPins > 0)) {
                (*view.minId)++;
            }
#ifdef CUDA_MEM_DEBUG
            CudaMemDebugRecord(buffer.data, size);
#endif
            return allocationSucceeded(buffer.data);
        }
    }
    // Ordinary temporaries can borrow stream-ordered slices even when
    // frozen. Graphs need stable pool addresses through the last replay.
    if (!graphRequest && !Q4CudaGraphMemoryPoolActive()) {
        if (void *slice = q4core::TryAllocatePrefillTemporary(id, size)) return allocationSucceeded(slice);
    }
    if (useAnyFittingPooledBuffer) {
        int selId = -1;
        for (int i = 0; i < bigBuffers.size(); i++) {
            if (!bigBuffers[i].busy && Q4CudaGraphScratchReusable(bigBuffers[i]) &&
                Q4CudaBufferReadyForReuseLocked(
                    bigBuffers[i], captureIdentity.valid) &&
                bigBuffers[i].size >= size &&
                (!sizingGraph || bigBuffers[i].graphPins) &&
                Q4CudaGraphPoolPointerReusableLocked(
                    bigBuffers[i].data, captureIdentity)) {
                if (selId == -1 || bigBuffers[selId].size > bigBuffers[i].size) {
                    selId = i;
                }
            }
        }
        if (selId != -1) return useBigBlock(selId);
    }
    if (capturePoolOnly && Q4CudaGraphRelaxParallelScratch(captureIdentity))
        goto retryPoolAllocation;
    void *ret = nullptr;
    if (tryResult && (capturePoolOnly || frozen)) {
        // Preflight may split already reserved memory. During capture
        // even this is forbidden. Register the block in the usual pool
        // below so graph pins and physical release track its lifetime.
        if (capturePoolOnly || !q4CudaGraphWorkspaceReserving ||
            !q4core::TryAllocateCudaReservation(id, size, &ret) || !ret) {
            *tryResult = FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
            return nullptr;
        }
    } else {
        if (useAnyFittingPooledBuffer) {
            Q4CudaPrintPoolRejectStateLocked(id, size, view.bigBuffers, view.smallBuffers);
        }
        if (capturePoolOnly) {
            q4CudaGraphLastError = "capture workspace exhausted: " + std::to_string(size) + " bytes on device " + std::to_string(id);
            Q4CudaSetThreadError();
            return nullptr;
        }
        state = Q4CudaCheckedMallocRaw(&ret, size, __FILE__, __LINE__);
        if (state == cudaErrorMemoryAllocation &&
            Q4CudaRetryMallocAfterReleasingIdle(size, &ret, id, __FILE__, __LINE__, &state)) {
            state = cudaSuccess;
        }
    }
    if (cudaSuccess != state) {
        if (tryResult != nullptr &&
            state == cudaErrorMemoryAllocation &&
            !Q4CudaGetThreadError()) {
            cudaGetLastError();
            *tryResult = FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
            return nullptr;
        }
        // An eager probe of an optional strict window runs before capture
        // and seal. Unwind through the existing graph recovery path before
        // a null Data allocation would terminate the process.
        const bool capacity = state == cudaErrorMemoryAllocation && !Q4CudaGetThreadError() && !capturePoolOnly;
        if (capacity && q4core::FastQ4FixedPrefillCapture()) {
            cudaGetLastError();
            throw q4core::CudaWorkspaceExhausted("insufficient CUDA prefill workspace for " +
                std::to_string(size) + " bytes on device " + std::to_string(id));
        }
        size_t freeMem = 0, totalMem = 0, available = 0;
        cudaMemGetInfo(&freeMem, &totalMem);
        const bool reserved = q4core::GetCudaReservationFreeBytes(id, available);
        fprintf(stderr, "Error: CUDA error when allocating %zu bytes on device %d! "
                        "gpuFree: %zu MB / %zu MB. phase=%s allocator=%s\n",
                size, id, freeMem >> 20, totalMem >> 20,
                (reserved || fastq4::memory::sealed()) ? "pooled-serving" : "startup",
                reserved ? "reserved" : frozen ? "frozen" : "driver");
        if (reserved)
            fprintf(stderr, "fastq4 reserved workspace free=%zu bytes (total across gaps). "
                            "Driver free memory cannot extend the reservation.\n", available);
        if (capacity && reserved && !graphRequest && q4core::RequestWorkspaceScope::Enabled()) {
            cudaGetLastError();
            throw q4core::CudaWorkspaceExhausted("reserved CUDA workspace exhausted for " +
                std::to_string(size) + " bytes on device " + std::to_string(id));
        }
        checkCudaErrors("", state);
        return nullptr;
    }
    (large ? bigBuffers : smallBuffers).emplace_back(ret, size, true);
    Q4CudaGraphPoolAfterAllocLocked(ret, captureIdentity);
#ifdef CUDA_MEM_DEBUG
    CudaMemDebugRecord(ret, size);
#endif
    return allocationSucceeded(ret);
}

Q4CudaTryMallocResult Q4CudaTryMalloc(
        void **ret, size_t size) {
    if (fastq4::memory::strict()) fastq4::memory::denied("Q4CudaTryMalloc", size);
    if (ret == nullptr) {
        return FASTQ4_CUDA_TRY_MALLOC_ERROR;
    }
    *ret = nullptr;
    if (Q4CudaGetThreadError()) {
        return FASTQ4_CUDA_TRY_MALLOC_ERROR;
    }
    Q4CudaTryMallocResult result = FASTQ4_CUDA_TRY_MALLOC_ERROR;
    *ret = Q4CudaMallocImpl(size, &result);
    if (Q4CudaGetThreadError()) {
        if (*ret != nullptr) {
            Q4CudaFree(*ret);
            *ret = nullptr;
        }
        return FASTQ4_CUDA_TRY_MALLOC_ERROR;
    }
    return result;
}

bool Q4CudaReserveGraphWorkspace(const std::vector<size_t> &requests) {
    if (Q4CudaGraphIsCapturingFast()) return false;
    Q4CudaAllocationRecorder suspend(nullptr);
    struct Reservation {
        bool previous = q4CudaGraphWorkspaceReserving;
        Reservation() { q4CudaGraphWorkspaceReserving = true; }
        ~Reservation() { q4CudaGraphWorkspaceReserving = previous; }
    } reservation;
    std::vector<void *> blocks;
    blocks.reserve(requests.size());
    bool ok = true;
    for (size_t size : requests) {
        if (!size) continue;
        void *ptr = nullptr;
        if (Q4CudaTryMalloc(&ptr, size) != FASTQ4_CUDA_TRY_MALLOC_SUCCESS) {
            q4CudaGraphLastError = "graph workspace reservation failed: " +
                std::to_string(size) + " bytes on device " + std::to_string(Q4CudaGetDevice());
            ok = false;
            break;
        }
        blocks.push_back(ptr);
    }
    for (void *ptr : blocks) Q4CudaFree(ptr);
    return ok;
}

void * Q4CudaMalloc(size_t size) {
    return Q4CudaMallocImpl(size, nullptr);
}

void Q4CudaForceFree(void *ret) {
    if (ret == nullptr) {
        return;
    }
    if (q4core::TryFreeCudaWorkspace(ret)) return;
    if (Q4CudaTryFreeWeightSlabPtr(ret)) {
        return;
    }
    int oriId = Q4CudaGetDevice();
    cudaError_t state = cudaSuccess;

    std::vector<Q4CudaMemPoolView> views = Q4SnapshotCudaMemPoolViews();
    for (auto &view : views) {
        std::lock_guard<std::mutex> lock(*view.lock);
        auto &cudaBuffers = *view.smallBuffers;
        for (int i = 0; i < (int)cudaBuffers.size(); i++) {
            if (cudaBuffers[i].data == ret) {
                if (cudaBuffers[i].graphPins > 0 ||
                    Q4CudaGraphPoolPointerProtectedLocked(ret)) {
                    if (cudaBuffers[i].busy) {
                        cudaBuffers[i].busy = false;
                        if (cudaBuffers[i].graphPins == 0) {
                            *view.noBusy += cudaBuffers[i].size;
                            *view.minId = std::min(*view.minId, i);
                        }
                    }
#ifdef CUDA_MEM_DEBUG
                    CudaMemDebugRemove(ret);
#endif
                    return;
                }
                state = cudaSetDevice(view.device);
                Q4CudaDestroyReuseEventLocked(cudaBuffers[i]);
                state = Q4CudaCheckedFree(cudaBuffers[i].data);
                if (cudaSuccess != state) {
                    printf("Error: CUDA error when force releasing memory on device %d!", view.device);
                }
                cudaBuffers.erase(cudaBuffers.begin() + i);
                *view.noBusy = 0;
                *view.minId = (int)cudaBuffers.size();
                for (int j = 0; j < (int)cudaBuffers.size(); j++) {
                    if (!cudaBuffers[j].busy && cudaBuffers[j].graphPins == 0) {
                        *view.noBusy += cudaBuffers[j].size;
                        *view.minId = std::min(*view.minId, j);
                    }
                }
#ifdef CUDA_MEM_DEBUG
                CudaMemDebugRemove(ret);
#endif
                Q4CudaSetDevice(oriId);
                checkCudaErrors("CUDA error when force releasing memory!", state);
                return;
            }
        }
        auto &bigBuffers = *view.bigBuffers;
        for (int i = 0; i < (int)bigBuffers.size(); i++) {
            if (bigBuffers[i].data == ret) {
                if (bigBuffers[i].graphPins > 0 ||
                    Q4CudaGraphPoolPointerProtectedLocked(ret)) {
                    bigBuffers[i].busy = false;
#ifdef CUDA_MEM_DEBUG
                    CudaMemDebugRemove(ret);
#endif
                    return;
                }
                state = cudaSetDevice(view.device);
                Q4CudaDestroyReuseEventLocked(bigBuffers[i]);
                state = Q4CudaCheckedFree(bigBuffers[i].data);
                if (cudaSuccess != state) {
                    printf("Error: CUDA error when force releasing big memory on device %d!", view.device);
                }
                bigBuffers.erase(bigBuffers.begin() + i);
#ifdef CUDA_MEM_DEBUG
                CudaMemDebugRemove(ret);
#endif
                Q4CudaSetDevice(oriId);
                checkCudaErrors("CUDA error when force releasing big memory!", state);
                return;
            }
        }
    }
#ifdef CUDA_MEM_DEBUG
    CudaMemDebugRemove(ret);
#endif
    state = Q4CudaCheckedFree(ret);
    Q4CudaSetDevice(oriId);
    checkCudaErrors("CUDA error when force releasing uncached memory!", state);
}

bool Q4CudaFreeAfterStream(void *ret, cudaStream_t stream) {
    if (ret == nullptr) {
        return true;
    }
    if (q4core::IsCudaWorkspacePointer(ret)) {
        if (stream == cudaStreamPerThread) {
            return q4core::TryFreeCudaWorkspace(ret);
        }
        return q4core::TryFreeCudaWorkspaceAfterStream(ret, reinterpret_cast<void *>(stream));
    }
    Q4CudaGraphCaptureIdentity captureIdentity =
        Q4CudaGraphCurrentCaptureIdentity();
    if (captureIdentity.valid || Q4CudaGraphIsCapturingFast()) {
        return false;
    }

    int device = Q4CudaGetDevice();
    Q4CudaMemPoolView view = Q4GetCudaMemPoolView(device);
    std::lock_guard<std::mutex> lock(*view.lock);
    auto deferBuffer = [&](CudaMemoryBuffer &buffer, int smallIndex) {
        if (!buffer.busy || buffer.reusePending ||
            !Q4CudaGraphPoolBeforeFreeLocked(ret, captureIdentity)) {
            return false;
        }
        if (buffer.reuseReadyEvent == nullptr) {
            cudaError_t createState = cudaEventCreateWithFlags(
                &buffer.reuseReadyEvent, cudaEventDisableTiming);
            if (createState != cudaSuccess) {
                checkCudaErrors(
                    "Error: CUDA error when creating deferred pool event!",
                    createState);
                return false;
            }
        }
        cudaError_t recordState = cudaEventRecord(
            buffer.reuseReadyEvent, stream);
        if (recordState != cudaSuccess) {
            checkCudaErrors(
                "Error: CUDA error when recording deferred pool event!",
                recordState);
            return false;
        }
        buffer.reusePending = true;
        buffer.busy = false;
        if (smallIndex >= 0 && buffer.graphPins == 0) {
            *view.noBusy += buffer.size;
            *view.minId = std::min(*view.minId, smallIndex);
        }
#ifdef CUDA_MEM_DEBUG
        CudaMemDebugRemove(ret);
#endif
        return true;
    };

    for (int i = 0; i < (int)view.smallBuffers->size(); ++i) {
        CudaMemoryBuffer &buffer = (*view.smallBuffers)[i];
        if (buffer.data == ret) {
            return deferBuffer(buffer, i);
        }
    }
    for (CudaMemoryBuffer &buffer : *view.bigBuffers) {
        if (buffer.data == ret) {
            return deferBuffer(buffer, -1);
        }
    }
    return false;
}

bool Q4CudaFreeAfterCurrentThreadStream(void *ret) {
    return Q4CudaFreeAfterStream(ret, cudaStreamPerThread);
}

void Q4CudaFree(void *ret) {
    if (ret == nullptr) {
        return;
    }
    if (q4core::TryFreeCudaWorkspace(ret)) return;
    if (Q4CudaTryFreeWeightSlabPtr(ret)) {
        return;
    }
    int oriId = Q4CudaGetDevice();
    Q4CudaGraphCaptureIdentity captureIdentity =
        Q4CudaGraphCurrentCaptureIdentity();

    // 优先只查当前 rank 的本地池。归还池内指针只修改 busy 标记，
    // 不调用 CUDA API。若本地未命中，再在不持锁时查询指针真实设备，
    // 仅检查 owner 的池；避免其它 rank 为释放本地临时张量而先抢 device 0 的锁。
    std::vector<Q4CudaMemPoolView> views = Q4SnapshotCudaMemPoolViews();
    auto releaseFromPool = [&](Q4CudaMemPoolView &view) {
        std::lock_guard<std::mutex> lock(*view.lock);
        auto &cudaBuffers = *view.smallBuffers;
        for (int i = 0; i < cudaBuffers.size(); i++) {
            if (cudaBuffers[i].data == ret) {
                if (!Q4CudaGraphPoolBeforeFreeLocked(
                        ret, captureIdentity)) {
                    return true;
                }
                if (cudaBuffers[i].busy) {
                    cudaBuffers[i].busy = false;
                    if (cudaBuffers[i].graphPins == 0) {
                        *view.noBusy += cudaBuffers[i].size;
                        *view.minId = std::min(*view.minId, i);
                    }
                }
#ifdef CUDA_MEM_DEBUG
                CudaMemDebugRemove(ret);
#endif
                return true;
            }
        }
        auto &bigBuffers = *view.bigBuffers;
        for (int i = 0; i < bigBuffers.size(); i++) {
            if (bigBuffers[i].data == ret) {
                if (!Q4CudaGraphPoolBeforeFreeLocked(
                        ret, captureIdentity)) {
                    return true;
                }
                bigBuffers[i].busy = false;
#ifdef CUDA_MEM_DEBUG
                CudaMemDebugRemove(ret);
#endif
                return true;
            }
        }
        return false;
    };

    auto currentView = std::find_if(views.begin(), views.end(),
                                    [&](const Q4CudaMemPoolView &view) {
                                        return view.device == oriId;
                                    });
    if (currentView != views.end() && releaseFromPool(*currentView)) {
        return;
    }

    int pointerDevice = -1;
    cudaPointerAttributes attributes;
    cudaError_t attributeState = cudaPointerGetAttributes(&attributes, ret);
    if (attributeState == cudaSuccess) {
#if (CUDART_VERSION < 10000) && !(defined(USE_ROCM))
        if (attributes.memoryType == cudaMemoryTypeDevice) {
#else
        if (attributes.type == cudaMemoryTypeDevice ||
            attributes.type == cudaMemoryTypeManaged) {
#endif
            pointerDevice = attributes.device;
        }
    } else {
        cudaGetLastError();
    }

    if (pointerDevice >= 0) {
        if (pointerDevice != oriId) {
            auto ownerView = std::find_if(views.begin(), views.end(),
                                          [&](const Q4CudaMemPoolView &view) {
                                              return view.device == pointerDevice;
                                          });
            if (ownerView != views.end() && releaseFromPool(*ownerView)) {
                return;
            }
        }
    } else {
        // Compatibility fallback for pointers whose attributes cannot be
        // queried. Never hold more than one device lock at a time.
        for (auto &view : views) {
            if (currentView != views.end() && view.lock == currentView->lock) {
                continue;
            }
            if (releaseFromPool(view)) {
                return;
            }
        }
    }

    // 未在任何池中找到：直接释放。此处不持有任何池锁，避免跨设备阻塞。
    if (Q4CudaGraphPoolPointerProtectedLocked(ret)) {
        return;
    }
    if (q4CudaGraphPoolPhase.load(std::memory_order_acquire) !=
            FASTQ4_CUDA_GRAPH_POOL_IDLE) {
        // Whole-step capture only supports allocations owned by fastq4's
        // tracked pool. Freeing an untracked pointer would invalidate a graph
        // that may retain it, so reject the capture instead.
        Q4CudaSetThreadError();
        return;
    }
#ifdef CUDA_MEM_DEBUG
    CudaMemDebugRemove(ret);
#endif
    if (pointerDevice >= 0 && pointerDevice != oriId) {
        cudaError_t switchState = cudaSetDevice(pointerDevice);
        if (switchState != cudaSuccess) {
            checkCudaErrors("CUDA error when switching to the pointer owner before release!", switchState);
            cudaError_t restoreState = cudaSetDevice(oriId);
            checkCudaErrors("CUDA error when restoring device after a failed release switch!", restoreState);
            return;
        }
    }
    if (q4CudaNcclActive.load(std::memory_order_relaxed)) {
        // 同 cudaMalloc：真实 cudaFree 前排空在途 NCCL，避免争用 CUDA 驱动锁导致跨 rank 死锁。
        cudaError_t syncState = cudaDeviceSynchronize();
        checkCudaErrors("CUDA error when synchronizing before release!", syncState);
    }
    cudaError_t state = Q4CudaCheckedFree(ret);
    cudaError_t restoreState = cudaSetDevice(oriId);
    checkCudaErrors("CUDA error when release memory!", state);
    checkCudaErrors("CUDA error when restoring device after release!", restoreState);
}

int Q4CudaTryMallocBigBuffers(size_t size, int count) {
    if (fastq4::memory::strict()) fastq4::memory::denied("Q4CudaTryMallocBigBuffers", size);
    if (size == 0 || count <= 0) {
        return 0;
    }
    int id = -1;
    cudaError_t state = cudaGetDevice(&id);
    if (state != cudaSuccess || id < 0) {
        checkCudaErrors("Error: CUDA error when finding device for reserve allocation!", state);
        return 0;
    }

    Q4CudaMemPoolView view = Q4GetCudaMemPoolView(id);
    std::lock_guard<std::mutex> lock(*view.lock);
    auto &bigBuffers = *view.bigBuffers;
    int allocated = 0;
    for (; allocated < count; allocated++) {
        void *ret = nullptr;
        // A reserve is itself reusable idle-pool capacity.  Do not use the
        // ordinary OOM retry here: that retry releases existing idle blocks and
        // could turn a partially successful reserve into one final block while
        // still reporting success to the caller.
        state = Q4CudaCheckedMallocRaw(&ret, size, __FILE__, __LINE__);
        if (state == cudaSuccess && ret == nullptr) {
            state = cudaErrorMemoryAllocation;
        }
        if (state != cudaSuccess || ret == nullptr) {
            if (ret != nullptr) {
                Q4CudaCheckedFree(ret);
                ret = nullptr;
            }
            size_t freeMem = 0, totalMem = 0;
            cudaMemGetInfo(&freeMem, &totalMem);
            fprintf(stderr,
                    "[fastq4] CUDA reserve allocation stopped on device %d: "
                    "%d/%d blocks of %.0f MB allocated, gpuFree %.0f/%.0f MB, "
                    "error=%s. Existing pool blocks were preserved.\n",
                    id, allocated, count, size / 1048576.0,
                    freeMem / 1048576.0, totalMem / 1048576.0,
                    cudaGetErrorString(state));
            fflush(stderr);
            // Capacity failures are handled by the return value.  Clear the
            // runtime's last-error slot without setting fastq4's capture-wide
            // error flags; callers that require the full reserve will abort.
            cudaGetLastError();
            if (state != cudaErrorMemoryAllocation) {
                checkCudaErrors(
                    "Error: unexpected CUDA failure during reserve allocation!",
                    state);
            }
            break;
        }
        bigBuffers.push_back(CudaMemoryBuffer(ret, size, false));
    }
    return allocated;
}

void Q4CudaMallocBigBuffer(size_t size) {
    if (fastq4::memory::strict()) fastq4::memory::denied("Q4CudaMallocBigBuffer", size);
    void * ret = nullptr;
    int id = -1;
    cudaGetDevice(&id);
    Q4CudaMemPoolView view = Q4GetCudaMemPoolView(id);
    std::lock_guard<std::mutex> lock(*view.lock);
    auto &bigBuffers = *view.bigBuffers;
    auto state = Q4CudaCheckedMallocWithIdlePoolRetry(&ret, size, id, view, __FILE__, __LINE__);
    if (cudaSuccess != state) {
        fprintf(stderr, "Error: CUDA error when allocating %zu MB memory on device %d!", size >> 20, id);
        checkCudaErrors("", state);
        return;
    }
    bigBuffers.push_back(CudaMemoryBuffer(ret, size, false));
}

static void Q4CudaClearBigBufferWithRetain(
        size_t retainBytes, bool currentDeviceOnly, bool boundedRetain = false) {
    if (q4CudaMallocDisabled.load(std::memory_order_relaxed)) {
        return;
    }
    int id = -1;
    std::vector<Q4CudaMemPoolView> views;
    if (currentDeviceOnly) {
        cudaGetDevice(&id);
        views.push_back(Q4GetCudaMemPoolView(id));
    } else {
        views = Q4SnapshotCudaMemPoolViews();
    }
    if (views.empty())
        return;
    cudaError_t state = cudaSuccess;
    bool switchedDevice = false;
    // 逐设备各自加锁清理：cudaSetDevice/cudaFree 只在对应设备锁内进行，
    // 不会同时持有多把设备锁，避免跨设备阻塞。
    for (auto &view : views) {
        std::lock_guard<std::mutex> lock(*view.lock);
        auto &bigBuffers = *view.bigBuffers;
        size_t littleMemSumLimit = retainBytes; // 留一小部分复用
        if (boundedRetain) {
            // Device capacity is constant; keep this cache local to callers
            // that opt into reuse, without extending every pool view.
            static thread_local std::map<int, size_t> capacities;
            size_t &capacity = capacities[view.device];
            if (capacity == 0) {
                cudaDeviceProp prop;
                state = cudaGetDeviceProperties(&prop, view.device);
                checkCudaErrors("Error: CUDA error when reading workspace capacity!", state);
                capacity = prop.totalGlobalMem;
            }
            // Retain reusable workspaces within a device-relative budget. Do not
            // query free memory on every forward: that may wait for queued GPU
            // work. Allocation pressure is handled by the idle-pool OOM retry.
            littleMemSumLimit = capacity / 4;
            size_t potentialIdleBytes = 0;
            for (const auto &buf : bigBuffers) {
                if (!buf.busy && buf.graphPins == 0) {
                    potentialIdleBytes += buf.size;
                }
            }
            if (potentialIdleBytes <= littleMemSumLimit) continue;
        }
        if (id < 0) {
            cudaGetDevice(&id);
        }
        state = cudaSetDevice(view.device);
        checkCudaErrors(
            "Error: CUDA error when switching device to clear big buffers!",
            state);
        switchedDevice = true;
        std::vector <CudaMemoryBuffer> temp;
        size_t littleMemSum = 0;
        size_t idleBytes = 0;
        std::vector <std::pair <std::size_t, int > > v;
        for (int i = 0; i < bigBuffers.size(); i++) {
            if (!bigBuffers[i].busy && bigBuffers[i].graphPins == 0 &&
                Q4CudaBufferReadyForReuseLocked(bigBuffers[i])) {
                v.push_back(std::make_pair(bigBuffers[i].size, i));
                idleBytes += bigBuffers[i].size;
            }
        }
        if (boundedRetain && idleBytes <= littleMemSumLimit) continue;
        std::sort(v.begin(), v.end());
        std::set <int> littleMemIds;
        for (int i = 0; i < v.size(); i++) {
            littleMemSum += v[i].first;
            if (littleMemSum > littleMemSumLimit) {
                break;
            }
            littleMemIds.insert(v[i].second);
        }
        for (int i = 0; i < bigBuffers.size(); i++) {
            if (!bigBuffers[i].busy && bigBuffers[i].graphPins == 0 &&
                Q4CudaBufferReadyForReuseLocked(bigBuffers[i]) &&
                littleMemIds.find(i) == littleMemIds.end() &&
                !Q4CudaGraphPoolPointerProtectedLocked(
                    bigBuffers[i].data)) {
                state = cudaSetDevice(view.device);
                Q4CudaDestroyReuseEventLocked(bigBuffers[i]);
                state = Q4CudaCheckedFree(bigBuffers[i].data);
                if (cudaSuccess != state)
                    printf("Error: CUDA error when release memory on device %d!", view.device);
                checkCudaErrors("", state);
            } else {
                temp.push_back(bigBuffers[i]);
            }
        }
        bigBuffers.clear();
        bigBuffers = temp;
    }
    if (switchedDevice && id >= 0) {
        cudaSetDevice(id);
    }
}

void Q4CudaClearBigBuffer() {
    Q4CudaClearBigBufferWithRetain(300ULL * 1024ULL * 1024ULL, false);
}

void Q4CudaTrimBigBuffer() {
    Q4CudaClearBigBufferWithRetain(0, false, true);
}

void Q4CudaClearBigBufferCurrentDevice() {
    Q4CudaClearBigBufferWithRetain(300ULL * 1024ULL * 1024ULL, true);
}

namespace {
// Only cache completed staging transfers. Other pinned allocations can still
// belong to a CUDA graph or be in use on an unrelated stream when freed.
struct PrefillHostPool {
    struct Buffer { int device; void *ptr; size_t bytes; };
    static constexpr size_t minBytes = 64ULL << 10;
    static constexpr size_t maxBytes = 64ULL << 20;
    std::mutex mutex;
    std::vector<Buffer> idle;
    size_t bytes = 0;

    void clear() {
        std::vector<Buffer> buffers;
        {
            std::lock_guard<std::mutex> lock(mutex);
            buffers.swap(idle);
            bytes = 0;
        }
        for (const auto &buffer : buffers) Q4CudaHostFreeSafe(buffer.ptr);
    }
};

PrefillHostPool &GetPrefillHostPool() {
    static auto *pool = new PrefillHostPool;
    return *pool;
}
} // namespace

void *q4core::AcquirePrefillHostBuffer(size_t bytes) {
    if (fastq4::memory::strict()) fastq4::memory::denied("prefill host buffer", bytes);
    if (bytes < PrefillHostPool::minBytes || bytes > PrefillHostPool::maxBytes ||
        Q4CudaRuntimeArch() != 89) return Q4CudaHostMalloc(bytes);
    auto &pool = GetPrefillHostPool();
    const int device = Q4CudaGetDevice();
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        for (auto &buffer : pool.idle) {
            if (buffer.device != device || buffer.bytes != bytes) continue;
            void *ptr = buffer.ptr;
            buffer = pool.idle.back();
            pool.idle.pop_back();
            pool.bytes -= bytes;
            return ptr;
        }
    }
    if (void *ptr = Q4CudaTryHostMalloc(bytes)) return ptr;
    pool.clear();
    return Q4CudaHostMalloc(bytes);
}

void q4core::ReleasePrefillHostBuffer(void *ptr, size_t bytes) {
    if (!ptr) return;
    if (bytes >= PrefillHostPool::minBytes && bytes <= PrefillHostPool::maxBytes &&
        Q4CudaRuntimeArch() == 89) {
        auto &pool = GetPrefillHostPool();
        const int device = Q4CudaGetDevice();
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (pool.idle.size() < 16 && pool.bytes + bytes <= PrefillHostPool::maxBytes) {
            pool.idle.push_back({device, ptr, bytes});
            pool.bytes += bytes;
            return;
        }
    }
    Q4CudaHostFree(ptr);
}

void Q4CudaClearBigBufferAll() {
    Q4CudaClearBigBufferWithRetain(0, false);
    GetPrefillHostPool().clear();
}

void Q4CudaCopyFromHostToDevice(void *dst, void *src, size_t size) {
    cudaError_t state = cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice);
    if (Q4CudaSwallowCaptureError("cudaMemcpy(HostToDevice)", state)) {
        return;
    }
    checkCudaErrors("Error: CUDA error when copy from memory to GPU!", state);
    //cudaDeviceSynchronize();
}

namespace {
struct HostSnapshotSlot {
    void *host = nullptr;
    size_t capacity = 0;
    cudaEvent_t copied = nullptr;
    ~HostSnapshotSlot() {
        if (copied) { cudaEventSynchronize(copied); cudaEventDestroy(copied); }
        if (host) Q4CudaHostFreeSafe(host);
    }
};

struct HostSnapshotPool {
    explicit HostSnapshotPool(int device) : device(device) {}
    ~HostSnapshotPool() {
        int previous = device;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        slots.clear();
        cudaSetDevice(previous);
    }

    int device;
    std::mutex mutex;
    std::vector<std::unique_ptr<HostSnapshotSlot>> slots;

    // Keep smaller slots available for other packets. Releasing even a
    // completed pinned allocation can stall submissions on a busy device.
    HostSnapshotSlot *Add(size_t size) {
        size_t bytes = 4096;
        while (bytes < size && bytes <= SIZE_MAX / 2) bytes *= 2;
        if (bytes < size) return nullptr;
        auto slot = std::make_unique<HostSnapshotSlot>();
        if (cudaEventCreateWithFlags(&slot->copied, cudaEventDisableTiming) != cudaSuccess ||
            !(slot->host = Q4CudaTryHostMalloc(bytes))) return nullptr;
        slot->capacity = bytes;
        slots.push_back(std::move(slot));
        return slots.back().get();
    }
};

HostSnapshotPool &CurrentHostSnapshots() {
    // Rank zero can be submitted by a different thread after graph capture.
    // A device owns its warm slots and each copy records the caller's stream.
    const int device = Q4CudaGetDevice();
    static std::mutex mutex;
    static std::map<int, HostSnapshotPool> devices;
    static thread_local std::map<int, HostSnapshotPool *> local;
    auto &pool = local[device];
    if (!pool) {
        std::lock_guard<std::mutex> lock(mutex);
        pool = &devices.try_emplace(device, device).first->second;
    }
    return *pool;
}
} // namespace

bool Q4CudaMtpReserveHostSnapshots(size_t maxPacketBytes) {
    auto &pool = CurrentHostSnapshots();
    std::lock_guard<std::mutex> lock(pool.mutex);
    // A verification can stage SWA clears, KV descriptors, budgets and
    // arrivals while the previous round still owns its four DMA sources.
    int available = std::count_if(pool.slots.begin(), pool.slots.end(),
        [&](const auto &slot) { return slot->capacity >= maxPacketBytes; });
    while (available < 8) {
        if (!pool.Add(maxPacketBytes)) return false;
        ++available;
    }
    return true;
}

bool Q4CudaUploadHostSnapshot(void *dst, const void *src, size_t size) {
    if (!size) return true;
    if (!src || !dst) return false;
    auto &pool = CurrentHostSnapshots();
    std::lock_guard<std::mutex> lock(pool.mutex);
    HostSnapshotSlot *available = nullptr;
    for (const auto &slot : pool.slots) {
        if (slot->capacity < size) continue;
        const auto result = cudaEventQuery(slot->copied);
        if (result == cudaErrorNotReady) continue;
        if (result != cudaSuccess) return false;
        available = slot.get();
        break;
    }
    if (!available) available = pool.Add(size);
    if (!available) return false;
    std::memcpy(available->host, src, size);
    if (cudaMemcpyAsync(dst, available->host, size, cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess)
        return false;
    if (cudaEventRecord(available->copied, cudaStreamPerThread) == cudaSuccess) return true;
    // An unrecorded copy must finish before another submitter can reuse its source.
    if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) available->capacity = 0;
    return false;
}

void Q4CudaCopyMtpHostInput(void *dst, const void *src, size_t bytes) {
    if (Q4CudaGraphIsCapturingFast() || !Q4CudaUploadHostSnapshot(dst, src, bytes))
        Q4CudaCopyFromHostToDevice(dst, const_cast<void *>(src), bytes);
}

void Q4CudaCopyFromPinnedHostToDevice(void *dst, void *src, size_t size) {
    cudaError_t state = cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, 0);
    checkCudaErrors("Error: CUDA error when async copy from pinned memory to GPU!", state);
}

void Q4CudaCopyFromHostToDeviceAsync(void *dst, void *src, size_t size, void *stream) {
    cudaError_t state = cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, (cudaStream_t)stream);
    checkCudaErrors("Error: CUDA error when async copy from memory to GPU!", state);
}

void Q4CudaCopyFromPinnedHostToDeviceAsync(void *dst, void *src, size_t size, void *stream) {
    cudaError_t state = cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, (cudaStream_t)stream);
    checkCudaErrors("Error: CUDA error when async copy from pinned memory to GPU!", state);
}

void Q4CudaCopyFromDeviceToHost(void *dst, void *src, size_t size) {
    cudaError_t state = cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost);
    if (Q4CudaSwallowCaptureError("cudaMemcpy(DeviceToHost)", state)) {
        return;
    }
    checkCudaErrors("Error: CUDA error when copy from GPU to memory!", state);
    //cudaDeviceSynchronize();
}

bool Q4CudaCopyFromDeviceToPinnedHostAsync(
        void *dst, const void *src, size_t size, void *stream) {
    if (size == 0) {
        return true;
    }
    return cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost,
                           (cudaStream_t)stream) == cudaSuccess;
}

bool Q4CudaCopyFromDeviceToHostAsyncCurrentThread(
        void *dst, const void *src, size_t size) {
    if (size == 0) {
        return true;
    }
    return cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost,
                           cudaStreamPerThread) == cudaSuccess;
}

bool Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
        void *dst, const void *src, size_t size) {
    if (size == 0) {
        return true;
    }
    return cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice,
                           cudaStreamPerThread) == cudaSuccess;
}

bool Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
        void *dst, const void *src, size_t size) {
    if (size == 0 || dst == src) {
        return true;
    }
    return cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice,
                           cudaStreamPerThread) == cudaSuccess;
}

bool Q4CudaMemcpy2DDeviceToDeviceAsyncCurrentThread(
        void *dst, size_t dstPitch, const void *src, size_t srcPitch,
        size_t widthBytes, size_t height) {
    if (widthBytes == 0 || height == 0 || dst == src) {
        return true;
    }
    return cudaMemcpy2DAsync(
        dst, dstPitch, src, srcPitch, widthBytes, height,
        cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess;
}

namespace {
template<int Capacity> struct BatchCopy2DParams {
    const uint8_t *src[Capacity];
    uint8_t *dst[Capacity];
    size_t srcPitch[Capacity], dstPitch[Capacity], width[Capacity], height[Capacity];
};
static_assert(sizeof(BatchCopy2DParams<64>) <= 4096);
template<int Capacity>
__global__ void BatchCopy2DKernel(
#if !defined(FASTQ4_CUDA_LEGACY_ONLY) && !defined(USE_ROCM) && CUDART_VERSION >= 12010 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
        const __grid_constant__
#endif
        BatchCopy2DParams<Capacity> p, int blocksPerCopy) {
    const int i = blockIdx.x / blocksPerCopy;
    const size_t start = size_t(blockIdx.x % blocksPerCopy) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(blocksPerCopy) * blockDim.x;
    const uint8_t *srcBase = p.src[i];
    uint8_t *dstBase = p.dst[i];
    const size_t srcPitch = p.srcPitch[i], dstPitch = p.dstPitch[i], width = p.width[i], height = p.height[i];
    const bool vectorized = ((uintptr_t(srcBase) | uintptr_t(dstBase) | srcPitch | dstPitch | width) & 15) == 0;
    if (vectorized) {
        const size_t cols = width >> 4;
        if (cols >= stride) {
            for (size_t row = 0; row < height; ++row) {
                const auto *srow = reinterpret_cast<const uint4 *>(srcBase + row * srcPitch);
                auto *drow = reinterpret_cast<uint4 *>(dstBase + row * dstPitch);
                for (size_t col = start; col < cols; col += stride)
                    drow[col] = srow[col];
            }
        } else {
            const size_t total = cols * height;
            for (size_t at = start; at < total; at += stride) {
                const size_t row = at / cols, col = at - row * cols;
                reinterpret_cast<uint4 *>(dstBase + row * dstPitch)[col] =
                    reinterpret_cast<const uint4 *>(srcBase + row * srcPitch)[col];
            }
        }
    } else {
        const size_t total = width * height;
        for (size_t at = start; at < total; at += stride) {
            const size_t row = at / width, col = at - row * width;
            dstBase[row * dstPitch + col] = srcBase[row * srcPitch + col];
        }
    }
}
template<int Capacity>
bool LaunchBatchCopy2D(
        void *const *dsts, const void *const *srcs, const size_t *dstPitch,
        const size_t *srcPitch, const size_t *widths, const size_t *heights, int count,
        cudaStream_t stream) {
    for (int begin = 0; begin < count; begin += Capacity) {
        BatchCopy2DParams<Capacity> p{};
        const int n = std::min(Capacity, count - begin);
        for (int j = 0; j < n; ++j) {
            const int i = begin + j;
            if (!srcs[i] || !dsts[i] || !widths[i] || widths[i] > srcPitch[i] || widths[i] > dstPitch[i] ||
                heights[i] > SIZE_MAX / widths[i]) return false;
            p.src[j] = static_cast<const uint8_t *>(srcs[i]); p.dst[j] = static_cast<uint8_t *>(dsts[i]);
            p.srcPitch[j] = srcPitch[i]; p.dstPitch[j] = dstPitch[i];
            p.width[j] = widths[i]; p.height[j] = heights[i];
        }
        const int arch = Q4CudaRuntimeArch();
        const int blocksPerCopy = (arch == 100 || arch == 103) ? std::max(8, (296 + n - 1) / n) : 8;
        BatchCopy2DKernel<<<n * blocksPerCopy, 256, 0, stream>>>(p, blocksPerCopy);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}
}
bool Q4CudaBatchCopy2DAsync(
        void *const *dsts, const void *const *srcs, const size_t *dstPitch,
        const size_t *srcPitch, const size_t *widths, const size_t *heights, int count, void *stream) {
    if (count < 0 || (count && (!dsts || !srcs || !dstPitch || !srcPitch || !widths || !heights))) return false;
    cudaStream_t s = stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12010 && !defined(FASTQ4_CUDA_LEGACY_ONLY) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    static_assert(sizeof(BatchCopy2DParams<256>) <= 32764);
    if (count > 64 && Q4CudaRuntimeArch() >= 90)
        return LaunchBatchCopy2D<256>(dsts, srcs, dstPitch, srcPitch, widths, heights, count, s);
#endif
    return LaunchBatchCopy2D<64>(dsts, srcs, dstPitch, srcPitch, widths, heights, count, s);
}
bool Q4CudaBatchCopy2DAsyncCurrentThread(
        void *const *dsts, const void *const *srcs, const size_t *dstPitch,
        const size_t *srcPitch, const size_t *widths, const size_t *heights, int count) {
    return Q4CudaBatchCopy2DAsync(dsts, srcs, dstPitch, srcPitch, widths, heights, count, cudaStreamPerThread);
}

namespace {
struct LogitGatherBatch {
    Q4CudaLogitShard shards[32];
    Q4CudaLogitRows requests[128];
};
constexpr int logitTile = 2048;
__global__ void GatherBf16Logits(LogitGatherBatch batch, int vocab) {
    const auto shard = batch.shards[blockIdx.z];
    const auto request = batch.requests[blockIdx.y];
    const int first = blockIdx.x * logitTile;
    if (first >= shard.columns) return;
    const auto *src = shard.src + size_t(request.first) * shard.columns + first;
    auto *dst = reinterpret_cast<uint32_t *>(request.dst) + shard.offset + first;
    const int n = min(logitTile, shard.columns - first);
    const bool aligned = ((uintptr_t(src) | uintptr_t(dst)) & 15) == 0 &&
                         shard.columns % 8 == 0 && vocab % 4 == 0;
    for (int row = 0; row < request.rows; ++row) {
        if (aligned) {
            const int i = threadIdx.x * 8;
            if (i < n) {
                const uint4 w = *reinterpret_cast<const uint4 *>(src + i);
                auto *out = reinterpret_cast<uint4 *>(dst + i);
                out[0] = make_uint4(w.x << 16, w.x & 0xffff0000u, w.y << 16, w.y & 0xffff0000u);
                out[1] = make_uint4(w.z << 16, w.z & 0xffff0000u, w.w << 16, w.w & 0xffff0000u);
            }
        } else {
            for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = uint32_t(src[i]) << 16;
        }
        src += shard.columns;
        dst += vocab;
    }
}
}

namespace {
// Write raw BF16 directly into the first half of each existing FP32 row slot
// (row pitch = 2 * vocab uint16_t = vocab * sizeof(float) bytes), unrolling
// 4 rows at a time to maximize NVLink memory-level parallelism and halve HBM writes.
__global__ void GatherBf16LogitsRaw(LogitGatherBatch batch, int vocab) {
    const auto shard = batch.shards[blockIdx.z];
    const auto request = batch.requests[blockIdx.y];
    const int first = blockIdx.x * logitTile;
    if (first >= shard.columns) return;
    const auto *src = shard.src + size_t(request.first) * shard.columns + first;
    auto *dst = reinterpret_cast<uint16_t *>(request.dst) + shard.offset + first;
    const size_t dstRowStride = size_t(vocab) * 2;
    const int n = min(logitTile, shard.columns - first);
    const bool aligned = ((uintptr_t(src) | uintptr_t(dst)) & 15) == 0 &&
                         shard.columns % 8 == 0 && vocab % 8 == 0;
    if (aligned) {
        const int i = threadIdx.x * 8;
        if (i >= n) return;
        int row = 0;
        for (; row + 3 < request.rows; row += 4) {
            const uint4 w0 = *reinterpret_cast<const uint4 *>(src + size_t(row + 0) * shard.columns + i);
            const uint4 w1 = *reinterpret_cast<const uint4 *>(src + size_t(row + 1) * shard.columns + i);
            const uint4 w2 = *reinterpret_cast<const uint4 *>(src + size_t(row + 2) * shard.columns + i);
            const uint4 w3 = *reinterpret_cast<const uint4 *>(src + size_t(row + 3) * shard.columns + i);
            *reinterpret_cast<uint4 *>(dst + size_t(row + 0) * dstRowStride + i) = w0;
            *reinterpret_cast<uint4 *>(dst + size_t(row + 1) * dstRowStride + i) = w1;
            *reinterpret_cast<uint4 *>(dst + size_t(row + 2) * dstRowStride + i) = w2;
            *reinterpret_cast<uint4 *>(dst + size_t(row + 3) * dstRowStride + i) = w3;
        }
        for (; row < request.rows; ++row) {
            *reinterpret_cast<uint4 *>(dst + size_t(row) * dstRowStride + i) =
                *reinterpret_cast<const uint4 *>(src + size_t(row) * shard.columns + i);
        }
    } else {
        for (int row = 0; row < request.rows; ++row) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
            src += shard.columns;
            dst += dstRowStride;
        }
    }
}

__global__ void ExpandStridedBf16RowsToFp32Kernel(float *logits, int vocab) {
    const int row = blockIdx.x;
    const auto *src = reinterpret_cast<const uint16_t *>(logits + size_t(row) * vocab);
    auto *dst = reinterpret_cast<uint32_t *>(logits + size_t(row) * vocab);
    // Expand from high columns down so FP32 stores never overwrite unread BF16 inputs.
    for (int base = ((vocab + blockDim.x - 1) / blockDim.x - 1) * blockDim.x; base >= 0; base -= blockDim.x) {
        const int col = base + threadIdx.x;
        uint32_t widened = col < vocab ? (uint32_t(src[col]) << 16) : 0u;
        __syncthreads();
        if (col < vocab) dst[col] = widened;
        __syncthreads();
    }
}
}

template <bool RawBf16>
static bool LaunchGatherBf16Logits(const Q4CudaLogitShard *shards, int shardCount,
                                  const Q4CudaLogitRows *requests, int count, int vocab) {
    if (count < 0 || shardCount < 1 || !shards || (count && !requests) || vocab <= 0) return false;
    for (int s = 0; s < shardCount; ++s) {
        const auto &v = shards[s];
        if (!v.src || v.offset < 0 || v.columns <= 0 || v.offset > vocab - v.columns) return false;
    }
    for (int i = 0; i < count; ++i)
        if (!requests[i].dst || requests[i].first < 0 || requests[i].rows < 0) return false;
    for (int s = 0; s < shardCount;) {
        LogitGatherBatch batch{};
        const int ns = std::min(shardCount - s, int(std::size(batch.shards)));
        std::copy_n(shards + s, ns, batch.shards);
        int width = 0;
        for (int i = 0; i < ns; ++i) width = std::max(width, batch.shards[i].columns);
        for (int begin = 0; begin < count;) {
            const int n = std::min(count - begin, int(std::size(batch.requests)));
            std::copy_n(requests + begin, n, batch.requests);
            if constexpr (RawBf16)
                GatherBf16LogitsRaw<<<dim3(1 + (width - 1) / logitTile, n, ns), 256, 0, cudaStreamPerThread>>>(batch, vocab);
            else
                GatherBf16Logits<<<dim3(1 + (width - 1) / logitTile, n, ns), 256, 0, cudaStreamPerThread>>>(batch, vocab);
            if (cudaGetLastError() != cudaSuccess) return false;
            begin += n;
        }
        s += ns;
    }
    return true;
}

bool Q4CudaGatherBf16Logits(const Q4CudaLogitShard *shards, int shardCount,
                                const Q4CudaLogitRows *requests, int count, int vocab) {
    return LaunchGatherBf16Logits<false>(shards, shardCount, requests, count, vocab);
}

bool Q4CudaGatherBf16LogitsRaw(const Q4CudaLogitShard *shards, int shardCount,
                                   const Q4CudaLogitRows *requests, int count, int vocab) {
    return LaunchGatherBf16Logits<true>(shards, shardCount, requests, count, vocab);
}

bool Q4CudaExpandStridedBf16RowsToFp32(float *logits, int rows, int vocab) {
    if (!logits || rows <= 0 || vocab <= 0) return false;
    ExpandStridedBf16RowsToFp32Kernel<<<rows, 256, 0, cudaStreamPerThread>>>(logits, vocab);
    return cudaGetLastError() == cudaSuccess;
}

namespace {
constexpr int Bf16SlicesPerLaunch = 128;
struct PackedBf16Slices { Q4CudaPackedBf16Slice items[Bf16SlicesPerLaunch]; };

// Expand in place from high columns down. During each pass the FP32 stores
// start beyond the final BF16 read. Each row/shard belongs to exactly one CTA.
__global__ void ExpandPackedBf16Slices(PackedBf16Slices p, int rowStride) {
    const auto slice = p.items[blockIdx.x];
    for (int64_t row = blockIdx.y; row < slice.rows; row += gridDim.y) {
        auto *out = reinterpret_cast<uint32_t *>(slice.base + size_t(row) * rowStride);
        const auto *bits = reinterpret_cast<const uint16_t *>(out);
        int end = slice.columns;
        while (end > int(blockDim.x)) {
            const int begin = end / 2 + end % 2;
            for (int64_t i = int64_t(begin) + threadIdx.x; i < end; i += blockDim.x)
                out[i] = uint32_t(bits[i]) << 16;
            __syncthreads();
            end = begin;
        }
        uint32_t value = threadIdx.x < end ? uint32_t(bits[threadIdx.x]) << 16 : 0;
        __syncthreads();
        if (threadIdx.x < end) out[threadIdx.x] = value;
    }
}
}

bool Q4CudaExpandPackedBf16Slices(const Q4CudaPackedBf16Slice *slices,
                                       int count, int rowStride) {
    if (count < 0 || (count && (!slices || rowStride <= 0))) return false;
    // In-place expansion cannot be retried after an earlier batch has written.
    for (int i = 0; i < count; ++i) {
        const auto &slice = slices[i];
        if (!slice.base || slice.columns <= 0 || slice.columns > rowStride || slice.rows < 0) return false;
    }
    for (int first = 0; first < count;) {
        PackedBf16Slices p{};
        const int n = std::min(Bf16SlicesPerLaunch, count - first);
        int rows = 0;
        for (int i = 0; i < n; ++i) {
            p.items[i] = slices[first + i];
            rows = std::max(rows, p.items[i].rows);
        }
        first += n;
        if (!rows) continue;
        ExpandPackedBf16Slices<<<dim3(n, std::min(rows, 65535)), 256, 0, cudaStreamPerThread>>>(p, rowStride);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

namespace {
    constexpr int FASTQ4_CUDA_BATCH_COPY_MAX_SEGMENTS = 128;
    constexpr int FASTQ4_CUDA_BATCH_COPY_WIDE_SEGMENTS = 160;
    constexpr int FASTQ4_CUDA_BATCH_COPY_BLOCKS_PER_SEGMENT = 8;

    template<int Capacity> struct Q4CudaBatchCopyParams {
        const uint8_t *srcs[Capacity];
        uint8_t *dsts[Capacity];
        size_t sizes[Capacity];
        int count;
        int blocksPerSeg;
    };

    static_assert(sizeof(Q4CudaBatchCopyParams<FASTQ4_CUDA_BATCH_COPY_WIDE_SEGMENTS>) <= 4096);

    template<int Capacity>
    __global__ void Q4CudaBatchCopyKernel(Q4CudaBatchCopyParams<Capacity> params) {
        int bps = params.blocksPerSeg;
        int segment = blockIdx.x / bps;
        int segmentBlock = blockIdx.x % bps;
        if (segment >= params.count) {
            return;
        }

        const uint8_t *src = params.srcs[segment];
        uint8_t *dst = params.dsts[segment];
        size_t bytes = params.sizes[segment];
        size_t first = (size_t)segmentBlock * blockDim.x + threadIdx.x;
        size_t stride = (size_t)bps * blockDim.x;
        uintptr_t alignMask = (uintptr_t)src | (uintptr_t)dst | bytes;
        if ((alignMask & 15) == 0) {
            const uint4 *vectorSrc = reinterpret_cast<const uint4*>(src);
            uint4 *vectorDst = reinterpret_cast<uint4*>(dst);
            size_t vectors = bytes / sizeof(uint4);
            for (size_t i = first; i < vectors; i += stride) {
                vectorDst[i] = vectorSrc[i];
            }
        } else if ((alignMask & 3) == 0) {
            const uint32_t *wordSrc = reinterpret_cast<const uint32_t*>(src);
            uint32_t *wordDst = reinterpret_cast<uint32_t*>(dst);
            size_t words = bytes / sizeof(uint32_t);
            for (size_t i = first; i < words; i += stride) {
                wordDst[i] = wordSrc[i];
            }
        } else {
            for (size_t i = first; i < bytes; i += stride) {
                dst[i] = src[i];
            }
        }
    }
}

template<int Capacity>
static bool Q4CudaLaunchBatchCopy(void *const *dsts, const void *const *srcs,
        const size_t *sizes, int count, void *stream) {
    // Rotate segment order by device id so multi-GPU DP all-to-all scatters
    // hit distinct destination ranks concurrently instead of 7-to-1 NVLink incast.
    int device = 0;
    const int startOffset = (count >= 8 && cudaGetDevice(&device) == cudaSuccess)
                                ? ((device * (count / 8)) % count)
                                : 0;
    for (int begin = 0; begin < count;) {
        int chunk = std::min(Capacity, count - begin);
        Q4CudaBatchCopyParams<Capacity> params;
        params.count = 0;
        size_t maxBytes = 0;
        for (int k = 0; k < chunk; k++) {
            int i = (startOffset + begin + k) % count;
            if (sizes[i] == 0 || dsts[i] == srcs[i]) {
                continue;
            }
            if (dsts[i] == nullptr || srcs[i] == nullptr) {
                return false;
            }
            int index = params.count++;
            params.srcs[index] = reinterpret_cast<const uint8_t*>(srcs[i]);
            params.dsts[index] = reinterpret_cast<uint8_t*>(dsts[i]);
            params.sizes[index] = sizes[i];
            if (sizes[i] > maxBytes) maxBytes = sizes[i];
        }
        begin += chunk;
        if (params.count == 0) {
            continue;
        }

        int bps = FASTQ4_CUDA_BATCH_COPY_BLOCKS_PER_SEGMENT;
        if (params.count >= 64) {
            if (maxBytes <= 8192) bps = 1;
            else if (maxBytes <= 131072) bps = 2;
            else if (maxBytes <= 262144) bps = 4;
        }
        params.blocksPerSeg = bps;
        int blocks = params.count * bps;
        Q4CudaBatchCopyKernel<<<
            blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(params);
        cudaError_t state = cudaGetLastError();
        checkCudaErrors("Error: CUDA error when launching batched device copy!", state);
        if (state != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool Q4CudaBatchCopyFromDeviceToDeviceAsync(
        void *const *dsts, const void *const *srcs,
        const size_t *sizes, int count, void *stream) {
    if (count < 0 ||
        (count > 0 && (dsts == nullptr || srcs == nullptr || sizes == nullptr))) {
        return false;
    }

#if !defined(USE_ROCM) && CUDART_VERSION >= 12010 && !defined(FASTQ4_CUDA_LEGACY_ONLY) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    // Keep the 24 KiB kernel parameter out of legacy device images in a multi-arch build.
    constexpr int largeSegments = 1024;
    static_assert(sizeof(Q4CudaBatchCopyParams<largeSegments>) <= 32764);
    if (count > FASTQ4_CUDA_BATCH_COPY_WIDE_SEGMENTS && Q4CudaRuntimeArch() >= 90)
        return Q4CudaLaunchBatchCopy<largeSegments>(dsts, srcs, sizes, count, stream);
#endif
    // A Hopper draft-cache trim can submit 144 segments on one stream.
    if (count > FASTQ4_CUDA_BATCH_COPY_MAX_SEGMENTS && count <= FASTQ4_CUDA_BATCH_COPY_WIDE_SEGMENTS &&
        Q4CudaRuntimeArch() == 90)
        return Q4CudaLaunchBatchCopy<FASTQ4_CUDA_BATCH_COPY_WIDE_SEGMENTS>(dsts, srcs, sizes, count, stream);
    return Q4CudaLaunchBatchCopy<FASTQ4_CUDA_BATCH_COPY_MAX_SEGMENTS>(dsts, srcs, sizes, count, stream);
}

bool Q4CudaBatchCopyFromDeviceToDeviceDmaAsync(
        void *const *dsts, const void *const *srcs,
        const size_t *sizes, int count, void *stream) {
    if (count < 0 ||
        (count > 0 && (dsts == nullptr || srcs == nullptr || sizes == nullptr))) {
        return false;
    }
    int active = 0;
    size_t totalBytes = 0;
    for (int i = 0; i < count; ++i) {
        if (sizes[i] == 0 || dsts[i] == srcs[i]) continue;
        if (dsts[i] == nullptr || srcs[i] == nullptr) return false;
        ++active;
        totalBytes += sizes[i];
    }
    if (active == 0) {
        return true;
    }
    // For coarse background transfers (e.g. SWA/draft PD staging), hardware Copy Engine
    // DMA consumes zero compute SMs and avoids preempting active decode graphs.
    if (active <= 32 && totalBytes >= (256ULL << 10)) {
        cudaStream_t s = stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread;
        for (int i = 0; i < count; ++i) {
            if (sizes[i] == 0 || dsts[i] == srcs[i]) continue;
            cudaError_t state = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDeviceToDevice, s);
            if (state != cudaSuccess) {
                checkCudaErrors("Error: CUDA error when launching DMA device copy!", state);
                return false;
            }
        }
        return true;
    }
    return Q4CudaBatchCopyFromDeviceToDeviceAsync(dsts, srcs, sizes, count,
        stream ? stream : static_cast<void *>(cudaStreamPerThread));
}

bool Q4CudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
        void *const *dsts, const void *const *srcs,
        const size_t *sizes, int count) {
    return Q4CudaBatchCopyFromDeviceToDeviceAsync(
        dsts, srcs, sizes, count, cudaStreamPerThread);
}

void *Q4CudaTryHostMalloc(size_t size) {
    if (fastq4::memory::sealed()) return fastq4::memory::stage(size);
    void *ptr = nullptr;
    const auto status = cudaHostAlloc(&ptr, size, cudaHostAllocDefault);
    if (status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported || status == cudaErrorOperatingSystem) {
        cudaGetLastError();
        return nullptr;
    }
    checkCudaErrors("Error allocating optional CUDA host memory", status);
    return ptr;
}

void *Q4CudaHostMalloc(size_t size) {
    if (fastq4::memory::sealed()) return fastq4::memory::stage(size);
    void *ptr = nullptr;
    cudaError_t state = cudaHostAlloc(&ptr, size, cudaHostAllocDefault);
    checkCudaErrors("Error: CUDA error when allocating pinned memory!", state);
    return ptr;
}

void Q4CudaHostFree(void *ptr) {
    if (fastq4::memory::staged(ptr)) return fastq4::memory::unstage(ptr);
    if (ptr != nullptr) {
        cudaError_t state = cudaFreeHost(ptr);
        checkCudaErrors("Error: CUDA error when freeing pinned memory!", state);
    }
}

void Q4CudaHostFreeSafe(void *ptr) {
    if (fastq4::memory::staged(ptr)) return fastq4::memory::unstage(ptr);
    if (ptr != nullptr) {
        cudaError_t state = cudaFreeHost(ptr);
        if (state != cudaSuccess && state != cudaErrorCudartUnloading) {
            checkCudaErrors("Error: CUDA error when freeing pinned memory!", state);
        }
    }
}

bool Q4CudaHostRegister(void *ptr, size_t size) {
    cudaError_t err = cudaHostRegister(ptr, size, cudaHostRegisterDefault);
    if (err != cudaSuccess) {
        fprintf(stderr, "Warning: cudaHostRegister failed (%s), falling back to unpinned memory\n",
                cudaGetErrorString(err));
        // Registration has a supported unpinned fallback. Do not leave its
        // handled error for an unrelated subsequent kernel's launch check.
        cudaGetLastError();
        return false;
    }
    return true;
}

void Q4CudaHostUnregister(void *ptr) {
    if (ptr != nullptr) {
        cudaHostUnregister(ptr);
    }
}

void Q4CudaCopyFromDeviceToDevice(void *dst, void *src, size_t size) {
    if (size == 0 || dst == src) {
        return;
    }

    cudaError_t state = cudaSuccess;
    if (Q4CudaGraphIsCapturingFast()) {
        state = cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice,
                                cudaStreamPerThread);
        checkCudaErrors("Error: CUDA error when async copy on GPU!", state);
        return;
    }

    state = cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice);
    checkCudaErrors("Error: CUDA error when copy on GPU!", state);
    //cudaDeviceSynchronize();
}

bool Q4CudaValidatePointerRange(const void *ptr, size_t bytes,
                                     int expectedDevice) {
    if (ptr == nullptr) {
        return bytes == 0;
    }

    int originalDevice = Q4CudaGetDevice();
    cudaError_t state = cudaSetDevice(expectedDevice);
    CUdeviceptr base = 0;
    size_t allocation = 0;
    CUresult rangeState = CUDA_ERROR_INVALID_VALUE;
    if (state == cudaSuccess) {
        rangeState = cuMemGetAddressRange(&base, &allocation,
                                          (CUdeviceptr)ptr);
    }
    cudaSetDevice(originalDevice);
    if (state != cudaSuccess || rangeState != CUDA_SUCCESS || base == 0) {
        cudaGetLastError();
        return false;
    }
    size_t offset = (size_t)((CUdeviceptr)ptr - base);
    return offset <= allocation && bytes <= allocation - offset;
}

static bool CanCopyCudaPeer(int dstId, int srcId) {
    static const bool forceStaged = []() {
        const char *value = ::q4core::Environment("FASTQ4_CUDA_FORCE_STAGED_COPY");
        if (!value || !*value) return false;
        std::string lowered(value);
        std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        return lowered != "0" && lowered != "false" && lowered != "off" && lowered != "no";
    }();
    if (forceStaged) return false;
    int peer = 0;
    if (cudaDeviceCanAccessPeer(&peer, dstId, srcId) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return peer != 0;
}

bool Q4CudaCopyPeerRowsAsync(int dstId, void *dst, size_t dstPitch,
                                  int srcId, const void *src, size_t srcPitch,
                                  size_t width, size_t rows) {
    if (dstId == srcId)
        return Q4CudaMemcpy2DDeviceToDeviceAsyncCurrentThread(dst, dstPitch, src, srcPitch, width, rows);
#ifndef USE_ROCM
    if (CanCopyCudaPeer(dstId, srcId)) {
        cudaMemcpy3DPeerParms copy{};
        copy.srcDevice = srcId;
        copy.srcPtr = make_cudaPitchedPtr(const_cast<void *>(src), srcPitch, width, rows);
        copy.dstDevice = dstId;
        copy.dstPtr = make_cudaPitchedPtr(dst, dstPitch, width, rows);
        copy.extent = make_cudaExtent(width, rows, 1);
        if (cudaMemcpy3DPeerAsync(&copy, cudaStreamPerThread) == cudaSuccess) return true;
        cudaGetLastError();
    }
#endif
    return false;
}

static void CopyBetweenDevices(int dstId, void *dst, int srcId, void *src, size_t size, bool callerOrdered) {
    if (size == 0 || dst == src) {
        return;
    }
    if (dst == nullptr || src == nullptr) {
        char buffer[512];
        snprintf(buffer, sizeof(buffer),
                 "Error: CUDA copy Between GPUs got null pointer. dstId = %d, srcId = %d, dst = %p, src = %p, size = %zu.\n",
                 dstId, srcId, dst, src, size);
        q4core::Q4Error(std::string(buffer));
        return;
    }
    int oriId = Q4CudaGetDevice();
    cudaError_t switchState = cudaSetDevice(dstId);
    bool destinationCapturing = false;
    if (switchState == cudaSuccess) {
        destinationCapturing = Q4CudaGraphIsCapturingFast();
    }
    cudaSetDevice(oriId);

    if (destinationCapturing) {
        // Record a send node on the source graph and a matching receive node on
        // the destination graph.  Unlike a destination-side peer-read kernel,
        // this dependency is generation-safe across repeated graph replays.
        if (!Q4NcclGraphPeerCopy(dstId, dst, srcId, src, size)) {
            Q4CudaSetThreadError();
        }
        cudaSetDevice(oriId);
        return;
    }
    const char *failedStage = "cudaMemcpyPeerAsync";
    cudaError_t state = cudaSuccess;
    const bool canPeerAccess = CanCopyCudaPeer(dstId, srcId);
    if (canPeerAccess) {
        if (callerOrdered && (oriId == srcId || oriId == dstId)) {
            state = cudaMemcpyPeerAsync(dst, dstId, src, srcId, size, cudaStreamPerThread);
            if (state == cudaSuccess) {
                checkCudaErrors("Ordered peer transfer failed", cudaStreamSynchronize(cudaStreamPerThread));
                return;
            }
            cudaGetLastError();
        }
        // Keep the synchronous handoff, but use an explicit stream for the
        // transfer. The synchronous peer API can fail inside the driver after
        // PP graph capture. Wait for producers on both devices before copying;
        // consumers on any thread may read the destination when we return.
        state = cudaSetDevice(srcId);
        if (state == cudaSuccess) state = cudaDeviceSynchronize();
        if (state == cudaSuccess) state = cudaSetDevice(dstId);
        if (state == cudaSuccess) state = cudaDeviceSynchronize();
        if (state == cudaSuccess) {
            state = cudaMemcpyPeerAsync(dst, dstId, src, srcId, size,
                                        cudaStreamPerThread);
        }
        if (state == cudaSuccess) state = cudaStreamSynchronize(cudaStreamPerThread);
        cudaSetDevice(oriId);
        if (state == cudaSuccess) {
            return;
        }
        cudaGetLastError();
    }

    // Bound pinned memory independently of tensor size. The caller waits for
    // each destination copy before reusing this thread's staging allocation,
    // preserving the synchronous handoff to other per-thread CUDA streams.
    struct StagingBuffer {
        uint8_t *data = nullptr;
        size_t capacity = 0;
        ~StagingBuffer() { if (data != nullptr) cudaFreeHost(data); }
    };
    static thread_local StagingBuffer staging;
    constexpr size_t maxStagingBytes = 64ULL << 20;
    const size_t partBytes = std::min(size, maxStagingBytes);
    if (staging.capacity < partBytes) {
        void *replacement = nullptr;
        state = cudaHostAlloc(&replacement, partBytes, cudaHostAllocPortable);
        if (state == cudaSuccess) {
            if (staging.data != nullptr) cudaFreeHost(staging.data);
            staging.data = (uint8_t *)replacement;
            staging.capacity = partBytes;
        } else {
            cudaGetLastError();
        }
    }
    // Pinned allocation is an optimization; retain a bounded pageable
    // fallback on hosts where pinning is unavailable or exhausted.
    std::unique_ptr<uint8_t[]> pageable;
    uint8_t *cpuData = staging.data;
    size_t capacity = staging.capacity;
    if (cpuData == nullptr) {
        pageable.reset(new uint8_t[partBytes]);
        cpuData = pageable.get();
        capacity = partBytes;
    }
    state = cudaSuccess;
    for (size_t offset = 0; offset < size && state == cudaSuccess;) {
        const size_t bytes = std::min(capacity, size - offset);
        state = cudaSetDevice(srcId);
        failedStage = "cudaSetDevice(src)";
        if (state == cudaSuccess) {
            state = cudaMemcpyAsync(cpuData, (uint8_t *)src + offset, bytes,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread);
            failedStage = "cudaMemcpyAsyncDeviceToHost";
        }
        if (state == cudaSuccess) {
            state = cudaStreamSynchronize(cudaStreamPerThread);
            failedStage = "cudaStreamSynchronize(src)";
        }
        if (state == cudaSuccess) {
            state = cudaSetDevice(dstId);
            failedStage = "cudaSetDevice(dst)";
        }
        if (state == cudaSuccess) {
            state = cudaMemcpyAsync((uint8_t *)dst + offset, cpuData, bytes,
                                    cudaMemcpyHostToDevice, cudaStreamPerThread);
            failedStage = "cudaMemcpyAsyncHostToDevice";
        }
        if (state == cudaSuccess) {
            state = cudaStreamSynchronize(cudaStreamPerThread);
            failedStage = "cudaStreamSynchronize(dst)";
        }
        offset += bytes;
    }
    if (state != cudaSuccess) {
        printf("Error: CUDA copy Between GPUs failed in %s. dstId = %d, srcId = %d, "
               "dst = %p, src = %p, size = %zu, canPeerAccess = %d.\n",
               failedStage, dstId, srcId, dst, src, size, canPeerAccess);
        fflush(stdout);
    }
    checkCudaErrors("Error: CUDA error when copy Between GPUs!", state);
    Q4CudaSetDevice(oriId);
}

void Q4CudaMemcpyBetweenDevices(int dstId, void *dst, int srcId, void *src, size_t size) {
    CopyBetweenDevices(dstId, dst, srcId, src, size, false);
}

void Q4CudaCopyOrderedPeer(int dstId, void *dst, int srcId, void *src, size_t size) {
    CopyBetweenDevices(dstId, dst, srcId, src, size, true);
}

namespace {
struct ThreadPeerCopyState {
    cudaStream_t stream = nullptr;
    cudaEvent_t readyEvent = nullptr, doneEvent = nullptr;
    int device = -1;
    bool pending = false;

    void Initialize(int dev) {
        device = dev;
        if (!stream) stream = static_cast<cudaStream_t>(Q4CudaStreamCreate(true));
        q4core::Q4Check(stream != nullptr, "Cannot create draft peer copy stream.");
        if (!readyEvent) q4core::Q4Check(
            cudaEventCreateWithFlags(&readyEvent, cudaEventDisableTiming) == cudaSuccess,
            "Cannot create draft peer copy ready event.");
        if (!doneEvent) q4core::Q4Check(
            cudaEventCreateWithFlags(&doneEvent, cudaEventDisableTiming) == cudaSuccess,
            "Cannot create draft peer copy completion event.");
    }

    ~ThreadPeerCopyState() {
        if (!stream && !readyEvent && !doneEvent) return;
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess)) return;
        if (doneEvent) cudaEventDestroy(doneEvent);
        if (readyEvent) cudaEventDestroy(readyEvent);
        if (stream) cudaStreamDestroy(stream);
        if (previous != device) cudaSetDevice(previous);
    }
};

ThreadPeerCopyState &GetThreadPeerCopyState() {
    static thread_local std::map<int, ThreadPeerCopyState> states;
    const int dev = Q4CudaGetDevice();
    q4core::Q4Check(dev >= 0, "Cannot determine draft peer copy device.");
    return states[dev];
}
} // namespace

void Q4CudaBeginPeerCopyCurrentThread() {
    auto &st = GetThreadPeerCopyState();
    if (!st.stream || !st.readyEvent || !st.doneEvent) st.Initialize(Q4CudaGetDevice());
    Q4CudaEventRecordCurrentThread(st.readyEvent);
    Q4CudaStreamWaitEvent(st.stream, st.readyEvent);
}

bool Q4CudaMemcpyPeerAsyncPeerStream(
        int dstId, void *dst, int srcId, const void *src, size_t size) {
    if (size == 0 || (dstId == srcId && dst == src)) return true;
    auto &st = GetThreadPeerCopyState();
    cudaError_t err = cudaMemcpyPeerAsync(dst, dstId, src, srcId, size, st.stream);
    if (err != cudaSuccess) {
        cudaGetLastError();
        // Earlier copies in this batch still own their buffers on the peer stream.
        Q4CudaStreamSynchronize(st.stream);
        return false;
    }
    return true;
}

void Q4CudaEndPeerCopyCurrentThread() {
    auto &st = GetThreadPeerCopyState();
    Q4CudaEventRecord(st.doneEvent, st.stream);
    st.pending = true;
}

void Q4CudaWaitPeerCopyCurrentThread() {
    auto &st = GetThreadPeerCopyState();
    if (st.pending) {
        Q4CudaCurrentThreadStreamWaitEvent(st.doneEvent);
        st.pending = false;
    }
}

bool Q4CudaMemcpyPeerAsyncCurrentThread(
        int dstId, void *dst, int srcId, const void *src, size_t size) {
    if (size == 0 || (dstId == srcId && dst == src)) {
        return true;
    }
    if (dstId == srcId) {
        return Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
            dst, src, size);
    }
    cudaError_t state = cudaMemcpyPeerAsync(dst, dstId, src, srcId, size,
                                            cudaStreamPerThread);
    if (state != cudaSuccess) {
        // Callers may deliberately fall back to a staged synchronous copy.
        // Consume the sticky runtime error before that fallback issues more
        // CUDA work.
        cudaGetLastError();
        return false;
    }
    return true;
}

void Q4CudaMemcpy2DDeviceToDevice(void * 	dst, size_t 	dpitch, const void * 	src,
                                       size_t 	spitch, size_t 	width, size_t 	height) {
    if (width == 0 || height == 0 || dst == src) {
        return;
    }

    cudaError_t state = cudaSuccess;
    if (Q4CudaGraphIsCapturingFast()) {
        // A failed managed capture can carry undersized allocation-failure
        // placeholders until every TP rank reaches the common abort barrier.
        // Do not submit a copy against those addresses; the graph is discarded.
        if (Q4CudaGetThreadError()) return;
        state = cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height,
                                  cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        checkCudaErrors("Error: CUDA error when async 2D copy on GPU!", state);
        return;
    }

    state = cudaMemcpy2D(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice);
    checkCudaErrors("Error: CUDA error when 2D copy on GPU!", state);
    DeviceSync();
}

void Q4CudaMemcpy2DHostToDevice(void *dst, size_t dpitch,
                                    const void *src, size_t spitch,
                                    size_t width, size_t height) {
    if (width == 0 || height == 0) {
        return;
    }
    cudaError_t state = cudaMemcpy2D(dst, dpitch, src, spitch, width, height,
                                     cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when 2D copying memory to GPU!", state);
}

void Q4CudaMemcpy2DDeviceToHost(void *dst, size_t dpitch,
                                    const void *src, size_t spitch,
                                    size_t width, size_t height) {
    if (width == 0 || height == 0) {
        return;
    }
    cudaError_t state = cudaMemcpy2D(dst, dpitch, src, spitch, width, height,
                                     cudaMemcpyDeviceToHost);
    checkCudaErrors("Error: CUDA error when 2D copying GPU to memory!", state);
}

template <int THREAD_PER_BLOCK>
__global__ void Q4ShiftAppendWindowKernel(uint8_t *cache, const uint8_t *newToken,
                                               int channels, int window, int unitSize) {
    int channel = blockIdx.x * THREAD_PER_BLOCK + threadIdx.x;
    if (channel >= channels) {
        return;
    }

    uint8_t *cacheRow = cache + (size_t) channel * window * unitSize;
    const uint8_t *newTokenRow = newToken + (size_t) channel * unitSize;
    int shiftBytes = (window - 1) * unitSize;
    for (int i = 0; i < shiftBytes; i++) {
        cacheRow[i] = cacheRow[i + unitSize];
    }
    for (int i = 0; i < unitSize; i++) {
        cacheRow[shiftBytes + i] = newTokenRow[i];
    }
}

void Q4CudaShiftAppendWindow(uint8_t *cache, const uint8_t *newToken, int channels, int window, int unitSize) {
    if (channels <= 0 || window <= 0 || unitSize <= 0) {
        return;
    }
    const int kThreads = 256;
    Q4ShiftAppendWindowKernel<kThreads>
        <<< (channels + kThreads - 1) / kThreads, kThreads >>>(cache, newToken, channels, window, unitSize);
    DeviceSync();
}

template <int THREAD_PER_BLOCK>
__global__ void Q4MemcpyBatchKernel (uint8_t** pointer) {
    int id = blockIdx.x;
    uint8_t *dst = pointer[id * 3];
    uint8_t *src = pointer[id * 3 + 1];
    size_t len = (size_t)(pointer[id * 3 + 2]);
    for (int i = threadIdx.x; i < len; i += THREAD_PER_BLOCK) {
        dst[i] = src[i];
    }
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RepeatKernel (void *inputOri, void *outputOri, int outer, int repeatTimes, int inputStride, int outputStride0, int outputStride1, int copyLen) {
    int id = blockIdx.x;
    int i = id / repeatTimes, j = id % repeatTimes;
    // The repeated tensor may exceed 2 GiB even though each row fits in int.
    // Promote before multiplication to avoid signed byte-offset overflow.
    uint8_t *output = (uint8_t*)outputOri + (size_t)i * outputStride0 + (size_t)j * outputStride1;
    uint8_t *input = (uint8_t*)inputOri + (size_t)i * inputStride;
    for (int x = threadIdx.x; x < copyLen; x += THREAD_PER_BLOCK) {
        output[x] = input[x];
    }
}

void Q4CudaRepeat(void *input, void *output, int outer, int repeatTimes, int inputStride, int outputStride0, int outputStride1, int copyLen) {
    Q4RepeatKernel <256> <<< outer * repeatTimes, 256 >>> (input, output, outer, repeatTimes, inputStride, outputStride0, outputStride1, copyLen);
    DeviceSync();
}

void Q4CudaMemcpy2DDeviceToDeviceBatch(void ** 	dsts, size_t *	dpitchs, void ** 	srcs,
                                            size_t *	spitchs, size_t *widths, size_t *	heights,
                                            int batch) {
    int total = 0;
    for (int i = 0; i < batch; i++) {
        total += heights[i];
    }
    uint8_t ** pointers = (uint8_t**)Q4CudaMalloc(sizeof(uint8_t*) * total * 3);
    uint8_t ** cpuPointers = new uint8_t*[total * 3];
    int cur = 0;
    for (int i = 0; i < batch; i++) {
        for (int h = 0; h < heights[i]; h++) {
            cpuPointers[cur * 3 + 0] = (uint8_t*)dsts[i] + h * dpitchs[i];
            cpuPointers[cur * 3 + 1] = (uint8_t*)srcs[i] + h * spitchs[i];
            cpuPointers[cur * 3 + 2] = (uint8_t*)(widths[i]);

            cur++;
        }
    }
    cudaMemcpy(pointers, cpuPointers, sizeof(uint8_t*) * total * 3, cudaMemcpyHostToDevice);
    Q4MemcpyBatchKernel <256> <<<total, 256>>> (pointers);

    Q4CudaFree(pointers);
    delete[] cpuPointers;

    DeviceSync();
}

bool Q4CudaExp(const q4core::Data &input, q4core::Data &output) {
    int len = input.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int threadPerBlock = std::min(256, len);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4ExpKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, len);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Q4ExpKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaInput, (half*)cudaOutput, len);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Q4ExpKernel<<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(
            (__nv_bfloat16*)cudaInput, (__nv_bfloat16*)cudaOutput, len);
    } else {
        printf("Exp datatype error.\n");
        exit(0);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaRelu(const q4core::Data &input, q4core::Data &output) {
    int len = input.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int threadPerBlock = std::min(256, len);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4ReluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, len);
    } else {
        printf("Relu datatype error.\n");
        exit(0);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaGelu(const q4core::Data &input, q4core::Data &output) {
    int len = input.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int threadPerBlock = std::min(256, len);
    if (input.dataType == q4core::DataType::FLOAT16) {
        Q4GeluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaInput, (half*)cudaOutput, len);
    } else if (input.dataType == q4core::DataType::FLOAT32) {
        Q4GeluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, len);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaGeluNew(const q4core::Data &input, q4core::Data &output) {
    int len = input.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int threadPerBlock = std::min(256, len);
    if (input.dataType == q4core::DataType::FLOAT16) {
        Q4GeluNewKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(
            (half*)cudaInput, (half*)cudaOutput, len);
    } else if (input.dataType == q4core::DataType::FLOAT32) {
        Q4GeluNewKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(
            cudaInput, cudaOutput, len);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaGeglu(const q4core::Data &input, q4core::Data &output) {
    int len = output.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int spatial = input.Count(input.dims.size() - 1), mid = spatial / 2;
    int threadPerBlock = std::min(1024, len);

    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4GegluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, len, spatial, mid);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Q4GegluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaInput, (half*)cudaOutput, len, spatial, mid);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Q4GegluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((__nv_bfloat16*)cudaInput, (__nv_bfloat16*)cudaOutput, len, spatial, mid);
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaSilu(const q4core::Data &input, q4core::Data &output) {
    int len = input.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int threadPerBlock = std::min(1024, len);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4SiluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, len);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Q4SiluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaInput, (half*)cudaOutput, len);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Q4SiluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(
            (__nv_bfloat16*)cudaInput, (__nv_bfloat16*)cudaOutput, len);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaSigmoid(const q4core::Data &input, q4core::Data &output) {
    int len = input.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int threadPerBlock = std::min(1024, len);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4SigmoidKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, len);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Q4SigmoidKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaInput, (half*)cudaOutput, len);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Q4SigmoidKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((__nv_bfloat16*)cudaInput, (__nv_bfloat16*)cudaOutput, len);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

template <typename InputT>
static bool Q4CudaLaunchSigmoidMulTo(
        InputT *input, const void *gate, q4core::DataType gateType,
        int len, int gateLen, int channelLen, int blocks, int threads) {
    if (gateType == q4core::DataType::FLOAT32) {
        Q4SigmoidMulToKernel<<<blocks, threads>>>(
            input, (const float*)gate, len, gateLen, channelLen);
    } else if (gateType == q4core::DataType::FLOAT16) {
        Q4SigmoidMulToKernel<<<blocks, threads>>>(
            input, (const half*)gate, len, gateLen, channelLen);
    } else if (gateType == q4core::DataType::BFLOAT16) {
        Q4SigmoidMulToKernel<<<blocks, threads>>>(
            input, (const __nv_bfloat16*)gate,
            len, gateLen, channelLen);
    } else {
        return false;
    }
    return true;
}

bool Q4CudaSigmoidMulTo(q4core::Data &input,
                             const q4core::Data &gate) {
    const int len = input.Count(0);
    const int gateLen = gate.Count(0);
    if (len <= 0 || gateLen <= 0 ||
        (input.dims != gate.dims && gateLen != 1 && len % gateLen != 0)) {
        return false;
    }
    void *inputData = Q4CudaPrepareInput(input);
    void *gateData = Q4CudaPrepareInput(gate);
    const int threads = std::min(256, len);
    const int blocks = (len + threads - 1) / threads;
    const int channelLen = len / gateLen;
    bool launched = false;
    if (input.dataType == q4core::FLOAT32 && gate.dataType == q4core::FLOAT32 &&
        channelLen >= 128 && channelLen % 4 == 0 &&
        !(reinterpret_cast<uintptr_t>(inputData) % alignof(float4)) &&
        (gateLen >= 32 || Q4CudaRuntimeArch() == 70)) {
        Q4SigmoidMulRowsKernel<<<gateLen, std::min(256, channelLen / 4)>>>(
            static_cast<float4 *>(inputData), static_cast<const float *>(gateData), channelLen / 4);
        launched = true;
    } else if (input.dataType == q4core::DataType::FLOAT32) {
        launched = Q4CudaLaunchSigmoidMulTo(
            (float*)inputData, gateData, gate.dataType,
            len, gateLen, channelLen, blocks, threads);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        launched = Q4CudaLaunchSigmoidMulTo(
            (half*)inputData, gateData, gate.dataType,
            len, gateLen, channelLen, blocks, threads);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (Q4CudaRuntimeArch() == 90 && len >= 131072 && len % 4 == 0 &&
            gate.dataType == q4core::DataType::BFLOAT16 && gateLen == len &&
            (reinterpret_cast<uintptr_t>(inputData) & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(gateData) & 7) == 0) {
            Q4BFloat16ElementwisePackedKernel<true><<<(len - 1) / 1024 + 1, 256>>>(
                (__nv_bfloat16*)inputData, (const __nv_bfloat16*)gateData, len, __float2bfloat16_rn(1.0f));
            launched = true;
        } else
#endif
        {
            launched = Q4CudaLaunchSigmoidMulTo(
                (__nv_bfloat16*)inputData, gateData, gate.dataType,
                len, gateLen, channelLen, blocks, threads);
        }
    }
    Q4CudaFinishInput(gate, gateData);
    Q4CudaFinishOutput(input, inputData);
    return launched;
}

bool Q4CudaMambaSoftplus(const q4core::Data &input, q4core::Data &output, q4core::Data &aLogData, q4core::Data &dtBiasData, float outputScale) {
    int dimsLen = input.dims.size();
    int outer = input.Count(0) / input.Count(dimsLen - 1);
    int channels = input.dims[dimsLen - 1];

    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    float *aLog = (float*) Q4CudaPrepareInput(aLogData);
    float *dtBias = (float*) Q4CudaPrepareInput(dtBiasData);

    int threadPerBlock = std::min(64, channels);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4MambaSoftplusKernel <<< outer, threadPerBlock >>> (cudaInput, cudaOutput, aLog, dtBias, channels, outputScale);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Q4MambaSoftplusKernel <<< outer, threadPerBlock >>> ((half*)cudaInput, (half*)cudaOutput, aLog, dtBias, channels, outputScale);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Q4MambaSoftplusKernel<<<outer, threadPerBlock>>>(
            (__nv_bfloat16*)cudaInput, (__nv_bfloat16*)cudaOutput, aLog, dtBias, channels, outputScale);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishInput(aLogData, aLog);
    Q4CudaFinishInput(dtBiasData, dtBias);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaSigmoidMambaSoftplus(q4core::Data &sigmoidInputOutput, const q4core::Data &softplusInput,
                                     q4core::Data &softplusOutput, const q4core::Data &aLogData, const q4core::Data &dtBiasData) {
    if (sigmoidInputOutput.dataDevice != q4core::DataDevice::CUDA ||
        softplusInput.dataDevice != q4core::DataDevice::CUDA ||
        softplusOutput.dataDevice != q4core::DataDevice::CUDA ||
        aLogData.dataDevice != q4core::DataDevice::CUDA ||
        dtBiasData.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }

    int dimsLen = softplusInput.dims.size();
    int outer = softplusInput.Count(0) / softplusInput.Count(dimsLen - 1);
    int channels = softplusInput.dims[dimsLen - 1];
    int threadPerBlock = std::min(64, channels);
    if (sigmoidInputOutput.dataType == q4core::DataType::FLOAT32) {
        Q4SigmoidMambaSoftplusKernel<<<outer, threadPerBlock>>>(
            (float *) sigmoidInputOutput.cudaData, (const float *) softplusInput.cudaData,
            (float *) softplusOutput.cudaData, (const float *) aLogData.cudaData, (const float *) dtBiasData.cudaData, channels);
    } else if (sigmoidInputOutput.dataType == q4core::DataType::FLOAT16) {
        Q4SigmoidMambaSoftplusKernel<<<outer, threadPerBlock>>>(
            (half *) sigmoidInputOutput.cudaData, (const half *) softplusInput.cudaData,
            (half *) softplusOutput.cudaData, (const float *) aLogData.cudaData, (const float *) dtBiasData.cudaData, channels);
    } else if (sigmoidInputOutput.dataType == q4core::DataType::BFLOAT16) {
        Q4SigmoidMambaSoftplusKernel<<<outer, threadPerBlock>>>(
            (__nv_bfloat16*)sigmoidInputOutput.cudaData, (const __nv_bfloat16*)softplusInput.cudaData,
            (__nv_bfloat16*)softplusOutput.cudaData, (const float*)aLogData.cudaData,
            (const float*)dtBiasData.cudaData, channels);
    } else {
        return false;
    }
    checkCudaErrors("Error: CUDA error in Q4CudaSigmoidMambaSoftplus.", cudaGetLastError());
    return true;
}

bool Q4CudaSigmoidMambaSoftplusCombinedFloat16(
        const q4core::Data &input,
        const q4core::Data &aLogData,
        const q4core::Data &dtBiasData,
        int batch, int seqLen, int inputChannels,
        int baOffset, int channels,
        q4core::Data &sigmoidOutput,
        q4core::Data &softplusOutput) {
    auto isDense = [](const q4core::Data &data) {
        if (data.dims.empty() ||
            data.strides.size() != data.dims.size()) {
            return false;
        }
        uint64_t expected = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; i--) {
            if (data.strides[i] != expected) {
                return false;
            }
            expected *= (uint64_t)data.dims[i];
        }
        return true;
    };
    if (batch <= 0 || seqLen <= 0 || inputChannels <= 0 ||
        baOffset < 0 || channels <= 0 ||
        baOffset + channels * 2 > inputChannels ||
        input.dataDevice != q4core::DataDevice::CUDA ||
        input.dataType != q4core::DataType::FLOAT16 ||
        input.cudaData == nullptr || !isDense(input) ||
        input.dims.back() != inputChannels ||
        input.Count(0) !=
            (uint64_t)batch * seqLen * inputChannels ||
        aLogData.dataDevice != q4core::DataDevice::CUDA ||
        aLogData.dataType != q4core::DataType::FLOAT32 ||
        aLogData.cudaData == nullptr || !isDense(aLogData) ||
        aLogData.Count(0) != (uint64_t)channels ||
        dtBiasData.dataDevice != q4core::DataDevice::CUDA ||
        dtBiasData.dataType != q4core::DataType::FLOAT32 ||
        dtBiasData.cudaData == nullptr || !isDense(dtBiasData) ||
        dtBiasData.Count(0) != (uint64_t)channels) {
        return false;
    }

    auto prepareOutput = [&](q4core::Data &output) {
        output.dataType = q4core::DataType::FLOAT16;
        output.dataDevice = input.dataDevice;
        output.dataDeviceIds = input.dataDeviceIds;
        output.Resize({batch, seqLen, channels});
        output.Allocate(false);
        return output.cudaData != nullptr;
    };
    if (!prepareOutput(sigmoidOutput) ||
        !prepareOutput(softplusOutput)) {
        return false;
    }

    int outer = batch * seqLen;
    int threadPerBlock = std::min(64, channels);
    Q4SigmoidMambaSoftplusCombinedHalfKernel
        <<<outer, threadPerBlock>>>(
            (const half *)input.cudaData,
            (half *)sigmoidOutput.cudaData,
            (half *)softplusOutput.cudaData,
            (const float *)aLogData.cudaData,
            (const float *)dtBiasData.cudaData,
            inputChannels, baOffset, channels);
    checkCudaErrors(
        "Error: CUDA error in "
        "Q4CudaSigmoidMambaSoftplusCombinedFloat16.",
        cudaGetLastError());
    return true;
}

bool Q4CudaSwiglu(const q4core::Data &input, q4core::Data &output) {
    int len = output.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int spatial = input.Count(input.dims.size() - 1), mid = spatial / 2;

    int threadPerBlock = std::min(1024, len);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4SwigluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, len, spatial, mid);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
#if !defined(CUDA_NO_TENSOR_CORE) && !defined(USE_ROCM)
        if (mid >= 256 && mid % 8 == 0 && spatial == 2 * mid && len / mid > 128 &&
            (reinterpret_cast<uintptr_t>(cudaInput) | reinterpret_cast<uintptr_t>(cudaOutput)) % 16 == 0 &&
            Q4CudaRuntimeArch() == 70) {
            Q4SwigluPrefillHalf8<<<len / mid, 256, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const Q4SwigluHalf8 *>(cudaInput),
                reinterpret_cast<Q4SwigluHalf8 *>(cudaOutput), mid / 8);
        } else
#endif
        {
            Q4SwigluKernel<<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(
                (half*)cudaInput, (half*)cudaOutput, len, spatial, mid);
        }
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        if (Q4CudaRuntimeArch() == 90 && len >= 262144 && len % 4 == 0 && mid % 4 == 0 && spatial % 4 == 0 &&
            ((reinterpret_cast<uintptr_t>(cudaInput) | reinterpret_cast<uintptr_t>(cudaOutput)) & 7) == 0) {
            Q4SwigluBFloat16PackedKernel<<<(len - 1) / 1024 + 1, 256>>>(
                (const __nv_bfloat16 *)cudaInput, (__nv_bfloat16 *)cudaOutput, len, spatial, mid);
        } else {
            Q4SwigluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((__nv_bfloat16*)cudaInput, (__nv_bfloat16*)cudaOutput, len, spatial, mid);
        }
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaCrossSwiglu(const q4core::Data &input, q4core::Data &output) {
    int len = output.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int spatial = input.Count(input.dims.size() - 1), mid = spatial / 2;

    int threadPerBlock = std::min(1024, len);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4CrossSwigluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, len, spatial, mid);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Q4CrossSwigluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaInput, (half*)cudaOutput, len, spatial, mid);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Q4CrossSwigluKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((__nv_bfloat16*)cudaInput, (__nv_bfloat16*)cudaOutput, len, spatial, mid);
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaAdd(const q4core::Data &input, float v, q4core::Data &output) {
    int len = input.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int threadPerBlock = std::min(256, len);

    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4AddKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, v, len);
    } else {
        Q4AddKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaInput, (half*)cudaOutput, __float2half_rn(v), len);
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaCopy(const q4core::Data &input, q4core::Data &output) {
    uint64_t len = input.GetBytes();
    if (len == 0) {
        return true;
    }
    uint8_t *cudaInput = (uint8_t *) Q4CudaPrepareInput(input);
    uint8_t *cudaOutput = (uint8_t *) Q4CudaPrepareOutput(output);
    int threadPerBlock = 256;

    if (len >= 256 && (((uintptr_t)cudaInput | (uintptr_t)cudaOutput | len) & 15) == 0) {
        const uint64_t vecCount = len >> 4;
        const uint64_t blocks = std::min<uint64_t>((vecCount + threadPerBlock - 1) / threadPerBlock, 65535);
        Q4CopyKernel <<< (unsigned)blocks, threadPerBlock >>>(
            (const uint4 *)cudaInput, (uint4 *)cudaOutput, vecCount);
    } else {
        const auto blocks = std::min<uint64_t>((len - 1) / threadPerBlock + 1, 65535);
        Q4CopyKernel<<<blocks, threadPerBlock>>>(cudaInput, cudaOutput, len);
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaMul(const q4core::Data &input, float v, q4core::Data &output) {
    int len = input.Count(0);
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    int threadPerBlock = std::min(256, len);

    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4MulKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaOutput, v, len);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Q4MulKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaInput, (half*)cudaOutput, __float2half_rn(v), len);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Q4MulKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(
            (__nv_bfloat16*)cudaInput, (__nv_bfloat16*)cudaOutput,
            __float2bfloat16_rn(v), len);
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaAddTo(q4core::Data &input0, const q4core::Data &input1, float alpha) {
    int len = input0.Count(0);
    float *cudaData = (float *) Q4CudaPrepareInput(input0);
    float *input1Data = (float *) Q4CudaPrepareInput(input1);

    int threadPerBlock = std::min(1024, len);
    if (input0.dataType == q4core::DataType::FLOAT32) {
        Q4AddToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaData, input1Data, alpha, len);
    } else if (input0.dataType == q4core::DataType::FLOAT16) {
#ifndef CUDA_NO_TENSOR_CORE
        if (len >= 2048 && (len & 7) == 0 &&
            ((reinterpret_cast<uintptr_t>(cudaData) | reinterpret_cast<uintptr_t>(input1Data)) & 15u) == 0u) {
            const int len8 = len >> 3;
            const half hAlpha = __float2half_rn(alpha);
            if (alpha == 1.0f) {
                Q4AddToHalfVec8Kernel<true><<<(len8 + 255) / 256, 256>>>(
                    reinterpret_cast<uint4 *>(cudaData), reinterpret_cast<const uint4 *>(input1Data), hAlpha, len8);
            } else {
                Q4AddToHalfVec8Kernel<false><<<(len8 + 255) / 256, 256>>>(
                    reinterpret_cast<uint4 *>(cudaData), reinterpret_cast<const uint4 *>(input1Data), hAlpha, len8);
            }
        } else
#endif
        {
            Q4AddToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaData, (half*)input1Data, __float2half_rn(alpha), len);
        }
    } else if (input0.dataType == q4core::DataType::BFLOAT16) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (Q4CudaRuntimeArch() == 90 && len >= 131072 && len % 4 == 0 &&
            (reinterpret_cast<uintptr_t>(cudaData) & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(input1Data) & 7) == 0) {
            Q4BFloat16ElementwisePackedKernel<false><<<(len - 1) / 1024 + 1, 256>>>(
                (__nv_bfloat16*)cudaData, (const __nv_bfloat16*)input1Data, len, __float2bfloat16_rn(alpha));
        } else
#endif
        {
            Q4AddToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((__nv_bfloat16*)cudaData, (__nv_bfloat16*)input1Data, __float2bfloat16_rn(alpha), len);
        }
    }

    Q4CudaFinishInput(input1, input1Data);
    Q4CudaFinishOutput(input0, cudaData);
    return true;
}

bool Q4CudaRepeatAddTo(
        q4core::Data &input0, const q4core::Data &input1,
        int outer, int outputStride, int inputStride, float alpha) {
    if (outer <= 0 || outputStride <= 0 || inputStride <= 0 ||
        outputStride % inputStride != 0) {
        return false;
    }
    const int len = outer * outputStride;
    float *output = (float *)Q4CudaPrepareInput(input0);
    float *input = (float *)Q4CudaPrepareInput(input1);
    const int threadPerBlock = std::min(1024, len);
    const int blocks = (len - 1) / threadPerBlock + 1;
    if (input0.dataType == q4core::DataType::FLOAT32) {
        Q4RepeatAddToKernel<<<blocks, threadPerBlock>>>(
            output, input, alpha, len, outputStride, inputStride);
    } else if (input0.dataType == q4core::DataType::FLOAT16) {
        Q4RepeatAddToKernel<<<blocks, threadPerBlock>>>(
            (half *)output, (half *)input, __float2half_rn(alpha),
            len, outputStride, inputStride);
    } else if (input0.dataType == q4core::DataType::BFLOAT16) {
        Q4RepeatAddToKernel<<<blocks, threadPerBlock>>>(
            (__nv_bfloat16 *)output, (__nv_bfloat16 *)input,
            __float2bfloat16_rn(alpha), len,
            outputStride, inputStride);
    } else {
        Q4CudaFinishInput(input1, input);
        Q4CudaFinishOutput(input0, output);
        return false;
    }
    Q4CudaFinishInput(input1, input);
    Q4CudaFinishOutput(input0, output);
    return true;
}

void Q4CudaAddHostToDevice(void *dst, void *hostSrc, int len, q4core::DataType dataType) {
    size_t bytes;
    if (dataType == q4core::DataType::FLOAT32) {
        bytes = (size_t)len * sizeof(float);
    } else if (dataType == q4core::DataType::FLOAT16 || dataType == q4core::DataType::BFLOAT16) {
        bytes = (size_t)len * sizeof(uint16_t);
    } else {
        printf("Q4CudaAddHostToDevice: unsupported dataType.\n");
        return;
    }

    void *tmpGpu = Q4CudaMalloc(bytes);
    Q4CudaCopyFromHostToDevice(tmpGpu, hostSrc, bytes);

    int threadPerBlock = std::min(1024, len);
    int blocks = (len - 1) / threadPerBlock + 1;
    if (dataType == q4core::DataType::FLOAT32) {
        Q4AddToKernel<<<blocks, threadPerBlock>>>((float*)dst, (float*)tmpGpu, 1.0f, len);
    } else if (dataType == q4core::DataType::FLOAT16) {
        Q4AddToKernel<<<blocks, threadPerBlock>>>((half*)dst, (half*)tmpGpu, __float2half_rn(1.0f), len);
    } else if (dataType == q4core::DataType::BFLOAT16) {
        Q4AddToKernel<<<blocks, threadPerBlock>>>((__nv_bfloat16*)dst, (__nv_bfloat16*)tmpGpu, __float2bfloat16_rn(1.0f), len);
    }

    Q4CudaFree(tmpGpu);
    DeviceSync();
}


__global__ void Q4SiluMulToBf16Vec8Kernel(__nv_bfloat16 *__restrict__ gate,
                                               const __nv_bfloat16 *__restrict__ up,
                                               size_t vecCount) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint4 *g4 = reinterpret_cast<uint4 *>(gate);
    const uint4 *u4 = reinterpret_cast<const uint4 *>(up);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < vecCount; idx += stride) {
        uint4 gv = g4[idx];
        const uint4 uv = u4[idx];
        __nv_bfloat16 *gp = reinterpret_cast<__nv_bfloat16 *>(&gv);
        const __nv_bfloat16 *up_p = reinterpret_cast<const __nv_bfloat16 *>(&uv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = __bfloat162float(gp[i]);
            const float y = __bfloat162float(up_p[i]);
            const float silu = x / (1.0f + __expf(-x));
            gp[i] = __float2bfloat16_rn(silu * y);
        }
        g4[idx] = gv;
    }
}

bool Q4CudaSiluMulTo(q4core::Data &gate, const q4core::Data &up) {
    if (gate.dataType != q4core::DataType::BFLOAT16 || up.dataType != q4core::DataType::BFLOAT16 ||
        gate.dims != up.dims || gate.dataDevice != q4core::DataDevice::CUDA ||
        up.dataDevice != q4core::DataDevice::CUDA || !gate.cudaData || !up.cudaData) {
        return false;
    }
    const size_t n = gate.Count(0);
    if ((n & 7) != 0 || ((uintptr_t(gate.cudaData) | uintptr_t(up.cudaData)) & 15) != 0) {
        return false;
    }
    const size_t vecCount = n >> 3;
    if (vecCount == 0) return true;
    const int threads = 256;
    const int blocks = int(std::min<size_t>((vecCount + threads - 1) / threads, 65535));
    Q4SiluMulToBf16Vec8Kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
        static_cast<__nv_bfloat16 *>(gate.cudaData),
        static_cast<const __nv_bfloat16 *>(up.cudaData), vecCount);
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaMulTo(q4core::Data &input0, const q4core::Data &input1, float alpha) {
    int len = input0.Count(0);
    float *cudaData = (float *) Q4CudaPrepareInput(input0);
    float *input1Data = (float *) Q4CudaPrepareInput(input1);

    int threadPerBlock = std::min(256, len);
    if (input1.Count(0) == 1) {
        if (input0.dataType == q4core::DataType::FLOAT32) {
            Q4MulSingleToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaData, input1Data, alpha, len);
        } else if (input0.dataType == q4core::DataType::FLOAT16) {
            Q4MulSingleToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaData, (half*)input1Data, alpha, len);
        } else if (input0.dataType == q4core::DataType::BFLOAT16) {
            Q4MulSingleToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((__nv_bfloat16*)cudaData, (__nv_bfloat16*)input1Data, alpha, len);
        }
    } else if (input0.dims == input1.dims) {
        if (input0.dataType == q4core::DataType::FLOAT32) {
            Q4MulToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaData, input1Data, alpha, len);
        } else if (input0.dataType == q4core::DataType::FLOAT16) {
            Q4MulToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaData, (half*)input1Data, alpha, len);
        } else if (input0.dataType == q4core::DataType::BFLOAT16) {
            Q4MulToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((__nv_bfloat16*)cudaData, (__nv_bfloat16*)input1Data, alpha, len);
        }
    } else {
        int channelLen = input0.Count(0) / input1.Count(0);
        if (input0.dataType == q4core::DataType::FLOAT32) {
            Q4ChannelMulToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaData, input1Data, alpha, len, channelLen);
        } else if (input0.dataType == q4core::DataType::FLOAT16) {
            Q4ChannelMulToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)cudaData, (half*)input1Data, alpha, len, channelLen);
        } else if (input0.dataType == q4core::DataType::BFLOAT16) {
            Q4ChannelMulToKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((__nv_bfloat16*)cudaData, (__nv_bfloat16*)input1Data, alpha, len, channelLen);
        }
    }
    Q4CudaFinishInput(input1, input1Data);
    Q4CudaFinishOutput(input0, cudaData);
    return true;
}

__device__ inline float Q4MulToCausalMaskValue(
        float a, float b, float alpha) {
    return a * (b * alpha);
}

__device__ inline half Q4MulToCausalMaskValue(
        half a, half b, float alpha) {
#ifdef CUDA_NO_TENSOR_CORE
    return __float2half(__half2float(b) * alpha * __half2float(a));
#else
    return __hmul(a, (half)((float)b * alpha));
#endif
}

__device__ inline __nv_bfloat16 Q4MulToCausalMaskValue(
        __nv_bfloat16 a, __nv_bfloat16 b, float alpha) {
    return __float2bfloat16_rn(
        __bfloat162float(a) * __bfloat162float(b) * alpha);
}

template <typename T>
__global__ void Q4MulToCausalMaskKernel(
        T *data, const T *scale, float alpha, int len,
        int n, int m, int base, T maskValue) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }
    int remainder = idx % (n * m);
    int i = remainder / m;
    int j = remainder % m;
    if (j >= i + base) {
        data[idx] = maskValue;
    } else {
        data[idx] =
            Q4MulToCausalMaskValue(data[idx], scale[idx], alpha);
    }
}

template <typename T>
__global__ void Q4MulCausalMaskKernel(
        const T *input, const T *scale, T *output,
        float alpha, int len, int n, int m, int base, T maskValue) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }
    int remainder = idx % (n * m);
    int i = remainder / m;
    int j = remainder % m;
    if (j >= i + base) {
        output[idx] = maskValue;
    } else {
        output[idx] =
            Q4MulToCausalMaskValue(input[idx], scale[idx], alpha);
    }
}

bool Q4CudaMulToCausalMask(
        q4core::Data &input0,
        const q4core::Data &input1,
        float alpha,
        int base,
        float maskValue) {
    if (input0.dims.size() < 2 || input0.dims != input1.dims ||
        input0.dataType != input1.dataType) {
        return false;
    }
    if (input0.dataType != q4core::DataType::FLOAT32 &&
        input0.dataType != q4core::DataType::FLOAT16 &&
        input0.dataType != q4core::DataType::BFLOAT16) {
        return false;
    }

    int len = input0.Count(0);
    if (len <= 0) {
        return true;
    }
    void *input0Data = Q4CudaPrepareInput(input0);
    void *input1Data = Q4CudaPrepareInput(input1);
    int dimsLen = input0.dims.size();
    int n = input0.dims[dimsLen - 2];
    int m = input0.dims[dimsLen - 1];
    int blockSize = std::min(256, len);
    int gridSize = (len + blockSize - 1) / blockSize;

    if (input0.dataType == q4core::DataType::FLOAT32) {
        Q4MulToCausalMaskKernel<float><<<gridSize, blockSize>>>(
            (float*)input0Data, (const float*)input1Data, alpha,
            len, n, m, base, maskValue);
    } else if (input0.dataType == q4core::DataType::FLOAT16) {
        Q4MulToCausalMaskKernel<half><<<gridSize, blockSize>>>(
            (half*)input0Data, (const half*)input1Data, alpha,
            len, n, m, base, __float2half(maskValue));
    } else {
        Q4MulToCausalMaskKernel<__nv_bfloat16>
            <<<gridSize, blockSize>>>(
                (__nv_bfloat16*)input0Data,
                (const __nv_bfloat16*)input1Data, alpha,
                len, n, m, base, __float2bfloat16_rn(maskValue));
    }

    DeviceSync();
    Q4CudaFinishInput(input1, input1Data);
    Q4CudaFinishOutput(input0, input0Data);
    return true;
}

bool Q4CudaMulCausalMask(
        const q4core::Data &input0,
        const q4core::Data &input1,
        q4core::Data &output,
        float alpha,
        int base,
        float maskValue) {
    if (input0.dims.size() < 2 || input0.dims != input1.dims ||
        output.dims != input0.dims ||
        input0.dataType != input1.dataType ||
        output.dataType != input0.dataType ||
        input0.dataDevice != q4core::DataDevice::CUDA ||
        input1.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        input0.cudaData == nullptr || input1.cudaData == nullptr ||
        output.cudaData == nullptr) {
        return false;
    }
    if (input0.dataType != q4core::DataType::FLOAT32 &&
        input0.dataType != q4core::DataType::FLOAT16 &&
        input0.dataType != q4core::DataType::BFLOAT16) {
        return false;
    }

    int len = input0.Count(0);
    if (len <= 0) {
        return true;
    }
    void *input0Data = Q4CudaPrepareInput(input0);
    void *input1Data = Q4CudaPrepareInput(input1);
    void *outputData = Q4CudaPrepareOutput(output);
    if (input0Data == nullptr || input1Data == nullptr ||
        outputData == nullptr) {
        Q4CudaFinishInput(input0, input0Data);
        Q4CudaFinishInput(input1, input1Data);
        Q4CudaFinishOutput(output, outputData);
        return false;
    }
    int dimsLen = input0.dims.size();
    int n = input0.dims[dimsLen - 2];
    int m = input0.dims[dimsLen - 1];
    int blockSize = std::min(256, len);
    int gridSize = (len + blockSize - 1) / blockSize;

    if (input0.dataType == q4core::DataType::FLOAT32) {
        Q4MulCausalMaskKernel<float><<<gridSize, blockSize>>>(
            (const float*)input0Data, (const float*)input1Data,
            (float*)outputData, alpha, len, n, m, base, maskValue);
    } else if (input0.dataType == q4core::DataType::FLOAT16) {
        Q4MulCausalMaskKernel<half><<<gridSize, blockSize>>>(
            (const half*)input0Data, (const half*)input1Data,
            (half*)outputData, alpha, len, n, m, base,
            __float2half(maskValue));
    } else {
        Q4MulCausalMaskKernel<__nv_bfloat16>
            <<<gridSize, blockSize>>>(
                (const __nv_bfloat16*)input0Data,
                (const __nv_bfloat16*)input1Data,
                (__nv_bfloat16*)outputData, alpha, len, n, m, base,
                __float2bfloat16_rn(maskValue));
    }

    DeviceSync();
    Q4CudaFinishInput(input0, input0Data);
    Q4CudaFinishInput(input1, input1Data);
    Q4CudaFinishOutput(output, outputData);
    return true;
}

template <typename T>
__global__ void Q4ClampKernel(T *data, int len, bool hasMin, float minValue, bool hasMax, float maxValue) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= len) {
        return;
    }
    float x = Q4CudaValueToFloat(data[idx]);
    if (hasMin && x < minValue) {
        x = minValue;
    }
    if (hasMax && x > maxValue) {
        x = maxValue;
    }
    data[idx] = Q4CudaFloatToValue<T>(x);
}

__global__ void Q4Glm5NextClampedSiluKernel(const __nv_bfloat16 *input,
        __nv_bfloat16 *output, int count, int intermediate, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int offset = (i / intermediate) * (2 * intermediate) + i % intermediate;
    float gate = __bfloat162float(input[offset]);
    float up = __bfloat162float(input[offset + intermediate]);
    if (gate > limit) gate = limit;
    if (up < -limit) up = -limit;
    if (up > limit) up = limit;
    // Preserve all three BF16 boundaries of Clamp -> Silu -> MulTo.
    gate = __bfloat162float(__float2bfloat16_rn(gate));
    up = __bfloat162float(__float2bfloat16_rn(up));
    const float activated = __bfloat162float(__float2bfloat16_rn(gate / (1.0f + expf(-gate))));
    output[i] = __float2bfloat16_rn(activated * up);
}

bool Q4CudaGlm5NextClampedSilu(const q4core::Data &input, float limit, q4core::Data &output) {
    using namespace q4core;
    if (input.dataDevice != DataDevice::CUDA || !input.cudaData || input.dims.empty() ||
        input.dims.back() <= 0 || input.dims.back() % 2 || input.dataType != DataType::BFLOAT16 ||
        !std::isfinite(limit) || limit < 0 || input.Count(0) > INT_MAX) return false;
    auto dims = input.dims;
    dims.back() /= 2;
    output.dataType = input.dataType;
    output.UpdateUnitSize();
    output.Resize(dims);
    output.ToDevice(DataDevice::CUDA, input.dataDeviceIds, false);
    output.Allocate(false);
    const int count = input.Count(0) / 2;
    if (count) Q4Glm5NextClampedSiluKernel<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16*)input.cudaData, (__nv_bfloat16*)output.cudaData, count, dims.back(), limit);
    Q4Check(cudaPeekAtLastError() == cudaSuccess, "GLM clamped SiLU launch failed.");
    return true;
}

bool Q4CudaClamp(q4core::Data &input, bool hasMin, float minValue, bool hasMax, float maxValue) {
    if (!hasMin && !hasMax) {
        return true;
    }
    if (input.dataDevice != q4core::DataDevice::CUDA || input.cudaData == nullptr) {
        return false;
    }
    int len = input.Count(0);
    if (len <= 0) {
        return true;
    }
    int threadPerBlock = std::min(1024, len);
    int blocks = (len - 1) / threadPerBlock + 1;
    if (input.dataType == q4core::DataType::FLOAT32) {
        Q4ClampKernel <<< blocks, threadPerBlock >>> (
            (float*)input.cudaData, len, hasMin, minValue, hasMax, maxValue);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Q4ClampKernel <<< blocks, threadPerBlock >>> (
            (half*)input.cudaData, len, hasMin, minValue, hasMax, maxValue);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Q4ClampKernel <<< blocks, threadPerBlock >>> (
            (__nv_bfloat16*)input.cudaData, len, hasMin, minValue, hasMax, maxValue);
    } else {
        return false;
    }
    DeviceSync();
    return true;
}

template<typename T>
__global__ void TransferAttnKernelFused(T *data, int n, int m, int outer) {
    extern __shared__ float shared[];

    int o = blockIdx.x;
    if (o >= outer) return;

    T *batchData = data + (size_t)o * n * m;
    float *matrix = shared;
    float *row = shared + n * m;

    for (int idx = threadIdx.x; idx < n * m; idx += blockDim.x) {
        matrix[idx] = Q4CudaValueToFloat(batchData[idx]);
    }
    __syncthreads();

    for (int i = 1; i < n; i++) {
        for (int j = threadIdx.x; j < i; j += blockDim.x) {
            row[j] = matrix[i * m + j];
        }
        __syncthreads();

        for (int j = threadIdx.x; j < i; j += blockDim.x) {
            float sum = row[j];
            for (int k = 0; k < i; k++) {
                sum += row[k] * matrix[k * m + j];
            }
            matrix[i * m + j] = sum;
        }
        __syncthreads();
    }

    for (int idx = threadIdx.x; idx < n * m; idx += blockDim.x) {
        int i = idx / m;
        int j = idx % m;
        float value = matrix[idx] + (i == j ? 1.0f : 0.0f);
        batchData[idx] = Q4CudaFloatToValue<T>(value);
    }
}

template<typename T>
__global__ void TransferAttnKernelRow(T *data, int n, int m, int outer, int row_idx) {
    extern __shared__ float shared[];

    int o = blockIdx.z;
    if (o >= outer) return;

    int tid = threadIdx.x;
    int j = tid + blockIdx.x * blockDim.x;

    T *batchData = data + (size_t)o * n * m;
    float *row_i = shared;

    for (int idx = tid; idx < row_idx; idx += blockDim.x) {
        row_i[idx] = Q4CudaValueToFloat(batchData[row_idx * m + idx]);
    }
    __syncthreads();

    if (j < row_idx) {
        float sum = row_i[j];
        for (int k = 0; k < row_idx; k++) {
            sum += row_i[k] * Q4CudaValueToFloat(batchData[k * m + j]);
        }
        batchData[row_idx * m + j] = Q4CudaFloatToValue<T>(sum);
    }
}

// CUDA kernel for adding identity matrix
template<typename T>
__global__ void AddIdentityKernel(T *data, int n, int m, int outer) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outer * n;
    
    if (idx < total) {
        int o = idx / n;
        int i = idx % n;
        int offset = o * n * m + i * m + i;
        float cur = Q4CudaValueToFloat(data[offset]);
        data[offset] = Q4CudaFloatToValue<T>(cur + 1.0f);
    }
}

bool Q4CudaTransferAttn(q4core::Data &input) {
    void *inputData = Q4CudaPrepareInput(input);

    int dimsLen = input.dims.size();
    int n = input.dims[dimsLen - 2];
    int m = input.dims[dimsLen - 1]; 
    int outer = input.Count(0) / input.Count(dimsLen - 2);

    bool useFusedTransferAttn = (n == m && n <= 64 && m <= 64) &&
                                q4core::GetBackendOptions().useFusedTransferAttn;

    if (useFusedTransferAttn) {
        int threadsPerBlock = 64;
        int sharedMemSize = (n * m + n) * sizeof(float);
        if (input.dataType == q4core::DataType::FLOAT32) {
            TransferAttnKernelFused<<<outer, threadsPerBlock, sharedMemSize>>>(
                (float*)inputData, n, m, outer);
        } else if (input.dataType == q4core::DataType::FLOAT16) {
            TransferAttnKernelFused<<<outer, threadsPerBlock, sharedMemSize>>>(
                (half*)inputData, n, m, outer);
        } else if (input.dataType == q4core::DataType::BFLOAT16) {
            TransferAttnKernelFused<<<outer, threadsPerBlock, sharedMemSize>>>(
                (__nv_bfloat16*)inputData, n, m, outer);
        }
    } else {
        for (int i = 1; i < n; i++) {
            int elementsToProcess = i;
            int threadsPerBlock = min(256, elementsToProcess);
            int blocksPerGrid = (elementsToProcess + threadsPerBlock - 1) / threadsPerBlock;

            dim3 blocks(blocksPerGrid, 1, outer);
            dim3 threads(threadsPerBlock, 1, 1);
            int sharedMemSize = elementsToProcess * sizeof(float);

            if (input.dataType == q4core::DataType::FLOAT32) {
                TransferAttnKernelRow<<<blocks, threads, sharedMemSize>>>(
                    (float*)inputData, n, m, outer, i);
            } else if (input.dataType == q4core::DataType::FLOAT16) {
                TransferAttnKernelRow<<<blocks, threads, sharedMemSize>>>(
                    (half*)inputData, n, m, outer, i);
            } else if (input.dataType == q4core::DataType::BFLOAT16) {
                TransferAttnKernelRow<<<blocks, threads, sharedMemSize>>>(
                    (__nv_bfloat16*)inputData, n, m, outer, i);
            }
            cudaDeviceSynchronize();
        }

        int totalDiag = outer * n;
        int threadsPerBlock = 256;
        int blocksPerGrid = (totalDiag + threadsPerBlock - 1) / threadsPerBlock;
        if (input.dataType == q4core::DataType::FLOAT32) {
            AddIdentityKernel<<<blocksPerGrid, threadsPerBlock>>>((float*)inputData, n, m, outer);
        } else if (input.dataType == q4core::DataType::FLOAT16) {
            AddIdentityKernel<<<blocksPerGrid, threadsPerBlock>>>((half*)inputData, n, m, outer);
        } else if (input.dataType == q4core::DataType::BFLOAT16) {
            AddIdentityKernel<<<blocksPerGrid, threadsPerBlock>>>((__nv_bfloat16*)inputData, n, m, outer);
        }
    }

    DeviceSync();
    Q4CudaFinishOutput(input, inputData);
    return true;
}

// CUDA核函数模板，支持float / half / bfloat16
template<typename T>
__global__ void CumSumLastDimKernel(T* data, int dim, int outer) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < outer) {
        T* row = data + tid * dim;
        
        // 对每一行进行累积和
        for (int j = 1; j < dim; j++) {
            float sum = Q4CudaValueToFloat(row[j]) + Q4CudaValueToFloat(row[j - 1]);
            row[j] = Q4CudaFloatToValue<T>(sum);
        }
    }
}

bool Q4CudaCumSumLastDim(q4core::Data &input) {
    void *inputData = Q4CudaPrepareInput(input);
    
    int dim = input.dims.back();
    int outer = input.Count(0) / dim;
    
    // 配置CUDA执行参数
    int threadsPerBlock = 256;
    int blocksPerGrid = (outer + threadsPerBlock - 1) / threadsPerBlock;
    
    // 根据数据类型调用相应的核函数
    if (input.dataType == q4core::DataType::FLOAT32) {
        CumSumLastDimKernel<<<blocksPerGrid, threadsPerBlock>>>(
            (float*)inputData, dim, outer);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        CumSumLastDimKernel<<<blocksPerGrid, threadsPerBlock>>>(
            (half*)inputData, dim, outer);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        CumSumLastDimKernel<<<blocksPerGrid, threadsPerBlock>>>(
            (__nv_bfloat16*)inputData, dim, outer);
    }

    DeviceSync();
    Q4CudaFinishOutput(input, inputData);
    
    return true; // 添加返回值
}

template<typename T>
__global__ void ApplyChunkDecayByLastLogGKernel(T *input, const T *g, int dim, int channels, int outer) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outer * dim * channels;

    if (idx < total) {
        int tokenIdx = (idx / channels) % dim;
        int outerIdx = idx / (dim * channels);
        float last = Q4CudaValueToFloat(g[outerIdx * dim + dim - 1]);
        float cur = Q4CudaValueToFloat(g[outerIdx * dim + tokenIdx]);
        float scale = expf(last - cur);
        float value = Q4CudaValueToFloat(input[idx]) * scale;
        input[idx] = Q4CudaFloatToValue<T>(value);
    }
}

bool Q4CudaApplyChunkDecayByLastLogG(q4core::Data &input, const q4core::Data &g) {
    void *inputData = Q4CudaPrepareInput(input);
    void *gData = Q4CudaPrepareInput(g);

    int dim = input.dims[input.dims.size() - 2];
    int channels = input.dims.back();
    int outer = g.Count(0) / dim;
    int total = outer * dim * channels;
    int blockSize = 256;
    int gridSize = (total + blockSize - 1) / blockSize;

    if (input.dataType == q4core::DataType::FLOAT32) {
        ApplyChunkDecayByLastLogGKernel<float><<<gridSize, blockSize>>>(
            (float*)inputData, (float*)gData, dim, channels, outer);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        ApplyChunkDecayByLastLogGKernel<half><<<gridSize, blockSize>>>(
            (half*)inputData, (half*)gData, dim, channels, outer);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        ApplyChunkDecayByLastLogGKernel<__nv_bfloat16><<<gridSize, blockSize>>>(
            (__nv_bfloat16*)inputData, (__nv_bfloat16*)gData, dim, channels, outer);
    }

    DeviceSync();
    Q4CudaFinishInput(g, gData);
    Q4CudaFinishOutput(input, inputData);
    return true;
}

// CUDA核函数模板，支持float和half
template<typename T>
__global__ void CausalMaskKernel(T *data, int n, int m, int outer, int base, T maskValue) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outer * n * m;
    
    if (idx < total) {
        int o = idx / (n * m);
        int remainder = idx % (n * m);
        int i = remainder / m;
        int j = remainder % m;
        
        if (j >= i + base) {
            data[idx] = maskValue;
        }
    }
}

bool Q4CudaCausalMask(q4core::Data &input, int base, float maskValue) {
    void *inputData = Q4CudaPrepareInput(input);
    int dimsLen = input.dims.size();
    int n = input.dims[dimsLen - 2], m = input.dims[dimsLen - 1], outer = input.Count(0) / input.Count(dimsLen - 2);
    
    int total = outer * n * m;
    int blockSize = 256;
    int gridSize = (total + blockSize - 1) / blockSize;
    
    // 根据数据类型调用相应的核函数
    if (input.dataType == q4core::DataType::FLOAT32) {
        float *floatData = (float *)inputData;
        CausalMaskKernel<float><<<gridSize, blockSize>>>(floatData, n, m, outer, base, maskValue);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        __half *halfData = (__half *)inputData;
        __half halfMaskValue = __float2half(maskValue);
        CausalMaskKernel<__half><<<gridSize, blockSize>>>(halfData, n, m, outer, base, halfMaskValue);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        __nv_bfloat16 *bf16Data = (__nv_bfloat16 *)inputData;
        __nv_bfloat16 bf16MaskValue = __float2bfloat16_rn(maskValue);
        CausalMaskKernel<__nv_bfloat16><<<gridSize, blockSize>>>(bf16Data, n, m, outer, base, bf16MaskValue);
    }
    
    // 等待核函数执行完成
    DeviceSync();
    
    Q4CudaFinishOutput(input, inputData);
    return true;
}

// CUDA核函数定义
template<typename T>
__global__ void MakeDecayMaskKernel(const T* input, T* output, int dim, int outer) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = outer * dim * dim;
    
    if (idx < total_elements) {
        int o = idx / (dim * dim);
        int remainder = idx % (dim * dim);
        int i = remainder / dim;
        int j = remainder % dim;
        
        if (j <= i) {
            float val_i = Q4CudaValueToFloat(input[o * dim + i]);
            float val_j = Q4CudaValueToFloat(input[o * dim + j]);
            output[idx] = Q4CudaFloatToValue<T>(expf(val_i - val_j));
        } else {
            output[idx] = Q4CudaFloatToValue<T>(0.0f);
        }
    }
}

bool Q4CudaMakeDecayMask(q4core::Data &input, q4core::Data &output) {
    void *inputData = Q4CudaPrepareInput(input);
    void *outputData = Q4CudaPrepareInput(output);

    int dim = input.dims.back();
    int outer = input.Count(0) / dim;
    int total_elements = outer * dim * dim;
    
    // 配置CUDA执行参数
    int blockSize = 256;
    int gridSize = (total_elements + blockSize - 1) / blockSize;
    
    // 根据数据类型调用相应的核函数
    if (input.dataType == q4core::DataType::FLOAT32) {
        MakeDecayMaskKernel<float><<<gridSize, blockSize>>>(
            (float*)inputData, (float*)outputData, dim, outer);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        MakeDecayMaskKernel<half><<<gridSize, blockSize>>>(
            (half*)inputData, (half*)outputData, dim, outer);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        MakeDecayMaskKernel<__nv_bfloat16><<<gridSize, blockSize>>>(
            (__nv_bfloat16*)inputData, (__nv_bfloat16*)outputData, dim, outer);
    }

    // 等待核函数执行完成
    DeviceSync();
    
    Q4CudaFinishInput(input, inputData);
    Q4CudaFinishOutput(output, outputData);
    
    return true;
}

template<typename T>
__global__ void CumSumLastDimMakeDecayMaskKernel(
        T *input, T *output, int dim, int outer) {
    int o = blockIdx.x;
    if (o >= outer) {
        return;
    }
    T *row = input + (size_t)o * dim;
    if (threadIdx.x == 0) {
        for (int j = 1; j < dim; j++) {
            float sum = Q4CudaValueToFloat(row[j]) +
                        Q4CudaValueToFloat(row[j - 1]);
            row[j] = Q4CudaFloatToValue<T>(sum);
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < dim * dim; idx += blockDim.x) {
        int i = idx / dim;
        int j = idx % dim;
        T *out = output + (size_t)o * dim * dim;
        if (j <= i) {
            float valI = Q4CudaValueToFloat(row[i]);
            float valJ = Q4CudaValueToFloat(row[j]);
            out[idx] = Q4CudaFloatToValue<T>(expf(valI - valJ));
        } else {
            out[idx] = Q4CudaFloatToValue<T>(0.0f);
        }
    }
}

template<typename T>
__global__ void CumSumDecayMaskNegMulCausalKernel(
        T *input, const T *matrix, T *decayMask, T *output,
        int dim, int outer) {
    int o = blockIdx.x;
    if (o >= outer) {
        return;
    }
    T *row = input + (size_t)o * dim;
    if (threadIdx.x == 0) {
        for (int j = 1; j < dim; j++) {
            float sum = Q4CudaValueToFloat(row[j]) +
                        Q4CudaValueToFloat(row[j - 1]);
            row[j] = Q4CudaFloatToValue<T>(sum);
        }
    }
    __syncthreads();

    const T *matrixRow = matrix + (size_t)o * dim * dim;
    T *decayRow = decayMask + (size_t)o * dim * dim;
    T *outputRow = output + (size_t)o * dim * dim;
    for (int idx = threadIdx.x; idx < dim * dim; idx += blockDim.x) {
        int i = idx / dim;
        int j = idx % dim;
        if (j <= i) {
            float valI = Q4CudaValueToFloat(row[i]);
            float valJ = Q4CudaValueToFloat(row[j]);
            T decay = Q4CudaFloatToValue<T>(expf(valI - valJ));
            decayRow[idx] = decay;
            if (j < i) {
                outputRow[idx] = Q4MulToCausalMaskValue(
                    matrixRow[idx], decay, -1.0f);
            } else {
                outputRow[idx] = Q4CudaFloatToValue<T>(0.0f);
            }
        } else {
            decayRow[idx] = Q4CudaFloatToValue<T>(0.0f);
            outputRow[idx] = Q4CudaFloatToValue<T>(0.0f);
        }
    }
}

bool Q4CudaCumSumLastDimMakeDecayMask(
        q4core::Data &input, q4core::Data &output) {
    if (input.dataType != output.dataType ||
        (input.dataType != q4core::DataType::FLOAT32 &&
         input.dataType != q4core::DataType::FLOAT16 &&
         input.dataType != q4core::DataType::BFLOAT16) ||
        input.dims.empty() || input.dims.back() <= 0 ||
        input.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        input.cudaData == nullptr || output.cudaData == nullptr) {
        return false;
    }
    std::vector<int> expectedOutputDims = input.dims;
    expectedOutputDims.push_back(input.dims.back());
    if (output.dims != expectedOutputDims) {
        return false;
    }

    void *inputData = Q4CudaPrepareInput(input);
    void *outputData = Q4CudaPrepareInput(output);
    int dim = input.dims.back();
    int outer = input.Count(0) / dim;
    if (outer <= 0) {
        Q4CudaFinishOutput(input, inputData);
        Q4CudaFinishOutput(output, outputData);
        return true;
    }

    int blockSize = 256;
    if (input.dataType == q4core::DataType::FLOAT32) {
        CumSumLastDimMakeDecayMaskKernel<float>
            <<<outer, blockSize>>>(
                (float*)inputData, (float*)outputData, dim, outer);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        CumSumLastDimMakeDecayMaskKernel<half>
            <<<outer, blockSize>>>(
                (half*)inputData, (half*)outputData, dim, outer);
    } else {
        CumSumLastDimMakeDecayMaskKernel<__nv_bfloat16>
            <<<outer, blockSize>>>(
                (__nv_bfloat16*)inputData,
                (__nv_bfloat16*)outputData, dim, outer);
    }

    DeviceSync();
    Q4CudaFinishOutput(input, inputData);
    Q4CudaFinishOutput(output, outputData);
    return true;
}

bool Q4CudaCumSumDecayMaskNegMulCausal(
        q4core::Data &input, const q4core::Data &matrix,
        q4core::Data &decayMask, q4core::Data &output) {
    if (input.dataType != matrix.dataType ||
        input.dataType != decayMask.dataType ||
        input.dataType != output.dataType ||
        (input.dataType != q4core::DataType::FLOAT32 &&
         input.dataType != q4core::DataType::FLOAT16 &&
         input.dataType != q4core::DataType::BFLOAT16) ||
        input.dims.empty() || input.dims.back() <= 0 ||
        input.dataDevice != q4core::DataDevice::CUDA ||
        matrix.dataDevice != q4core::DataDevice::CUDA ||
        decayMask.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        input.cudaData == nullptr || matrix.cudaData == nullptr ||
        decayMask.cudaData == nullptr || output.cudaData == nullptr) {
        return false;
    }
    std::vector<int> expectedMatrixDims = input.dims;
    expectedMatrixDims.push_back(input.dims.back());
    if (matrix.dims != expectedMatrixDims ||
        decayMask.dims != expectedMatrixDims ||
        output.dims != expectedMatrixDims) {
        return false;
    }

    void *inputData = Q4CudaPrepareInput(input);
    void *matrixData = Q4CudaPrepareInput(matrix);
    void *decayData = Q4CudaPrepareOutput(decayMask);
    void *outputData = Q4CudaPrepareOutput(output);
    int dim = input.dims.back();
    int outer = input.Count(0) / dim;
    if (outer <= 0) {
        Q4CudaFinishOutput(input, inputData);
        Q4CudaFinishInput(matrix, matrixData);
        Q4CudaFinishOutput(decayMask, decayData);
        Q4CudaFinishOutput(output, outputData);
        return true;
    }

    int blockSize = 256;
    if (input.dataType == q4core::DataType::FLOAT32) {
        CumSumDecayMaskNegMulCausalKernel<float>
            <<<outer, blockSize>>>(
                (float*)inputData, (const float*)matrixData,
                (float*)decayData, (float*)outputData, dim, outer);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        CumSumDecayMaskNegMulCausalKernel<half>
            <<<outer, blockSize>>>(
                (half*)inputData, (const half*)matrixData,
                (half*)decayData, (half*)outputData, dim, outer);
    } else {
        CumSumDecayMaskNegMulCausalKernel<__nv_bfloat16>
            <<<outer, blockSize>>>(
                (__nv_bfloat16*)inputData,
                (const __nv_bfloat16*)matrixData,
                (__nv_bfloat16*)decayData,
                (__nv_bfloat16*)outputData, dim, outer);
    }

    DeviceSync();
    Q4CudaFinishOutput(input, inputData);
    Q4CudaFinishInput(matrix, matrixData);
    Q4CudaFinishOutput(decayMask, decayData);
    Q4CudaFinishOutput(output, outputData);
    return true;
}

#ifndef USE_ROCM
// The existing generic kernels remain the fallback for all other shapes,
// explicit thread-count overrides, alignments, and opt-out configurations.
template <class T, bool ReleaseDependent = false>
static bool TryLaunchQ4RMSNormDecode(const T *input, const float *weight, T *output,
                                        int outer, int channels, float eps) {
    using namespace q4core::normdecode;
    if (outer < 1 || channels < 4096 || channels % 2 ||
        reinterpret_cast<uintptr_t>(input) % alignof(uint32_t) ||
        reinterpret_cast<uintptr_t>(output) % alignof(uint32_t) ||
        reinterpret_cast<uintptr_t>(weight) % alignof(float2)) {
        return false;
    }
    const char *flag = ::q4core::Environment("FASTQ4_CUDA_RMSNORM_DECODE");
    if (flag != nullptr && flag[0] != '\0' &&
        !Q4CudaEnvFlagEnabled("FASTQ4_CUDA_RMSNORM_DECODE")) {
        return false;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local std::map<int, int> smCounts;
    auto it = smCounts.find(device);
    if (it == smCounts.end()) {
        cudaFuncAttributes attr{};
        int sms = 0;
        if (cudaFuncGetAttributes(&attr, Kernel<T, true, 0>) != cudaSuccess ||
            attr.maxThreadsPerBlock < Threads ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
            cudaGetLastError();
            sms = 0;
        }
        it = smCounts.emplace(device, sms).first;
    }
    // Split disjoint rows only while their tiles fit in one wave. Once the
    // rows themselves fill the device a single reduction per row is cheaper.
    const int tiles = 1 + (channels - 1) / Threads;
    const uintptr_t x = reinterpret_cast<uintptr_t>(input), y = reinterpret_cast<uintptr_t>(output);
    if (outer <= it->second / tiles && (x < y ? y - x : x - y) >= size_t(outer) * channels * sizeof(T)) {
        const dim3 grid(outer, tiles);
        if (channels == 5120)
            Kernel<T, true, 5120, UnrolledPairs, ReleaseDependent><<<grid, Threads>>>(input, weight, output, eps);
        else if (channels / 2 <= VirtualThreads * UnrolledPairs)
            Kernel<T, true, 0, UnrolledPairs, ReleaseDependent><<<grid, Threads>>>(input, weight, output, eps, channels);
        else
            Kernel<T, true, 0, 0, ReleaseDependent><<<grid, Threads>>>(input, weight, output, eps, channels);
        return true;
    }
    if constexpr (ReleaseDependent) return false;
    if (!std::is_same_v<T, half> || channels != 5120 || it->second == 0) return false;
    // The register-cached row avoids reloading the row and the second barrier of
    // the 1024-thread kernel during small SM120 verification batches.
    if (outer > 8 && (outer > it->second / 2 || Q4CudaRuntimeArch() != 120)) return false;
    Kernel<T><<<outer, Threads>>>(input, weight, output, eps);
    return true;
}
bool q4core::normdecode::TryReleaseHalf(const half *input, const float *weight, half *output,
                                        int rows, int channels, float eps) {
    return TryLaunchQ4RMSNormDecode<half, true>(input, weight, output, rows, channels, eps);
}
#endif

static bool LaunchQ4RMSNormFloat16(
        const half *input, const float *weight, half *output,
        int outer, int channels, float eps, int threadCount) {
#ifndef USE_ROCM
    if (threadCount == 0 && ((channels & 1) || ((uintptr_t)input | (uintptr_t)output) % 4)) {
        q4core::cuda_norm::RMSNorm<half><<<outer, 256>>>(input, weight, output, channels, eps);
        return true;
    }
#endif

    if (channels == 128 && threadCount == 32) {
        Q4RMSNormHalf128ExactKernel<<<outer, 32>>>(
            input, weight, output, eps);
        return true;
    }
    if (threadCount != 0) {
        return false;
    }
#ifndef USE_ROCM
    if (TryLaunchQ4RMSNormDecode(input, weight, output, outer, channels, eps)) {
        return true;
    }
#endif
    if (channels < 512) {
        Q4RMSNormKernelInner1<64><<<outer, 64>>>(
            (half*)input, (float*)weight, output, outer, channels, eps);
        return true;
    } else if (channels < 4096) {
        Q4RMSNormKernelInner1<512><<<outer, 512>>>(
            (half*)input, (float*)weight, output, outer, channels, eps);
        return true;
    }

    // A 4096-wide decode row maps exactly one aligned 16-byte vector to each
    // of 512 threads. Other shapes retain the generic launch.
    if (channels == 4096 &&
        ((uintptr_t)input % alignof(uint4)) == 0 &&
        ((uintptr_t)output % alignof(uint4)) == 0 &&
        ((uintptr_t)weight % alignof(float4)) == 0) {
        Q4RMSNormHalf4096Kernel<<<outer, 512>>>(
            input, weight, output, eps);
        return true;
    }
    const char *virtualThreadsEnv = ::q4core::Environment(
        "FASTQ4_CUDA_RMSNORM_VIRTUAL_1024");
    bool useVirtualThreads =
        virtualThreadsEnv == nullptr || virtualThreadsEnv[0] == '\0' ||
        Q4CudaEnvFlagEnabled(
            "FASTQ4_CUDA_RMSNORM_VIRTUAL_1024");
    if (useVirtualThreads && channels == 5120 && outer >= 64) {
        Q4RMSNormHalfVirtual1024Kernel<<<outer, 512>>>(
            (half*)input, (float*)weight, output, channels, eps);
        return true;
    }
    Q4RMSNormKernelInner1<1024><<<outer, 1024>>>(
        (half*)input, (float*)weight, output, outer, channels, eps);
    return true;
}

static bool LaunchQ4RMSNormBFloat16(
        __nv_bfloat16 *input, float *weight, __nv_bfloat16 *output,
        int outer, int channels, float eps, int threadCount) {
#ifndef USE_ROCM
    if (threadCount == 0 && ((channels & 1) || ((uintptr_t)input | (uintptr_t)output) % 4)) {
        q4core::cuda_norm::RMSNorm<__nv_bfloat16><<<outer, 256>>>(input, weight, output, channels, eps);
        return true;
    }
    if (channels == 3072 && threadCount == 256) {
        Q4RMSNormBFloat16Hidden3072ExactKernel<<<outer, 256>>>(
            input, weight, output, eps);
        return true;
    }
#endif
    if (threadCount != 0) {
        return false;
    }
#ifndef USE_ROCM
    if (TryLaunchQ4RMSNormDecode(input, weight, output, outer, channels, eps)) {
        return true;
    }
    if (channels == 5120 && outer > 0 &&
        (outer <= 8 || (outer <= 128 && Q4CudaRuntimeArch() == 90))) {
        Q4RMSNormBFloat16Decode5120Kernel<512><<<outer, 512>>>(input, weight, output, eps);
        return true;
    }
#endif
    if (channels < 512) {
        Q4RMSNormKernelInner1<64><<<outer, 64>>>(
            input, weight, output, outer, channels, eps);
    } else if (channels < 4096) {
        Q4RMSNormKernelInner1<512><<<outer, 512>>>(
            input, weight, output, outer, channels, eps);
    } else {
        Q4RMSNormKernelInner1<1024><<<outer, 1024>>>(
            input, weight, output, outer, channels, eps);
    }
    return true;
}

bool Q4CudaRMSNormFloat16WithThreadCount(
        const q4core::Data &input, q4core::Data &weight,
        q4core::Data &output, float eps, int threadCount) {
    if (input.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA ||
        input.dataType != q4core::DataType::FLOAT16 ||
        output.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        input.dims.empty() || input.dims != output.dims ||
        input.strides.empty() || output.strides.empty() ||
        input.strides.back() != 1 || output.strides.back() != 1 ||
        weight.dims.size() != 1 || weight.dims[0] != input.dims.back() ||
        input.cudaData == nullptr || output.cudaData == nullptr ||
        weight.cudaData == nullptr) {
        return false;
    }
    int axis = (int)input.dims.size() - 1;
    int outer = input.Count(0) / input.Count(axis);
    int channels = input.dims[axis];
    return LaunchQ4RMSNormFloat16(
        (const half*)input.cudaData, (const float*)weight.cudaData,
        (half*)output.cudaData, outer, channels, eps, threadCount);
}

bool Q4CudaRMSNormBFloat16WithThreadCount(
        const q4core::Data &input, q4core::Data &weight,
        q4core::Data &output, float eps, int threadCount) {
    if (input.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA ||
        input.dataType != q4core::DataType::BFLOAT16 ||
        output.dataType != q4core::DataType::BFLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        input.dims.empty() || input.dims != output.dims ||
        input.strides.empty() || output.strides.empty() ||
        input.strides.back() != 1 || output.strides.back() != 1 ||
        weight.dims.size() != 1 || weight.dims[0] != input.dims.back() ||
        input.cudaData == nullptr || output.cudaData == nullptr ||
        weight.cudaData == nullptr) {
        return false;
    }
    int axis = (int)input.dims.size() - 1;
    int outer = input.Count(0) / input.Count(axis);
    int channels = input.dims[axis];
    return LaunchQ4RMSNormBFloat16(
        (__nv_bfloat16*)input.cudaData, (float*)weight.cudaData,
        (__nv_bfloat16*)output.cudaData, outer, channels, eps, threadCount);
}

bool Q4CudaRMSNorm(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, float eps) {
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareInput(output);

    int dimsLen = input.dims.size();
    int axis = dimsLen - 1;
    int outer = input.Count(0) / input.Count(axis);
    int channels = input.dims[axis];

    if (input.dataType == q4core::DataType::FLOAT32) {
#ifndef USE_ROCM
        if (channels % 4 || ((uintptr_t)cudaInput | (uintptr_t)cudaOutput | (uintptr_t)weight.cudaData) % 16) {
            q4core::cuda_norm::RMSNorm<float><<<outer, 256>>>(
                cudaInput, (const float*)weight.cudaData, cudaOutput, channels, eps);
        } else
#endif
        if (channels < 64) {
            Q4RMSNormKernelInner1<1> <<< outer, 1 >>>(cudaInput, (float *) weight.cudaData, cudaOutput, outer,
                                                           channels, eps);
        } else if (channels < 512) {
            Q4RMSNormKernelInner1<64> <<< outer, 64 >>>(cudaInput, (float *) weight.cudaData, cudaOutput, outer,
                                                             channels, eps);
        } else if (channels < 4096) {
            Q4RMSNormKernelInner1<512> <<< outer, 512 >>>(cudaInput, (float *) weight.cudaData, cudaOutput, outer,
                                                               channels, eps);
        } else {
            Q4RMSNormKernelInner1<1024> <<< outer, 1024 >>>(cudaInput, (float *) weight.cudaData, cudaOutput, outer,
                                                                 channels, eps);
        }
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        LaunchQ4RMSNormFloat16(
            (half*)cudaInput, (float*)weight.cudaData, (half*)cudaOutput,
            outer, channels, eps, channels == 128 ? 32 : 0);
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        int threadCount = 0;
#ifndef USE_ROCM
        threadCount = channels == 3072 ? 256 : 0;
#endif
        LaunchQ4RMSNormBFloat16(
            (__nv_bfloat16*)cudaInput, (float*)weight.cudaData,
            (__nv_bfloat16*)cudaOutput, outer, channels, eps, threadCount);
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaRMSNormCombinedQKFloat16(
        const q4core::Data &qkvInput, const q4core::Data &weight,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float eps,
        q4core::Data &q, q4core::Data &k) {
    auto isDense = [](const q4core::Data &data) {
        if (data.dims.empty() ||
            data.strides.size() != data.dims.size()) {
            return false;
        }
        uint64_t expected = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; i--) {
            if (data.strides[i] != expected) {
                return false;
            }
            expected *= (uint64_t)data.dims[i];
        }
        return true;
    };
    if (batch <= 0 || seqLen <= 0 ||
        keyHeads <= 0 || valueHeads < keyHeads ||
        kDim != 128 || vDim != 128 ||
        !std::isfinite(eps) || eps < 0.0f ||
        qkvInput.dataDevice != q4core::DataDevice::CUDA ||
        qkvInput.dataType != q4core::DataType::FLOAT16 ||
        qkvInput.cudaData == nullptr || !isDense(qkvInput) ||
        qkvInput.Count(0) !=
            (uint64_t)batch * seqLen *
            (keyHeads * kDim * 2 + valueHeads * vDim) ||
        weight.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        weight.cudaData == nullptr || !isDense(weight) ||
        weight.Count(0) != (uint64_t)kDim) {
        return false;
    }

    auto prepareOutput = [&](q4core::Data &output) {
        output.dataType = q4core::DataType::FLOAT16;
        output.dataDevice = qkvInput.dataDevice;
        output.dataDeviceIds = qkvInput.dataDeviceIds;
        output.Resize({batch, seqLen, keyHeads, kDim});
        output.Allocate(false);
        return output.cudaData != nullptr;
    };
    if (!prepareOutput(q) || !prepareOutput(k)) {
        return false;
    }

    int rows = batch * seqLen;
    Q4RMSNormCombinedQKHalf128ExactKernel<<<rows * keyHeads, 32>>>(
        (const half *)qkvInput.cudaData,
        (const float *)weight.cudaData,
        (half *)q.cudaData, (half *)k.cudaData,
        keyHeads, valueHeads, eps);
    checkCudaErrors(
        "Error: CUDA error in Q4CudaRMSNormCombinedQKFloat16.",
        cudaGetLastError());
    return true;
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RMSNormSiluMulHalfKernel(const half *input, const float *weight,
                                                const half *gateInput, half *output,
                                                int channels, float eps) {
    int o = blockIdx.x;
    input = input + o * channels;
    gateInput = gateInput + o * channels;
    output = output + o * channels;

    constexpr int WARP_SIZE = 32;
    constexpr int NUM_WARPS = THREAD_PER_BLOCK / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS];
    __shared__ float scale;

    unsigned int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    int half2_channels = channels / 2;
    const half2 *input_h2 = reinterpret_cast<const half2 *>(input);
    float sum2 = 0.0f;
    for (int i = tid; i < half2_channels; i += THREAD_PER_BLOCK) {
        half2 v = input_h2[i];
        float2 fv = __half22float2(v);
        sum2 += fv.x * fv.x + fv.y * fv.y;
    }
    if ((channels & 1) && tid == 0) {
        float x = __half2float(input[channels - 1]);
        sum2 += x * x;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    if (lane_id == 0) {
        warp_sums[warp_id] = sum2;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            scale = rsqrtf(val / channels + eps);
        }
    }
    __syncthreads();

    float s = scale;
    half2 *output_h2 = reinterpret_cast<half2 *>(output);
    const half2 *gate_h2 = reinterpret_cast<const half2 *>(gateInput);
    for (int i = tid; i < half2_channels; i += THREAD_PER_BLOCK) {
        half2 v = input_h2[i];
        float2 fv = __half22float2(v);

        half2 gateVec = gate_h2[i];
        half gate0In = __low2half(gateVec);
        half gate1In = __high2half(gateVec);

#ifdef CUDA_NO_TENSOR_CORE
        float gate0Float = __half2float(gate0In);
        float gate1Float = __half2float(gate1In);
        half gate0 = __float2half(gate0Float / (1.0f + expf(-gate0Float)));
        half gate1 = __float2half(gate1Float / (1.0f + expf(-gate1Float)));
#else
        half gate0 = __hdiv(gate0In, __hadd(__float2half(1.0f), hexp(-gate0In)));
        half gate1 = __hdiv(gate1In, __hadd(__float2half(1.0f), hexp(-gate1In)));
#endif

        half rms0 = __float2half_rn(fv.x * s * __ldg(&weight[i * 2]));
        half rms1 = __float2half_rn(fv.y * s * __ldg(&weight[i * 2 + 1]));

#ifdef CUDA_NO_TENSOR_CORE
        half out0 = __float2half(__half2float(rms0) * __half2float(gate0));
        half out1 = __float2half(__half2float(rms1) * __half2float(gate1));
#else
        half out0 = __hmul(rms0, gate0);
        half out1 = __hmul(rms1, gate1);
#endif
        output_h2[i] = __halves2half2(out0, out1);
    }

    if ((channels & 1) && tid == 0) {
        int last = channels - 1;
#ifdef CUDA_NO_TENSOR_CORE
        float gateFloat = __half2float(gateInput[last]);
        half gate = __float2half(gateFloat / (1.0f + expf(-gateFloat)));
        half rms = __float2half(__half2float(input[last]) * s * __ldg(&weight[last]));
        output[last] = __float2half(__half2float(rms) * __half2float(gate));
#else
        half gate = __hdiv(gateInput[last], __hadd(__float2half(1.0f), hexp(-gateInput[last])));
        half rms = __float2half_rn(__half2float(input[last]) * s * __ldg(&weight[last]));
        output[last] = __hmul(rms, gate);
#endif
    }
}

// Apply the same exact two-reduction mapping to the fused recurrent gate path,
// while keeping both input and gate values in registers for in-place safety.
__global__ __launch_bounds__(32) void Q4RMSNormSiluMulHalf128ExactKernel(
        const half *input, const float *weight, const half *gateInput,
        half *output, float eps) {
    constexpr int CHANNELS = 128;
    int row = blockIdx.x;
    int lane = threadIdx.x;
    input += (size_t)row * CHANNELS;
    gateInput += (size_t)row * CHANNELS;
    output += (size_t)row * CHANNELS;
    const half2 *input2 = reinterpret_cast<const half2 *>(input);
    const half2 *gate2 = reinterpret_cast<const half2 *>(gateInput);

    float2 value0 = __half22float2(input2[lane]);
    float2 value1 = __half22float2(input2[lane + 32]);
    float sum0 = value0.x * value0.x + value0.y * value0.y;
    float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    float scale = 0.0f;
    if (lane == 0) {
        scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
    }
    scale = __shfl_sync(0xffffffffu, scale, 0);

    float2 inputValues[2] = {value0, value1};
    half2 gateValues[2] = {gate2[lane], gate2[lane + 32]};
    half2 *output2 = reinterpret_cast<half2 *>(output);
#pragma unroll
    for (int part = 0; part < 2; part++) {
        int index = lane + part * 32;
        float2 value = inputValues[part];
        half gate0In = __low2half(gateValues[part]);
        half gate1In = __high2half(gateValues[part]);
#ifdef CUDA_NO_TENSOR_CORE
        float gate0Float = __half2float(gate0In);
        float gate1Float = __half2float(gate1In);
        half gate0 = __float2half(gate0Float / (1.0f + expf(-gate0Float)));
        half gate1 = __float2half(gate1Float / (1.0f + expf(-gate1Float)));
#else
        half gate0 = __hdiv(gate0In, __hadd(__float2half(1.0f), hexp(-gate0In)));
        half gate1 = __hdiv(gate1In, __hadd(__float2half(1.0f), hexp(-gate1In)));
#endif
        half rms0 = __float2half_rn(value.x * scale * __ldg(weight + index * 2));
        half rms1 = __float2half_rn(value.y * scale * __ldg(weight + index * 2 + 1));
#ifdef CUDA_NO_TENSOR_CORE
        half out0 = __float2half(__half2float(rms0) * __half2float(gate0));
        half out1 = __float2half(__half2float(rms1) * __half2float(gate1));
#else
        half out0 = __hmul(rms0, gate0);
        half out1 = __hmul(rms1, gate1);
#endif
        output2[index] = __halves2half2(out0, out1);
    }
}

// Keep the exact 128-channel RMSNorm and SiLU arithmetic above, but read the
// gate from one slice of a wider token-major projection.  Each logical input
// row is one value head, while combinedGateInput advances once per token.
__global__ void Q4RMSNormSiluMulHalf128CombinedGateExactKernel(
        const half *input, const float *weight,
        const half *combinedGateInput, half *output,
        int gateStride, int gateOffset, int gateHeads, float eps, int rows) {
    constexpr int CHANNELS = 128;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    int token = row / gateHeads;
    int head = row - token * gateHeads;
    input += (size_t)row * CHANNELS;
    combinedGateInput +=
        (size_t)token * gateStride + gateOffset + head * CHANNELS;
    output += (size_t)row * CHANNELS;
    const half2 *input2 = reinterpret_cast<const half2 *>(input);
    const half2 *gate2 =
        reinterpret_cast<const half2 *>(combinedGateInput);

    float2 value0 = __half22float2(input2[lane]);
    float2 value1 = __half22float2(input2[lane + 32]);
    float sum0 = value0.x * value0.x + value0.y * value0.y;
    float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    float scale = 0.0f;
    if (lane == 0) {
        scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
    }
    scale = __shfl_sync(0xffffffffu, scale, 0);

    float2 inputValues[2] = {value0, value1};
    half2 gateValues[2] = {gate2[lane], gate2[lane + 32]};
    half2 *output2 = reinterpret_cast<half2 *>(output);
#pragma unroll
    for (int part = 0; part < 2; part++) {
        int index = lane + part * 32;
        float2 value = inputValues[part];
        half gate0In = __low2half(gateValues[part]);
        half gate1In = __high2half(gateValues[part]);
#ifdef CUDA_NO_TENSOR_CORE
        float gate0Float = __half2float(gate0In);
        float gate1Float = __half2float(gate1In);
        half gate0 =
            __float2half(gate0Float / (1.0f + expf(-gate0Float)));
        half gate1 =
            __float2half(gate1Float / (1.0f + expf(-gate1Float)));
#else
        half gate0 =
            __hdiv(gate0In, __hadd(__float2half(1.0f), hexp(-gate0In)));
        half gate1 =
            __hdiv(gate1In, __hadd(__float2half(1.0f), hexp(-gate1In)));
#endif
        half rms0 = __float2half_rn(
            value.x * scale * __ldg(weight + index * 2));
        half rms1 = __float2half_rn(
            value.y * scale * __ldg(weight + index * 2 + 1));
#ifdef CUDA_NO_TENSOR_CORE
        half out0 =
            __float2half(__half2float(rms0) * __half2float(gate0));
        half out1 =
            __float2half(__half2float(rms1) * __half2float(gate1));
#else
        half out0 = __hmul(rms0, gate0);
        half out1 = __hmul(rms1, gate1);
#endif
        output2[index] = __halves2half2(out0, out1);
    }
}

// Fuse [batch, heads, paddedSeq, 128] -> [batch, seq, heads, 128]
// with the exact output RMSNorm and z gate.  This avoids the temporary copy
// required by an in-place head/sequence transpose.
template<int Warps>
__global__ __launch_bounds__(32*Warps) void Q4RMSNormSiluMulHalf128HeadMajorCombinedGateExactKernel(
        const half *headMajorInput, const float *weight,
        const half *combinedGateInput, half *output,
        int seqLen, int paddedSeqLen,
        int gateStride, int gateOffset, int gateHeads, float eps,int rows) {
    constexpr int CHANNELS = 128;
    int row = blockIdx.x*Warps+threadIdx.x/32;
    if(row>=rows)return;
    int lane = threadIdx.x&31;
    int token = row / gateHeads;
    int head = row - token * gateHeads;
    int batch = token / seqLen;
    int tokenInBatch = token - batch * seqLen;
    headMajorInput +=
        (((size_t)batch * gateHeads + head) * paddedSeqLen +
         tokenInBatch) * CHANNELS;
    combinedGateInput +=
        (size_t)token * gateStride + gateOffset + head * CHANNELS;
    output += (size_t)row * CHANNELS;
    const half2 *input2 =
        reinterpret_cast<const half2 *>(headMajorInput);
    const half2 *gate2 =
        reinterpret_cast<const half2 *>(combinedGateInput);

    float2 value0 = __half22float2(input2[lane]);
    float2 value1 = __half22float2(input2[lane + 32]);
    float sum0 = value0.x * value0.x + value0.y * value0.y;
    float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    float scale = 0.0f;
    if (lane == 0) {
        scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
    }
    scale = __shfl_sync(0xffffffffu, scale, 0);

    float2 inputValues[2] = {value0, value1};
    half2 gateValues[2] = {gate2[lane], gate2[lane + 32]};
    half2 *output2 = reinterpret_cast<half2 *>(output);
#pragma unroll
    for (int part = 0; part < 2; part++) {
        int index = lane + part * 32;
        float2 value = inputValues[part];
        half gate0In = __low2half(gateValues[part]);
        half gate1In = __high2half(gateValues[part]);
#ifdef CUDA_NO_TENSOR_CORE
        float gate0Float = __half2float(gate0In);
        float gate1Float = __half2float(gate1In);
        half gate0 =
            __float2half(gate0Float / (1.0f + expf(-gate0Float)));
        half gate1 =
            __float2half(gate1Float / (1.0f + expf(-gate1Float)));
#else
        half gate0 =
            __hdiv(gate0In, __hadd(__float2half(1.0f), hexp(-gate0In)));
        half gate1 =
            __hdiv(gate1In, __hadd(__float2half(1.0f), hexp(-gate1In)));
#endif
        half rms0 = __float2half_rn(
            value.x * scale * __ldg(weight + index * 2));
        half rms1 = __float2half_rn(
            value.y * scale * __ldg(weight + index * 2 + 1));
#ifdef CUDA_NO_TENSOR_CORE
        half out0 =
            __float2half(__half2float(rms0) * __half2float(gate0));
        half out1 =
            __float2half(__half2float(rms1) * __half2float(gate1));
#else
        half out0 = __hmul(rms0, gate0);
        half out1 = __hmul(rms1, gate1);
#endif
        output2[index] = __halves2half2(out0, out1);
    }
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// Keep the KV state layout and BF16 rounding points of the unfused path.
// Warps partition K; large batches reuse Q/K normalization across both V tiles.
// Packed pairs improve state bandwidth without changing either reduction tree.
template<bool SLOTS = false, int VEC = 1, bool LOOP = false>
__global__ void Q4GdnNormBaBf16KV128Kernel(
        __nv_bfloat16 *state, const __nv_bfloat16 *q, const __nv_bfloat16 *k,
        const __nv_bfloat16 *v, const __nv_bfloat16 *a, const __nv_bfloat16 *b,
        const float *norm, const float *aLog, const float *dtBias,
        __nv_bfloat16 *output, int group, float eps, float qScale,
        const int *slotIds = nullptr, int keyHeads = 0, int valueHeads = 0, int capacity = 0) {
    constexpr int K_WARPS = 8;
    if constexpr (SLOTS) {
        const int batch = blockIdx.z;
        const int slot = slotIds[batch];
        if (slot < 0 || slot >= capacity) return;
        const size_t convOffset = (size_t)batch * (2 * keyHeads + valueHeads) * 128;
        q += convOffset; k += convOffset; v += convOffset;
        a += (size_t)batch * valueHeads * 2;
        b += (size_t)batch * valueHeads * 2;
        state += (size_t)slot * valueHeads * 128 * 128;
        output += (size_t)batch * valueHeads * 128;
    }
    const int head = blockIdx.x;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int qkBase = (head / group) * 128;
    __shared__ float qn[128], kn[128], sums[4], scales[2], gate[2];
    __shared__ float partial[VEC][K_WARPS][32], delta[VEC][32];
    if (threadIdx.x < 64) {
        const int j = threadIdx.x * 2;
        float q0 = __bfloat162float(q[qkBase+j]);
        float q1 = __bfloat162float(q[qkBase+j+1]);
        float k0 = __bfloat162float(k[qkBase+j]);
        float k1 = __bfloat162float(k[qkBase+j+1]);
        float sq = q0*q0+q1*q1, sk = k0*k0+k1*k1;
#pragma unroll
        for (int offset=16; offset>0; offset>>=1) {
            sq += __shfl_down_sync(0xffffffffu,sq,offset);
            sk += __shfl_down_sync(0xffffffffu,sk,offset);
        }
        if (lane==0) { sums[warp]=sq; sums[warp+2]=sk; }
    }
    if (threadIdx.x==64) {
        float br = __bfloat162float(b[head]);
        float ar = __bfloat162float(a[head]);
        gate[0] = __bfloat162float(__float2bfloat16_rn(1.0f/(1.0f+expf(-br))));
        float g = -expf(aLog[head])*Q4Softplus(ar+dtBias[head]);
        gate[1] = expf(__bfloat162float(__float2bfloat16_rn(g)));
    }
    __syncthreads();
    if (threadIdx.x==0) {
        scales[0]=rsqrtf((sums[0]+sums[1])/128.0f+eps);
        scales[1]=rsqrtf((sums[2]+sums[3])/128.0f+eps);
    }
    __syncthreads();
    if (threadIdx.x<128) {
        const int j=threadIdx.x;
        float qv=__bfloat162float(__float2bfloat16_rn(
            __bfloat162float(q[qkBase+j])*scales[0]*norm[j]));
        qn[j]=__bfloat162float(__float2bfloat16_rn(qv*qScale));
        kn[j]=__bfloat162float(__float2bfloat16_rn(
            __bfloat162float(k[qkBase+j])*scales[1]*norm[j]));
    }
    __syncthreads();
#pragma unroll 1
    for (int tile = 0; tile < (LOOP ? 2 : 1); ++tile) {
        const int column = (LOOP ? tile : blockIdx.y) * 32 * VEC + lane * VEC;
        constexpr int ITEMS=128/K_WARPS;
        using Raw = typename std::conditional<VEC == 1, unsigned short, unsigned int>::type;
        union Packed { Raw raw; __nv_bfloat16 value[VEC]; __nv_bfloat162 pair; };
        float values[ITEMS][VEC], sum[VEC] = {};
#pragma unroll
        for (int item=0;item<ITEMS;++item) {
            int j=warp+item*K_WARPS;
            Packed loaded;
            loaded.raw = *reinterpret_cast<const Raw *>(state+(size_t)head*128*128+j*128+column);
            if constexpr (VEC == 2) {
                const float2 x = __bfloat1622float2(loaded.pair);
                const float2 decayed = __bfloat1622float2(
                    __floats2bfloat162_rn(x.x * gate[1], x.y * gate[1]));
                values[item][0] = decayed.x; values[item][1] = decayed.y;
                sum[0] += decayed.x * kn[j]; sum[1] += decayed.y * kn[j];
            } else {
                values[item][0] = __bfloat162float(__float2bfloat16_rn(
                    __bfloat162float(loaded.value[0]) * gate[1]));
                sum[0] += values[item][0] * kn[j];
            }
        }
#pragma unroll
        for (int c=0;c<VEC;++c) partial[c][warp][lane]=sum[c];
        __syncthreads();
        if (warp==0) {
#pragma unroll
            for (int c=0;c<VEC;++c) {
                float total=0.0f;
#pragma unroll
                for (int i=0;i<K_WARPS;++i) total+=partial[c][i][lane];
                delta[c][lane]=(__bfloat162float(v[head*128+column+c])-total)*gate[0];
            }
        }
        __syncthreads();
#pragma unroll
        for (int c=0;c<VEC;++c) sum[c]=0.0f;
#pragma unroll
        for (int item=0;item<ITEMS;++item) {
            int j=warp+item*K_WARPS;
            Packed updated;
            if constexpr (VEC == 2) {
                updated.pair = __floats2bfloat162_rn(
                    values[item][0] + kn[j] * delta[0][lane],
                    values[item][1] + kn[j] * delta[1][lane]);
                const float2 x = __bfloat1622float2(updated.pair);
                sum[0] += x.x * qn[j]; sum[1] += x.y * qn[j];
            } else {
                updated.value[0] = __float2bfloat16_rn(values[item][0] + kn[j] * delta[0][lane]);
                sum[0] += __bfloat162float(updated.value[0]) * qn[j];
            }
            *reinterpret_cast<Raw *>(state+(size_t)head*128*128+j*128+column)=updated.raw;
        }
#pragma unroll
        for (int c=0;c<VEC;++c) partial[c][warp][lane]=sum[c];
        __syncthreads();
        if (warp==0) {
            Packed result;
#pragma unroll
            for (int c=0;c<VEC;++c) {
                float total=0.0f;
#pragma unroll
                for (int i=0;i<K_WARPS;++i) total+=partial[c][i][lane];
                result.value[c]=__float2bfloat16_rn(total);
            }
            *reinterpret_cast<Raw *>(output+head*128+column)=result.raw;
        }
        if constexpr (LOOP) __syncthreads();
    }
}

// Two independent warp reductions reproduce the original 64-thread RMSNorm.
// Round RMSNorm and SiLU separately to BF16 before their final multiplication.
__global__ __launch_bounds__(128) void Q4RMSNormSiluMulBf16KV128Kernel(
        const __nv_bfloat16 *input, const float *weight,
        const __nv_bfloat16 *gate, __nv_bfloat16 *output, float eps, int rows) {
    const int row=blockIdx.x*4+threadIdx.x/32;
    if (row>=rows) return;
    const int lane=threadIdx.x%32;
    input+=(size_t)row*128;
    gate+=(size_t)row*128;
    output+=(size_t)row*128;
    float values[4], gates[4];
#pragma unroll
    for (int i=0;i<4;++i) {
        int j=lane*2+(i/2)*64+i%2;
        values[i]=__bfloat162float(input[j]);
        gates[i]=__bfloat162float(gate[j]);
    }
    float sum0=values[0]*values[0]+values[1]*values[1];
    float sum1=values[2]*values[2]+values[3]*values[3];
#pragma unroll
    for (int offset=16;offset>0;offset>>=1) {
        sum0+=__shfl_down_sync(0xffffffffu,sum0,offset);
        sum1+=__shfl_down_sync(0xffffffffu,sum1,offset);
    }
    float scale=rsqrtf(__shfl_sync(0xffffffffu,sum0+sum1,0)/128.0f+eps);
#pragma unroll
    for (int i=0;i<4;++i) {
        int j=lane*2+(i/2)*64+i%2;
        float rms=__bfloat162float(__float2bfloat16_rn(values[i]*scale*weight[j]));
        float silu=__bfloat162float(__float2bfloat16_rn(gates[i]/(1.0f+expf(-gates[i]))));
        output[j]=__float2bfloat16_rn(rms*silu);
    }
}

static bool Q4GdnResidentContiguous(const q4core::Data &data,
                                       q4core::DataType dtype, int device) {
    if (data.dataDevice != q4core::DataDevice::CUDA || data.dataType != dtype ||
        data.cudaData == nullptr || data.multiDeviceData || data.dims.empty() ||
        data.strides.size() != data.dims.size() ||
        (!data.dataDeviceIds.empty() && data.dataDeviceIds != std::vector<int>{device})) {
        return false;
    }
    uint64_t stride = 1;
    for (int i = (int)data.dims.size() - 1; i >= 0; --i) {
        if (data.dims[i] <= 0 || data.strides[i] != stride) return false;
        stride *= data.dims[i];
    }
    return true;
}
#endif

bool Q4CudaRMSNormSiluMulBFloat16(
        const q4core::Data &input, q4core::Data &weight,
        const q4core::Data &gateInput, q4core::Data &output, float eps) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    using namespace q4core;
    if (Q4CudaRuntimeArch() != 90 || Q4CudaGetLinearExactBatchThreshold() != 0) return false;
    const int device = Q4CudaGetDevice();
    if (!Q4GdnResidentContiguous(input, BFLOAT16, device) ||
        !Q4GdnResidentContiguous(gateInput, BFLOAT16, device) ||
        !Q4GdnResidentContiguous(output, BFLOAT16, device) ||
        !Q4GdnResidentContiguous(weight, FLOAT32, device) ||
        input.dims != gateInput.dims || output.dims != input.dims ||
        input.dims.back() != 128 || weight.dims != std::vector<int>{128}) return false;
    const uint64_t rows = input.Count(0) / 128;
    if (rows == 0 || rows > INT_MAX) return false;
    Q4RMSNormSiluMulBf16KV128Kernel<<<(rows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16 *)input.cudaData, (const float *)weight.cudaData,
        (const __nv_bfloat16 *)gateInput.cudaData, (__nv_bfloat16 *)output.cudaData, eps, (int)rows);
    checkCudaErrors("Error: CUDA error in Q4CudaRMSNormSiluMulBFloat16.", cudaGetLastError());
    return true;
#else
    return false;
#endif
}

bool Q4RecurrentGatedDeltaRuleNormBaBFloat16(
        q4core::Data &q, q4core::Data &k, q4core::Data &v,
        q4core::Data &a, q4core::Data &b, q4core::Data &normWeight,
        q4core::Data &aLog, q4core::Data &dtBias, q4core::Data &state,
        q4core::Data &output, float eps, float qScale) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    using namespace q4core;
    if (Q4CudaRuntimeArch() != 90 || Q4CudaGetLinearExactBatchThreshold() != 0 ||
        state.isLinearAttentionTransposed) return false;
    const int device = Q4CudaGetDevice();
    for (const Data *data : {&q, &k, &v, &a, &b, &state}) {
        if (!Q4GdnResidentContiguous(*data, BFLOAT16, device)) return false;
    }
    for (const Data *data : {&normWeight, &aLog, &dtBias}) {
        if (!Q4GdnResidentContiguous(*data, FLOAT32, device)) return false;
    }
    // Single-token token-major Q/K/V; recurrent state remains [1,Hv,K,V].
    if (state.dims.size() != 4 || q.dims.size() != 4 ||
        state.dims[0] != 1 || state.dims[2] != 128 || state.dims[3] != 128) return false;
    const int heads = state.dims[1], keyHeads = q.dims[2];
    if (keyHeads <= 0 || heads % keyHeads != 0 ||
        q.dims != std::vector<int>({1, 1, keyHeads, 128}) || k.dims != q.dims ||
        v.dims != std::vector<int>({1, 1, heads, 128}) ||
        a.dims != std::vector<int>({1, 1, heads}) || b.dims != a.dims ||
        normWeight.dims != std::vector<int>{128} ||
        aLog.dims != std::vector<int>{heads} || dtBias.dims != aLog.dims) return false;
    output.dataType = BFLOAT16;
    output.dataDevice = DataDevice::CUDA;
    output.dataDeviceIds = state.dataDeviceIds;
    output.Resize({1, 1, heads, 128});
    output.Allocate(false);
    Q4GdnNormBaBf16KV128Kernel<><<<dim3(heads, 4), 256, 0, cudaStreamPerThread>>>(
        (__nv_bfloat16 *)state.cudaData, (const __nv_bfloat16 *)q.cudaData,
        (const __nv_bfloat16 *)k.cudaData, (const __nv_bfloat16 *)v.cudaData,
        (const __nv_bfloat16 *)a.cudaData, (const __nv_bfloat16 *)b.cudaData,
        (const float *)normWeight.cudaData, (const float *)aLog.cudaData,
        (const float *)dtBias.cudaData, (__nv_bfloat16 *)output.cudaData,
        heads / keyHeads, eps, qScale);
    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleNormBaBFloat16.", cudaGetLastError());
    return true;
#else
    return false;
#endif
}

// CUDA Graph must index persistent state pools at replay time. It must never
// capture a request's temporary cache view or reinterpret BF16 state as FP16.
bool Q4CudaBFloat16GdnGraphSupported() {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    return Q4CudaRuntimeArch() == 90 && q4core::Q4CudaGetLinearExactBatchThreshold() == 0;
#else
    return false;
#endif
}

bool Q4RecurrentGatedDeltaRuleBFloat16Slots(
        const q4core::Data &conv, const q4core::Data &ba,
        const q4core::Data &norm, const q4core::Data &aLog, const q4core::Data &dtBias,
        q4core::Data &statePool, const q4core::Data &slotIds, q4core::Data &output,
        int batch, int keyHeads, int valueHeads, float eps, float qScale) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    using namespace q4core;
    if (!Q4CudaBFloat16GdnGraphSupported() || batch <= 0 || batch > 65535 ||
        keyHeads <= 0 || valueHeads <= 0 || valueHeads % keyHeads != 0 ||
        statePool.isLinearAttentionTransposed) return false;
    const int device = Q4CudaGetDevice();
    for (const Data *data : {&conv, &ba, (const Data *)&statePool}) {
        if (!Q4GdnResidentContiguous(*data, BFLOAT16, device)) return false;
    }
    for (const Data *data : {&norm, &aLog, &dtBias}) {
        if (!Q4GdnResidentContiguous(*data, FLOAT32, device)) return false;
    }
    if (!Q4GdnResidentContiguous(slotIds, q4core::INT32, device) || slotIds.Count(0) != (uint64_t)batch ||
        statePool.dims.size() != 4 || statePool.dims[0] < batch ||
        statePool.dims[1] != valueHeads || statePool.dims[2] != 128 || statePool.dims[3] != 128 ||
        conv.dims.back() != (2 * keyHeads + valueHeads) * 128 ||
        conv.Count(0) != (uint64_t)batch * conv.dims.back() ||
        ba.dims.back() != valueHeads * 2 || ba.Count(0) != (uint64_t)batch * valueHeads * 2 ||
        norm.dims != std::vector<int>{128} || aLog.dims != std::vector<int>{valueHeads} ||
        dtBias.dims != aLog.dims) return false;
    output.dataType = BFLOAT16;
    output.dataDevice = DataDevice::CUDA;
    output.dataDeviceIds = statePool.dataDeviceIds;
    output.Resize({batch, valueHeads, 1, 128});
    output.Allocate(false);
    const auto *q = (const __nv_bfloat16 *)conv.cudaData;
    const auto *b = (const __nv_bfloat16 *)ba.cudaData;
    const bool packed = batch >= 4 &&
        ((reinterpret_cast<uintptr_t>(statePool.cudaData) | reinterpret_cast<uintptr_t>(output.cudaData)) & 3) == 0;
    const bool loop = packed && batch >= 32;
    auto kernel = loop ? Q4GdnNormBaBf16KV128Kernel<true, 2, true> :
        (packed ? Q4GdnNormBaBf16KV128Kernel<true, 2> : Q4GdnNormBaBf16KV128Kernel<true>);
    kernel<<<dim3(valueHeads, loop ? 1 : (packed ? 2 : 4), batch), 256, 0, cudaStreamPerThread>>>(
        (__nv_bfloat16 *)statePool.cudaData, q, q + keyHeads * 128, q + 2 * keyHeads * 128,
        b + valueHeads, b, (const float *)norm.cudaData, (const float *)aLog.cudaData,
        (const float *)dtBias.cudaData, (__nv_bfloat16 *)output.cudaData,
        valueHeads / keyHeads, eps, qScale, (const int *)slotIds.cudaData,
        keyHeads, valueHeads, statePool.dims[0]);
    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleBFloat16Slots.", cudaGetLastError());
    return true;
#else
    return false;
#endif
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
template<bool PACKED = false>
__global__ void Q4BFloat16ConvSiluSlotsKernel(
        __nv_bfloat16 *pool, const int *slots, const __nv_bfloat16 *input,
        const float *weight, const float *bias, __nv_bfloat16 *output,
        int batch, int channels, int capacity) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = PACKED ? blockIdx.y * channels + index : index;
    if (PACKED ? index >= channels : row >= batch * channels) return;
    const int channel = PACKED ? index : row % channels;
    const int slot = slots[PACKED ? blockIdx.y : row / channels];
    if (slot < 0 || slot >= capacity) return;
    auto *cache = pool + ((size_t)slot * channels + channel) * 4;
    __nv_bfloat16 x0, x1, x2, x3 = input[row];
    float4 w;
    if constexpr (PACKED) {
        union Packed { uint2 raw; __nv_bfloat16 values[4]; } old, next;
        old.raw=*reinterpret_cast<const uint2 *>(cache);
        x0=old.values[1]; x1=old.values[2]; x2=old.values[3];
        next.values[0]=x0; next.values[1]=x1; next.values[2]=x2; next.values[3]=x3;
        *reinterpret_cast<uint2 *>(cache)=next.raw;
        w=*reinterpret_cast<const float4 *>(weight+channel*4);
    } else {
        x0=cache[1]; x1=cache[2]; x2=cache[3];
        cache[0]=x0; cache[1]=x1; cache[2]=x2; cache[3]=x3;
        w=make_float4(weight[channel*4],weight[channel*4+1],weight[channel*4+2],weight[channel*4+3]);
    }
    float value = bias ? bias[channel] : 0.0f;
    value += __bfloat162float(x0) * w.x;
    value += __bfloat162float(x1) * w.y;
    value += __bfloat162float(x2) * w.z;
    value += __bfloat162float(x3) * w.w;
    float conv = __bfloat162float(__float2bfloat16_rn(value));
    output[row] = __float2bfloat16_rn(conv / (1.0f + expf(-conv)));
}
#endif

bool Q4CudaBFloat16ConvSiluSlots(
        q4core::Data &pool, const q4core::Data &slots, const q4core::Data &input,
        const q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int batch) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    using namespace q4core;
    if (!Q4CudaBFloat16GdnGraphSupported() || batch <= 0) return false;
    const int device = Q4CudaGetDevice();
    if (!Q4GdnResidentContiguous(pool, BFLOAT16, device) ||
        !Q4GdnResidentContiguous(input, BFLOAT16, device) ||
        !Q4GdnResidentContiguous(weight, FLOAT32, device) ||
        !Q4GdnResidentContiguous(slots, q4core::INT32, device) || slots.Count(0) != (uint64_t)batch ||
        pool.dims.size() != 4 || pool.dims[0] < batch || pool.dims[1] != 1 || pool.dims[3] != 4) return false;
    const int channels = pool.dims[2];
    if (input.dims != std::vector<int>({batch, channels, 1}) ||
        (uint64_t)batch * channels > INT_MAX ||
        (weight.dims != std::vector<int>({channels, 4}) &&
         weight.dims != std::vector<int>({channels, 1, 4})) ||
        (!bias.dims.empty() && (!Q4GdnResidentContiguous(bias, FLOAT32, device) ||
                               bias.dims != std::vector<int>{channels}))) return false;
    output.dataType = BFLOAT16;
    output.dataDevice = DataDevice::CUDA;
    output.dataDeviceIds = pool.dataDeviceIds;
    output.Resize({batch, channels, 1});
    output.Allocate(false);
    const bool packed = batch <= 65535 && (reinterpret_cast<uintptr_t>(pool.cudaData) & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15) == 0;
    auto kernel = packed ? Q4BFloat16ConvSiluSlotsKernel<true> : Q4BFloat16ConvSiluSlotsKernel<>;
    const dim3 grid = packed ? dim3((channels - 1) / 128 + 1, batch) : dim3((batch * channels + 255) / 256);
    kernel<<<grid, packed ? 128 : 256, 0, cudaStreamPerThread>>>(
        (__nv_bfloat16 *)pool.cudaData, (const int *)slots.cudaData, (const __nv_bfloat16 *)input.cudaData,
        (const float *)weight.cudaData, bias.dims.empty() ? nullptr : (const float *)bias.cudaData,
        (__nv_bfloat16 *)output.cudaData, batch, channels, pool.dims[0]);
    checkCudaErrors("Error: CUDA error in Q4CudaBFloat16ConvSiluSlots.", cudaGetLastError());
    return true;
#else
    return false;
#endif
}

static bool LaunchQ4RMSNormSiluMulFloat16(
        const half *input, const float *weight, const half *gateInput,
        half *output, int outer, int channels, float eps, int threadCount) {
    if (channels == 128 && threadCount == 32) {
        Q4RMSNormSiluMulHalf128ExactKernel<<<outer, 32>>>(
            input, weight, gateInput, output, eps);
        return true;
    }
    if (threadCount != 0) {
        return false;
    }
    if (channels < 512) {
        Q4RMSNormSiluMulHalfKernel<64><<<outer, 64>>>(
            input, weight, gateInput, output, channels, eps);
    } else if (channels < 4096) {
        Q4RMSNormSiluMulHalfKernel<512><<<outer, 512>>>(
            input, weight, gateInput, output, channels, eps);
    } else {
        Q4RMSNormSiluMulHalfKernel<1024><<<outer, 1024>>>(
            input, weight, gateInput, output, channels, eps);
    }
    return true;
}

bool Q4CudaRMSNormSiluMulFloat16WithThreadCount(
        const q4core::Data &input, q4core::Data &weight,
        const q4core::Data &gateInput, q4core::Data &output,
        float eps, int threadCount) {
    if (input.dataDevice != q4core::DataDevice::CUDA || gateInput.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA || weight.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (input.dataType != q4core::DataType::FLOAT16 || gateInput.dataType != q4core::DataType::FLOAT16 ||
        output.dataType != q4core::DataType::FLOAT16 || weight.dataType != q4core::DataType::FLOAT32) {
        return false;
    }
    if (input.dims.size() == 0 || input.dims != gateInput.dims || output.dims != input.dims ||
        input.strides.empty() || gateInput.strides.empty() || output.strides.empty() ||
        input.strides.back() != 1 || gateInput.strides.back() != 1 || output.strides.back() != 1 ||
        weight.dims.size() != 1 || weight.dims[0] != input.dims.back()) {
        return false;
    }

    int channels = input.dims.back();
    int outer = input.Count(0) / channels;
    const half *cudaInput = (const half *) input.cudaData;
    const float *cudaWeight = (const float *) weight.cudaData;
    const half *cudaGateInput = (const half *) gateInput.cudaData;
    half *cudaOutput = (half *) output.cudaData;

    if (!LaunchQ4RMSNormSiluMulFloat16(
            cudaInput, cudaWeight, cudaGateInput, cudaOutput,
            outer, channels, eps, threadCount)) {
        return false;
    }
    checkCudaErrors("Error: CUDA error in Q4CudaRMSNormSiluMulFloat16.", cudaGetLastError());
    return true;
}

bool Q4CudaRMSNormSiluMulFloat16(
        const q4core::Data &input, q4core::Data &weight,
        const q4core::Data &gateInput, q4core::Data &output, float eps) {
    return Q4CudaRMSNormSiluMulFloat16WithThreadCount(
        input, weight, gateInput, output, eps,
        !input.dims.empty() && input.dims.back() == 128 ? 32 : 0);
}

bool Q4CudaRMSNormSiluMulFloat16CombinedGate(
        const q4core::Data &input, q4core::Data &weight,
        const q4core::Data &combinedGateInput,
        int gateOffset, int gateHeads,
        q4core::Data &output, float eps) {
    auto isDense = [](const q4core::Data &data) {
        if (data.dims.empty() ||
            data.strides.size() != data.dims.size()) {
            return false;
        }
        uint64_t expected = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; i--) {
            if (data.strides[i] != expected) {
                return false;
            }
            expected *= (uint64_t)data.dims[i];
        }
        return true;
    };
    if (input.dataDevice != q4core::DataDevice::CUDA ||
        combinedGateInput.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA ||
        input.dataType != q4core::DataType::FLOAT16 ||
        combinedGateInput.dataType != q4core::DataType::FLOAT16 ||
        output.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        input.cudaData == nullptr || combinedGateInput.cudaData == nullptr ||
        output.cudaData == nullptr || weight.cudaData == nullptr ||
        !isDense(input) || !isDense(combinedGateInput) ||
        !isDense(output) || input.dims != output.dims ||
        input.dims.back() != 128 || weight.dims.size() != 1 ||
        weight.dims[0] != 128 || gateHeads <= 0 || gateOffset < 0 ||
        !std::isfinite(eps) || eps < 0.0f) {
        return false;
    }

    int gateStride = combinedGateInput.dims.back();
    if (gateOffset > gateStride ||
        (int64_t)gateHeads * 128 > gateStride - gateOffset) {
        return false;
    }
    int64_t inputCount = input.Count(0);
    int64_t combinedCount = combinedGateInput.Count(0);
    if (inputCount <= 0 || inputCount % 128 != 0 ||
        combinedCount <= 0 || combinedCount % gateStride != 0) {
        return false;
    }
    int64_t outer64 = inputCount / 128;
    int64_t tokens64 = combinedCount / gateStride;
    if (outer64 != tokens64 * gateHeads ||
        outer64 > std::numeric_limits<int>::max()) {
        return false;
    }

    const int warps = outer64 >= 1024 ? 4 : 1;
    Q4RMSNormSiluMulHalf128CombinedGateExactKernel<<<
        (outer64 + warps - 1) / warps, warps * 32>>>(
        (const half *)input.cudaData,
        (const float *)weight.cudaData,
        (const half *)combinedGateInput.cudaData,
        (half *)output.cudaData,
        gateStride, gateOffset, gateHeads, eps, (int)outer64);
    checkCudaErrors(
        "Error: CUDA error in "
        "Q4CudaRMSNormSiluMulFloat16CombinedGate.",
        cudaGetLastError());
    return true;
}

bool Q4CudaRMSNormSiluMulFloat16HeadMajorCombinedGate(
        const q4core::Data &headMajorInput, q4core::Data &weight,
        const q4core::Data &combinedGateInput,
        int batch, int seqLen,
        int gateOffset, int gateHeads,
        q4core::Data &output, float eps) {
    auto isDense = [](const q4core::Data &data) {
        if (data.dims.empty() ||
            data.strides.size() != data.dims.size()) {
            return false;
        }
        uint64_t expected = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; i--) {
            if (data.strides[i] != expected) {
                return false;
            }
            expected *= (uint64_t)data.dims[i];
        }
        return true;
    };
    if (batch <= 0 || seqLen <= 0 || gateHeads <= 0 ||
        gateOffset < 0 || !std::isfinite(eps) || eps < 0.0f ||
        headMajorInput.dataDevice != q4core::DataDevice::CUDA ||
        combinedGateInput.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA ||
        headMajorInput.dataType != q4core::DataType::FLOAT16 ||
        combinedGateInput.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        headMajorInput.cudaData == nullptr ||
        combinedGateInput.cudaData == nullptr ||
        weight.cudaData == nullptr ||
        !isDense(headMajorInput) || !isDense(combinedGateInput) ||
        headMajorInput.dims.size() != 4 ||
        headMajorInput.dims[0] != batch ||
        headMajorInput.dims[1] != gateHeads ||
        headMajorInput.dims[2] < seqLen ||
        headMajorInput.dims[3] != 128 ||
        weight.dims.size() != 1 || weight.dims[0] != 128) {
        return false;
    }

    int paddedSeqLen = headMajorInput.dims[2];
    int gateStride = combinedGateInput.dims.back();
    if (gateOffset > gateStride ||
        (int64_t)gateHeads * 128 > gateStride - gateOffset ||
        combinedGateInput.Count(0) !=
            (uint64_t)batch * seqLen * gateStride) {
        return false;
    }
    int64_t outer64 = (int64_t)batch * seqLen * gateHeads;
    if (outer64 <= 0 || outer64 > std::numeric_limits<int>::max()) {
        return false;
    }

    output.dataType = q4core::DataType::FLOAT16;
    output.dataDevice = headMajorInput.dataDevice;
    output.dataDeviceIds = headMajorInput.dataDeviceIds;
    output.Resize({batch, seqLen, gateHeads, 128});
    output.Allocate(false);
    if (output.cudaData == nullptr || !isDense(output)) {
        return false;
    }

    const char *multirowEnv = ::q4core::Environment("FASTQ4_CUDA_GDN_NORM_MULTIROW");
    bool multirow = multirowEnv == nullptr || multirowEnv[0] == '\0' ||
        Q4CudaEnvFlagEnabled("FASTQ4_CUDA_GDN_NORM_MULTIROW");
    if (multirow && outer64 >= 64) {
        Q4RMSNormSiluMulHalf128HeadMajorCombinedGateExactKernel<4><<<((int)outer64 + 3) / 4, 128>>>(
        (const half *)headMajorInput.cudaData,
        (const float *)weight.cudaData,
        (const half *)combinedGateInput.cudaData,
        (half *)output.cudaData,
        seqLen, paddedSeqLen,
        gateStride, gateOffset, gateHeads, eps, (int)outer64);
    } else {
        Q4RMSNormSiluMulHalf128HeadMajorCombinedGateExactKernel<1><<<(int)outer64, 32>>>(
        (const half *)headMajorInput.cudaData,
        (const float *)weight.cudaData,
        (const half *)combinedGateInput.cudaData,
        (half *)output.cudaData,
        seqLen, paddedSeqLen,
        gateStride, gateOffset, gateHeads, eps, (int)outer64);
    }
    checkCudaErrors(
        "Error: CUDA error in "
        "Q4CudaRMSNormSiluMulFloat16HeadMajorCombinedGate.",
        cudaGetLastError());
    return true;
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RMSNormPartKernel(float *input, float *weight, float *output,
                                          int outer, int channels, int start, int end, float eps) {
    int o = blockIdx.x;
    input = input + o * channels;
    output = output + o * channels;
    int partChannels = end - start;

    constexpr int WARP_SIZE = 32;
    constexpr int NUM_WARPS = THREAD_PER_BLOCK / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS > 0 ? NUM_WARPS : 1];
    __shared__ float scale;

    unsigned int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    // Copy [0, start) and [end, channels)
    for (int i = tid; i < start; i += THREAD_PER_BLOCK) {
        output[i] = input[i];
    }
    for (int i = end + tid; i < channels; i += THREAD_PER_BLOCK) {
        output[i] = input[i];
    }

    // Compute sum of squares over [start, end)
    float sum2 = 0.0f;
    for (int i = tid; i < partChannels; i += THREAD_PER_BLOCK) {
        float x = input[start + i];
        sum2 += x * x;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    if (THREAD_PER_BLOCK > WARP_SIZE) {
        if (lane_id == 0) {
            warp_sums[warp_id] = sum2;
        }
        __syncthreads();
        if (warp_id == 0) {
            float val = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
            if (lane_id == 0) {
                scale = rsqrtf(val / partChannels + eps);
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            scale = rsqrtf(sum2 / partChannels + eps);
        }
        __syncthreads();
    }

    float s = scale;
    for (int i = tid; i < partChannels; i += THREAD_PER_BLOCK) {
        output[start + i] = input[start + i] * s * __ldg(&weight[i]);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RMSNormPartKernel(half *input, float *weight, half *output,
                                          int outer, int channels, int start, int end, float eps) {
    int o = blockIdx.x;
    input = input + o * channels;
    output = output + o * channels;
    int partChannels = end - start;

    constexpr int WARP_SIZE = 32;
    constexpr int NUM_WARPS = THREAD_PER_BLOCK / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS];
    __shared__ float scale;

    unsigned int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    for (int i = tid; i < start; i += THREAD_PER_BLOCK) {
        output[i] = input[i];
    }
    for (int i = end + tid; i < channels; i += THREAD_PER_BLOCK) {
        output[i] = input[i];
    }

    float sum2 = 0.0f;
    for (int i = tid; i < partChannels; i += THREAD_PER_BLOCK) {
        float x = __half2float(input[start + i]);
        sum2 += x * x;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    if (lane_id == 0) {
        warp_sums[warp_id] = sum2;
    }
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            scale = rsqrtf(val / partChannels + eps);
        }
    }
    __syncthreads();

    float s = scale;
    for (int i = tid; i < partChannels; i += THREAD_PER_BLOCK) {
        output[start + i] = __float2half(__half2float(input[start + i]) * s * __ldg(&weight[i]));
    }
}

template <int THREAD_PER_BLOCK>
__global__ void Q4RMSNormPartKernel(__nv_bfloat16 *input, float *weight, __nv_bfloat16 *output,
                                          int outer, int channels, int start, int end, float eps) {
    int o = blockIdx.x;
    input = input + o * channels;
    output = output + o * channels;
    int partChannels = end - start;

    constexpr int WARP_SIZE = 32;
    constexpr int NUM_WARPS = THREAD_PER_BLOCK / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS];
    __shared__ float scale;

    unsigned int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    for (int i = tid; i < start; i += THREAD_PER_BLOCK) {
        output[i] = input[i];
    }
    for (int i = end + tid; i < channels; i += THREAD_PER_BLOCK) {
        output[i] = input[i];
    }

    float sum2 = 0.0f;
    for (int i = tid; i < partChannels; i += THREAD_PER_BLOCK) {
        float x = __bfloat162float(input[start + i]);
        sum2 += x * x;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    if (lane_id == 0) {
        warp_sums[warp_id] = sum2;
    }
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            scale = rsqrtf(val / partChannels + eps);
        }
    }
    __syncthreads();

    float s = scale;
    for (int i = tid; i < partChannels; i += THREAD_PER_BLOCK) {
        output[start + i] = __float2bfloat16_rn(__bfloat162float(input[start + i]) * s * __ldg(&weight[i]));
    }
}

bool Q4CudaRMSNormPart(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, float eps, int start, int end) {
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareInput(output);

    int dimsLen = input.dims.size();
    int axis = dimsLen - 1;
    int outer = input.Count(0) / input.Count(axis);
    int channels = input.dims[axis];
    int partChannels = end - start;

    if (input.dataType == q4core::DataType::FLOAT32) {
        if (partChannels < 64) {
            Q4RMSNormPartKernel<1> <<< outer, 1 >>>(cudaInput, (float *) weight.cudaData, cudaOutput, outer, channels, start, end, eps);
        } else if (partChannels < 512) {
            Q4RMSNormPartKernel<64> <<< outer, 64 >>>(cudaInput, (float *) weight.cudaData, cudaOutput, outer, channels, start, end, eps);
        } else if (partChannels < 4096) {
            Q4RMSNormPartKernel<512> <<< outer, 512 >>>(cudaInput, (float *) weight.cudaData, cudaOutput, outer, channels, start, end, eps);
        } else {
            Q4RMSNormPartKernel<1024> <<< outer, 1024 >>>(cudaInput, (float *) weight.cudaData, cudaOutput, outer, channels, start, end, eps);
        }
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        if (partChannels < 512) {
            Q4RMSNormPartKernel<64> <<< outer, 64 >>>((half*)cudaInput, (float*) weight.cudaData, (half*)cudaOutput, outer, channels, start, end, eps);
        } else if (partChannels < 4096) {
            Q4RMSNormPartKernel<512> <<< outer, 512 >>>((half*)cudaInput, (float*) weight.cudaData, (half*)cudaOutput, outer, channels, start, end, eps);
        } else {
            Q4RMSNormPartKernel<1024> <<< outer, 1024 >>>((half*)cudaInput, (float*) weight.cudaData, (half*)cudaOutput, outer, channels, start, end, eps);
        }
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        if (partChannels < 512) {
            Q4RMSNormPartKernel<64> <<< outer, 64 >>>((__nv_bfloat16*)cudaInput, (float*) weight.cudaData, (__nv_bfloat16*)cudaOutput, outer, channels, start, end, eps);
        } else if (partChannels < 4096) {
            Q4RMSNormPartKernel<512> <<< outer, 512 >>>((__nv_bfloat16*)cudaInput, (float*) weight.cudaData, (__nv_bfloat16*)cudaOutput, outer, channels, start, end, eps);
        } else {
            Q4RMSNormPartKernel<1024> <<< outer, 1024 >>>((__nv_bfloat16*)cudaInput, (float*) weight.cudaData, (__nv_bfloat16*)cudaOutput, outer, channels, start, end, eps);
        }
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

template <int THREAD_PER_BLOCK, typename T>
__global__ void Q4RMSNormPartSum2Kernel(const T *input, float *sumOut,
                                             int outer, int channels, int start, int end) {
    int o = blockIdx.x;
    input = input + o * channels;
    int partChannels = end - start;

    constexpr int WARP_SIZE = 32;
    constexpr int NUM_WARPS = THREAD_PER_BLOCK / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS > 0 ? NUM_WARPS : 1];

    unsigned int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    float sum2 = 0.0f;
    for (int i = tid; i < partChannels; i += THREAD_PER_BLOCK) {
        float x = (float)input[start + i];
        sum2 += x * x;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_down_sync(0xffffffff, sum2, offset);
    }
    if (THREAD_PER_BLOCK > WARP_SIZE) {
        if (lane_id == 0) {
            warp_sums[warp_id] = sum2;
        }
        __syncthreads();
        if (warp_id == 0) {
            float val = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
            if (lane_id == 0) {
                sumOut[o] = val;
            }
        }
    } else {
        if (tid == 0) {
            sumOut[o] = sum2;
        }
    }
}

template <>
__global__ void Q4RMSNormPartSum2Kernel<1, half>(const half *input, float *sumOut,
                                                       int outer, int channels, int start, int end) {
    int o = blockIdx.x;
    const half *base = input + o * channels;
    float sum2 = 0.0f;
    for (int i = start; i < end; i++) {
        float x = __half2float(base[i]);
        sum2 += x * x;
    }
    sumOut[o] = sum2;
}

template <>
__global__ void Q4RMSNormPartSum2Kernel<1, float>(const float *input, float *sumOut,
                                                        int outer, int channels, int start, int end) {
    int o = blockIdx.x;
    const float *base = input + o * channels;
    float sum2 = 0.0f;
    for (int i = start; i < end; i++) {
        float x = base[i];
        sum2 += x * x;
    }
    sumOut[o] = sum2;
}

template <>
__global__ void Q4RMSNormPartSum2Kernel<1, __nv_bfloat16>(const __nv_bfloat16 *input, float *sumOut,
                                                                int outer, int channels, int start, int end) {
    int o = blockIdx.x;
    const __nv_bfloat16 *base = input + o * channels;
    float sum2 = 0.0f;
    for (int i = start; i < end; i++) {
        float x = __bfloat162float(base[i]);
        sum2 += x * x;
    }
    sumOut[o] = sum2;
}

bool Q4CudaRMSNormPartSum2(const q4core::Data &input, float *sumOut, int start, int end) {
    int dimsLen = input.dims.size();
    int axis = dimsLen - 1;
    int outer = input.Count(0) / input.Count(axis);
    int channels = input.dims[axis];
    int partChannels = end - start;
    if (outer <= 0 || partChannels <= 0) {
        return true;
    }

    void *cudaInput = (void*) Q4CudaPrepareInput(input);

    if (input.dataType == q4core::DataType::FLOAT32) {
        const float *p = (const float*) cudaInput;
        if (partChannels < 64) {
            Q4RMSNormPartSum2Kernel<1, float> <<< outer, 1 >>>(p, sumOut, outer, channels, start, end);
        } else if (partChannels < 512) {
            Q4RMSNormPartSum2Kernel<64, float> <<< outer, 64 >>>(p, sumOut, outer, channels, start, end);
        } else if (partChannels < 4096) {
            Q4RMSNormPartSum2Kernel<512, float> <<< outer, 512 >>>(p, sumOut, outer, channels, start, end);
        } else {
            Q4RMSNormPartSum2Kernel<1024, float> <<< outer, 1024 >>>(p, sumOut, outer, channels, start, end);
        }
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        const half *p = (const half*) cudaInput;
        if (partChannels < 64) {
            Q4RMSNormPartSum2Kernel<1, half> <<< outer, 1 >>>(p, sumOut, outer, channels, start, end);
        } else if (partChannels < 512) {
            Q4RMSNormPartSum2Kernel<64, half> <<< outer, 64 >>>(p, sumOut, outer, channels, start, end);
        } else if (partChannels < 4096) {
            Q4RMSNormPartSum2Kernel<512, half> <<< outer, 512 >>>(p, sumOut, outer, channels, start, end);
        } else {
            Q4RMSNormPartSum2Kernel<1024, half> <<< outer, 1024 >>>(p, sumOut, outer, channels, start, end);
        }
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        const __nv_bfloat16 *p = (const __nv_bfloat16*) cudaInput;
        if (partChannels < 64) {
            Q4RMSNormPartSum2Kernel<1, __nv_bfloat16> <<< outer, 1 >>>(p, sumOut, outer, channels, start, end);
        } else if (partChannels < 512) {
            Q4RMSNormPartSum2Kernel<64, __nv_bfloat16> <<< outer, 64 >>>(p, sumOut, outer, channels, start, end);
        } else if (partChannels < 4096) {
            Q4RMSNormPartSum2Kernel<512, __nv_bfloat16> <<< outer, 512 >>>(p, sumOut, outer, channels, start, end);
        } else {
            Q4RMSNormPartSum2Kernel<1024, __nv_bfloat16> <<< outer, 1024 >>>(p, sumOut, outer, channels, start, end);
        }
    } else {
        printf("Error: Q4CudaRMSNormPartSum2 unsupported dtype %d.\n", (int)input.dataType);
        return false;
    }

    Q4CudaFinishInput(input, cudaInput);
    return true;
}

template <int THREAD_PER_BLOCK, typename T>
__global__ void Q4RMSNormPartApplyKernel(const T *input, const float *weight, T *output,
                                              const float *sumIn,
                                              int outer, int channels, int start, int end,
                                              int partChannelsGlobal, float eps) {
    int o = blockIdx.x;
    const T *inRow = input + o * channels;
    T *outRow = output + o * channels;
    int partChannels = end - start;

    __shared__ float scale;
    if (threadIdx.x == 0) {
        scale = rsqrtf(sumIn[o] / partChannelsGlobal + eps);
    }
    __syncthreads();

    if (input != output) {
        for (int i = threadIdx.x; i < start; i += THREAD_PER_BLOCK) {
            outRow[i] = inRow[i];
        }
        for (int i = end + threadIdx.x; i < channels; i += THREAD_PER_BLOCK) {
            outRow[i] = inRow[i];
        }
    }

    float s = scale;
    for (int i = threadIdx.x; i < partChannels; i += THREAD_PER_BLOCK) {
        outRow[start + i] = (T)((float)inRow[start + i] * s * __ldg(&weight[i]));
    }
}

bool Q4CudaRMSNormPartApply(const q4core::Data &input, q4core::Data &weight, q4core::Data &output,
                                 const float *sumIn, float eps, int start, int end, int partChannelsGlobal) {
    int dimsLen = input.dims.size();
    int axis = dimsLen - 1;
    int outer = input.Count(0) / input.Count(axis);
    int channels = input.dims[axis];
    int partChannels = end - start;
    if (outer <= 0) {
        return true;
    }

    void *cudaInput = (void*) Q4CudaPrepareInput(input);
    void *cudaOutput = (void*) Q4CudaPrepareInput(output);

    auto pickThreads = [](int n) -> int {
        if (n < 64) return 64;
        if (n < 512) return 64;
        if (n < 4096) return 512;
        return 1024;
    };
    int threads = pickThreads(partChannels);

    if (input.dataType == q4core::DataType::FLOAT32) {
        const float *p = (const float*) cudaInput;
        float *o = (float*) cudaOutput;
        if (threads == 64) {
            Q4RMSNormPartApplyKernel<64, float> <<< outer, 64 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        } else if (threads == 512) {
            Q4RMSNormPartApplyKernel<512, float> <<< outer, 512 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        } else {
            Q4RMSNormPartApplyKernel<1024, float> <<< outer, 1024 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        }
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        const half *p = (const half*) cudaInput;
        half *o = (half*) cudaOutput;
        if (threads == 64) {
            Q4RMSNormPartApplyKernel<64, half> <<< outer, 64 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        } else if (threads == 512) {
            Q4RMSNormPartApplyKernel<512, half> <<< outer, 512 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        } else {
            Q4RMSNormPartApplyKernel<1024, half> <<< outer, 1024 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        }
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        const __nv_bfloat16 *p = (const __nv_bfloat16*) cudaInput;
        __nv_bfloat16 *o = (__nv_bfloat16*) cudaOutput;
        if (threads == 64) {
            Q4RMSNormPartApplyKernel<64, __nv_bfloat16> <<< outer, 64 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        } else if (threads == 512) {
            Q4RMSNormPartApplyKernel<512, __nv_bfloat16> <<< outer, 512 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        } else {
            Q4RMSNormPartApplyKernel<1024, __nv_bfloat16> <<< outer, 1024 >>>(p, (const float*) weight.cudaData, o, sumIn, outer, channels, start, end, partChannelsGlobal, eps);
        }
    } else {
        printf("Error: Q4CudaRMSNormPartApply unsupported dtype %d.\n", (int)input.dataType);
        return false;
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaLayerNormWithEpsilon(const q4core::Data &input,
        const q4core::Data &gamma, const q4core::Data &beta,
        q4core::Data &output, float epsilon) {
    using namespace q4core;
    if (input.dataType != FLOAT32 || gamma.dataType != FLOAT32 ||
        beta.dataType != FLOAT32 || output.dataType != FLOAT32 ||
        input.dataDevice != DataDevice::CUDA || gamma.dataDevice != DataDevice::CUDA ||
        beta.dataDevice != DataDevice::CUDA || output.dataDevice != DataDevice::CUDA ||
        input.dims.empty() || input.dims.back() != 128 || output.dims != input.dims ||
        gamma.Count(0) != 128 || beta.Count(0) != 128 || epsilon <= 0 ||
        !input.cudaData || !gamma.cudaData || !beta.cudaData || !output.cudaData) return false;
    Q4LayerNormKernelInner1<64><<<input.Count(0) / 128, 64>>>(
        (float *)input.cudaData, (float *)gamma.cudaData, (float *)beta.cudaData,
        (float *)output.cudaData, input.Count(0) / 128, 128, epsilon);
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaLayerNorm(const q4core::Data &input, q4core::Data &gamma, q4core::Data &beta, q4core::Data &output, int axis) {
    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareInput(output);

    int dimsLen = input.dims.size();
    axis = (axis % dimsLen + dimsLen) % dimsLen;
    int outer = input.Count(0) / input.Count(axis);
    int channels = input.dims[axis];
    int inner = input.strides[axis];

    if (inner == 1) {
        if (gamma.dataType != q4core::DataType::FLOAT32 || beta.dataType != q4core::DataType::FLOAT32) {
            printf("layernorm datatype error.\n");
            exit(0);    
        } else if (input.dataType == q4core::DataType::FLOAT32) {
            if (channels < 64) {
                Q4LayerNormKernelInner1<1> <<< outer, 1 >>>(cudaInput, (float *) gamma.cudaData,
                                                                (float *) beta.cudaData, cudaOutput,
                                                                outer, channels);
            } else if (channels < 512) {
                Q4LayerNormKernelInner1<64> <<< outer, 64 >>>(cudaInput, (float *) gamma.cudaData,
                                                                (float *) beta.cudaData, cudaOutput,
                                                                outer, channels);
            } else {
                Q4LayerNormKernelInner1<512> <<< outer, 512 >>>(cudaInput, (float *) gamma.cudaData,
                                                                    (float *) beta.cudaData, cudaOutput,
                                                                    outer, channels);
            }
        } else if (input.dataType == q4core::DataType::FLOAT16) {
            if (channels < 64) {
                Q4LayerNormKernelInner1<1> <<< outer, 1 >>>((half*)cudaInput, (float *) gamma.cudaData,
                                                                (float *) beta.cudaData, (half*)cudaOutput,
                                                                outer, channels);
            } else if (channels < 512) {
                Q4LayerNormKernelInner1<64> <<< outer, 64 >>>((half*)cudaInput, (float *) gamma.cudaData,
                                                                (float *) beta.cudaData, (half*)cudaOutput,
                                                                outer, channels);
            } else {
                Q4LayerNormKernelInner1<512> <<< outer, 512 >>>((half*)cudaInput, (float *) gamma.cudaData,
                                                                    (float *) beta.cudaData, (half*)cudaOutput,
                                                                    outer, channels);
            }
        } else {
            printf("layernorm datatype error.\n");
            exit(0);    
        }
    } else {
        printf("layernorm error.\n");
        exit(0);
    }

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

/*#ifndef USE_ROCM
// 自定义函子，用于处理每一行的 TopK 操作  
struct TopKFunctor {
    float* cudaInput;        // 指向原始输入数据的设备指针  
    float* cudaOutput;       // 指向输出数据的设备指针  
    int channels;
    int topk;

    // 构造函数  
    TopKFunctor(float* cudaInput, float* cudaOutput, int channels, int topk)
        : cudaInput(cudaInput), cudaOutput(cudaOutput), channels(channels), topk(topk) {}

    // thrust::for_each 会为每个行索引 i 调用这个操作符  
    // __host__ __device__ 使得函子可以在主机和设备上被调用（Thrust 要求）  
    __host__ __device__
    void operator()(int i) const {
        thrust::device_ptr<float> d_input(cudaInput);
        thrust::device_ptr<float> d_output(cudaOutput);

        // 当前行的起始位置  
        thrust::device_ptr<float> row_start = d_input + i * channels;
        thrust::device_ptr<float> row_end = row_start + channels;
        
        // 创建索引序列 [0, 1, 2, ..., channels-1]
        thrust::device_vector<int> indices(channels);
        thrust::sequence(indices.begin(), indices.end());
        
        // 使用zip迭代器将值和索引组合在一起  
        auto begin = thrust::make_zip_iterator(
            thrust::make_tuple(row_start, indices.begin()));
        auto end = thrust::make_zip_iterator(
            thrust::make_tuple(row_end, indices.end()));
        
        // 按值降序排序  
        thrust::sort(begin, end, 
            thrust::greater<thrust::tuple<float, int>>());
        
        // 复制前topk个结果到输出  
        for (int k = 0; k < topk; ++k) {
            d_output[i * topk * 2 + k * 2] = indices[k];     // 索引  
            d_output[i * topk * 2 + k * 2 + 1] = row_start[k]; // 值  
        }
    }
};

// 主函数/调用部分  
void topk_parallel_thrust(float* d_input, float* d_output, int outer, int channels, int topk) {
    // 创建函子实例  
    TopKFunctor functor(d_input, d_output, channels, topk);

    // 使用 thrust::for_each 和 counting_iterator 来并行处理每一行  
    thrust::for_each(
        thrust::counting_iterator<int>(0),      // 起始迭代器 (0)
        thrust::counting_iterator<int>(outer),  // 结束迭代器 (outer)
        functor                                 // 应用于每个元素的函子  
    );
}
#endif */

bool Q4CudaTopK(const q4core::Data &input, q4core::Data &output, int topk) {
    if (topk > 50) {
        printf("topk: unsupport topk > 50.");
        exit(0);
    }

    float *cudaInput = (float *) Q4CudaPrepareInput(input);
    float *cudaOutput = (float *) Q4CudaPrepareInput(output);

    int dimsLen = input.dims.size();
    int outer = input.Count(0) / input.Count(dimsLen - 1);
    int channels = input.dims[dimsLen - 1];

// #ifdef USE_ROCM
    if (topk == 1) {
        Q4LayerNormKernelTop1 <256> <<< outer, 256 >>> (cudaInput, cudaOutput, channels);
    } else {
        Q4LayerNormKernelTopK <64, 50> <<< outer, 64 >>> (cudaInput, cudaOutput, topk, channels);
    }
/*
#else
    if (outer > 4 || topk == 1) {
        if (topk == 1) {
            Q4LayerNormKernelTop1 <256> <<< outer, 256 >>> (cudaInput, cudaOutput, channels);
        } else {
            Q4LayerNormKernelTopK <64, 50> <<< outer, 64 >>> (cudaInput, cudaOutput, topk, channels);
        }    
    } else {
        TopKFunctor functor(cudaInput, cudaOutput, channels, topk);
        for (int i = 0; i < outer; ++i) {
            functor(i);
        }
    }
#endif */
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

__device__ __forceinline__ float Q4RouterLogitToFloat(float value) {
    return value;
}

__device__ __forceinline__ float Q4RouterLogitToFloat(half value) {
    return __half2float(value);
}

__device__ __forceinline__ float Q4RouterLogitToFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

#ifndef USE_ROCM
template <typename T>
__device__ __forceinline__ void Q4RouterLoad8(
        const T *source, float (&values)[8]) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        values[i] = Q4RouterLogitToFloat(source[i]);
    }
}

template <>
__device__ __forceinline__ void Q4RouterLoad8<float>(
        const float *source, float (&values)[8]) {
    q4core::cuda::LoadRouter8(source, values);
}

template <>
__device__ __forceinline__ void Q4RouterLoad8<half>(
        const half *source, float (&values)[8]) {
    uint4 packed = *reinterpret_cast<const uint4*>(source);
    half2 pair0 = *reinterpret_cast<half2*>(&packed.x);
    half2 pair1 = *reinterpret_cast<half2*>(&packed.y);
    half2 pair2 = *reinterpret_cast<half2*>(&packed.z);
    half2 pair3 = *reinterpret_cast<half2*>(&packed.w);
    float2 value0 = __half22float2(pair0);
    float2 value1 = __half22float2(pair1);
    float2 value2 = __half22float2(pair2);
    float2 value3 = __half22float2(pair3);
    values[0] = value0.x;
    values[1] = value0.y;
    values[2] = value1.x;
    values[3] = value1.y;
    values[4] = value2.x;
    values[5] = value2.y;
    values[6] = value3.x;
    values[7] = value3.y;
}

template <>
__device__ __forceinline__ void Q4RouterLoad8<__nv_bfloat16>(
        const __nv_bfloat16 *source, float (&values)[8]) {
    uint4 packed = *reinterpret_cast<const uint4*>(source);
    __nv_bfloat162 pair0 = *reinterpret_cast<__nv_bfloat162*>(&packed.x);
    __nv_bfloat162 pair1 = *reinterpret_cast<__nv_bfloat162*>(&packed.y);
    __nv_bfloat162 pair2 = *reinterpret_cast<__nv_bfloat162*>(&packed.z);
    __nv_bfloat162 pair3 = *reinterpret_cast<__nv_bfloat162*>(&packed.w);
    float2 value0 = __bfloat1622float2(pair0);
    float2 value1 = __bfloat1622float2(pair1);
    float2 value2 = __bfloat1622float2(pair2);
    float2 value3 = __bfloat1622float2(pair3);
    values[0] = value0.x;
    values[1] = value0.y;
    values[2] = value1.x;
    values[3] = value1.y;
    values[4] = value2.x;
    values[5] = value2.y;
    values[6] = value3.x;
    values[7] = value3.y;
}
#endif

__device__ __forceinline__ float Q4RouterBiasToFloat(
        const void *bias, int biasType, int expert) {
    if (biasType == 1) {
        return __half2float(((const half*)bias)[expert]);
    }
    if (biasType == 2) {
        return __bfloat162float(((const __nv_bfloat16*)bias)[expert]);
    }
    return ((const float*)bias)[expert];
}

struct Q4RouterCandidate {
    float key;
    int id;
};

__device__ __forceinline__ bool Q4RouterCandidateBetter(
        const Q4RouterCandidate &a, const Q4RouterCandidate &b) {
    if (a.id < 0) {
        return false;
    }
    if (b.id < 0) {
        return true;
    }
    return a.key != b.key ? a.key > b.key : a.id < b.id;
}

__device__ __forceinline__ void Q4RouterCandidateCompareSwap(
        Q4RouterCandidate &a, Q4RouterCandidate &b) {
    if (Q4RouterCandidateBetter(b, a)) {
        Q4RouterCandidate temp = a;
        a = b;
        b = temp;
    }
}

#ifndef USE_ROCM
// Laguna's sigmoid router has a fixed 256-expert, top-10 shape. Keep the
// transformed row and the TopK scan in one warp so the normal decode path does
// not need shared-memory staging or block-wide synchronization. Exact ties are
// uncommon for model logits; when they occur, reproduce the legacy 64-thread
// merge order below so expert ordering remains compatible.
template <typename T>
__global__ void Q4FusedSigmoidSelectExpert256Top10Kernel(
        const T *logits, const void *bias, int32_t *index, float *score,
        int tokens, int hasBias, int biasType, int needNorm, float routeScale) {
    constexpr int EXPERTS = 256;
    constexpr int TOPK = 10;
    constexpr int LEGACY_THREADS = 64;
    constexpr float NEG_INF = -1.0e30f;
    constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;

    __shared__ float selectedKeys[TOPK];
    __shared__ int selectedIds[TOPK];
    __shared__ float selectedProb[TOPK];
    __shared__ float legacyKeys[LEGACY_THREADS][TOPK];
    __shared__ float legacyIds[LEGACY_THREADS][TOPK];

    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    int lane = threadIdx.x;
    int firstExpert = lane * 8;
    const T *tokenLogits = logits + (size_t)token * EXPERTS;

    float rawLogits[8];
    float probabilities[8];
    float choiceKeys[8];
    float correctionBias[8];
    Q4RouterLoad8(tokenLogits + firstExpert, rawLogits);
    if (hasBias) {
        if (biasType == 1) {
            Q4RouterLoad8((const half*)bias + firstExpert, correctionBias);
        } else if (biasType == 2) {
            Q4RouterLoad8((const __nv_bfloat16*)bias + firstExpert, correctionBias);
        } else {
            Q4RouterLoad8((const float*)bias + firstExpert, correctionBias);
        }
    } else {
#pragma unroll
        for (int part = 0; part < 8; part++) {
            correctionBias[part] = 0.0f;
        }
    }
#pragma unroll
    for (int part = 0; part < 8; part++) {
        float probability = 1.0f / (1.0f + __expf(-rawLogits[part]));
        probabilities[part] = probability;
        choiceKeys[part] = probability + correctionBias[part];
    }

#pragma unroll
    for (int rank = 0; rank < TOPK; rank++) {
        Q4RouterCandidate best = {choiceKeys[0], firstExpert};
#pragma unroll
        for (int part = 1; part < 8; part++) {
            Q4RouterCandidate candidate = {choiceKeys[part], firstExpert + part};
            if (Q4RouterCandidateBetter(candidate, best)) {
                best = candidate;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            Q4RouterCandidate other;
            other.key = __shfl_xor_sync(FULL_WARP_MASK, best.key, mask);
            other.id = __shfl_xor_sync(FULL_WARP_MASK, best.id, mask);
            if (Q4RouterCandidateBetter(other, best)) {
                best = other;
            }
        }

        int owner = best.id >> 3;
        int ownerPart = best.id & 7;
        float probability = probabilities[ownerPart];
        probability = __shfl_sync(FULL_WARP_MASK, probability, owner);
        if (lane == 0) {
            selectedKeys[rank] = best.key;
            selectedIds[rank] = best.id;
            selectedProb[rank] = probability;
        }

        if (lane == owner) {
#pragma unroll
            for (int part = 0; part < 8; part++) {
                if (part == ownerPart) {
                    choiceKeys[part] = NEG_INF;
                }
            }
        }
    }

    __syncwarp(FULL_WARP_MASK);
    float cutoff = lane == 0 ? selectedKeys[TOPK - 1] : 0.0f;
    cutoff = __shfl_sync(FULL_WARP_MASK, cutoff, 0);
    int useLegacyMerge = 0;
#pragma unroll
    for (int part = 0; part < 8; part++) {
        useLegacyMerge |= choiceKeys[part] == cutoff;
    }
    useLegacyMerge = __any_sync(FULL_WARP_MASK, useLegacyMerge);
    if (lane == 0) {
#pragma unroll
        for (int i = 1; i < TOPK; i++) {
            useLegacyMerge |= selectedKeys[i] == selectedKeys[i - 1];
        }
    }
    useLegacyMerge = __shfl_sync(FULL_WARP_MASK, useLegacyMerge, 0);

    if (!useLegacyMerge) {
        if (lane == 0) {
            float selectedSum = 1.0f;
            if (needNorm) {
                selectedSum = 0.0f;
#pragma unroll
                for (int rank = 0; rank < TOPK; rank++) {
                    selectedSum += selectedProb[rank];
                }
            }
            int32_t *tokenIndex = index + (size_t)token * TOPK;
            float *tokenScore = score + (size_t)token * TOPK;
#pragma unroll
            for (int rank = 0; rank < TOPK; rank++) {
                tokenIndex[rank] = selectedIds[rank];
                tokenScore[rank] = selectedProb[rank] / selectedSum * routeScale;
            }
        }
        return;
    }

    // The fast scan marks winners as consumed in choiceKeys. Restore those
    // entries before constructing the exact legacy lists.
#pragma unroll
    for (int rank = 0; rank < TOPK; rank++) {
        int expert = lane == 0 ? selectedIds[rank] : 0;
        float key = lane == 0 ? selectedKeys[rank] : 0.0f;
        expert = __shfl_sync(FULL_WARP_MASK, expert, 0);
        key = __shfl_sync(FULL_WARP_MASK, key, 0);
        int owner = expert >> 3;
        int ownerPart = expert & 7;
        if (lane == owner) {
#pragma unroll
            for (int part = 0; part < 8; part++) {
                if (part == ownerPart) {
                    choiceKeys[part] = key;
                }
            }
        }
    }

    // Populate the same 64 virtual lists as Q4SelectExpertKernel. One
    // physical warp handles two virtual threads per lane; this path is only
    // taken for exact ranking-key ties.
#pragma unroll
    for (int half = 0; half < 2; half++) {
        int virtualTid = lane + half * 32;
#pragma unroll
        for (int rank = 0; rank < TOPK; rank++) {
            legacyKeys[virtualTid][rank] = -1.0e100;
            legacyIds[virtualTid][rank] = -1.0f;
        }
#pragma unroll
        for (int part = 0; part < 4; part++) {
            int expert = virtualTid + part * LEGACY_THREADS;
            int owner = expert >> 3;
            int ownerPart = expert & 7;
            float key = NEG_INF;
#pragma unroll
            for (int sourcePart = 0; sourcePart < 8; sourcePart++) {
                float candidate = __shfl_sync(
                    FULL_WARP_MASK, choiceKeys[sourcePart], owner);
                if (sourcePart == ownerPart) {
                    key = candidate;
                }
            }
#pragma unroll
            for (int rank = 0; rank < TOPK; rank++) {
                if (key > legacyKeys[virtualTid][rank]) {
#pragma unroll
                    for (int shift = TOPK - 1; shift > rank; shift--) {
                        legacyKeys[virtualTid][shift] = legacyKeys[virtualTid][shift - 1];
                        legacyIds[virtualTid][shift] = legacyIds[virtualTid][shift - 1];
                    }
                    legacyKeys[virtualTid][rank] = key;
                    legacyIds[virtualTid][rank] = (float)expert;
                    break;
                }
            }
        }
    }
    __syncwarp(FULL_WARP_MASK);

    for (int stride = 32; stride > 0; stride >>= 1) {
        if (lane < stride) {
            int pos0 = 0;
            int pos1 = 0;
            while (pos0 + pos1 < TOPK) {
                if (legacyKeys[lane][pos0] > legacyKeys[lane + stride][pos1]) {
                    pos0++;
                } else {
                    pos1++;
                }
            }
            pos0--;
            pos1--;
            for (int pos = TOPK - 1; pos >= 0; pos--) {
                if (pos1 < 0 ||
                    (pos0 >= 0 && legacyKeys[lane][pos0] < legacyKeys[lane + stride][pos1])) {
                    legacyKeys[lane][pos] = legacyKeys[lane][pos0];
                    legacyIds[lane][pos] = legacyIds[lane][pos0];
                    pos0--;
                } else {
                    legacyKeys[lane][pos] = legacyKeys[lane + stride][pos1];
                    legacyIds[lane][pos] = legacyIds[lane + stride][pos1];
                    pos1--;
                }
            }
        }
        __syncwarp(FULL_WARP_MASK);
    }

#pragma unroll
    for (int rank = 0; rank < TOPK; rank++) {
        int expert = lane == 0 ? (int)legacyIds[0][rank] : 0;
        expert = __shfl_sync(FULL_WARP_MASK, expert, 0);
        int owner = expert >> 3;
        int ownerPart = expert & 7;
        float probability = probabilities[ownerPart];
        probability = __shfl_sync(FULL_WARP_MASK, probability, owner);
        if (lane == 0) {
            selectedIds[rank] = expert;
            selectedProb[rank] = probability;
        }
    }

    if (lane == 0) {
        float selectedSum = 1.0f;
        if (needNorm) {
            selectedSum = 0.0f;
#pragma unroll
            for (int rank = 0; rank < TOPK; rank++) {
                selectedSum += selectedProb[rank];
            }
        }
        int32_t *tokenIndex = index + (size_t)token * TOPK;
        float *tokenScore = score + (size_t)token * TOPK;
#pragma unroll
        for (int rank = 0; rank < TOPK; rank++) {
            tokenIndex[rank] = selectedIds[rank];
            tokenScore[rank] = selectedProb[rank] / selectedSum * routeScale;
        }
    }
}

template <bool Softmax, int Experts, int TopK, bool Sigmoid = false, bool BatchSoftmax = false>
__global__ void Q4SelectExpertFixedTopKKernel(const float *logits, const float *bias, int32_t *index,
                                                   float *score, int hasBias, int needNorm, float routeScale) {
    q4core::cuda::SelectExpertFixedRow<Softmax, Experts, TopK, Sigmoid, BatchSoftmax>(
        logits, bias, index, score, hasBias, needNorm, routeScale);
}

#ifndef USE_ROCM

namespace {
// Sort one warp's 32 keys, then merge the upper halves. Keeping 16 per
// warp preserves the ninth key, needed to detect a tie across the cutoff.
template<bool WaitPdl = false>
__global__ void SelectExpertEightRows(const float *probability, const float *bias,
        int32_t *ids, float *scores, int normalize, float scale) {
    constexpr int top = 8, experts = 256;
    const int row = blockIdx.x, thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    const float biasVal = bias ? bias[thread] : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (WaitPdl) {
        cudaGridDependencySynchronize();
    }
    // The verify expert can initialize its per-CTA barriers and tensor memory
    // before its grid dependency wait, while this CTA selects the routes.
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    probability += row * experts;
    ids += row * top;
    scores += row * top;
    float key = probability[thread] + biasVal;
    if (!isfinite(key)) key = -FLT_MAX;
    int id = thread;
    auto exchange = [&](int distance, bool keepHigh) {
        const float other = __shfl_xor_sync(0xffffffffu, key, distance);
        const int otherId = __shfl_xor_sync(0xffffffffu, id, distance);
        const bool higher = other > key || (other == key && otherId < id);
        if (higher == keepHigh) {
            key = other;
            id = otherId;
        }
    };
#pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
        for (int d = width / 2; d; d /= 2)
            exchange(d, ((lane & width) == 0) == ((lane & d) == 0));
    }

    __shared__ float keys[8][16];
    __shared__ int indices[8][16];
    if (lane < 16) {
        keys[warp][lane] = key;
        indices[warp][lane] = id;
    }
    __syncthreads();
#pragma unroll
    for (int stride = 1; stride < 8; stride *= 2) {
        if (warp % (2 * stride) == 0) {
            const int source = lane < 16 ? warp : warp + stride;
            const int position = lane < 16 ? lane : 31 - lane;
            key = keys[source][position];
            id = indices[source][position];
#pragma unroll
            for (int d = 16; d; d /= 2) exchange(d, (lane & d) == 0);
            if (lane < 16) {
                keys[warp][lane] = key;
                indices[warp][lane] = id;
            }
        }
        __syncthreads();
    }
    if (warp != 0) return;
    const float next = __shfl_down_sync(0xffffffffu, key, 1);
    if (__any_sync(0xffffffffu, lane < top && key == next)) {
        __shared__ q4core::cuda::RouterTopKScratch<top> fallback;
        q4core::cuda::SelectRouterTopK<experts, top>(
            probability, bias, ids, scores, bias ? 1 : 0, normalize, scale, fallback);
        return;
    }
    float value = probability[id];
    if (!isfinite(value)) value = 0.f;
    float sum = 1.f;
    if (normalize) {
        sum = 0.f;
#pragma unroll
        for (int i = 0; i < top; ++i) sum += __shfl_sync(0xffffffffu, value, i);
        if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.f;
    }
    if (lane < top) {
        ids[lane] = id;
        scores[lane] = value / sum * scale;
    }
}
}

#endif


#endif

__device__ __forceinline__ void Q4WriteNormalizedLogitsTop8(
        float key, int expert, int lane,
        int32_t *tokenIndex, float *tokenScore, float routeScale) {
    constexpr int TOPK = 8;
    constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;
    float maxKey = __shfl_sync(FULL_WARP_MASK, key, 0);
    float selected = lane < TOPK ? expf(key - maxKey) : 0.0f;
    float selectedSum = selected;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        selectedSum +=
            __shfl_down_sync(FULL_WARP_MASK, selectedSum, offset);
    }
    selectedSum =
        __shfl_sync(FULL_WARP_MASK, selectedSum, 0);
    if (lane < TOPK) {
        tokenIndex[lane] = expert;
        tokenScore[lane] = selected / selectedSum * routeScale;
    }
}

// Reproduce the original 64-thread SelectExpert merge tree with one physical
// warp.  This is only needed when equal routing keys make a fixed total-order
// comparator insufficient: the legacy tie order depends on how candidates are
// distributed across the merge tree.
template <typename T>
__device__ __forceinline__ void Q4WriteLegacyNormalizedLogitsTop8(
        const T *tokenLogits, int lane,
        float *legacyKeys, int *legacyIds,
        int32_t *tokenIndex, float *tokenScore, float routeScale) {
    constexpr int THREADS = 64;
    constexpr int TOPK = 8;
    constexpr float NEG_INF = -1.0e30f;
    constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;

    // Each physical lane initializes the two logical selector threads that
    // occupied the same lane in the original two-warp implementation.
#pragma unroll
    for (int logicalThread = lane; logicalThread < THREADS;
         logicalThread += 32) {
#pragma unroll
        for (int rank = 0; rank < TOPK; rank++) {
            legacyKeys[logicalThread * TOPK + rank] = -1.0e100;
            legacyIds[logicalThread * TOPK + rank] = -1;
        }
#pragma unroll
        for (int part = 0; part < 4; part++) {
            int expert = logicalThread + part * THREADS;
            float key = Q4RouterLogitToFloat(tokenLogits[expert]);
#pragma unroll
            for (int rank = 0; rank < TOPK; rank++) {
                int offset = logicalThread * TOPK + rank;
                if (key > legacyKeys[offset]) {
#pragma unroll
                    for (int shift = TOPK - 1; shift > rank; shift--) {
                        int dst = logicalThread * TOPK + shift;
                        legacyKeys[dst] = legacyKeys[dst - 1];
                        legacyIds[dst] = legacyIds[dst - 1];
                    }
                    legacyKeys[offset] = key;
                    legacyIds[offset] = expert;
                    break;
                }
            }
        }
    }
    __syncwarp(FULL_WARP_MASK);

    int row0 = lane * TOPK;
    int row1 = (lane + 32) * TOPK;
    int pos0 = 0;
    int pos1 = 0;
    while (pos0 + pos1 < TOPK) {
        if (legacyKeys[row0 + pos0] > legacyKeys[row1 + pos1]) {
            pos0++;
        } else {
            pos1++;
        }
    }
    pos0--;
    pos1--;
    for (int pos = TOPK - 1; pos >= 0; pos--) {
        if (pos1 < 0 ||
            (pos0 >= 0 && legacyKeys[row0 + pos0] < legacyKeys[row1 + pos1])) {
            legacyKeys[row0 + pos] = legacyKeys[row0 + pos0];
            legacyIds[row0 + pos] = legacyIds[row0 + pos0];
            pos0--;
        } else {
            legacyKeys[row0 + pos] = legacyKeys[row1 + pos1];
            legacyIds[row0 + pos] = legacyIds[row1 + pos1];
            pos1--;
        }
    }
    __syncwarp(FULL_WARP_MASK);

    for (int stride = 16; stride > 0; stride >>= 1) {
        if (lane < stride) {
            row0 = lane * TOPK;
            row1 = (lane + stride) * TOPK;
            pos0 = 0;
            pos1 = 0;
            while (pos0 + pos1 < TOPK) {
                if (legacyKeys[row0 + pos0] > legacyKeys[row1 + pos1]) {
                    pos0++;
                } else {
                    pos1++;
                }
            }
            pos0--;
            pos1--;
            for (int pos = TOPK - 1; pos >= 0; pos--) {
                if (pos1 < 0 ||
                    (pos0 >= 0 &&
                     legacyKeys[row0 + pos0] < legacyKeys[row1 + pos1])) {
                    legacyKeys[row0 + pos] = legacyKeys[row0 + pos0];
                    legacyIds[row0 + pos] = legacyIds[row0 + pos0];
                    pos0--;
                } else {
                    legacyKeys[row0 + pos] = legacyKeys[row1 + pos1];
                    legacyIds[row0 + pos] = legacyIds[row1 + pos1];
                    pos1--;
                }
            }
        }
        __syncwarp(FULL_WARP_MASK);
    }

    int expert = lane < TOPK ? legacyIds[lane] : -1;
    float key = lane < TOPK ?
        Q4RouterLogitToFloat(tokenLogits[expert]) : NEG_INF;
    Q4WriteNormalizedLogitsTop8(
        key, expert, lane, tokenIndex, tokenScore, routeScale);
}

// Pack a finite FP16 logit and a deterministic equal-key priority into one
// sortable integer. Ambiguous top-k ties are detected and sent through the
// exact legacy merge path below.
__device__ __forceinline__ uint32_t Q4PackFp16RouterCandidate(
        half key, int expert) {
    uint32_t bits = __half_as_ushort(key);
    // The float comparator treats +0 and -0 as equal.
    if ((bits & 0x7fffu) == 0) {
        bits = 0;
    }
    uint32_t ordered =
        (bits & 0x8000u) ? (~bits & 0xffffu) : (bits ^ 0x8000u);
    int selectorThread = expert & 63;
    int reversedThread =
        __brev((unsigned int)selectorThread) >> 26;
    int selectorPart = expert >> 6;
    uint32_t tiePriority =
        (uint32_t)((reversedThread << 2) | (3 - selectorPart));
    return (ordered << 16) | (tiePriority << 8) |
           (uint32_t)expert;
}

__device__ __forceinline__ void Q4PackedRouterCompareSwap(
        uint32_t &a, uint32_t &b) {
    if (b > a) {
        uint32_t temp = a;
        a = b;
        b = temp;
    }
}

// FP16 no-bias Qwen3.5 router specialization.  One warp owns one token and
// ranks all 256 logits in registers.  Distinct top-k values avoid the generic
// two-warp merge; ambiguous ties use the exact legacy merge in the same block.
// The kernel has no cross-CTA state, so it remains safe under CUDA Graph replay
// and concurrent tokens.
__global__ __launch_bounds__(32)
void Q4FusedSoftmaxSelectExpertFp16Packed256Top8Kernel(
        const half *logits, int32_t *index, float *score,
        int tokens, float routeScale) {
    constexpr int EXPERTS = 256;
    constexpr int TOPK = 8;
    constexpr float NEG_INF = -1.0e30f;
    constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;

    __shared__ float legacyKeys[64][TOPK];
    __shared__ int legacyIds[64][TOPK];

    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    int lane = threadIdx.x;
    const half *tokenLogits = logits + (size_t)token * EXPERTS;

    uint32_t local[8];
#pragma unroll
    for (int part = 0; part < 8; part++) {
        int expert = lane + part * 32;
        local[part] =
            Q4PackFp16RouterCandidate(tokenLogits[expert], expert);
    }

    // Sort each lane's eight candidates in descending order.
    Q4PackedRouterCompareSwap(local[0], local[1]);
    Q4PackedRouterCompareSwap(local[2], local[3]);
    Q4PackedRouterCompareSwap(local[4], local[5]);
    Q4PackedRouterCompareSwap(local[6], local[7]);
    Q4PackedRouterCompareSwap(local[0], local[2]);
    Q4PackedRouterCompareSwap(local[1], local[3]);
    Q4PackedRouterCompareSwap(local[4], local[6]);
    Q4PackedRouterCompareSwap(local[5], local[7]);
    Q4PackedRouterCompareSwap(local[1], local[2]);
    Q4PackedRouterCompareSwap(local[5], local[6]);
    Q4PackedRouterCompareSwap(local[0], local[4]);
    Q4PackedRouterCompareSwap(local[3], local[7]);
    Q4PackedRouterCompareSwap(local[1], local[5]);
    Q4PackedRouterCompareSwap(local[2], local[6]);
    Q4PackedRouterCompareSwap(local[1], local[4]);
    Q4PackedRouterCompareSwap(local[3], local[6]);
    Q4PackedRouterCompareSwap(local[2], local[4]);
    Q4PackedRouterCompareSwap(local[3], local[5]);
    Q4PackedRouterCompareSwap(local[3], local[4]);

    int selectedExpert = -1;
    float selectedKey = NEG_INF;
#pragma unroll
    for (int rank = 0; rank < TOPK + 1; rank++) {
        uint32_t best = local[0];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            uint32_t other =
                __shfl_down_sync(FULL_WARP_MASK, best, offset);
            if (lane + offset < 32 && other > best) {
                best = other;
            }
        }
        uint32_t winner =
            __shfl_sync(FULL_WARP_MASK, best, 0);
        int winnerExpert = (int)(winner & 0xffu);
        if (lane == rank) {
            selectedExpert = winnerExpert;
            selectedKey =
                Q4RouterLogitToFloat(tokenLogits[winnerExpert]);
        }
        if (local[0] == winner) {
#pragma unroll
            for (int part = 0; part < 7; part++) {
                local[part] = local[part + 1];
            }
            local[7] = 0;
        }
    }

    bool ambiguous = false;
#pragma unroll
    for (int i = 1; i < TOPK; i++) {
        float keyI = __shfl_sync(FULL_WARP_MASK, selectedKey, i);
#pragma unroll
        for (int j = 0; j < i; j++) {
            float keyJ = __shfl_sync(FULL_WARP_MASK, selectedKey, j);
            ambiguous |= keyI == keyJ;
        }
    }
    ambiguous |=
        __shfl_sync(FULL_WARP_MASK, selectedKey, TOPK) ==
        __shfl_sync(FULL_WARP_MASK, selectedKey, TOPK - 1);

    int32_t *tokenIndex = index + (size_t)token * TOPK;
    float *tokenScore = score + (size_t)token * TOPK;
    if (ambiguous) {
        Q4WriteLegacyNormalizedLogitsTop8(
            tokenLogits, lane, &legacyKeys[0][0], &legacyIds[0][0],
            tokenIndex, tokenScore, routeScale);
    } else {
        Q4WriteNormalizedLogitsTop8(
            selectedKey, selectedExpert, lane,
            tokenIndex, tokenScore, routeScale);
    }
}

// Qwen3.5 batch-1 decode specialization for 256 experts and top-8.  The
// correction-bias path retains the full shared-memory softmax.  Without a bias,
// ranking can use logits directly; when selected scores are normalized, the
// global softmax denominator cancels, so only the winning eight need expf.
// Equal-key ordering follows the original 64-thread SelectExpert merge tree.
// 256-thread (8-warp bitonic) fused Softmax + Top-8 router for 256 experts (SM80+).
// Each thread handles 1 expert; when scores are normalized and unbiased, ranking uses
// logits directly and only the 8 winners compute expf. Exact ties at rank 7==8 fall back
// to SelectRouterTopK with full softmax probabilities.
template <typename T>
__device__ __noinline__ void Q4WriteLegacyNormalizedLogitsTop8Parallel64(
        const T * __restrict__ tokenLogits, int tid,
        float *legacyKeys, int *legacyIds,
        int32_t * __restrict__ tokenIndex, float * __restrict__ tokenScore, float routeScale) {
    constexpr int THREADS = 64;
    constexpr int TOPK = 8;
    constexpr float NEG_INF = -1.0e30f;
    if (tid < THREADS) {
        float k[4] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
        int id[4] = {-1, -1, -1, -1};
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int expert = tid + part * THREADS;
            const float key = Q4RouterLogitToFloat(tokenLogits[expert]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (key > k[r]) {
#pragma unroll
                    for (int s = 3; s > r; --s) { k[s] = k[s - 1]; id[s] = id[s - 1]; }
                    k[r] = key;
                    id[r] = expert;
                    break;
                }
            }
        }
        const int base = tid * TOPK;
#pragma unroll
        for (int r = 0; r < 4; ++r) { legacyKeys[base + r] = k[r]; legacyIds[base + r] = id[r]; }
#pragma unroll
        for (int r = 4; r < TOPK; ++r) { legacyKeys[base + r] = -CUDART_INF_F; legacyIds[base + r] = -1; }
    }
    __syncthreads();
    if (tid < 32) {
        const int lane = tid;
#pragma unroll
        for (int stride = 32; stride > 0; stride >>= 1) {
            if (lane < stride) {
                const int row0 = lane * TOPK;
                const int row1 = (lane + stride) * TOPK;
                int pos0 = 0, pos1 = 0;
                while (pos0 + pos1 < TOPK) {
                    if (legacyKeys[row0 + pos0] > legacyKeys[row1 + pos1]) pos0++;
                    else pos1++;
                }
                pos0--; pos1--;
                for (int pos = TOPK - 1; pos >= 0; pos--) {
                    if (pos1 < 0 || (pos0 >= 0 && legacyKeys[row0 + pos0] < legacyKeys[row1 + pos1])) {
                        legacyKeys[row0 + pos] = legacyKeys[row0 + pos0];
                        legacyIds[row0 + pos] = legacyIds[row0 + pos0];
                        pos0--;
                    } else {
                        legacyKeys[row0 + pos] = legacyKeys[row1 + pos1];
                        legacyIds[row0 + pos] = legacyIds[row1 + pos1];
                        pos1--;
                    }
                }
            }
            __syncwarp(0xffffffffu);
        }
        const int expert = lane < TOPK ? legacyIds[lane] : -1;
        const float key = lane < TOPK ? Q4RouterLogitToFloat(tokenLogits[expert]) : NEG_INF;
        Q4WriteNormalizedLogitsTop8(key, expert, lane, tokenIndex, tokenScore, routeScale);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename T, int BLOCK_THREADS, bool NORMALIZE_SELECTED_LOGITS>
__device__ __forceinline__ void Q4FusedSoftmaxSelectExpert256Top8Row(
        const T *logits, const float *bias, int32_t *index, float *score,
        int tokens, int hasBias, int needNorm, float routeScale);

template <typename T, bool LEGACY_SCORES = false>
__global__ __launch_bounds__(256)
void Q4FusedSoftmaxSelectExpert256Top8BitonicKernel(
        const T * __restrict__ logits, int32_t * __restrict__ indices,
        float * __restrict__ scores, int tokens, float routeScale) {
    constexpr int top = 8, experts = 256;
    const int row = blockIdx.x;
    if (row >= tokens) return;
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const T *rowLogits = logits + size_t(row) * experts;
    int32_t *ids = indices + size_t(row) * top;
    float *outScores = scores + size_t(row) * top;

    float key = Q4RouterLogitToFloat(rowLogits[thread]);
    if constexpr (LEGACY_SCORES) {
        // The generic selector uses -1e30 as its exhausted-list sentinel.
        if (__syncthreads_or(!isfinite(key) || key <= -1.0e30f)) {
            Q4FusedSoftmaxSelectExpert256Top8Row<T,256,true>(
                logits, nullptr, indices, scores, tokens, 0, 1, routeScale);
            return;
        }
    }
    if (!isfinite(key)) key = -FLT_MAX;
    int id = thread;

    auto exchange = [&](int distance, bool keepHigh) {
        const float other = __shfl_xor_sync(0xffffffffu, key, distance);
        const int otherId = __shfl_xor_sync(0xffffffffu, id, distance);
        const bool higher = other > key || (other == key && otherId < id);
        if (higher == keepHigh) {
            key = other;
            id = otherId;
        }
    };
#pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
        for (int d = width / 2; d; d /= 2)
            exchange(d, ((lane & width) == 0) == ((lane & d) == 0));
    }

    __shared__ float keys[8][16];
    __shared__ int idxBuf[8][16];
    if (lane < 16) {
        keys[warp][lane] = key;
        idxBuf[warp][lane] = id;
    }
    __syncthreads();
#pragma unroll
    for (int stride = 1; stride < 8; stride *= 2) {
        if (warp % (2 * stride) == 0) {
            const int source = lane < 16 ? warp : warp + stride;
            const int position = lane < 16 ? lane : 31 - lane;
            key = keys[source][position];
            id = idxBuf[source][position];
#pragma unroll
            for (int d = 16; d; d /= 2) exchange(d, (lane & d) == 0);
            if (lane < 16) {
                keys[warp][lane] = key;
                idxBuf[warp][lane] = id;
            }
        }
        __syncthreads();
    }
    __shared__ int sHasTie;
    if (warp == 0) {
        const float next = __shfl_down_sync(0xffffffffu, key, 1);
        const int hasTie = __any_sync(0xffffffffu, (LEGACY_SCORES ? lane < top : lane == top - 1) && key == next) ? 1 : 0;
        if (lane == 0) sHasTie = hasTie;
    }
    __syncthreads();
    if (sHasTie) {
        __shared__ float legacyKeys[64 * top];
        __shared__ int legacyIds[64 * top];
        if constexpr (LEGACY_SCORES) {
            if (warp == 0) {
                Q4WriteLegacyNormalizedLogitsTop8(
                    rowLogits, lane, legacyKeys, legacyIds, ids, outScores, routeScale);
            }
        } else {
            Q4WriteLegacyNormalizedLogitsTop8Parallel64(
                rowLogits, thread, legacyKeys, legacyIds, ids, outScores, routeScale);
        }
        return;
    }
    if constexpr (LEGACY_SCORES) {
        if (warp == 0) {
            Q4WriteNormalizedLogitsTop8(key, id, lane, ids, outScores, routeScale);
        }
        return;
    }
    if (warp == 0) {
        const float maxKey = __shfl_sync(0xffffffffu, key, 0);
        float value = (lane < top && isfinite(key)) ? expf(key - maxKey) : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < top; ++i) sum += __shfl_sync(0xffffffffu, value, i);
        if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
        if (lane < top) {
            ids[lane] = id;
            outScores[lane] = value / sum * routeScale;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// 1-warp-per-token exact softmax+top8 for 256 experts (SM80+ general path, SM90+ PDL).
// Zero shared memory, zero __syncthreads(), coalesced float4 loads, exact tie detection
// with identical legacy tie-breaking fallback.
template <typename T>
__device__ __noinline__ void Q4Router256Top8LegacyTieFallback(
        const T * __restrict__ rowLogits, int32_t * __restrict__ ids,
        float * __restrict__ outScores, float routeScale, int lane) {
    constexpr int TOPK = 8;
    float cKey[2][TOPK];
    int cId[2][TOPK];
    for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
        const int sel = lane + halfIdx * 32;
#pragma unroll
        for (int rank = 0; rank < TOPK; ++rank) {
            cKey[halfIdx][rank] = -CUDART_INF_F;
            cId[halfIdx][rank] = -1;
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int expert = sel + p * 64;
            const float key = Q4RouterLogitToFloat(rowLogits[expert]);
#pragma unroll
            for (int rank = 0; rank < TOPK; ++rank) {
                if (key > cKey[halfIdx][rank]) {
#pragma unroll
                    for (int shift = TOPK - 1; shift > rank; --shift) {
                        cKey[halfIdx][shift] = cKey[halfIdx][shift - 1];
                        cId[halfIdx][shift] = cId[halfIdx][shift - 1];
                    }
                    cKey[halfIdx][rank] = key;
                    cId[halfIdx][rank] = expert;
                    break;
                }
            }
        }
    }
    auto mergeLegacy = [](float (&aK)[TOPK], int (&aI)[TOPK], const float (&bK)[TOPK], const int (&bI)[TOPK]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        // Compare the left list with the reversed right list. Strict comparison
        // gives the right side the last slot on a tie, as in the serial merge.
        float keys[TOPK];
        int entries[TOPK];
#pragma unroll
        for (int i = 0; i < TOPK; ++i) {
            const int j = TOPK - 1 - i;
            const bool left = aK[i] > bK[j];
            keys[i] = left ? aK[i] : bK[j];
            entries[i] = left ? (i << 9) | (aI[i] + 1) : ((TOPK + j) << 9) | (bI[j] + 1);
        }
        // The survivors form a bitonic sequence. Within an equal-value run
        // the legacy output places the retained left entries first.
#pragma unroll
        for (int d = TOPK / 2; d > 0; d /= 2) {
#pragma unroll
            for (int pair = 0; pair < TOPK / 2; ++pair) {
                const int i = (pair / d) * (2 * d) + pair % d, j = i + d;
                const float a = keys[i], b = keys[j];
                const int x = entries[i], y = entries[j];
                const bool swap = a < b || (a == b && x > y);
                keys[i] = swap ? b : a;
                keys[j] = swap ? a : b;
                entries[i] = swap ? y : x;
                entries[j] = swap ? x : y;
            }
        }
#pragma unroll
        for (int i = 0; i < TOPK; ++i) {
            aK[i] = keys[i];
            aI[i] = (entries[i] & 511) - 1;
        }
#else
        int pos0 = 0, pos1 = 0;
        while (pos0 + pos1 < TOPK) {
            if (aK[pos0] > bK[pos1]) pos0++;
            else pos1++;
        }
        pos0--;
        pos1--;
        float mK[TOPK];
        int mI[TOPK];
        for (int pos = TOPK - 1; pos >= 0; --pos) {
            if (pos1 < 0 || (pos0 >= 0 && aK[pos0] < bK[pos1])) {
                mK[pos] = aK[pos0];
                mI[pos] = aI[pos0];
                pos0--;
            } else {
                mK[pos] = bK[pos1];
                mI[pos] = bI[pos1];
                pos1--;
            }
        }
#pragma unroll
        for (int k = 0; k < TOPK; ++k) { aK[k] = mK[k]; aI[k] = mI[k]; }
#endif
    };
    mergeLegacy(cKey[0], cId[0], cKey[1], cId[1]);
    for (int off = 16; off > 0; off >>= 1) {
        float oK[TOPK]; int oI[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            oK[k] = __shfl_down_sync(0xffffffffu, cKey[0][k], off);
            oI[k] = __shfl_down_sync(0xffffffffu, cId[0][k], off);
        }
        if (lane < off) {
            mergeLegacy(cKey[0], cId[0], oK, oI);
        }
    }
    if (lane == 0) {
        const float mx = cKey[0][0];
        float ex[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            ex[k] = expf(cKey[0][k] - mx);
        }
        // Match Q4WriteNormalizedLogitsTop8 __shfl_down_sync(16,8,4,2,1) reduction order exactly.
        const float s04 = ex[0] + ex[4];
        const float s15 = ex[1] + ex[5];
        const float s26 = ex[2] + ex[6];
        const float s37 = ex[3] + ex[7];
        const float s = (s04 + s26) + (s15 + s37);
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            ids[k] = cId[0][k];
            outScores[k] = ex[k] / s * routeScale;
        }
    }
}

__device__ __forceinline__ uint64_t Q4PackRouter256Key(float v, int eid) {
    if (!isfinite(v)) v = -1.0e38f;
    v = v + 0.0f; // normalize -0.0f -> +0.0f so == matches bit equality
    uint32_t u = __float_as_uint(v);
    u ^= (u >> 31) ? 0xffffffffu : 0x80000000u;
    return (uint64_t(u) << 9) | uint64_t(255 - eid);
}

__device__ __forceinline__ float Q4UnpackRouter256Val(uint64_t key) {
    uint32_t u = uint32_t(key >> 9);
    u ^= (u & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(u);
}

template <typename T, bool PDL = false>
__global__ __launch_bounds__(32)
void Q4FusedSoftmaxSelectExpert256Top8WarpKernel(
        const T * __restrict__ logits, int32_t * __restrict__ index,
        float * __restrict__ score, int tokens, float routeScale) {
    constexpr int TOPK = 8;
    const int token = blockIdx.x;
    if (token >= tokens) return;
    const int lane = threadIdx.x;
    const T *rowLogits = logits + (size_t)token * 256;
    int32_t *ids = index + (size_t)token * TOPK;
    float *outScores = score + (size_t)token * TOPK;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif

    uint64_t k0, k1, k2, k3, k4, k5, k6, k7;
    if constexpr (std::is_same_v<T, float>) {
        const float4 v0 = reinterpret_cast<const float4 *>(rowLogits)[lane];
        const float4 v1 = reinterpret_cast<const float4 *>(rowLogits)[lane + 32];
        k0 = Q4PackRouter256Key(v0.x, lane * 4 + 0);
        k1 = Q4PackRouter256Key(v0.y, lane * 4 + 1);
        k2 = Q4PackRouter256Key(v0.z, lane * 4 + 2);
        k3 = Q4PackRouter256Key(v0.w, lane * 4 + 3);
        k4 = Q4PackRouter256Key(v1.x, 128 + lane * 4 + 0);
        k5 = Q4PackRouter256Key(v1.y, 128 + lane * 4 + 1);
        k6 = Q4PackRouter256Key(v1.z, 128 + lane * 4 + 2);
        k7 = Q4PackRouter256Key(v1.w, 128 + lane * 4 + 3);
    } else if constexpr (std::is_same_v<T, half>) {
        // Specialized 32-bit key ((orderedFp16 << 8) | (255 - id)) + SM80+ redux.sync.max.u32.
        const uint4 raw = reinterpret_cast<const uint4 *>(rowLogits)[lane];
        const uint16_t *h16 = reinterpret_cast<const uint16_t *>(&raw);
        const int base = lane * 8;
        auto packH = [](uint16_t rawBits, int id) -> uint32_t {
            uint32_t bits = static_cast<uint32_t>(rawBits);
            if (bits == 0x8000u) bits = 0u;
            const uint32_t ordered = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits | 0x8000u);
            return (ordered << 8) | static_cast<uint32_t>(255 - id);
        };
        uint32_t u0 = packH(h16[0], base + 0), u1 = packH(h16[1], base + 1);
        uint32_t u2 = packH(h16[2], base + 2), u3 = packH(h16[3], base + 3);
        uint32_t u4 = packH(h16[4], base + 4), u5 = packH(h16[5], base + 5);
        uint32_t u6 = packH(h16[6], base + 6), u7 = packH(h16[7], base + 7);
        auto cswap32 = [](uint32_t &a, uint32_t &b) {
            const uint32_t hi = max(a, b);
            const uint32_t lo = min(a, b);
            a = hi; b = lo;
        };
        cswap32(u0, u1); cswap32(u2, u3); cswap32(u4, u5); cswap32(u6, u7);
        cswap32(u0, u2); cswap32(u1, u3); cswap32(u4, u6); cswap32(u5, u7);
        cswap32(u1, u2); cswap32(u5, u6); cswap32(u0, u4); cswap32(u3, u7);
        cswap32(u1, u5); cswap32(u2, u6);
        cswap32(u1, u4); cswap32(u3, u6);
        cswap32(u2, u4); cswap32(u3, u5);
        cswap32(u3, u4);

        float myTopVal = -1.0e38f;
        int myTopId = 256;
#pragma unroll
        for (int step = 0; step < TOPK; ++step) {
            uint32_t wK = u0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(wK) : "r"(u0));
#else
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                wK = max(wK, __shfl_xor_sync(0xffffffffu, wK, d));
            }
#endif
            if (u0 == wK) {
                u0 = u1; u1 = u2; u2 = u3; u3 = u4;
                u4 = u5; u5 = u6; u6 = u7; u7 = 0u;
            }
            if (lane == step) {
                const uint32_t ordered = wK >> 8;
                const uint32_t bits = (ordered & 0x8000u) ? (ordered & 0x7fffu) : (~ordered & 0xffffu);
                myTopVal = __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
                myTopId = 255 - int(wK & 0xffu);
            }
        }
        Q4WriteNormalizedLogitsTop8(
            lane < TOPK ? myTopVal : -1.0e30f,
            lane < TOPK ? myTopId : -1,
            lane, ids, outScores, routeScale);
        return;
    } else {
        k0 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[0 * 32 + lane]), 0 * 32 + lane);
        k1 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[1 * 32 + lane]), 1 * 32 + lane);
        k2 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[2 * 32 + lane]), 2 * 32 + lane);
        k3 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[3 * 32 + lane]), 3 * 32 + lane);
        k4 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[4 * 32 + lane]), 4 * 32 + lane);
        k5 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[5 * 32 + lane]), 5 * 32 + lane);
        k6 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[6 * 32 + lane]), 6 * 32 + lane);
        k7 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[7 * 32 + lane]), 7 * 32 + lane);
    }

    // Optimal 19-comparator 8-element descending sort network (zero branches, all registers)
    auto cswap = [](uint64_t &a, uint64_t &b) {
        const uint64_t hi = a > b ? a : b;
        const uint64_t lo = a > b ? b : a;
        a = hi; b = lo;
    };
    cswap(k0, k1); cswap(k2, k3); cswap(k4, k5); cswap(k6, k7);
    cswap(k0, k2); cswap(k1, k3); cswap(k4, k6); cswap(k5, k7);
    cswap(k1, k2); cswap(k5, k6); cswap(k0, k4); cswap(k3, k7);
    cswap(k1, k5); cswap(k2, k6);
    cswap(k1, k4); cswap(k3, k6);
    cswap(k2, k4); cswap(k3, k5);
    cswap(k3, k4);

    float myTopVal = -1.0e38f;
    int myTopId = 256;
    uint32_t prevValBits = 0u;
    bool hasTie = false;

#pragma unroll
    for (int step = 0; step <= TOPK; ++step) {
        uint64_t wK = k0;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const uint64_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
            if (oK > wK) wK = oK;
        }
        if (step < TOPK) {
            if (k0 == wK) {
                k0 = k1; k1 = k2; k2 = k3; k3 = k4;
                k4 = k5; k5 = k6; k6 = k7; k7 = 0ull;
            }
            if (lane == step) {
                myTopVal = Q4UnpackRouter256Val(wK);
                myTopId = 255 - int(wK & 511ull);
            }
            if (step == TOPK - 1) prevValBits = uint32_t(wK >> 9);
        } else {
            hasTie = (uint32_t(wK >> 9) == prevValBits);
        }
    }

    if (__builtin_expect(hasTie, 0)) {
        Q4Router256Top8LegacyTieFallback(rowLogits, ids, outScores, routeScale, lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
    const float value = (lane < TOPK && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
    float sum = value;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
    if (lane < TOPK) {
        ids[lane] = myTopId;
        outScores[lane] = value / sum * routeScale;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename T, int BLOCK_THREADS, bool NORMALIZE_SELECTED_LOGITS>
__device__ __forceinline__ void Q4FusedSoftmaxSelectExpert256Top8Row(
        const T *logits, const float *bias, int32_t *index, float *score,
        int tokens, int hasBias, int needNorm, float routeScale) {
    constexpr int THREADS = 64;
    constexpr int EXPERTS = 256;
    constexpr int TOPK = 8;
    constexpr int CANDIDATES = TOPK + 1;
    constexpr float NEG_INF = -1.0e30f;
    static_assert(BLOCK_THREADS >= THREADS &&
                      BLOCK_THREADS <= EXPERTS &&
                      EXPERTS % BLOCK_THREADS == 0,
                  "router block width must divide 256 and cover 64 selectors");

    __shared__ float reduceData[THREADS];
    __shared__ float probabilities[EXPERTS];
    __shared__ float maxValue;
    __shared__ float sumValue;
    __shared__ float warpTopKeys[2][CANDIDATES];
    __shared__ int warpTopIds[2][CANDIDATES];
    __shared__ float standardTopKeys[CANDIDATES];
    __shared__ int standardTopIds[CANDIDATES];
    __shared__ float legacyKeys[THREADS][TOPK];
    __shared__ int legacyIds[THREADS][TOPK];
    __shared__ int useLegacyMerge;

    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const T *tokenLogits = logits + (size_t)token * EXPERTS;

    // Use all 256 threads for the expensive exponential while preserving the
    // old 64-thread softmax reduction tree exactly.  Each of the first 64
    // threads still combines experts tid + {0, 64, 128, 192} in the original
    // order, so scores and close correction-bias boundaries remain unchanged.
#pragma unroll
    for (int expert = tid; expert < EXPERTS; expert += BLOCK_THREADS) {
        probabilities[expert] =
            Q4RouterLogitToFloat(tokenLogits[expert]);
    }
    __syncthreads();

    float localMax = NEG_INF;
    if constexpr (!NORMALIZE_SELECTED_LOGITS) {
        if (tid < THREADS) {
#pragma unroll
            for (int part = 0; part < 4; part++) {
                int expert = tid + part * THREADS;
                localMax = fmaxf(localMax, probabilities[expert]);
            }
            reduceData[tid] = localMax;
        }
        __syncthreads();
        if (warp == 0) {
            float reducedMax = fmaxf(localMax, reduceData[lane + 32]);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other =
                    __shfl_down_sync(0xffffffffu, reducedMax, offset);
                if (lane < offset) {
                    reducedMax = fmaxf(reducedMax, other);
                }
            }
            if (lane == 0) {
                maxValue = reducedMax;
            }
        }
        __syncthreads();

#pragma unroll
        for (int expert = tid; expert < EXPERTS;
             expert += BLOCK_THREADS) {
            probabilities[expert] =
                expf(probabilities[expert] - maxValue);
        }
        __syncthreads();

        float localSum = 0.0f;
        if (tid < THREADS) {
#pragma unroll
            for (int part = 0; part < 4; part++) {
                localSum += probabilities[tid + part * THREADS];
            }
            reduceData[tid] = localSum;
        }
        __syncthreads();
        if (warp == 0) {
            float reducedSum = localSum + reduceData[lane + 32];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other =
                    __shfl_down_sync(0xffffffffu, reducedSum, offset);
                if (lane < offset) {
                    reducedSum += other;
                }
            }
            if (lane == 0) {
                sumValue =
                    fabsf(reducedSum) < 1.0e-6f ? 1.0e-4f : reducedSum;
            }
        }
        __syncthreads();

#pragma unroll
        for (int expert = tid; expert < EXPERTS;
             expert += BLOCK_THREADS) {
            probabilities[expert] /= sumValue;
        }
        __syncthreads();
    }

    Q4RouterCandidate local[4];
    if (tid < THREADS) {
#pragma unroll
        for (int part = 0; part < 4; part++) {
            int expert = tid + part * THREADS;
            if constexpr (NORMALIZE_SELECTED_LOGITS) {
                local[part].key = probabilities[expert];
            } else {
                local[part].key =
                    probabilities[expert] +
                    (hasBias ? bias[expert] : 0.0f);
            }
            local[part].id = expert;
        }

        Q4RouterCandidateCompareSwap(local[0], local[1]);
        Q4RouterCandidateCompareSwap(local[2], local[3]);
        Q4RouterCandidateCompareSwap(local[0], local[2]);
        Q4RouterCandidateCompareSwap(local[1], local[3]);
        Q4RouterCandidateCompareSwap(local[1], local[2]);

        unsigned int warpMask = 0xffffffffu;
        int cursor = 0;
#pragma unroll
        for (int rank = 0; rank < CANDIDATES; rank++) {
            Q4RouterCandidate best = cursor < 4 ?
                local[cursor] :
                Q4RouterCandidate{NEG_INF, -1};
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                Q4RouterCandidate other;
                other.key =
                    __shfl_down_sync(warpMask, best.key, offset);
                other.id =
                    __shfl_down_sync(warpMask, best.id, offset);
                if (lane + offset < 32 &&
                    Q4RouterCandidateBetter(other, best)) {
                    best = other;
                }
            }
            int winner = __shfl_sync(warpMask, best.id, 0);
            if (lane == 0) {
                warpTopKeys[warp][rank] = best.key;
                warpTopIds[warp][rank] = best.id;
            }
            if (cursor < 4 && local[cursor].id == winner) {
                cursor++;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int positions[2] = {0, 0};
#pragma unroll
        for (int rank = 0; rank < CANDIDATES; rank++) {
            Q4RouterCandidate first = positions[0] < CANDIDATES ?
                Q4RouterCandidate{warpTopKeys[0][positions[0]], warpTopIds[0][positions[0]]} :
                Q4RouterCandidate{NEG_INF, -1};
            Q4RouterCandidate second = positions[1] < CANDIDATES ?
                Q4RouterCandidate{warpTopKeys[1][positions[1]], warpTopIds[1][positions[1]]} :
                Q4RouterCandidate{NEG_INF, -1};
            bool takeFirst = Q4RouterCandidateBetter(first, second);
            Q4RouterCandidate chosen = takeFirst ? first : second;
            positions[takeFirst ? 0 : 1]++;
            standardTopKeys[rank] = chosen.key;
            standardTopIds[rank] = chosen.id;
        }
        if constexpr (NORMALIZE_SELECTED_LOGITS) {
            bool ambiguous = false;
#pragma unroll
            for (int i = 1; i < TOPK; i++) {
#pragma unroll
                for (int j = 0; j < i; j++) {
                    ambiguous |= standardTopKeys[i] == standardTopKeys[j];
                }
            }
            useLegacyMerge = ambiguous ||
                standardTopKeys[TOPK] == standardTopKeys[TOPK - 1];
        } else {
            useLegacyMerge = 0;
        }
    }
    __syncthreads();

    if constexpr (NORMALIZE_SELECTED_LOGITS) {
        if (useLegacyMerge) {
            if (warp == 0) {
                Q4WriteLegacyNormalizedLogitsTop8(
                    tokenLogits, lane,
                    &legacyKeys[0][0], &legacyIds[0][0],
                    index + (size_t)token * TOPK,
                    score + (size_t)token * TOPK,
                    routeScale);
            }
        } else if (warp == 0) {
            float key =
                lane < TOPK ? standardTopKeys[lane] : NEG_INF;
            int expert =
                lane < TOPK ? standardTopIds[lane] : -1;
            Q4WriteNormalizedLogitsTop8(
                key, expert, lane,
                index + (size_t)token * TOPK,
                score + (size_t)token * TOPK,
                routeScale);
        }
    } else if (tid == 0) {
        float selectedSum = 1.0f;
        if (needNorm) {
            selectedSum = 0.0f;
#pragma unroll
            for (int rank = 0; rank < TOPK; rank++) {
                selectedSum += probabilities[standardTopIds[rank]];
            }
        }
        int32_t *tokenIndex = index + (size_t)token * TOPK;
        float *tokenScore = score + (size_t)token * TOPK;
#pragma unroll
        for (int rank = 0; rank < TOPK; rank++) {
            int expert = standardTopIds[rank];
            tokenIndex[rank] = expert;
            tokenScore[rank] = probabilities[expert] / selectedSum * routeScale;
        }
    }
}

template <typename T>
__global__ __launch_bounds__(128, 4)
void Q4FusedSoftmaxSelectExpert256Top8Warp4Kernel(
        const T * __restrict__ logits, int32_t * __restrict__ index,
        float * __restrict__ score, int tokens, float routeScale) {
    constexpr int TOPK = 8;
    const int warpInBlock = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = (blockIdx.x << 2) + warpInBlock;
    if (token >= tokens) return;
    const T *rowLogits = logits + (size_t)token * 256;
    int32_t *ids = index + (size_t)token * TOPK;
    float *outScores = score + (size_t)token * TOPK;

    uint64_t k0, k1, k2, k3, k4, k5, k6, k7;
    if constexpr (std::is_same_v<T, float>) {
        const float4 v0 = reinterpret_cast<const float4 *>(rowLogits)[lane];
        const float4 v1 = reinterpret_cast<const float4 *>(rowLogits)[lane + 32];
        k0 = Q4PackRouter256Key(v0.x, lane * 4 + 0);
        k1 = Q4PackRouter256Key(v0.y, lane * 4 + 1);
        k2 = Q4PackRouter256Key(v0.z, lane * 4 + 2);
        k3 = Q4PackRouter256Key(v0.w, lane * 4 + 3);
        k4 = Q4PackRouter256Key(v1.x, 128 + lane * 4 + 0);
        k5 = Q4PackRouter256Key(v1.y, 128 + lane * 4 + 1);
        k6 = Q4PackRouter256Key(v1.z, 128 + lane * 4 + 2);
        k7 = Q4PackRouter256Key(v1.w, 128 + lane * 4 + 3);
    } else if constexpr (std::is_same_v<T, half>) {
        // Specialized 32-bit key ((orderedFp16 << 8) | (255 - id)) + SM80+ redux.sync.max.u32.
        const uint4 raw = reinterpret_cast<const uint4 *>(rowLogits)[lane];
        const uint16_t *h16 = reinterpret_cast<const uint16_t *>(&raw);
        const int base = lane * 8;
        auto packH = [](uint16_t rawBits, int id) -> uint32_t {
            uint32_t bits = static_cast<uint32_t>(rawBits);
            if (bits == 0x8000u) bits = 0u;
            const uint32_t ordered = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits | 0x8000u);
            return (ordered << 8) | static_cast<uint32_t>(255 - id);
        };
        uint32_t u0 = packH(h16[0], base + 0), u1 = packH(h16[1], base + 1);
        uint32_t u2 = packH(h16[2], base + 2), u3 = packH(h16[3], base + 3);
        uint32_t u4 = packH(h16[4], base + 4), u5 = packH(h16[5], base + 5);
        uint32_t u6 = packH(h16[6], base + 6), u7 = packH(h16[7], base + 7);
        auto cswap32 = [](uint32_t &a, uint32_t &b) {
            const uint32_t hi = max(a, b);
            const uint32_t lo = min(a, b);
            a = hi; b = lo;
        };
        cswap32(u0, u1); cswap32(u2, u3); cswap32(u4, u5); cswap32(u6, u7);
        cswap32(u0, u2); cswap32(u1, u3); cswap32(u4, u6); cswap32(u5, u7);
        cswap32(u1, u2); cswap32(u5, u6); cswap32(u0, u4); cswap32(u3, u7);
        cswap32(u1, u5); cswap32(u2, u6);
        cswap32(u1, u4); cswap32(u3, u6);
        cswap32(u2, u4); cswap32(u3, u5);
        cswap32(u3, u4);

        float myTopVal = -1.0e38f;
        int myTopId = 256;
#pragma unroll
        for (int step = 0; step < TOPK; ++step) {
            uint32_t wK = u0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(wK) : "r"(u0));
#else
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                wK = max(wK, __shfl_xor_sync(0xffffffffu, wK, d));
            }
#endif
            if (u0 == wK) {
                u0 = u1; u1 = u2; u2 = u3; u3 = u4;
                u4 = u5; u5 = u6; u6 = u7; u7 = 0u;
            }
            if (lane == step) {
                const uint32_t ordered = wK >> 8;
                const uint32_t bits = (ordered & 0x8000u) ? (ordered & 0x7fffu) : (~ordered & 0xffffu);
                myTopVal = __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
                myTopId = 255 - int(wK & 0xffu);
            }
        }
        Q4WriteNormalizedLogitsTop8(
            lane < TOPK ? myTopVal : -1.0e30f,
            lane < TOPK ? myTopId : -1,
            lane, ids, outScores, routeScale);
        return;
    } else {
        k0 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[0 * 32 + lane]), 0 * 32 + lane);
        k1 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[1 * 32 + lane]), 1 * 32 + lane);
        k2 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[2 * 32 + lane]), 2 * 32 + lane);
        k3 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[3 * 32 + lane]), 3 * 32 + lane);
        k4 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[4 * 32 + lane]), 4 * 32 + lane);
        k5 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[5 * 32 + lane]), 5 * 32 + lane);
        k6 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[6 * 32 + lane]), 6 * 32 + lane);
        k7 = Q4PackRouter256Key(Q4RouterLogitToFloat(rowLogits[7 * 32 + lane]), 7 * 32 + lane);
    }

    auto cswap = [](uint64_t &a, uint64_t &b) {
        const uint64_t hi = a > b ? a : b;
        const uint64_t lo = a > b ? b : a;
        a = hi; b = lo;
    };
    cswap(k0, k1); cswap(k2, k3); cswap(k4, k5); cswap(k6, k7);
    cswap(k0, k2); cswap(k1, k3); cswap(k4, k6); cswap(k5, k7);
    cswap(k1, k2); cswap(k5, k6); cswap(k0, k4); cswap(k3, k7);
    cswap(k1, k5); cswap(k2, k6);
    cswap(k1, k4); cswap(k3, k6);
    cswap(k2, k4); cswap(k3, k5);
    cswap(k3, k4);

    float myTopVal = -1.0e38f;
    int myTopId = 256;
    uint32_t prevValBits = 0u;
    bool hasTie = false;

#pragma unroll
    for (int step = 0; step <= TOPK; ++step) {
        uint64_t wK = k0;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const uint64_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
            if (oK > wK) wK = oK;
        }
        if (step < TOPK) {
            if (k0 == wK) {
                k0 = k1; k1 = k2; k2 = k3; k3 = k4;
                k4 = k5; k5 = k6; k6 = k7; k7 = 0ull;
            }
            if (lane == step) {
                myTopVal = Q4UnpackRouter256Val(wK);
                myTopId = 255 - int(wK & 511ull);
            }
            const uint32_t curBits = uint32_t(wK >> 9);
            if (step > 0 && curBits == prevValBits) hasTie = true;
            prevValBits = curBits;
        } else {
            if (uint32_t(wK >> 9) == prevValBits) hasTie = true;
        }
    }

    if (__builtin_expect(hasTie, 0)) {
        Q4Router256Top8LegacyTieFallback(rowLogits, ids, outScores, routeScale, lane);
        return;
    }

    Q4WriteNormalizedLogitsTop8(
        lane < TOPK ? myTopVal : -1.0e30f,
        lane < TOPK ? myTopId : -1,
        lane, ids, outScores, routeScale);
}

template <typename T, int BLOCK_THREADS, bool NORMALIZE_SELECTED_LOGITS>
__global__ __launch_bounds__(BLOCK_THREADS)
void Q4FusedSoftmaxSelectExpert256Top8Kernel(
        const T *logits, const float *bias, int32_t *index, float *score,
        int tokens, int hasBias, int needNorm, float routeScale) {
    Q4FusedSoftmaxSelectExpert256Top8Row<T, BLOCK_THREADS, NORMALIZE_SELECTED_LOGITS>(
        logits, bias, index, score, tokens, hasBias, needNorm, routeScale);
}

// General 256-expert router used by both the softmax/top-8 and
// sigmoid/top-10 entry points.  Keep this path feature-complete for Laguna and
// for bias types that the Qwen3.5 no-bias specializations do not handle.
template <typename T, int ROUTER_TOPK, bool ROUTER_SIGMOID>
__global__ void Q4FusedSelectExpert256Kernel(
        const T *logits, const void *bias, int32_t *index, float *score,
        int tokens, int hasBias, int biasType, int needNorm, float routeScale) {
    constexpr int THREADS = 64;
    constexpr int EXPERTS = 256;
    constexpr int TOPK = ROUTER_TOPK;
    constexpr int CANDIDATES = TOPK + 1;
    constexpr float NEG_INF = -1.0e30f;

    __shared__ float reduceData[THREADS];
    __shared__ float probabilities[EXPERTS];
    __shared__ float maxValue;
    __shared__ float sumValue;
    __shared__ float selectKeys[THREADS][TOPK];
    __shared__ float selectIds[THREADS][TOPK];
    __shared__ float warpTopKeys[2][CANDIDATES];
    __shared__ int warpTopIds[2][CANDIDATES];
    __shared__ float standardTopKeys[CANDIDATES];
    __shared__ int standardTopIds[CANDIDATES];
    __shared__ int useLegacyMerge;

    int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const T *tokenLogits = logits + (size_t)token * EXPERTS;

    // Use all 256 threads for the score transform. The softmax specialization
    // preserves the old 64-thread reduction tree exactly.
    probabilities[tid] = Q4RouterLogitToFloat(tokenLogits[tid]);
    __syncthreads();

    if constexpr (ROUTER_SIGMOID) {
        probabilities[tid] = 1.0f / (1.0f + expf(-probabilities[tid]));
    } else {
        float localMax = NEG_INF;
        if (tid < THREADS) {
#pragma unroll
            for (int part = 0; part < 4; part++) {
                int expert = tid + part * THREADS;
                localMax = fmaxf(localMax, probabilities[expert]);
            }
            reduceData[tid] = localMax;
        }
        __syncthreads();
        if (warp == 0) {
            float reducedMax = fmaxf(localMax, reduceData[lane + 32]);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other = __shfl_down_sync(0xffffffffu, reducedMax, offset);
                if (lane < offset) {
                    reducedMax = fmaxf(reducedMax, other);
                }
            }
            if (lane == 0) {
                maxValue = reducedMax;
            }
        }
        __syncthreads();

        probabilities[tid] = expf(probabilities[tid] - maxValue);
        __syncthreads();

        float localSum = 0.0f;
        if (tid < THREADS) {
#pragma unroll
            for (int part = 0; part < 4; part++) {
                localSum += probabilities[tid + part * THREADS];
            }
            reduceData[tid] = localSum;
        }
        __syncthreads();
        if (warp == 0) {
            float reducedSum = localSum + reduceData[lane + 32];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other = __shfl_down_sync(0xffffffffu, reducedSum, offset);
                if (lane < offset) {
                    reducedSum += other;
                }
            }
            if (lane == 0) {
                sumValue = fabsf(reducedSum) < 1.0e-6f ? 1.0e-4f : reducedSum;
            }
        }
        __syncthreads();

        probabilities[tid] /= sumValue;
    }
    __syncthreads();

    Q4RouterCandidate local[4];
    if (tid < THREADS) {
#pragma unroll
        for (int part = 0; part < 4; part++) {
            int expert = tid + part * THREADS;
            local[part].key = probabilities[expert] +
                (hasBias ? Q4RouterBiasToFloat(bias, biasType, expert) : 0.0f);
            local[part].id = expert;
        }

        Q4RouterCandidateCompareSwap(local[0], local[1]);
        Q4RouterCandidateCompareSwap(local[2], local[3]);
        Q4RouterCandidateCompareSwap(local[0], local[2]);
        Q4RouterCandidateCompareSwap(local[1], local[3]);
        Q4RouterCandidateCompareSwap(local[1], local[2]);

        unsigned int warpMask = 0xffffffffu;
        int cursor = 0;
#pragma unroll
        for (int rank = 0; rank < CANDIDATES; rank++) {
            Q4RouterCandidate best = cursor < 4 ?
                local[cursor] : Q4RouterCandidate{NEG_INF, -1};
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                Q4RouterCandidate other;
                other.key = __shfl_down_sync(warpMask, best.key, offset);
                other.id = __shfl_down_sync(warpMask, best.id, offset);
                if (lane + offset < 32 && Q4RouterCandidateBetter(other, best)) {
                    best = other;
                }
            }
            int winner = __shfl_sync(warpMask, best.id, 0);
            if (lane == 0) {
                warpTopKeys[warp][rank] = best.key;
                warpTopIds[warp][rank] = best.id;
            }
            if (cursor < 4 && local[cursor].id == winner) {
                cursor++;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int positions[2] = {0, 0};
#pragma unroll
        for (int rank = 0; rank < CANDIDATES; rank++) {
            Q4RouterCandidate first = positions[0] < CANDIDATES ?
                Q4RouterCandidate{warpTopKeys[0][positions[0]], warpTopIds[0][positions[0]]} :
                Q4RouterCandidate{NEG_INF, -1};
            Q4RouterCandidate second = positions[1] < CANDIDATES ?
                Q4RouterCandidate{warpTopKeys[1][positions[1]], warpTopIds[1][positions[1]]} :
                Q4RouterCandidate{NEG_INF, -1};
            bool takeFirst = Q4RouterCandidateBetter(first, second);
            Q4RouterCandidate chosen = takeFirst ? first : second;
            positions[takeFirst ? 0 : 1]++;
            standardTopKeys[rank] = chosen.key;
            standardTopIds[rank] = chosen.id;
        }

        bool ambiguous = false;
#pragma unroll
        for (int i = 1; i < TOPK; i++) {
#pragma unroll
            for (int j = 0; j < i; j++) {
                ambiguous |= standardTopKeys[i] == standardTopKeys[j];
            }
        }
        useLegacyMerge = ambiguous || standardTopKeys[TOPK] == standardTopKeys[TOPK - 1];
    }
    __syncthreads();

    if (useLegacyMerge) {
        if (tid < THREADS) {
#pragma unroll
            for (int rank = 0; rank < TOPK; rank++) {
                selectKeys[tid][rank] = -1.0e100;
                selectIds[tid][rank] = -1.0f;
            }
#pragma unroll
            for (int part = 0; part < 4; part++) {
                int expert = tid + part * THREADS;
                float key = probabilities[expert] +
                    (hasBias ? Q4RouterBiasToFloat(bias, biasType, expert) : 0.0f);
#pragma unroll
                for (int rank = 0; rank < TOPK; rank++) {
                    if (key > selectKeys[tid][rank]) {
#pragma unroll
                        for (int shift = TOPK - 1; shift > rank; shift--) {
                            selectKeys[tid][shift] = selectKeys[tid][shift - 1];
                            selectIds[tid][shift] = selectIds[tid][shift - 1];
                        }
                        selectKeys[tid][rank] = key;
                        selectIds[tid][rank] = (float)expert;
                        break;
                    }
                }
            }
        }
        __syncthreads();

        if (tid < 32) {
            int pos0 = 0;
            int pos1 = 0;
            while (pos0 + pos1 < TOPK) {
                if (selectKeys[tid][pos0] > selectKeys[tid + 32][pos1]) {
                    pos0++;
                } else {
                    pos1++;
                }
            }
            pos0--;
            pos1--;
            for (int pos = TOPK - 1; pos >= 0; pos--) {
                if (pos1 < 0 ||
                    (pos0 >= 0 && selectKeys[tid][pos0] < selectKeys[tid + 32][pos1])) {
                    selectKeys[tid][pos] = selectKeys[tid][pos0];
                    selectIds[tid][pos] = selectIds[tid][pos0];
                    pos0--;
                } else {
                    selectKeys[tid][pos] = selectKeys[tid + 32][pos1];
                    selectIds[tid][pos] = selectIds[tid + 32][pos1];
                    pos1--;
                }
            }
        }
        __syncthreads();

        if (warp == 0) {
            constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;
            for (int stride = 16; stride > 0; stride >>= 1) {
                if (lane < stride) {
                    int pos0 = 0;
                    int pos1 = 0;
                    while (pos0 + pos1 < TOPK) {
                        if (selectKeys[tid][pos0] > selectKeys[tid + stride][pos1]) {
                            pos0++;
                        } else {
                            pos1++;
                        }
                    }
                    pos0--;
                    pos1--;
                    for (int pos = TOPK - 1; pos >= 0; pos--) {
                        if (pos1 < 0 ||
                            (pos0 >= 0 && selectKeys[tid][pos0] < selectKeys[tid + stride][pos1])) {
                            selectKeys[tid][pos] = selectKeys[tid][pos0];
                            selectIds[tid][pos] = selectIds[tid][pos0];
                            pos0--;
                        } else {
                            selectKeys[tid][pos] = selectKeys[tid + stride][pos1];
                            selectIds[tid][pos] = selectIds[tid + stride][pos1];
                            pos1--;
                        }
                    }
                }
                __syncwarp(FULL_WARP_MASK);
            }

            if (lane == 0) {
                float selectedSum = 1.0f;
                if (needNorm) {
                    selectedSum = 0.0f;
#pragma unroll
                    for (int rank = 0; rank < TOPK; rank++) {
                        selectedSum += probabilities[(int)selectIds[0][rank]];
                    }
                }
                int32_t *tokenIndex = index + (size_t)token * TOPK;
                float *tokenScore = score + (size_t)token * TOPK;
#pragma unroll
                for (int rank = 0; rank < TOPK; rank++) {
                    int expert = (int)selectIds[0][rank];
                    tokenIndex[rank] = expert;
                    tokenScore[rank] = probabilities[expert] / selectedSum * routeScale;
                }
            }
        }
    } else if (tid == 0) {
        float selectedSum = 1.0f;
        if (needNorm) {
            selectedSum = 0.0f;
#pragma unroll
            for (int rank = 0; rank < TOPK; rank++) {
                selectedSum += probabilities[standardTopIds[rank]];
            }
        }
        int32_t *tokenIndex = index + (size_t)token * TOPK;
        float *tokenScore = score + (size_t)token * TOPK;
#pragma unroll
        for (int rank = 0; rank < TOPK; rank++) {
            int expert = standardTopIds[rank];
            tokenIndex[rank] = expert;
            tokenScore[rank] = probabilities[expert] / selectedSum * routeScale;
        }
    }
}

template <int ROUTER_TOPK, bool ROUTER_SIGMOID, int EXPERTS = 256>
static bool Q4CudaFusedSelectExpert(
        const q4core::Data &logits, const q4core::Data *gateBias,
        q4core::Data &index, q4core::Data &score,
        bool needNorm, float routeScale) {
    bool hasBias = gateBias != nullptr && !gateBias->dims.empty();

    const void *cudaLogits = Q4CudaPrepareInput(logits);
    const void *cudaBias = hasBias ? Q4CudaPrepareInput(*gateBias) : nullptr;
    int32_t *cudaIndex = (int32_t*)Q4CudaPrepareOutput(index);
    float *cudaScore = (float*)Q4CudaPrepareOutput(score);
    if (cudaLogits == nullptr || cudaIndex == nullptr || cudaScore == nullptr || (hasBias && cudaBias == nullptr)) {
        Q4CudaFinishInput(logits, (void*)cudaLogits);
        if (hasBias) {
            Q4CudaFinishInput(*gateBias, (void*)cudaBias);
        }
        return false;
    }

    int tokens = logits.Count(0) / EXPERTS;
    int biasType = !hasBias || gateBias->dataType == q4core::DataType::FLOAT32 ? 0 :
                   (gateBias->dataType == q4core::DataType::FLOAT16 ? 1 : 2);
#ifndef USE_ROCM
    if constexpr (ROUTER_SIGMOID && ROUTER_TOPK == 8) {
        Q4SelectExpertFixedTopKKernel<false, EXPERTS, 8, true><<<tokens, 32>>>(
            (const float *)cudaLogits, (const float *)cudaBias, cudaIndex, cudaScore,
            hasBias ? 1 : 0, needNorm ? 1 : 0, routeScale);
    } else if constexpr (ROUTER_SIGMOID) {
        if (logits.dataType == q4core::DataType::FLOAT16) {
            Q4FusedSigmoidSelectExpert256Top10Kernel<half><<<tokens, 32>>>(
                (const half*)cudaLogits, cudaBias, cudaIndex, cudaScore,
                tokens, hasBias ? 1 : 0, biasType,
                needNorm ? 1 : 0, routeScale);
        } else if (logits.dataType == q4core::DataType::BFLOAT16) {
            Q4FusedSigmoidSelectExpert256Top10Kernel<__nv_bfloat16>
                <<<tokens, 32>>>(
                    (const __nv_bfloat16*)cudaLogits, cudaBias,
                    cudaIndex, cudaScore, tokens, hasBias ? 1 : 0,
                    biasType, needNorm ? 1 : 0, routeScale);
        } else {
            Q4FusedSigmoidSelectExpert256Top10Kernel<float><<<tokens, 32>>>(
                (const float*)cudaLogits, cudaBias, cudaIndex, cudaScore,
                tokens, hasBias ? 1 : 0, biasType,
                needNorm ? 1 : 0, routeScale);
        }
    } else
#endif
    {
    bool useSelectedLogitFastPath =
        !ROUTER_SIGMOID && ROUTER_TOPK == 8 && !hasBias && needNorm;
    const int arch = Q4CudaRuntimeArch();
    const bool useWarpTop8 = useSelectedLogitFastPath && (arch == 70 ? tokens <= 4096 : arch >= 75 && tokens <= 256);
    if (logits.dataType == q4core::DataType::FLOAT16) {
        if (useWarpTop8) {
            bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (Q4CudaRuntimeArch() >= 90) {
                static thread_local int prevDev = -1;
                static thread_local bool pdlOk = false;
                const int dev = Q4CudaGetDevice();
                if (dev != prevDev) {
                    cudaFuncAttributes attr{};
                    auto rc = cudaFuncGetAttributes(&attr, Q4FusedSoftmaxSelectExpert256Top8WarpKernel<half, true>);
                    pdlOk = (rc == cudaSuccess && attr.binaryVersion >= 90 && attr.ptxVersion >= 90);
                    if (rc != cudaSuccess) cudaGetLastError();
                    prevDev = dev;
                }
                if (pdlOk) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = dim3(tokens);
                    cfg.blockDim = dim3(32);
                    cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread;
                    cfg.attrs = &attr;
                    cfg.numAttrs = 1;
                    launchedPdl = (cudaLaunchKernelEx(&cfg, Q4FusedSoftmaxSelectExpert256Top8WarpKernel<half, true>,
                        (const half*)cudaLogits, cudaIndex, cudaScore, tokens, routeScale) == cudaSuccess);
                }
            }
#endif
            if (!launchedPdl) {
                Q4FusedSoftmaxSelectExpert256Top8WarpKernel<half, false>
                    <<<tokens, 32, 0, cudaStreamPerThread>>>(
                        (const half*)cudaLogits, cudaIndex, cudaScore, tokens, routeScale);
            }
        } else if (useSelectedLogitFastPath && arch >= 75 && tokens > 256) {
            Q4FusedSoftmaxSelectExpert256Top8Warp4Kernel<half>
                <<<(tokens + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                    (const half*)cudaLogits, cudaIndex, cudaScore,
                    tokens, routeScale);
        } else if (useSelectedLogitFastPath) {
            Q4FusedSoftmaxSelectExpertFp16Packed256Top8Kernel
                <<<tokens, 32>>>(
                    (const half*)cudaLogits, cudaIndex, cudaScore,
                    tokens, routeScale);
        } else {
            Q4FusedSelectExpert256Kernel<
                half, ROUTER_TOPK, ROUTER_SIGMOID><<<tokens, 256>>>(
                    (const half*)cudaLogits, cudaBias, cudaIndex, cudaScore,
                    tokens, hasBias ? 1 : 0, biasType,
                    needNorm ? 1 : 0, routeScale);
        }
    } else if (logits.dataType == q4core::DataType::BFLOAT16) {
        if (useSelectedLogitFastPath) {
            Q4FusedSoftmaxSelectExpert256Top8Kernel<
                __nv_bfloat16, 64, true><<<tokens, 64>>>(
                    (const __nv_bfloat16*)cudaLogits, nullptr,
                    cudaIndex, cudaScore, tokens, 0, 1, routeScale);
        } else {
            Q4FusedSelectExpert256Kernel<
                __nv_bfloat16, ROUTER_TOPK, ROUTER_SIGMOID><<<tokens, 256>>>(
                    (const __nv_bfloat16*)cudaLogits, cudaBias,
                    cudaIndex, cudaScore, tokens, hasBias ? 1 : 0, biasType,
                    needNorm ? 1 : 0, routeScale);
        }
    } else {
        if (useWarpTop8) {
            bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (Q4CudaRuntimeArch() >= 90) {
                static thread_local int prevDev = -1;
                static thread_local bool pdlOk = false;
                const int dev = Q4CudaGetDevice();
                if (dev != prevDev) {
                    cudaFuncAttributes attr{};
                    auto rc = cudaFuncGetAttributes(&attr, Q4FusedSoftmaxSelectExpert256Top8WarpKernel<float, true>);
                    pdlOk = (rc == cudaSuccess && attr.binaryVersion >= 90 && attr.ptxVersion >= 90);
                    if (rc != cudaSuccess) cudaGetLastError();
                    prevDev = dev;
                }
                if (pdlOk) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = dim3(tokens);
                    cfg.blockDim = dim3(32);
                    cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread;
                    cfg.attrs = &attr;
                    cfg.numAttrs = 1;
                    launchedPdl = (cudaLaunchKernelEx(&cfg, Q4FusedSoftmaxSelectExpert256Top8WarpKernel<float, true>,
                        (const float*)cudaLogits, cudaIndex, cudaScore, tokens, routeScale) == cudaSuccess);
                }
            }
#endif
            if (!launchedPdl) {
                Q4FusedSoftmaxSelectExpert256Top8WarpKernel<float, false>
                    <<<tokens, 32, 0, cudaStreamPerThread>>>(
                        (const float*)cudaLogits, cudaIndex, cudaScore, tokens, routeScale);
            }
        } else if (useSelectedLogitFastPath && tokens <= 4 && Q4CudaRuntimeArch() == 75) {
            Q4FusedSoftmaxSelectExpert256Top8BitonicKernel<float, true>
                <<<tokens, 256, 0, cudaStreamPerThread>>>(
                    (const float*)cudaLogits, cudaIndex, cudaScore, tokens, routeScale);
        } else if (useSelectedLogitFastPath && arch >= 75 && tokens > 256) {
            Q4FusedSoftmaxSelectExpert256Top8Warp4Kernel<float>
                <<<(tokens + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                    (const float*)cudaLogits, cudaIndex, cudaScore,
                    tokens, routeScale);
        } else if (useSelectedLogitFastPath) {
            Q4FusedSoftmaxSelectExpert256Top8Kernel<float, 64, true>
                <<<tokens, 64>>>(
                    (const float*)cudaLogits, nullptr,
                    cudaIndex, cudaScore, tokens, 0, 1, routeScale);
        } else {
            Q4FusedSelectExpert256Kernel<
                float, ROUTER_TOPK, ROUTER_SIGMOID><<<tokens, 256>>>(
                    (const float*)cudaLogits, cudaBias, cudaIndex, cudaScore,
                    tokens, hasBias ? 1 : 0, biasType,
                    needNorm ? 1 : 0, routeScale);
        }
    }
    }

    cudaError_t state = cudaGetLastError();
    bool success = state == cudaSuccess;
    if (!success) {
        checkCudaErrors("Error: fused SelectExpert launch failed!", state);
    }
    Q4CudaFinishInput(logits, (void*)cudaLogits);
    if (hasBias) {
        Q4CudaFinishInput(*gateBias, (void*)cudaBias);
    }
    Q4CudaFinishOutput(index, cudaIndex);
    Q4CudaFinishOutput(score, cudaScore);
    return success;
}

bool Q4CudaFusedSoftmaxSelectExpert(
        const q4core::Data &logits, const q4core::Data *gateBias,
        q4core::Data &index, q4core::Data &score,
        int topk, bool needNorm, float routeScale) {
#ifndef USE_ROCM
    const bool softmax512Top10Shape =
        topk == 10 && !logits.dims.empty() &&
        logits.dims.back() == 512 && logits.Count(0) > 0 &&
        logits.dataType == q4core::DataType::FLOAT32;
    if (softmax512Top10Shape) {
        const bool hasBias =
            gateBias != nullptr && !gateBias->dims.empty();
        if (hasBias &&
            (gateBias->Count(0) != 512 ||
             gateBias->dataType != q4core::DataType::FLOAT32)) {
            return false;
        }
        const float *cudaLogits = reinterpret_cast<const float *>(
            Q4CudaPrepareInput(logits));
        const float *cudaBias = hasBias
            ? reinterpret_cast<const float *>(
                  Q4CudaPrepareInput(*gateBias))
            : nullptr;
        int32_t *cudaIndex = reinterpret_cast<int32_t *>(
            Q4CudaPrepareOutput(index));
        float *cudaScore = reinterpret_cast<float *>(
            Q4CudaPrepareOutput(score));
        if (cudaLogits == nullptr || cudaIndex == nullptr ||
            cudaScore == nullptr || (hasBias && cudaBias == nullptr)) {
            Q4CudaFinishInput(logits, (void *)cudaLogits);
            if (hasBias) {
                Q4CudaFinishInput(*gateBias, (void *)cudaBias);
            }
            return false;
        }
        const int tokens = (int)(logits.Count(0) / 512);
        if (tokens >= 32 && !hasBias) {
            Q4SelectExpertFixedTopKKernel<true, 512, 10, false, true><<<tokens, 256>>>(
                cudaLogits, nullptr, cudaIndex, cudaScore, 0, needNorm, routeScale);
        } else {
            Q4SelectExpertFixedTopKKernel<true, 512, 10><<<tokens, 256>>>(
                cudaLogits, cudaBias, cudaIndex, cudaScore, hasBias, needNorm, routeScale);
        }
        const cudaError_t state = cudaGetLastError();
        if (state != cudaSuccess) {
            checkCudaErrors(
                "Error: fused softmax SelectExpert launch failed!",
                state);
        }
        Q4CudaFinishInput(logits, (void *)cudaLogits);
        if (hasBias) {
            Q4CudaFinishInput(*gateBias, (void *)cudaBias);
        }
        Q4CudaFinishOutput(index, cudaIndex);
        Q4CudaFinishOutput(score, cudaScore);
        return state == cudaSuccess;
    }
#endif
    if (topk != 8 || logits.dims.empty() || logits.dims.back() != 256 || logits.Count(0) == 0 ||
        (logits.dataType != q4core::DataType::FLOAT16 &&
         logits.dataType != q4core::DataType::BFLOAT16 &&
         logits.dataType != q4core::DataType::FLOAT32)) {
        return false;
    }
    bool hasBias = gateBias != nullptr && !gateBias->dims.empty();
    if (hasBias && (gateBias->Count(0) != 256 ||
                    (gateBias->dataType != q4core::DataType::FLOAT32 &&
                     gateBias->dataType != q4core::DataType::FLOAT16 &&
                     gateBias->dataType != q4core::DataType::BFLOAT16))) {
        return false;
    }
    return Q4CudaFusedSelectExpert<8, false>(
        logits, gateBias, index, score, needNorm, routeScale);
}

bool Q4CudaFusedSigmoidSelectExpert(
        const q4core::Data &logits, const q4core::Data *gateBias,
        q4core::Data &index, q4core::Data &score,
        int topk, bool needNorm, float routeScale) {
#ifndef USE_ROCM
    const int experts = logits.dims.empty() ? 0 : logits.dims.back();
    if (topk == 8 && (experts == 128 || experts == 256) &&
        logits.Count(0) > 0 && logits.dataType == q4core::DataType::FLOAT32) {
        if (gateBias && !gateBias->dims.empty() &&
            (gateBias->Count(0) != experts || gateBias->dataType != q4core::DataType::FLOAT32))
            return false;
        if (experts == 128)
            return Q4CudaFusedSelectExpert<8, true, 128>(
                logits, gateBias, index, score, needNorm, routeScale);
        return Q4CudaFusedSelectExpert<8, true>(
            logits, gateBias, index, score, needNorm, routeScale);
    }
#endif
    if (topk != 10 || logits.dims.empty() || logits.dims.back() != 256 || logits.Count(0) == 0 ||
        (logits.dataType != q4core::DataType::FLOAT16 &&
         logits.dataType != q4core::DataType::BFLOAT16 &&
         logits.dataType != q4core::DataType::FLOAT32)) {
        return false;
    }
    bool hasBias = gateBias != nullptr && !gateBias->dims.empty();
    if (hasBias && (gateBias->Count(0) != 256 ||
                    (gateBias->dataType != q4core::DataType::FLOAT32 &&
                     gateBias->dataType != q4core::DataType::FLOAT16 &&
                     gateBias->dataType != q4core::DataType::BFLOAT16))) {
        return false;
    }
    return Q4CudaFusedSelectExpert<10, true>(
        logits, gateBias, index, score, needNorm, routeScale);
}

template <int Threads, int MaxK>
__global__ void Q4SelectExpertKernel(float *logits, float *bias, int32_t *index, float *score,
        int n, int numExperts, int topk, int hasBias, bool needNorm, float routeScale) {
    q4core::cuda::SelectExpertRow<Threads, MaxK>(logits, bias, index, score, numExperts, topk,
                                                  hasBias, needNorm, routeScale);
}

// Keep one launcher for the generic fallback and independent selector tests.
void LaunchQ4SelectExpertGeneric(float *logits, float *bias, int32_t *index, float *score,
                                      int rows, int experts, int topk, int hasBias, bool needNorm,
                                      float routeScale) {
    Q4SelectExpertKernel<64, 50><<<rows, 64>>>(
        logits, bias, index, score, rows, experts, topk, hasBias, needNorm, routeScale);
}

bool Q4CudaSelectExpert(const q4core::Data &logits, const q4core::Data *gateBias,
    q4core::Data &index, q4core::Data &score, int topk, bool needNorm, float routeScale) {
    if (logits.dims.empty() || logits.dataType != q4core::DataType::FLOAT32) {
        return false;
    }
    int dimsLen = logits.dims.size();
    int numExperts = logits.dims[dimsLen - 1]; // number of experts
    int n = numExperts > 0 ? logits.Count(0) / numExperts : 0; // number of tokens
    if (topk <= 0 || topk > 50 || topk > numExperts || n <= 0) {
        printf("SelectExpert: unsupported shape or topk (tokens=%d, experts=%d, topk=%d), "
               "falling back to CPU implementation.\n", n, numExperts, topk);
        return false; // 返回 false 表示不支持，应该回退到 CPU
    }
    
    float *cudaLogits = (float *) Q4CudaPrepareInput(logits);
    float *cudaBias = nullptr;
    int hasBias = 0;
    if (gateBias != nullptr && gateBias->dims.size() > 0) {
        cudaBias = (float *) Q4CudaPrepareInput(*gateBias);
        hasBias = 1;
    }
    int32_t *cudaIndex = (int32_t *) Q4CudaPrepareOutput(index);
    float *cudaScore = (float *) Q4CudaPrepareOutput(score);
    if (cudaLogits == nullptr || cudaIndex == nullptr || cudaScore == nullptr ||
        (hasBias && cudaBias == nullptr)) {
        Q4CudaFinishInput(logits, cudaLogits);
        if (hasBias) {
            Q4CudaFinishInput(*gateBias, cudaBias);
        }
        return false;
    }

    // Keep shape specializations narrow and preserve the generic kernel's
    // original MAXK=50 instantiation exactly: changing
    // its shared-memory row stride changes legacy merge behavior for prefill.
#ifdef USE_ROCM
    LaunchQ4SelectExpertGeneric(
        cudaLogits, cudaBias, cudaIndex, cudaScore, n, numExperts,
        topk, hasBias, needNorm, routeScale);
#else
    if (numExperts == 384 && topk == 6) {
        Q4SelectExpertFixedTopKKernel<false, 384, 6><<<n, 32>>>(
            cudaLogits, cudaBias, cudaIndex, cudaScore,
            hasBias, needNorm, routeScale);
    } else if (numExperts == 256 && topk == 8 && n <= 8 && hasBias &&
               (Q4CudaRuntimeArch() == 90 || Q4CudaRuntimeArch() == 100 || Q4CudaRuntimeArch() == 103)) {
        bool launched = false;
        if (q4core::cuda_pdl::Follows(q4core::cuda_pdl::Producer::VerifyRouter)) {
            launched = q4core::cuda_launch::Launch<SelectExpertEightRows<true>>(
                n, 256, 0, cudaStreamPerThread, cudaLogits, cudaBias, cudaIndex, cudaScore, needNorm, routeScale);
            if (!launched) cudaGetLastError();
        }
        if (!launched) {
            SelectExpertEightRows<false><<<n, 256>>>(cudaLogits, cudaBias, cudaIndex, cudaScore, needNorm, routeScale);
        }
        q4core::cuda_pdl::Mark(q4core::cuda_pdl::Producer::VerifyRouter);
    } else if (numExperts == 256 && topk == 8 && n <= 8 && Q4CudaRuntimeArch() >= 80) {
        SelectExpertEightRows<false><<<n, 256, 0, cudaStreamPerThread>>>(
            cudaLogits, hasBias ? cudaBias : nullptr, cudaIndex, cudaScore, needNorm, routeScale);
    } else if (numExperts == 256 && topk == 8) {
        // Each CTA handles one row; this specialization has no batch-size limit.
        Q4SelectExpertFixedTopKKernel<false, 256, 8><<<n, 32>>>(
            cudaLogits, cudaBias, cudaIndex, cudaScore,
            hasBias, needNorm, routeScale);
    } else if (n <= 8 && numExperts == 288 && topk == 8) {
        Q4SelectExpertFixedTopKKernel<false, 288, 8><<<n, 32>>>(
            cudaLogits, cudaBias, cudaIndex, cudaScore,
            hasBias, needNorm, routeScale);
    } else if (n <= 9 && numExperts == 512 && topk == 10) {
        Q4SelectExpertFixedTopKKernel<false, 512, 10><<<n, 32>>>(
            cudaLogits, cudaBias, cudaIndex, cudaScore,
            hasBias, needNorm, routeScale);
    } else {
        LaunchQ4SelectExpertGeneric(
            cudaLogits, cudaBias, cudaIndex, cudaScore, n, numExperts,
            topk, hasBias, needNorm, routeScale);
    }
#endif
    
    Q4CudaFinishInput(logits, cudaLogits);
    if (gateBias != nullptr && gateBias->dims.size() > 0) {
        Q4CudaFinishInput(*gateBias, cudaBias);
    }
    Q4CudaFinishOutput(index, cudaIndex);
    Q4CudaFinishOutput(score, cudaScore);
    return true;
}

__global__ void Q4CudaMaskAndRemapExpertsKernel(int32_t *index, float *score,
                                                     int total, int expertStart, int expertEnd) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }
    int expert = index[tid];
    if (expert >= expertStart && expert < expertEnd) {
        index[tid] = expert - expertStart;
    } else {
        // All fused local-expert backends treat a negative id as an inactive
        // route.  Keeping expert 0 here would still run its full gate/up and
        // down projections before the zero score discarded the result.
        index[tid] = -1;
        score[tid] = 0.0f;
    }
}

bool Q4CudaMaskAndRemapExpertsForLocalRange(q4core::Data &index, q4core::Data &score,
                                                 int expertStart, int expertEnd) {
    if (expertStart < 0 || expertStart >= expertEnd ||
        index.dataDevice != q4core::DataDevice::CUDA ||
        score.dataDevice != q4core::DataDevice::CUDA ||
        index.dataType != q4core::DataType::INT32 ||
        score.dataType != q4core::DataType::FLOAT32 ||
        index.cudaData == nullptr || score.cudaData == nullptr ||
        index.Count(0) != score.Count(0)) {
        return false;
    }
    int total = index.Count(0);
    if (total <= 0) {
        return true;
    }
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    Q4CudaMaskAndRemapExpertsKernel <<< blocks, threads, 0, cudaStreamPerThread >>> (
        (int32_t*)index.cudaData, (float*)score.cudaData, total, expertStart, expertEnd);
    DeviceSync();
    return true;
}

bool Q4CudaPermute(q4core::Data &input, const std::vector<int> &axis) {
    if (input.dataDevice != q4core::DataDevice::CUDA) {
        printf("permute: data should in cuda.\n");
        exit(0);
    }
    int len = input.Count(0);
    size_t tempBytes = (size_t)len * input.unitSize;
    bool permuteFastPath =
        axis == std::vector <int> {1, 0, 2} ||
        axis == std::vector <int> {0, 2, 1} ||
        axis == std::vector <int> {2, 0, 1, 3} ||
        axis == std::vector <int> {1, 2, 0, 3} ||
        axis == std::vector <int> {0, 2, 1, 3};
    size_t alignedTempBytes = Q4CudaAlignBytes(tempBytes, 256);
    size_t axisTempBytes = permuteFastPath ? 0 : Q4CudaAlignBytes(axis.size() * 3 * sizeof(int), 256);
    size_t tempBufferBytes = 0;
    bool tempOwn = false;
    uint8_t *tempData = (uint8_t *)Q4BorrowCudaTempBuffer(
        alignedTempBytes + axisTempBytes, &tempBufferBytes, &tempOwn);
    if (tempData == nullptr || tempBufferBytes < alignedTempBytes + axisTempBytes) {
        printf("Q4CudaPermute: failed to borrow CUDA temp buffer.\n");
        fflush(stdout);
        return false;
    }
    // Permute is an asynchronous CUDA operator. A synchronous D2D copy here
    // both serialized ordinary eager execution and invalidated an active CUDA
    // Graph capture. Keep the copy and all following transpose kernels on the
    // same per-thread stream so ordering is preserved without a host barrier.
    cudaError_t copyState = cudaMemcpyAsync(
        tempData, input.cudaData, len * input.unitSize,
        cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    if (copyState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error when staging an in-place permute!", copyState);
        Q4ReleaseCudaTempBuffer(tempData, tempOwn);
        return false;
    }

    std::vector<int> new_dims;
    for (int i = 0; i < axis.size(); i++) {
        new_dims.push_back(input.dims[axis[i]]);
    }
    if (axis == std::vector <int> {1, 0, 2}) {
        int n = input.dims[0];
        int m = input.dims[1];
        int k = input.dims[2];
        Q4TransposeByRowKernel <256>
                <<<n * m, 256, 0, cudaStreamPerThread>>>
                ((uint8_t*)input.cudaData, (uint8_t*)tempData, n, m, k * input.unitSize);
        input.Resize(new_dims);
    } else if (axis == std::vector <int> {2, 0, 1, 3}) {
        int n = input.dims[0] * input.dims[1];
        int m = input.dims[2];
        int k = input.dims[3];
        Q4TransposeByRowKernel <256>
                <<<n * m, 256, 0, cudaStreamPerThread>>>
                ((uint8_t*)input.cudaData, (uint8_t*)tempData, n, m, k * input.unitSize);
        input.Resize(new_dims);
    } else if (axis == std::vector <int> {1, 2, 0, 3}) {
        int n = input.dims[0];
        int m = input.dims[1] * input.dims[2];
        int k = input.dims[3];
        Q4TransposeByRowKernel <256>
                <<<n * m, 256, 0, cudaStreamPerThread>>>
                ((uint8_t*)input.cudaData, (uint8_t*)tempData, n, m, k * input.unitSize);
        input.Resize(new_dims);
    } else if (axis == std::vector <int> {0, 2, 1}) {
        int batch = input.dims[0];
        int n = input.dims[1];
        int m = input.dims[2];
        if (!Q4LaunchTransposeLastTwo(
                input.cudaData, tempData, batch, n, m,
                input.unitSize, 0)) {
            Q4TransposeLastTwoByBatchKernel<256>
                <<<batch * n * m, 256, 0, cudaStreamPerThread>>>(
                (uint8_t*)input.cudaData, (uint8_t*)tempData,
                batch, n, m, input.unitSize);
        }
        input.Resize(new_dims);
    } else if (axis == std::vector <int> {0, 2, 1, 3}) {
        int batch = input.dims[0];
        int n = input.dims[1];
        int m = input.dims[2];
        int rowBytes = input.dims[3] * input.unitSize;
        Q4LaunchBlockTranspose(input.cudaData, tempData, batch, n, m, rowBytes);
        input.Resize(new_dims);
    } else {
        std::vector<int> temp;
        int len = input.Count(0);
        for (int i = 0; i < axis.size(); i++) {
            temp.push_back(axis[i]);
        }
        for (int i = 0; i < axis.size(); i++) {
            temp.push_back(input.Count(i + 1));
        }
        input.Resize(new_dims);
        for (int i = 0; i < axis.size(); i++) {
            temp.push_back(input.Count(i + 1));
        }

        int *cudaTemp = (int *)(tempData + alignedTempBytes);
        cudaMemcpy(cudaTemp, temp.data(), temp.size() * sizeof(int), cudaMemcpyHostToDevice);
        int threadPerBlock = std::min(256, len);
        if (input.unitSize == 4) {
            Q4PermuteKernel
                <<<(len - 1) / threadPerBlock + 1, threadPerBlock, 0,
                   cudaStreamPerThread>>>(
                    (float *) input.cudaData,(float *)tempData, cudaTemp,(int) axis.size(), len);
        } else if (input.unitSize == 2) {
            Q4PermuteKernel
                <<<(len - 1) / threadPerBlock + 1, threadPerBlock, 0,
                   cudaStreamPerThread>>>(
                    (uint16_t *) input.cudaData,(uint16_t *)tempData, cudaTemp,(int) axis.size(), len);
        } else if (input.unitSize == 1) {
            Q4PermuteKernel
                <<<(len - 1) / threadPerBlock + 1, threadPerBlock, 0,
                   cudaStreamPerThread>>>(
                    (uint8_t *) input.cudaData,(uint8_t *)tempData, cudaTemp,(int) axis.size(), len);
        }

    }

    DeviceSync();
    Q4ReleaseCudaTempBuffer(tempData, tempOwn);
    return true;
}

bool Q4CudaPermuteTo(const q4core::Data &input, q4core::Data &output,
                          const std::vector<int> &axis) {
    if (input.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        input.cudaData == nullptr || output.cudaData == nullptr ||
        axis.size() != input.dims.size() ||
        input.dataType != output.dataType ||
        input.Count(0) != output.Count(0)) {
        return false;
    }

    if (axis == std::vector<int>{0, 2, 1} && input.dims.size() == 3) {
        int batch = input.dims[0];
        int n = input.dims[1];
        int m = input.dims[2];
        if (!Q4LaunchTransposeLastTwo(
                output.cudaData, input.cudaData, batch, n, m,
                input.unitSize, cudaStreamPerThread)) {
            return false;
        }
    } else if (axis == std::vector<int>{0, 2, 1, 3} &&
               input.dims.size() == 4) {
        int batch = input.dims[0];
        int n = input.dims[1];
        int m = input.dims[2];
        int rowBytes = input.dims[3] * input.unitSize;
        Q4LaunchBlockTranspose(output.cudaData, input.cudaData, batch, n, m, rowBytes);
    } else {
        return false;
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4FloatToHalf(void *a, void *b, int len) {
    if (len >= 65536 && (len & 7) == 0 && (((uintptr_t)a | (uintptr_t)b) & 15) == 0) {
        int vecs = len / 8;
        Q4CudaFloat2HalfVec8Kernel<<<(vecs + 255) / 256, 256>>>(
            (const float4*)a, (uint4*)b, vecs);
        DeviceSync();
        return true;
    }
    int threadPerBlock = std::min(256, len);
    Q4CudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((float*)a, (half*)b, len);
    DeviceSync();
    return true;
}

bool Q4HalfToFloat(void *a, void *b, int len) {
    if (len >= 65536 && (len & 7) == 0 && (((uintptr_t)a | (uintptr_t)b) & 15) == 0) {
        int vecs = len / 8;
        Q4CudaHalf2FloatVec8Kernel<<<(vecs + 255) / 256, 256>>>(
            (const uint4*)a, (float4*)b, vecs);
        DeviceSync();
        return true;
    }
    int threadPerBlock = std::min(256, len);
    Q4CudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)a, (float*)b, len);
    DeviceSync();
    return true;
}

bool Q4BF16ToFloat(void *a, void *b, int len) {
    if (len >= 65536 && (len & 7) == 0 && (((uintptr_t)a | (uintptr_t)b) & 15) == 0) {
        int vecs = len / 8;
        Q4CudaBF162FloatVec8Kernel<<<(vecs + 255) / 256, 256>>>(
            reinterpret_cast<const uint4 *>(a), reinterpret_cast<uint4 *>(b), vecs);
    } else {
        int threadPerBlock = std::min(256, len);
        Q4CudaBF162FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((uint16_t*)a, (float*)b, len);
    }
    DeviceSync();
    return true;
}

bool Q4FloatToBF16(void *a, void *b, int len) {
    int threadPerBlock = std::min(256, len);
    Q4CudaFloat2Bf16Kernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((float*)a, (__nv_bfloat16*)b, len);
    DeviceSync();
    return true;
}

bool Q4BF16ToHalf(void *a, void *b, int len) {
    int threadPerBlock = std::min(256, len);
    Q4CudaBF162HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((uint16_t*)a, (half*)b, len);
    DeviceSync();
    return true;
}

bool Q4HalfToBF16(void *a, void *b, int len) {
    int threadPerBlock = std::min(256, len);
    Q4CudaHalf2BF16Kernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>((half*)a, (__nv_bfloat16*)b, len);
    DeviceSync();
    return true;
}

bool Q4CudaEmbedding(const q4core::Data &input, const q4core::Data &weight,q4core::Data &output) {
    if (weight.dataType == q4core::DATA_GGUF_FORMAT) {
        const bool ok = Q4CudaGGUFEmbedding(input, weight, output);
        q4core::Q4Check(ok, "Unsupported packed CUDA embedding.\n");
        DeviceSync();
        return ok;
    }
    int vocabSize = weight.dims[0], embSize = weight.dims[1];
    uint64_t inputLen = input.Count(0);

    float *inputData = (float*)input.cudaData;
    float *dstOutputData = (float*)output.cudaData;

    if (weight.dataType == q4core::DataType::FLOAT32) {
        float *outputData = (float *) dstOutputData;
        float *weightData = (float *) weight.cudaData;
        if (!Q4LaunchFloatEmbeddingVector(
                inputData, weightData, outputData, inputLen, embSize)) {
            Q4CudaFloatEmbeddingKernel<128><<<inputLen, 128>>>(
                inputData, weightData, outputData, embSize);
        }
    } else if (weight.dataType == q4core::DataType::FLOAT16 && output.dataType == q4core::FLOAT32) {
        Q4CudaEmbeddingToFloatKernel<128><<<inputLen, 128>>>(
            inputData, (const half *)weight.cudaData, dstOutputData, embSize);
    } else if (weight.dataType == q4core::DataType::FLOAT16) {
        half *outputData = (half *) dstOutputData;
        half *weightData = (half *) weight.cudaData;
        if (!Q4LaunchFloatEmbeddingVector(
                inputData, weightData, outputData, inputLen, embSize)) {
            Q4CudaFloatEmbeddingKernel<128><<<inputLen, 128>>>(
                inputData, weightData, outputData, embSize);
        }
    } else if (weight.dataType == q4core::DataType::BFLOAT16) {
        float *outputData = (float *) dstOutputData;
        __nv_bfloat16 *weightData = (__nv_bfloat16 *) weight.cudaData;
        Q4CudaEmbeddingToFloatKernel<128><<<inputLen, 128>>>(
            inputData, weightData, outputData, embSize);
    } else {
        
    }

    DeviceSync();
    return true;
}

bool Q4CudaEmbeddingDirect(const q4core::Data &input, const q4core::Data &weight, q4core::Data &output) {
    int vocabSize = weight.dims[0], embSize = weight.dims[1];
    uint64_t inputLen = input.Count(0);

    float *inputData = (float*)input.cudaData;

    if (weight.dataType == q4core::DataType::FLOAT32) {
        float *outputData = (float *) output.cudaData;
        float *weightData = (float *) weight.cudaData;
        if (!Q4LaunchFloatEmbeddingVector(
                inputData, weightData, outputData, inputLen, embSize)) {
            Q4CudaFloatEmbeddingKernel<128><<<inputLen, 128>>>(
                inputData, weightData, outputData, embSize);
        }
    } else if (weight.dataType == q4core::DataType::FLOAT16) {
        half *outputData = (half *) output.cudaData;
        half *weightData = (half *) weight.cudaData;
        if (!Q4LaunchFloatEmbeddingVector(
                inputData, weightData, outputData, inputLen, embSize)) {
            Q4CudaFloatEmbeddingKernel<128><<<inputLen, 128>>>(
                inputData, weightData, outputData, embSize);
        }
    } else if (weight.dataType == q4core::DataType::BFLOAT16) {
        __nv_bfloat16 *outputData = (__nv_bfloat16 *) output.cudaData;
        __nv_bfloat16 *weightData = (__nv_bfloat16 *) weight.cudaData;
        if (!Q4LaunchFloatEmbeddingVector(
                inputData, weightData, outputData, inputLen, embSize)) {
            Q4CudaFloatEmbeddingKernel<128><<<inputLen, 128>>>(
                inputData, weightData, outputData, embSize);
        }
    }

    DeviceSync();
    return true;
}

bool Q4CudaBatchMatMulSingleRows(const q4core::Data &input,
        const q4core::Data &weight, q4core::Data &output, bool transposeWeight, float alpha) {
    auto denseCuda = [](const q4core::Data &data) {
        return data.dataDevice == q4core::DataDevice::CUDA && data.cudaData &&
            !data.multiDeviceData && data.dims.size() == 3 && data.strides.size() == 3 &&
            data.dims[0] > 0 && data.dims[1] > 0 && data.dims[2] > 0 &&
            data.strides[2] == 1 && data.strides[1] == data.dims[2] &&
            data.strides[0] == (uint64_t)data.dims[1] * data.dims[2];
    };
    if (!denseCuda(input) || !denseCuda(weight) || &output == &input || &output == &weight ||
        input.dataDeviceIds != weight.dataDeviceIds || input.dataType != weight.dataType ||
        input.dims[0] != weight.dims[0] ||
        input.dims[2] != weight.dims[transposeWeight ? 2 : 1] ||
        (input.dataType != q4core::DataType::FLOAT32 &&
         input.dataType != q4core::DataType::FLOAT16 &&
         input.dataType != q4core::DataType::BFLOAT16)) return false;

    const int batch = input.dims[0], rows = input.dims[1], m = input.dims[2];
    const int k = weight.dims[transposeWeight ? 1 : 2];
    if (!input.dataDeviceIds.empty()) Q4CudaSetDevice(input.dataDeviceIds[0]);
    output.dataType = input.dataType;
    output.ToDevice(q4core::DataDevice::CUDA, input.dataDeviceIds, false);
    output.Resize({batch, rows, k});
    output.Allocate();
    auto handle = getQ4CublasHandle();
    const auto operation = transposeWeight ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int weightStride = transposeWeight ? m : k;
    const long long inputSpatial = (long long)rows * m;
    const long long weightSpatial = (long long)m * k;
    const long long outputSpatial = (long long)rows * k;
    const float beta = 0;
    for (int row = 0; row < rows; ++row) {
        const void *x = (const char *)input.cudaData + (size_t)row * m * input.unitSize;
        void *y = (char *)output.cudaData + (size_t)row * k * output.unitSize;
        cublasStatus_t status;
        if (input.dataType == q4core::DataType::BFLOAT16) {
            status = cublasGemmStridedBatchedEx(handle, operation, CUBLAS_OP_N,
                k, 1, m, &alpha, weight.cudaData, CUDA_R_16BF, weightStride, weightSpatial,
                x, CUDA_R_16BF, m, inputSpatial, &beta, y, CUDA_R_16BF, k, outputSpatial,
                batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else if (input.dataType == q4core::DataType::FLOAT16) {
            const half halfAlpha = __float2half(alpha), halfBeta = __float2half(beta);
            status = cublasHgemmStridedBatched(handle, operation, CUBLAS_OP_N,
                k, 1, m, &halfAlpha, (const half *)weight.cudaData, weightStride, weightSpatial,
                (const half *)x, m, inputSpatial, &halfBeta, (half *)y, k, outputSpatial, batch);
        } else {
            status = cublasSgemmStridedBatched(handle, operation, CUBLAS_OP_N,
                k, 1, m, &alpha, (const float *)weight.cudaData, weightStride, weightSpatial,
                (const float *)x, m, inputSpatial, &beta, (float *)y, k, outputSpatial, batch);
        }
        q4core::Q4Check(status == CUBLAS_STATUS_SUCCESS,
            "CUDA single-row batched MatMul failed.");
    }
    return true;
}

bool Q4CudaBatchMatMul(const q4core::Data &input0, const q4core::Data &input1, q4core::Data &output,
                            int input0Spatial, int input1Spatial, int outputSpatial,
                            int input0Stride, int input1Stride,
                            int batch, int n, int m, int k, float alpha) {
    float *cudaInput0 = (float *) Q4CudaPrepareInput(input0);
    float *cudaInput1 = (float *) Q4CudaPrepareInput(input1);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    float beta = 0;
    auto q4CublasHandle = getQ4CublasHandle();
    cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;

    if (input0.dataType == q4core::DataType::FLOAT32 && input1.dataType == q4core::DataType::FLOAT32) {
        status = cublasSgemmStridedBatched(q4CublasHandle,
                                        CUBLAS_OP_N, CUBLAS_OP_N,
                                        k, n, m, &alpha,
                                        cudaInput1, input1Stride, input1Spatial,
                                        cudaInput0, input0Stride, input0Spatial,
                                        &beta,
                                        cudaOutput, k, k * n, batch);
    } else if (input0.dataType == q4core::DataType::FLOAT16 && input1.dataType == q4core::DataType::FLOAT16) {
        half h_alpha = __float2half(alpha), h_beta = __float2half(beta);
        status = cublasHgemmStridedBatched(q4CublasHandle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                k, n, m, &h_alpha,
                (half*)cudaInput1, input1Stride, input1Spatial,
                (half*)cudaInput0, input0Stride, input0Spatial,
                &h_beta,
                (half*)cudaOutput, k, k * n, batch);
    } else if (input0.dataType == q4core::DataType::BFLOAT16 &&
               input1.dataType == q4core::DataType::BFLOAT16) {
        status = cublasGemmStridedBatchedEx(
                q4CublasHandle, CUBLAS_OP_N, CUBLAS_OP_N,
                k, n, m, &alpha,
                cudaInput1, CUDA_R_16BF, input1Stride, input1Spatial,
                cudaInput0, CUDA_R_16BF, input0Stride, input0Spatial,
                &beta, cudaOutput, CUDA_R_16BF, k, k * n, batch,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (input0.dataType == q4core::DataType::FLOAT32 && input1.dataType == q4core::DataType::FLOAT16) {
        auto runHalfGemm = [&]() {
            size_t tempInput0Bytes = input0.Count(0) * sizeof(half);
            size_t tempOutputBytes = output.Count(0) * sizeof(half);
            size_t tempInput0AlignedBytes = Q4CudaAlignBytes(tempInput0Bytes, 256);
            size_t needBytes = tempInput0AlignedBytes + tempOutputBytes;
            size_t workspaceBytes = 0;
            bool workspaceOwn = false;
            uint8_t *workspace = (uint8_t*)Q4BorrowCudaTempBuffer(needBytes, &workspaceBytes, &workspaceOwn);
            bool useWorkspace = workspace != nullptr && workspaceBytes >= needBytes;
            half *tempInput0 = nullptr;
            half *tempOutput = nullptr;
            if (useWorkspace) {
                tempInput0 = (half*)workspace;
                tempOutput = (half*)(workspace + tempInput0AlignedBytes);
            } else {
                Q4ReleaseCudaTempBuffer(workspace, workspaceOwn);
                tempInput0 = (half*)Q4CudaMalloc(tempInput0Bytes);
                tempOutput = (half*)Q4CudaMalloc(tempOutputBytes);
                if (tempInput0 == nullptr || tempOutput == nullptr) {
                    Q4CudaFree(tempInput0);
                    Q4CudaFree(tempOutput);
                    return CUBLAS_STATUS_ALLOC_FAILED;
                }
            }
            Q4FloatToHalf(cudaInput0, tempInput0, input0.Count(0));

            half h_alpha = __float2half(alpha), h_beta = __float2half(beta);
            cublasStatus_t halfStatus = cublasHgemmStridedBatched(q4CublasHandle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    k, n, m, &h_alpha,
                    (half*)cudaInput1, input1Stride, input1Spatial,
                    (half*)tempInput0, input0Stride, input0Spatial,
                    &h_beta,
                    (half*)tempOutput, k, k * n, batch);
            if (halfStatus == CUBLAS_STATUS_SUCCESS) {
                Q4HalfToFloat(tempOutput, cudaOutput, output.Count(0));
            }
            if (useWorkspace) {
                Q4ReleaseCudaTempBuffer(workspace, workspaceOwn);
            } else {
                Q4CudaFree(tempInput0);
                Q4CudaFree(tempOutput);
            }
            return halfStatus;
        };

        size_t tempInput1Bytes = input1.Count(0) * sizeof(float);
        size_t workspaceBytes = 0;
        bool workspaceOwn = false;
        float *tempInput1 = (float*)Q4BorrowCudaTempBuffer(tempInput1Bytes, &workspaceBytes, &workspaceOwn);
        if (tempInput1 != nullptr && workspaceBytes >= tempInput1Bytes) {
            Q4HalfToFloat(cudaInput1, tempInput1, input1.Count(0));
            status = cublasSgemmStridedBatched(q4CublasHandle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    k, n, m, &alpha,
                    tempInput1, input1Stride, input1Spatial,
                    cudaInput0, input0Stride, input0Spatial,
                    &beta,
                    cudaOutput, k, k * n, batch);
            Q4ReleaseCudaTempBuffer(tempInput1, workspaceOwn);
        } else {
            Q4ReleaseCudaTempBuffer(tempInput1, workspaceOwn);
            status = runHalfGemm();
        }
    }

    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("status = %d\n", (int)status);
        printf("%d %d %d\n", k, n, m);
        printf("Error: cublas error in batch MatMul.\n");
        throw("cublas error");
        exit(0);
    }

    Q4CudaFinishInput(input0, cudaInput0);
    Q4CudaFinishInput(input1, cudaInput1);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

__global__ void Q4MappedGdnKktPointerKernel(
        const half *input0, const half *input1, half *output,
        const half **input0Pointers, const half **input1Pointers,
        half **outputPointers, int totalChunks, int keyHeads,
        int valueHeads, int matrixElements, int outputElements) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = valueHeads * totalChunks;
    if (index >= count) {
        return;
    }
    int valueHead = index / totalChunks;
    int chunk = index - valueHead * totalChunks;
    int keyHead = valueHead / (valueHeads / keyHeads);
    input0Pointers[index] =
        input0 + ((size_t)valueHead * totalChunks + chunk) * matrixElements;
    input1Pointers[index] =
        input1 + ((size_t)keyHead * totalChunks + chunk) * matrixElements;
    outputPointers[index] =
        output + ((size_t)valueHead * totalChunks + chunk) * outputElements;
}

static cublasStatus_t Q4RunRepeatedHeadGdnKkt(
        cublasHandle_t handle,
        const half *input0, const half *input1, half *output,
        int totalChunks, int keyHeads, int valueHeads,
        int rows, int columns, int inner, float alpha) {
    if (handle == nullptr || input0 == nullptr || input1 == nullptr ||
        output == nullptr || totalChunks <= 0 || keyHeads <= 0 ||
        valueHeads <= keyHeads || valueHeads % keyHeads != 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int headGroup = valueHeads / keyHeads;
    const long long input0MatrixElements = (long long)rows * inner;
    const long long input1MatrixElements = (long long)columns * inner;
    const long long outputMatrixElements = (long long)rows * columns;
    half hAlpha = __float2half(alpha);
    half hBeta = __float2half(0.0f);
    for (int valueHead = 0; valueHead < valueHeads; valueHead++) {
        int keyHead = valueHead / headGroup;
        cublasStatus_t status = cublasHgemmStridedBatched(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            columns, rows, inner, &hAlpha,
            input1 + (long long)keyHead * totalChunks * input1MatrixElements,
            inner, input1MatrixElements,
            input0 + (long long)valueHead * totalChunks * input0MatrixElements,
            inner, input0MatrixElements, &hBeta,
            output + (long long)valueHead * totalChunks * outputMatrixElements,
            columns, outputMatrixElements, totalChunks);
        if (status != CUBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

bool Q4CudaBatchMatMulTransBHeadMapped(
        const q4core::Data &input0, const q4core::Data &input1,
        q4core::Data &output, int headGroup, float alpha) {
    if (headGroup <= 1 || !std::isfinite(alpha) ||
        input0.dataDevice != q4core::DataDevice::CUDA ||
        input1.dataDevice != q4core::DataDevice::CUDA ||
        input0.dataType != q4core::DataType::FLOAT16 ||
        input1.dataType != q4core::DataType::FLOAT16 ||
        input0.cudaData == nullptr || input1.cudaData == nullptr ||
        input0.dims.size() != 5 || input1.dims.size() != 5 ||
        input0.dims[0] != 1 || input1.dims[0] != 1 ||
        input0.dims[1] != input1.dims[1] * headGroup ||
        input0.dims[2] != input1.dims[2] ||
        input0.dims[3] != input1.dims[3] ||
        input0.dims[4] != input1.dims[4] ||
        input0.dims[3] != 64 || input0.dims[4] != 128 ||
        !Q4CudaDataHasDenseStrides(input0) ||
        !Q4CudaDataHasDenseStrides(input1) ||
        !Q4CudaDataCanShareDevice(input0, input1)) {
        return false;
    }
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(input0, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }
    const int valueHeads = input0.dims[1];
    const int keyHeads = input1.dims[1];
    const int totalChunks = input0.dims[2];
    const int rows = input0.dims[3];
    const int inner = input0.dims[4];
    const int columns = input1.dims[3];
    const int batch = valueHeads * totalChunks;
    if (batch <= 0) {
        return false;
    }
    output.dataType = q4core::DataType::FLOAT16;
    output.Resize({1, valueHeads, totalChunks, rows, columns});
    output.ToDevice(
        q4core::DataDevice::CUDA, std::vector<int>{device});
    output.Allocate(false);
    if (output.cudaData == nullptr ||
        !Q4CudaDataHasDenseStrides(output) ||
        !Q4CudaDataCanShareDevice(input0, output)) {
        return false;
    }

    auto runRepeatedHeadFallback = [&](const char *reason,
                                       int mappedStatus) -> bool {
        static bool warned = false;
        if (reason != nullptr && !warned) {
            printf("fastq4 CUDA: mapped ragged GDN KKT %s (%d); "
                   "falling back to strided repeated-head GEMMs.\n",
                   reason, mappedStatus);
            warned = true;
        }
        cublasStatus_t fallbackStatus = Q4RunRepeatedHeadGdnKkt(
            getQ4CublasHandle(),
            (const half *)input0.cudaData,
            (const half *)input1.cudaData,
            (half *)output.cudaData,
            totalChunks, keyHeads, valueHeads,
            rows, columns, inner, alpha);
        if (fallbackStatus != CUBLAS_STATUS_SUCCESS) {
            printf("Error: repeated-head GDN KKT fallback failed (%d).\n",
                   (int)fallbackStatus);
            return false;
        }
        return true;
    };

    const char *pointerMode =
        ::q4core::Environment("FASTQ4_CUDA_GDN_MAPPED_KKT_BATCHED_POINTERS");
    bool useMappedPointers = pointerMode == nullptr || pointerMode[0] == '\0' ||
        Q4CudaEnvFlagEnabled(
            "FASTQ4_CUDA_GDN_MAPPED_KKT_BATCHED_POINTERS");
    if (!useMappedPointers) {
        return runRepeatedHeadFallback(nullptr, 0);
    }

    struct PointerScratch {
        void *data = nullptr;
        size_t capacity = 0;
        int device = -1;
        ~PointerScratch() {
            if (data == nullptr || device < 0) {
                return;
            }
            int oldDevice = 0;
            cudaGetDevice(&oldDevice);
            cudaSetDevice(device);
            Q4CudaFree(data);
            cudaSetDevice(oldDevice);
        }
    };
    static thread_local PointerScratch scratch;
    size_t pointerBytes = (size_t)batch * sizeof(half*);
    size_t needBytes = pointerBytes * 3;
    if (scratch.device != device || scratch.capacity < needBytes) {
        if (scratch.data != nullptr) {
            Q4CudaSyncCurrentThreadStream();
            Q4CudaFree(scratch.data);
        }
        scratch.data = Q4CudaMalloc(needBytes);
        if (scratch.data == nullptr) {
            scratch.capacity = 0;
            scratch.device = -1;
            return runRepeatedHeadFallback("pointer scratch allocation failed", 0);
        }
        scratch.capacity = needBytes;
        scratch.device = device;
    }
    const half **input0Pointers = (const half **)scratch.data;
    const half **input1Pointers = (const half **)(
        (uint8_t*)scratch.data + pointerBytes);
    half **outputPointers = (half **)(
        (uint8_t*)scratch.data + pointerBytes * 2);
    int threads = 256;
    Q4MappedGdnKktPointerKernel<<<
        (batch + threads - 1) / threads, threads>>>(
        (const half *)input0.cudaData,
        (const half *)input1.cudaData,
        (half *)output.cudaData,
        input0Pointers, input1Pointers, outputPointers,
        totalChunks, keyHeads, valueHeads, rows * inner,
        rows * columns);
    cudaError_t pointerState = cudaGetLastError();
    if (pointerState != cudaSuccess) {
        return runRepeatedHeadFallback(
            "pointer setup failed", (int)pointerState);
    }

    half hAlpha = __float2half(alpha);
    half hBeta = __float2half(0.0f);
    cublasStatus_t status = cublasHgemmBatched(
        getQ4CublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
        columns, rows, inner, &hAlpha,
        input1Pointers, inner,
        input0Pointers, inner, &hBeta,
        outputPointers, columns, batch);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return runRepeatedHeadFallback("batched GEMM failed", (int)status);
    }
    return true;
}

bool Q4CudaBatchMatMulTransB(const q4core::Data &input0, const q4core::Data &input1, q4core::Data &output,
                                  int input0Spatial, int input1Spatial, int outputSpatial,
                                  int input0Stride, int input1Stride,
                                  int batch, int n, int m, int k, float alpha) {
    float *cudaInput0 = (float *) Q4CudaPrepareInput(input0);
    float *cudaInput1 = (float *) Q4CudaPrepareInput(input1);
    float *cudaOutput = (float *) Q4CudaPrepareOutput(output);
    // Packed callers may pass zero. Row views in a strided batch share their parent output pitch.
    const int outputPitch = outputSpatial > 0 ? outputSpatial : k * n;
    float beta = 0;
    auto q4CublasHandle = getQ4CublasHandle();
    cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;

    if (input0.dataType == q4core::DataType::FLOAT32 && input1.dataType == q4core::DataType::FLOAT32) {
        status = cublasSgemmStridedBatched(q4CublasHandle,
                                       CUBLAS_OP_T, CUBLAS_OP_N,
                                       k, n, m, &alpha,
                                       cudaInput1, input1Stride, input1Spatial,
                                       cudaInput0, input0Stride, input0Spatial,
                                       &beta,
                                       cudaOutput, k, outputPitch, batch);
    } else if (output.dataType == q4core::FLOAT32 && input0.dataType == input1.dataType &&
               (input0.dataType == q4core::BFLOAT16 || input0.dataType == q4core::FLOAT16)) {
        const auto type = input0.dataType == q4core::BFLOAT16 ? CUDA_R_16BF : CUDA_R_16F;
        status = cublasGemmStridedBatchedEx(q4CublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
                k, n, m, &alpha, cudaInput1, type, input1Stride, input1Spatial,
                cudaInput0, type, input0Stride, input0Spatial, &beta, cudaOutput, CUDA_R_32F,
                k, outputPitch, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (input0.dataType == q4core::DataType::FLOAT16 && input1.dataType == q4core::DataType::FLOAT16) {
        half h_alpha = __float2half(alpha), h_beta = __float2half(beta);
        status = cublasHgemmStridedBatched(q4CublasHandle,
                                        CUBLAS_OP_T, CUBLAS_OP_N,
                                        k, n, m, &h_alpha,
                                        (half*)cudaInput1, input1Stride, input1Spatial,
                                        (half*)cudaInput0, input0Stride, input0Spatial,
                                        &h_beta,
                                        (half*)cudaOutput, k, outputPitch, batch);
    } else if (input0.dataType == q4core::DataType::BFLOAT16 &&
               input1.dataType == q4core::DataType::BFLOAT16) {
        bool handled = false;
        if (handled) {
            status = CUBLAS_STATUS_SUCCESS;
        } else {
            status = cublasGemmStridedBatchedEx(
                    q4CublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
                    k, n, m, &alpha,
                    cudaInput1, CUDA_R_16BF, input1Stride, input1Spatial,
                    cudaInput0, CUDA_R_16BF, input0Stride, input0Spatial,
                    &beta, cudaOutput, CUDA_R_16BF, k, outputPitch, batch,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    } else if (input0.dataType == q4core::DataType::FLOAT32 && input1.dataType == q4core::DataType::FLOAT16) {
        auto runHalfGemm = [&]() {
            size_t tempInput0Bytes = input0.Count(0) * sizeof(half);
            size_t tempOutputBytes = output.Count(0) * sizeof(half);
            size_t tempInput0AlignedBytes = Q4CudaAlignBytes(tempInput0Bytes, 256);
            size_t needBytes = tempInput0AlignedBytes + tempOutputBytes;
            size_t workspaceBytes = 0;
            bool workspaceOwn = false;
            uint8_t *workspace = (uint8_t*)Q4BorrowCudaTempBuffer(needBytes, &workspaceBytes, &workspaceOwn);
            bool useWorkspace = workspace != nullptr && workspaceBytes >= needBytes;
            half *tempInput0 = nullptr;
            half *tempOutput = nullptr;
            if (useWorkspace) {
                tempInput0 = (half*)workspace;
                tempOutput = (half*)(workspace + tempInput0AlignedBytes);
            } else {
                Q4ReleaseCudaTempBuffer(workspace, workspaceOwn);
                tempInput0 = (half*)Q4CudaMalloc(tempInput0Bytes);
                tempOutput = (half*)Q4CudaMalloc(tempOutputBytes);
                if (tempInput0 == nullptr || tempOutput == nullptr) {
                    Q4CudaFree(tempInput0);
                    Q4CudaFree(tempOutput);
                    return CUBLAS_STATUS_ALLOC_FAILED;
                }
            }
            Q4FloatToHalf(cudaInput0, tempInput0, input0.Count(0));

            half h_alpha = __float2half(alpha), h_beta = __float2half(beta);
            cublasStatus_t halfStatus = cublasHgemmStridedBatched(q4CublasHandle,
                                            CUBLAS_OP_T, CUBLAS_OP_N,
                                            k, n, m, &h_alpha,
                                            (half*)cudaInput1, input1Stride, input1Spatial,
                                            (half*)tempInput0, input0Stride, input0Spatial,
                                            &h_beta,
                                            (half*)tempOutput, k, k * n, batch);
            if (halfStatus == CUBLAS_STATUS_SUCCESS) {
                if (outputPitch == k * n) {
                    Q4HalfToFloat(tempOutput, cudaOutput, output.Count(0));
                } else {
                    for (int i = 0; i < batch; ++i)
                        Q4HalfToFloat(tempOutput + size_t(i) * k * n, cudaOutput + size_t(i) * outputPitch, k * n);
                }
            }
            if (useWorkspace) {
                Q4ReleaseCudaTempBuffer(workspace, workspaceOwn);
            } else {
                Q4CudaFree(tempInput0);
                Q4CudaFree(tempOutput);
            }
            return halfStatus;
        };

        size_t tempInput1Bytes = input1.Count(0) * sizeof(float);
        size_t workspaceBytes = 0;
        bool workspaceOwn = false;
        float *tempInput1 = (float*)Q4BorrowCudaTempBuffer(tempInput1Bytes, &workspaceBytes, &workspaceOwn);
        if (tempInput1 != nullptr && workspaceBytes >= tempInput1Bytes) {
            Q4HalfToFloat(cudaInput1, tempInput1, input1.Count(0));
            status = cublasSgemmStridedBatched(q4CublasHandle,
                                            CUBLAS_OP_T, CUBLAS_OP_N,
                                            k, n, m, &alpha,
                                            tempInput1, input1Stride, input1Spatial,
                                            cudaInput0, input0Stride, input0Spatial,
                                            &beta,
                                            cudaOutput, k, outputPitch, batch);
            Q4ReleaseCudaTempBuffer(tempInput1, workspaceOwn);
        } else {
            Q4ReleaseCudaTempBuffer(tempInput1, workspaceOwn);
            status = runHalfGemm();
        }
    }

    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("status = %d\n", (int)status);
        printf("%d %d %d\n", k, n, m);
        printf("Error: cublas error in batch MatMulTransB.\n");
        throw("cublas error");
        exit(0);
    }

    Q4CudaFinishInput(input0, cudaInput0);
    Q4CudaFinishInput(input1, cudaInput1);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaRotatePosition2D(q4core::Data &data, const q4core::Data &positionIds,
                                 const q4core::Data &sinData, const q4core::Data &cosData, int rotaryDim) {
    float *cudaData = (float *) Q4CudaPrepareInput(data);
    float *cudaPositionIds = (float *) Q4CudaPrepareInput(positionIds);
    float *cudaSin = (float *) Q4CudaPrepareInput(sinData);
    float *cudaCos = (float *) Q4CudaPrepareInput(cosData);

    int outer = data.dims[0] * data.dims[1];
    int spatial = data.Count(2);
    int len = data.dims[0], bs = data.dims[1];
    int n = data.dims[2], m = data.dims[3];
    Q4RotatePosition2DKernel <<< outer * 2 * n, std::min(rotaryDim, m / 4) >>> (cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                len, bs, spatial, n, m,
                                                                                (int)positionIds.dims.back(), (int)sinData.dims[1], rotaryDim);

    Q4CudaFinishInput(positionIds, cudaPositionIds);
    Q4CudaFinishInput(sinData, cudaSin);
    Q4CudaFinishInput(cosData, cudaCos);
    Q4CudaFinishOutput(data, cudaData);

    return true;
}

bool Q4CudaNearlyRotatePosition2D(q4core::Data &data, const q4core::Data &positionIds,
                                       const q4core::Data &sinData, const q4core::Data &cosData, int rotaryDim, int positionStride) {
    float *cudaData = (float *) Q4CudaPrepareInput(data);
    float *cudaPositionIds = (float *) Q4CudaPrepareInput(positionIds);
    float *cudaSin = (float *) Q4CudaPrepareInput(sinData);
    float *cudaCos = (float *) Q4CudaPrepareInput(cosData);

    int outer = data.dims[0] * data.dims[1];
    int spatial = data.Count(2);
    int len = data.dims[0], bs = data.dims[1];
    int n = data.dims[2], m = data.dims[3];
    positionStride = (int)positionIds.dims.back() * positionStride;

    if (data.dataType == q4core::DataType::FLOAT32) {
        Q4NearlyRotatePosition2DKernel <<< outer * n, std::min(rotaryDim, m / 2) >>> (cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                    len, bs, spatial, n, m,
                                                                                    positionStride, (int)sinData.dims[1], rotaryDim);
    } else if (data.dataType == q4core::DataType::FLOAT16) {
        Q4NearlyRotatePosition2DKernel <<< outer * n, std::min(rotaryDim, m / 2) >>> ((half*)cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                    len, bs, spatial, n, m,
                                                                                    positionStride, (int)sinData.dims[1], rotaryDim);
    } else if (data.dataType == q4core::DataType::BFLOAT16) {
        Q4NearlyRotatePosition2DKernel <<< outer * n, std::min(rotaryDim, m / 2) >>> ((__nv_bfloat16*)cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                    len, bs, spatial, n, m,
                                                                                    positionStride, (int)sinData.dims[1], rotaryDim);
    }

    Q4CudaFinishInput(positionIds, cudaPositionIds);
    Q4CudaFinishInput(sinData, cudaSin);
    Q4CudaFinishInput(cosData, cudaCos);
    Q4CudaFinishOutput(data, cudaData);
    return true;
}

bool Q4CudaLlamaRotatePosition2D(q4core::Data &data, const q4core::Data &positionIds,
                                      const q4core::Data &sinData, const q4core::Data &cosData, int rotaryDim) {
    float *cudaData = (float *) Q4CudaPrepareInput(data);
    float *cudaPositionIds = (float *) Q4CudaPrepareInput(positionIds);
    float *cudaSin = (float *) Q4CudaPrepareInput(sinData);
    float *cudaCos = (float *) Q4CudaPrepareInput(cosData);

    int outer = data.dims[0] * data.dims[1];
    int spatial = data.Count(2);
    int bs = data.dims[0], len = data.dims[1];
    int n = data.dims[2], m = data.dims[3];

    if (data.dataType == q4core::DataType::FLOAT32) {
        Q4LlamaRotatePosition2DKernel <<< outer * n, std::min(rotaryDim, m / 2) >>> (cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                 len, bs, spatial, n, m,
                                                                                 (int)positionIds.dims.back(), (int)sinData.dims[1], rotaryDim);
    } else if (data.dataType == q4core::DataType::FLOAT16) {
        Q4LlamaRotatePosition2DKernel <<< outer * n, std::min(rotaryDim, m / 2) >>> ((half*)cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                 len, bs, spatial, n, m,
                                                                                 (int)positionIds.dims.back(), (int)sinData.dims[1], rotaryDim);
    } else if (data.dataType == q4core::DataType::BFLOAT16) {
        Q4LlamaRotatePosition2DKernel <<< outer * n, std::min(rotaryDim, m / 2) >>> ((__nv_bfloat16*)cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                 len, bs, spatial, n, m,
                                                                                 (int)positionIds.dims.back(), (int)sinData.dims[1], rotaryDim);
    }
    Q4CudaFinishInput(positionIds, cudaPositionIds);
    Q4CudaFinishInput(sinData, cudaSin);
    Q4CudaFinishInput(cosData, cudaCos);
    Q4CudaFinishOutput(data, cudaData);
    return true;
}

bool Q4CudaLlamaRotatePosition2DPart(q4core::Data &data, const q4core::Data &positionIds,
                                      const q4core::Data &sinData, const q4core::Data &cosData, int rotaryDim, int part) {
    float *cudaData = (float *) Q4CudaPrepareInput(data);
    float *cudaPositionIds = (float *) Q4CudaPrepareInput(positionIds);
    float *cudaSin = (float *) Q4CudaPrepareInput(sinData);
    float *cudaCos = (float *) Q4CudaPrepareInput(cosData);

    int outer = data.dims[0] * data.dims[1];
    int spatial = data.Count(2);
    int bs = data.dims[0], len = data.dims[1];
    int n = data.dims[2], m = data.dims[3];

    if (data.dataType == q4core::DataType::FLOAT32) {
        Q4LlamaRotatePosition2DPartKernel <<< outer * n, std::min(rotaryDim, part / 2) >>> (cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                 len, bs, spatial, n, m,
                                                                                 (int)positionIds.dims.back(), (int)sinData.dims[1], part);
    } else if (data.dataType == q4core::DataType::FLOAT16) {
        Q4LlamaRotatePosition2DPartKernel <<< outer * n, std::min(rotaryDim, part / 2) >>> ((half*)cudaData, cudaPositionIds, cudaSin, cudaCos,
                                                                                 len, bs, spatial, n, m,
                                                                                 (int)positionIds.dims.back(), (int)sinData.dims[1], part);
    }
    Q4CudaFinishInput(positionIds, cudaPositionIds);
    Q4CudaFinishInput(sinData, cudaSin);
    Q4CudaFinishInput(cosData, cudaCos);
    Q4CudaFinishOutput(data, cudaData);
    return true;
}

bool Q4CudaRopeEncoding(q4core::Data &data, const q4core::Data &positionIds, int rotaryDim, float ropeTheta, float ropeScale, bool preciseFreq) {
    float *cudaData = (float *) Q4CudaPrepareInput(data);
    float *cudaPositionIds = (float *) Q4CudaPrepareInput(positionIds);

    int outer = data.dims[0] * data.dims[1];
    int spatial = data.Count(2);
    int bs = data.dims[0], len = data.dims[1];
    int n = data.dims[2], m = data.dims[3];

    int halfDim = rotaryDim / 2;
    if (data.dataType == q4core::DataType::FLOAT32) {
        Q4RopeEncodingKernel <<< outer * n, halfDim >>> (cudaData, cudaPositionIds,
                                                                                 len, bs, spatial, n, m,
                                                                                 (int)positionIds.dims.back(), rotaryDim, ropeTheta, ropeScale, preciseFreq);
    } else if (data.dataType == q4core::DataType::FLOAT16) {
        Q4RopeEncodingKernel <<< outer * n, halfDim >>> ((half*)cudaData, cudaPositionIds,
                                                                                 len, bs, spatial, n, m,
                                                                                 (int)positionIds.dims.back(), rotaryDim, ropeTheta, ropeScale, preciseFreq);
    } else if (data.dataType == q4core::DataType::BFLOAT16) {
        Q4RopeEncodingKernel <<< outer * n, halfDim >>> ((__nv_bfloat16*)cudaData, cudaPositionIds,
                                                                                 len, bs, spatial, n, m,
                                                                                 (int)positionIds.dims.back(), rotaryDim, ropeTheta, ropeScale, preciseFreq);
    }
    Q4CudaFinishInput(positionIds, cudaPositionIds);
    Q4CudaFinishOutput(data, cudaData);
    return true;
}

bool Q4CudaInterleavedRope(q4core::Data &data, const q4core::Data &positionIds, int rotaryDim,
                                      int sectionT, int sectionH, int sectionW,
                                      float ropeTheta, float ropeScale) {
    q4core::Q4Check(data.dims.size() == 4, "Qwen4 interleaved RoPE expects [batch, seq, heads, dim] input.");
    q4core::Q4Check(data.dims[0] == 1, "Qwen4 interleaved RoPE currently supports batch size 1 only.");
    q4core::Q4Check(positionIds.dims.size() == 2 && positionIds.dims[0] == 3,
                             "Qwen4 interleaved RoPE expects position ids with shape [3, seq].");
    q4core::Q4Check(sectionT + sectionH + sectionW == rotaryDim / 2,
                             "Qwen4 interleaved RoPE section sizes must sum to rotary_dim / 2.");

    float *cudaData = (float *) Q4CudaPrepareInput(data);
    float *cudaPositionIds = (float *) Q4CudaPrepareInput(positionIds);

    int outer = data.dims[0] * data.dims[1];
    int spatial = data.Count(2);
    int len = data.dims[1];
    int n = data.dims[2], m = data.dims[3];
    int halfDim = rotaryDim / 2;
    int positionStride = (int) positionIds.dims.back();

    if (data.dataType == q4core::DataType::FLOAT32) {
        Q4InterleavedRopeKernel <<< outer * n, halfDim >>> (
            cudaData, cudaPositionIds, len, spatial, n, m, positionStride,
            rotaryDim, sectionH, sectionW, ropeTheta, ropeScale);
    } else if (data.dataType == q4core::DataType::FLOAT16) {
        Q4InterleavedRopeKernel <<< outer * n, halfDim >>> (
            (half*) cudaData, cudaPositionIds, len, spatial, n, m, positionStride,
            rotaryDim, sectionH, sectionW, ropeTheta, ropeScale);
    } else if (data.dataType == q4core::DataType::BFLOAT16) {
        Q4InterleavedRopeKernel <<< outer * n, halfDim >>> (
            (__nv_bfloat16*) cudaData, cudaPositionIds, len, spatial, n, m, positionStride,
            rotaryDim, sectionH, sectionW, ropeTheta, ropeScale);
    }
    Q4CudaFinishInput(positionIds, cudaPositionIds);
    Q4CudaFinishOutput(data, cudaData);
    return true;
}

bool Q4CudaRepeatPenalty (q4core::Data &input, q4core::Data &penalty, q4core::Data &penaltyScale) {
    float *inputData = (float*)input.cudaData;
    float *penaltyData = (float*)penalty.cudaData;
    float *penaltyScaleData = (float*)penaltyScale.cudaData;
    int batch = penalty.dims[0], tokens = penalty.dims[1];
    int vocabs = input.dims.back();

    Q4RepeatPenaltyKernel <64> <<<batch, 64>>> (inputData, penaltyData, penaltyScaleData, tokens, vocabs);
    return true;
}

__global__ void Q4CudaNaiveConv2DKernel(float *input, float *weight, float *bias, int inputChannels, int outputChannels, int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, int inputHeight, int inputWidth, int outputHeight, int outputWidth, float *output) {
    int oc = blockIdx.x;
    output += oc * outputHeight * outputWidth;
    {
        float *startWeight = weight + oc * (inputChannels * kernelH * kernelW);
        for (int t = threadIdx.x; t < outputHeight * outputWidth; t += blockDim.x) {
            int oh = t / outputWidth;
            int ow = t % outputWidth;

            int ih = oh * strideH - padH;
            int iw = ow * strideW - padW;
            float value = bias[oc];
            float *curWeight = startWeight;
            for (int c = 0; c < inputChannels; c++) {
                float *curInput = (float*)input + c * inputHeight * inputWidth;
                for (int h = 0; h < kernelH; h++) {
                    for (int w = 0; w < kernelW; w++) {
                        float inputValue = 0;
                        if (ih + h >= 0 && ih + h < inputHeight && iw + w >= 0 && iw + w < inputWidth) {
                            inputValue = curInput[(ih + h) * inputWidth + (iw + w)];
                        }
                        value += inputValue * (*(curWeight++));
                    }
                }
            }
            output[oh * outputWidth + ow] = value;
        }
    }
}

__global__ void Q4CudaNaiveConv2DHalfKernel(float *input, half *weight, float *bias, int inputChannels, int outputChannels, int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, int inputHeight, int inputWidth, int outputHeight, int outputWidth, float *output) {
    int oc = blockIdx.x;
    output += oc * outputHeight * outputWidth;
    {
        half *startWeight = weight + oc * (inputChannels * kernelH * kernelW);
        for (int t = threadIdx.x; t < outputHeight * outputWidth; t += blockDim.x) {
            int oh = t / outputWidth;
            int ow = t % outputWidth;

            int ih = oh * strideH - padH;
            int iw = ow * strideW - padW;
            float value = bias[oc];
            half *curWeight = startWeight;
            for (int c = 0; c < inputChannels; c++) {
                float *curInput = (float*)input + c * inputHeight * inputWidth;
                for (int h = 0; h < kernelH; h++) {
                    for (int w = 0; w < kernelW; w++) {
                        float inputValue = 0;
                        if (ih + h >= 0 && ih + h < inputHeight && iw + w >= 0 && iw + w < inputWidth) {
                            inputValue = curInput[(ih + h) * inputWidth + (iw + w)];
                        }
                        value += inputValue * __half2float(*(curWeight++));
                    }
                }
            }
            output[oh * outputWidth + ow] = value;
        }
    }
}

template <typename T>
// CUDA kernel for per-channel 1D convolution
__global__ void Conv1DPerChannelKernel(
    T* input,
    const float* weight,
    const float* bias,
    T* output,
    int batchSize,
    int inputChannels,
    int outputChannels,
    int inputLength,
    int outputLength,
    int kernelSize,
    int stride,
    int padding,
    int groups) {
    
    // 计算当前线程处理的位置
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int totalElements = batchSize * outputChannels * outputLength;
    
    if (tid >= totalElements) return;
    
    // 解析输出位置 (batch, channel, position)
    int ol = tid % outputLength;
    int oc = (tid / outputLength) % outputChannels;
    int b = tid / (outputChannels * outputLength);
    
    // 对于逐通道卷积，每个输出通道对应一个输入通道
    int g = oc;  // group index (因为 groups = inputChannels)
    int ic = g;  // 对应的输入通道
    
    // 计算输入起始位置
    int il_start = ol * stride - padding;
    
    // 初始化输出值（加上bias）
    float value = bias ? bias[oc] : 0.0f;
    
    // 获取权重和输入的指针
    const float* curWeight = weight + oc * kernelSize;
    const T* curInput = input + b * inputChannels * inputLength + ic * inputLength;
    
    // 执行卷积
    #pragma unroll
    for (int k = 0; k < kernelSize; k++) {
        int inputPos = il_start + k;
        
        // 边界检查
        if (inputPos >= 0 && inputPos < inputLength) {
            value += (float)curInput[inputPos] * curWeight[k];
        }
    }
    
    // 写入输出
    output[tid] = (T)value;
}

// 主函数
bool Q4CudaConv1DPerChannelFloat32(
    const q4core::Data &input,
    q4core::Data &weight,
    q4core::Data &bias,
    int inputChannels, 
    int outputChannels, 
    int kernelSize, 
    int stride, 
    int padding, 
    q4core::Data &output) {
    
    int groups = inputChannels;
    std::vector<int> dims = input.dims;
    int batchSize = dims[0];
    int inputLength = dims[2];
    int outputLength = (inputLength + 2 * padding - kernelSize) / stride + 1;
    
    // 准备输出维度
    output.Resize({batchSize, outputChannels, outputLength});
    
    // 获取设备指针
    float *d_input = (float*)input.cudaData;
    float *d_weight = (float*)weight.cudaData;
    float *d_bias = bias.dims.size() > 0 ? (float*)bias.cudaData : nullptr;
    float *d_output = (float*)output.cudaData;
    
    // 配置kernel参数
    int totalElements = batchSize * outputChannels * outputLength;
    int threadsPerBlock = 256;
    int blocksPerGrid = (totalElements + threadsPerBlock - 1) / threadsPerBlock;

    if (input.dataType == q4core::DataType::FLOAT32) {
        Conv1DPerChannelKernel<float> <<<blocksPerGrid, threadsPerBlock>>>(
                d_input, d_weight, d_bias, d_output,
                batchSize, inputChannels, outputChannels,
                inputLength, outputLength,
                kernelSize, stride, padding, groups
        );
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Conv1DPerChannelKernel<half> <<<blocksPerGrid, threadsPerBlock>>>(
                (half*)d_input, d_weight, d_bias, (half*)d_output,
                batchSize, inputChannels, outputChannels,
                inputLength, outputLength,
                kernelSize, stride, padding, groups
        );
    } else if (input.dataType == q4core::DataType::BFLOAT16) {
        Conv1DPerChannelKernel<__nv_bfloat16> <<<blocksPerGrid, threadsPerBlock>>>(
                (__nv_bfloat16*)d_input, d_weight, d_bias, (__nv_bfloat16*)d_output,
                batchSize, inputChannels, outputChannels,
                inputLength, outputLength,
                kernelSize, stride, padding, groups
        );
    }

    DeviceSync();
    return true;
}

__global__ void Q4Conv1DPerChannelSiluSingleTokenHalfKernel(const half *input, const float *weight,
                                                                 const float *bias, half *output, int channels) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }

    const half *curInput = input + c * 4;
    const float *curWeight = weight + c * 4;
    float value = bias ? bias[c] : 0.0f;
    value += __half2float(curInput[0]) * curWeight[0];
    value += __half2float(curInput[1]) * curWeight[1];
    value += __half2float(curInput[2]) * curWeight[2];
    value += __half2float(curInput[3]) * curWeight[3];

    half conv = __float2half_rn(value);
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(conv);
    output[c] = __float2half(x / (1.0f + expf(-x)));
#else
    output[c] = __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
}

__global__ void Q4ShiftAppendConv1DPerChannelSiluSingleTokenHalfKernel(
    half *cache, const half *newToken, const float *weight, const float *bias,
    half *output, int batch, int channels) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (row >= total) {
        return;
    }

    int c = row % channels;
    half *cacheRow = cache + row * 4;
    const float *curWeight = weight + c * 4;
    half x0 = cacheRow[1];
    half x1 = cacheRow[2];
    half x2 = cacheRow[3];
    half x3 = newToken[row];
    cacheRow[0] = x0;
    cacheRow[1] = x1;
    cacheRow[2] = x2;
    cacheRow[3] = x3;

    float value = bias ? bias[c] : 0.0f;
    value += __half2float(x0) * curWeight[0];
    value += __half2float(x1) * curWeight[1];
    value += __half2float(x2) * curWeight[2];
    value += __half2float(x3) * curWeight[3];

    half conv = __float2half_rn(value);
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(conv);
    output[row] = __float2half(x / (1.0f + expf(-x)));
#else
    output[row] = __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
}

__global__ void Q4ShiftAppendConv1DPerChannelSiluTwoTokenHalfKernel(
    half *cache, const half *newTokens, const float *weight, const float *bias,
    half *output, half *firstTokenCache, int batch, int channels) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (row >= total) {
        return;
    }

    int c = row % channels;
    half *cacheRow = cache + row * 4;
    const half *tokenRow = newTokens + row * 2;
    half t0 = tokenRow[0];
    half t1 = tokenRow[1];
    half x1 = cacheRow[1];
    half x2 = cacheRow[2];
    half x3 = cacheRow[3];

    if (firstTokenCache) {
        half *firstRow = firstTokenCache + row * 4;
        firstRow[0] = x1;
        firstRow[1] = x2;
        firstRow[2] = x3;
        firstRow[3] = t0;
    }

    cacheRow[0] = x2;
    cacheRow[1] = x3;
    cacheRow[2] = t0;
    cacheRow[3] = t1;

    const float *curWeight = weight + c * 4;
    float value0 = bias ? bias[c] : 0.0f;
    value0 += __half2float(x1) * curWeight[0];
    value0 += __half2float(x2) * curWeight[1];
    value0 += __half2float(x3) * curWeight[2];
    value0 += __half2float(t0) * curWeight[3];

    float value1 = bias ? bias[c] : 0.0f;
    value1 += __half2float(x2) * curWeight[0];
    value1 += __half2float(x3) * curWeight[1];
    value1 += __half2float(t0) * curWeight[2];
    value1 += __half2float(t1) * curWeight[3];

    half conv0 = __float2half_rn(value0);
    half conv1 = __float2half_rn(value1);
    half *outputRow = output + row * 2;
#ifdef CUDA_NO_TENSOR_CORE
    float y0 = __half2float(conv0);
    float y1 = __half2float(conv1);
    outputRow[0] = __float2half(y0 / (1.0f + expf(-y0)));
    outputRow[1] = __float2half(y1 / (1.0f + expf(-y1)));
#else
    outputRow[0] = __hdiv(conv0, __hadd(__float2half(1.0f), hexp(-conv0)));
    outputRow[1] = __hdiv(conv1, __hadd(__float2half(1.0f), hexp(-conv1)));
#endif
}

static constexpr int FASTQ4_CUDA_MTP_FAST_SEQ_MAX = 8;
static constexpr int FASTQ4_CUDA_MTP_PREFIX_SNAPSHOT_MAX =
    FASTQ4_CUDA_MTP_FAST_SEQ_MAX - 1;
// Ordinary batched prefill does not materialize per-token MTP snapshots.  Its
// conv cache update can therefore reuse the pointer kernel for a much longer
// sequence without growing the fixed snapshot-pointer array.
static constexpr int FASTQ4_CUDA_BATCH_PREFILL_SEQ_MAX = 4096;

bool Q4CudaDataHasDenseStrides(const q4core::Data &data) {
    if (data.dims.empty() || data.strides.size() != data.dims.size()) {
        return false;
    }
    uint64_t expected = 1;
    for (int i = (int)data.dims.size() - 1; i >= 0; i--) {
        if (data.dims[i] < 0 || data.strides[i] != expected) {
            return false;
        }
        if (data.dims[i] > 0 && expected > ~(uint64_t)0 / (uint64_t)data.dims[i]) {
            return false;
        }
        expected *= (uint64_t)data.dims[i];
    }
    return true;
}

static bool Q4CudaResolveDataDeviceId(const q4core::Data &data,
                                            int &deviceId, bool capturing) {
    if (data.dataDevice != q4core::DataDevice::CUDA ||
        data.dataDeviceIds.size() > 1) {
        return false;
    }
    if (data.cudaData == nullptr) {
        return false;
    }
    // cudaPointerGetAttributes is a synchronous pointer query and invalidates
    // an active stream capture. Whole-step graph paths run the identical
    // topology eagerly first, where the pointer/metadata agreement below is
    // checked. During capture allocations and device placement are frozen, so
    // the single-device metadata is the graph-safe source of truth. Ambiguous
    // views (no device id) still fail closed and use the eager fallback.
    if (capturing) {
        if (data.dataDeviceIds.size() != 1 || data.dataDeviceIds[0] < 0) {
            return false;
        }
        deviceId = data.dataDeviceIds[0];
        return true;
    }
    // Fake/view tensors may omit dataDeviceIds, and a reused view may retain a
    // stale id from its previous owner.  Resolve the allocation itself and,
    // when metadata is present, require both sources to agree.
    int pointerDevice = GetPointerDeviceId(data.cudaData);
    if (pointerDevice < 0 ||
        (!data.dataDeviceIds.empty() && data.dataDeviceIds[0] != pointerDevice)) {
        return false;
    }
    deviceId = pointerDevice;
    return true;
}

bool Q4CudaResolveDataDeviceId(const q4core::Data &data, int &deviceId) {
    return Q4CudaResolveDataDeviceId(data, deviceId, Q4CudaGraphIsCapturingFast());
}

bool Q4CudaDataCanShareDevice(const q4core::Data &reference,
                                          const q4core::Data &other) {
    if (reference.multiDeviceData || other.multiDeviceData ||
        reference.dataDevice != q4core::DataDevice::CUDA ||
        other.dataDevice != q4core::DataDevice::CUDA ||
        reference.dataDeviceIds.size() > 1 || other.dataDeviceIds.size() > 1) {
        return false;
    }
    int referenceDevice = -1;
    int otherDevice = -1;
    return Q4CudaResolveDataDeviceId(reference, referenceDevice) &&
           Q4CudaResolveDataDeviceId(other, otherDevice) &&
           referenceDevice == otherDevice;
}

namespace {
    struct Q4CudaGraphPointerTableScope {
        const void *owner = nullptr;
        size_t nextSlot = 0;
    };

    static thread_local std::vector<Q4CudaGraphPointerTableScope>
        q4CudaGraphPointerTableScopes;
}

void Q4CudaGraphPointerTablesBegin(const void *owner) {
    Q4CudaGraphPointerTableScope scope;
    scope.owner = owner;
    q4CudaGraphPointerTableScopes.push_back(scope);
}

void Q4CudaGraphPointerTablesEnd() {
    if (q4CudaGraphPointerTableScopes.empty()) {
        Q4CudaSetThreadError();
        return;
    }
    q4CudaGraphPointerTableScopes.pop_back();
}

// Batched linear-attention kernels consume small arrays of request-local
// cache pointers. Ordinary eager execution reuses one per-thread scratch and
// updates it on the same PTDS immediately before each consumer. Whole-step
// graph warmup instead assigns one stable table per deterministic call slot;
// this keeps graph addresses valid without accumulating a new CUDA allocation
// for every request's exact pointer vector.
static void **Q4CudaStagePointers(const std::vector<void*> &pointers) {
    struct PointerTable {
        void *data = nullptr;
        size_t capacity = 0;
        int device = -1;
        std::vector<void*> pointers;

        ~PointerTable() {
            if (data == nullptr || device < 0) {
                return;
            }
            int oldDevice = 0;
            cudaGetDevice(&oldDevice);
            cudaSetDevice(device);
            Q4CudaFree(data);
            cudaSetDevice(oldDevice);
        }
    };
    using PointerTableKey = std::tuple<const void*, int, size_t>;
    static thread_local std::map<PointerTableKey,
                                 std::unique_ptr<PointerTable> > graphTables;
    static thread_local PointerTable eagerScratch;
    if (pointers.empty()) {
        return nullptr;
    }
    int device = Q4CudaGetDevice();
    size_t bytes = pointers.size() * sizeof(void*);
    bool graphScoped = !q4CudaGraphPointerTableScopes.empty() &&
        q4CudaGraphPointerTableScopes.back().owner != nullptr;
    PointerTable *table = nullptr;
    if (graphScoped) {
        Q4CudaGraphPointerTableScope &scope =
            q4CudaGraphPointerTableScopes.back();
        PointerTableKey key(scope.owner, device, scope.nextSlot++);
        auto &entry = graphTables[key];
        if (entry == nullptr) {
            if (Q4CudaGraphIsCapturingFast()) {
                Q4CudaSetThreadError();
                return nullptr;
            }
            entry.reset(new PointerTable());
        }
        table = entry.get();
    } else {
        table = &eagerScratch;
    }

    bool needAllocate = table->device != device ||
                        table->capacity < bytes;
    bool needUpdate = needAllocate || table->pointers != pointers;
    if ((needAllocate || needUpdate) && Q4CudaGraphIsCapturingFast()) {
        // The warmup for this exact graph topology must create and populate
        // every slot. A miss here means host control flow changed; finish the
        // common TP capture protocol and discard the graph.
        Q4CudaSetThreadError();
        return nullptr;
    }
    if (needAllocate) {
        if (table->data != nullptr) {
            Q4CudaSyncCurrentThreadStream();
            Q4CudaFree(table->data);
        }
        table->data = Q4CudaMalloc(bytes);
        table->capacity = bytes;
        table->device = device;
        if (table->data == nullptr) {
            Q4CudaSetThreadError();
            return nullptr;
        }
    }
    if (needUpdate) {
        table->pointers = pointers;
        checkCudaErrors(
            "Error: CUDA error when staging batched cache pointers.",
            cudaMemcpyAsync(table->data, table->pointers.data(), bytes,
                            cudaMemcpyHostToDevice, cudaStreamPerThread));
    }
    return (void**)table->data;
}

bool Q4CudaGetRaggedGdnMetadata(
        const std::vector<int> &seqLens, int chunkSize,
        Q4CudaRaggedGdnMetadataView &view) {
    struct RaggedMetadataCache {
        int *data = nullptr;
        size_t capacity = 0;
        int device = -1;
        int chunkSize = 0;
        std::vector<int> seqLens;
        Q4CudaRaggedGdnMetadataView view;

        ~RaggedMetadataCache() {
            if (data == nullptr || device < 0) {
                return;
            }
            int oldDevice = 0;
            cudaGetDevice(&oldDevice);
            cudaSetDevice(device);
            Q4CudaFree(data);
            cudaSetDevice(oldDevice);
        }
    };
    static thread_local RaggedMetadataCache cache;
    view = Q4CudaRaggedGdnMetadataView();
    if (seqLens.empty() || chunkSize <= 0) {
        return false;
    }
    int device = Q4CudaGetDevice();
    if (cache.data != nullptr && cache.device == device &&
        cache.chunkSize == chunkSize && cache.seqLens == seqLens) {
        view = cache.view;
        return true;
    }

    const int batch = (int)seqLens.size();
    std::vector<int> tokenOffsets(batch + 1, 0);
    std::vector<int> chunkOffsets(batch + 1, 0);
    int maxChunks = 0;
    int maxPaddedTokens = 0;
    for (int request = 0; request < batch; request++) {
        const int len = seqLens[request];
        if (len <= 0 || tokenOffsets[request] >
                std::numeric_limits<int>::max() - len) {
            return false;
        }
        const int chunks = (len + chunkSize - 1) / chunkSize;
        if (chunkOffsets[request] >
                std::numeric_limits<int>::max() - chunks) {
            return false;
        }
        tokenOffsets[request + 1] = tokenOffsets[request] + len;
        chunkOffsets[request + 1] = chunkOffsets[request] + chunks;
        maxChunks = std::max(maxChunks, chunks);
        maxPaddedTokens = std::max(maxPaddedTokens, chunks * chunkSize);
    }
    const int totalChunks = chunkOffsets.back();
    std::vector<int> metadata;
    metadata.reserve((batch + 1) * 2 + totalChunks * 2);
    metadata.insert(metadata.end(), tokenOffsets.begin(), tokenOffsets.end());
    metadata.insert(metadata.end(), chunkOffsets.begin(), chunkOffsets.end());
    for (int request = 0; request < batch; request++) {
        int token = tokenOffsets[request];
        for (int chunk = chunkOffsets[request];
             chunk < chunkOffsets[request + 1]; chunk++) {
            metadata.push_back(token);
            token += chunkSize;
        }
    }
    for (int request = 0; request < batch; request++) {
        int remaining = seqLens[request];
        for (int chunk = chunkOffsets[request];
             chunk < chunkOffsets[request + 1]; chunk++) {
            metadata.push_back(std::min(chunkSize, remaining));
            remaining -= chunkSize;
        }
    }

    const size_t bytes = metadata.size() * sizeof(int);
    if (cache.device != device || cache.capacity < bytes) {
        if (cache.data != nullptr) {
            Q4CudaSyncCurrentThreadStream();
            Q4CudaFree(cache.data);
        }
        cache.data = (int*)Q4CudaMalloc(bytes);
        if (cache.data == nullptr) {
            cache = RaggedMetadataCache();
            return false;
        }
        cache.capacity = bytes;
        cache.device = device;
    }
    cudaError_t copyState = cudaMemcpyAsync(
        cache.data, metadata.data(), bytes, cudaMemcpyHostToDevice,
        cudaStreamPerThread);
    if (copyState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error caching ragged GDN metadata.", copyState);
        return false;
    }
    cache.chunkSize = chunkSize;
    cache.seqLens = seqLens;
    cache.view.tokenOffsets = cache.data;
    cache.view.chunkOffsets = cache.data + batch + 1;
    cache.view.chunkTokenBases = cache.data + (batch + 1) * 2;
    cache.view.chunkValidTokens =
        cache.view.chunkTokenBases + totalChunks;
    cache.view.batch = batch;
    cache.view.totalTokens = tokenOffsets.back();
    cache.view.totalChunks = totalChunks;
    cache.view.maxChunks = maxChunks;
    cache.view.maxPaddedTokens = maxPaddedTokens;
    view = cache.view;
    return true;
}

// 处理最多8个新token的conv1d(kernel=4)滑窗更新, 并在处理完第t个token后
// 把当时的滑窗状态写入对应快照 (用于MTP验证的逐token状态回滚)。
__global__ void Q4ShiftAppendConv1DPerChannelSiluMultiTokenHalfKernel(
    half *cache, const half *newTokens, const float *weight, const float *bias,
    half *output,
    half *snap0, half *snap1, half *snap2, half *snap3, half *snap4, half *snap5,
    half *snap6,
    int numSnaps,
    int batch, int channels, int numTokens) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (row >= total) {
        return;
    }

    int c = row % channels;
    half *cacheRow = cache + (size_t)row * 4;
    const half *tokenRow = newTokens + (size_t)row * numTokens;
    half x0 = cacheRow[0];
    half x1 = cacheRow[1];
    half x2 = cacheRow[2];
    half x3 = cacheRow[3];

    const float *curWeight = weight + (size_t)c * 4;
    float biasVal = bias ? bias[c] : 0.0f;
    half *outputRow = output + (size_t)row * numTokens;
    for (int t = 0; t < numTokens; t++) {
        x0 = x1;
        x1 = x2;
        x2 = x3;
        x3 = tokenRow[t];
        float value = biasVal;
        value += __half2float(x0) * curWeight[0];
        value += __half2float(x1) * curWeight[1];
        value += __half2float(x2) * curWeight[2];
        value += __half2float(x3) * curWeight[3];
        half conv = __float2half_rn(value);
#ifdef CUDA_NO_TENSOR_CORE
        float y = __half2float(conv);
        outputRow[t] = __float2half(y / (1.0f + expf(-y)));
#else
        outputRow[t] = __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
        half *snapBase = nullptr;
        if (t < numSnaps) {
            switch (t) {
                case 0: snapBase = snap0; break;
                case 1: snapBase = snap1; break;
                case 2: snapBase = snap2; break;
                case 3: snapBase = snap3; break;
                case 4: snapBase = snap4; break;
                case 5: snapBase = snap5; break;
                case 6: snapBase = snap6; break;
                default: break;
            }
        }
        if (snapBase != nullptr) {
            half *snapRow = snapBase + (size_t)row * 4;
            snapRow[0] = x0;
            snapRow[1] = x1;
            snapRow[2] = x2;
            snapRow[3] = x3;
        }
    }

    cacheRow[0] = x0;
    cacheRow[1] = x1;
    cacheRow[2] = x2;
    cacheRow[3] = x3;
}

__global__ void Q4ShiftAppendConv1DPerChannelSiluMultiTokenHalfPointerKernel(
    half **pointers, const half *newTokens, const float *weight,
    const float *bias, half *output, int batch, int channels,
    int numTokens, int numSnaps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (row >= total) {
        return;
    }
    int batchIndex = row / channels;
    int channel = row - batchIndex * channels;
    half *cacheRow = pointers[batchIndex] + (size_t)channel * 4;
    const half *tokenRow = newTokens + (size_t)row * numTokens;
    half x0 = cacheRow[0];
    half x1 = cacheRow[1];
    half x2 = cacheRow[2];
    half x3 = cacheRow[3];
    const float *curWeight = weight + (size_t)channel * 4;
    float biasValue = bias == nullptr ? 0.0f : bias[channel];
    half *outputRow = output + (size_t)row * numTokens;
    for (int token = 0; token < numTokens; token++) {
        x0 = x1;
        x1 = x2;
        x2 = x3;
        x3 = tokenRow[token];
        float value = biasValue;
        value += __half2float(x0) * curWeight[0];
        value += __half2float(x1) * curWeight[1];
        value += __half2float(x2) * curWeight[2];
        value += __half2float(x3) * curWeight[3];
        half conv = __float2half_rn(value);
#ifdef CUDA_NO_TENSOR_CORE
        float y = __half2float(conv);
        outputRow[token] = __float2half(y / (1.0f + expf(-y)));
#else
        outputRow[token] =
            __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
        if (token < numSnaps) {
            half *snapshot = pointers[batch + batchIndex * numSnaps + token];
            if (snapshot != nullptr) {
                half *snapshotRow = snapshot + (size_t)channel * 4;
                snapshotRow[0] = x0;
                snapshotRow[1] = x1;
                snapshotRow[2] = x2;
                snapshotRow[3] = x3;
            }
        }
    }
    cacheRow[0] = x0;
    cacheRow[1] = x1;
    cacheRow[2] = x2;
    cacheRow[3] = x3;
}

// One request and at most seven prefix snapshots fit in launch parameters.
// This avoids staging a device pointer table for the single-request path.
struct Q4InlineConvCachePointers {
    half *values[8];
    __device__ half *operator[](int index) const { return values[index]; }
};

#ifndef CUDA_NO_TENSOR_CORE
// A CTA owns 32 channels. Four warps convolve separate token rows and write
// their prefix windows. Only the last row advances the live window.
static __global__ void Q4GdnVerifyConvRowsKernel(Q4InlineConvCachePointers caches,
        const half *input, const float *weight, const float *bias, half *output,
        int channels, int steps, int stride, int offset, int captures) {
    struct alignas(8) Window { half x[4]; };
    const int channel = int(blockIdx.x) * 32 + threadIdx.x % 32;
    const int warp = threadIdx.x / 32, warps = blockDim.x / 32;
    Window tail;
    if (channel < channels) {
        const Window old = reinterpret_cast<const Window*>(caches[0])[channel];
        const float4 w = reinterpret_cast<const float4*>(weight)[channel];
        const float b = bias ? bias[channel] : 0.f;
        for (int t = warp; t < steps; t += warps) {
            Window next;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = t + j - 3;
                next.x[j] = row < 0 ? old.x[row + 4] : input[size_t(row) * stride + offset + channel];
            }
            float sum = b;
            sum += float(next.x[0]) * w.x;
            sum += float(next.x[1]) * w.y;
            sum += float(next.x[2]) * w.z;
            sum += float(next.x[3]) * w.w;
            const half y = __float2half_rn(sum);
            output[size_t(t) * channels + channel] = __hdiv(y, __hadd(__float2half(1.f), hexp(-y)));
            if (t < captures) reinterpret_cast<Window*>(caches[t + 1])[channel] = next;
            if (t == steps - 1) tail = next;
        }
    }
    // All readers of old must finish before its owner publishes the tail.
    __syncthreads();
    if (channel < channels && warp == (steps - 1) % warps)
        reinterpret_cast<Window*>(caches[0])[channel] = tail;
}
#endif

template <typename PointerTable, typename T, bool tokenMajor = true>
__global__ void Q4ShiftAppendConv1DPerChannelSiluMultiTokenPointerKernel(
    PointerTable pointers, const T *newTokens, const float *weight,
    const float *bias, T *output, int batch, int channels,
    int numTokens, int inputChannels, int inputOffset, int numSnaps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (row >= total) {
        return;
    }
    int batchIndex = row / channels;
    int channel = row - batchIndex * channels;
    T *cacheRow = pointers[batchIndex] + (size_t)channel * 4;
    const T *tokenBatch =
        newTokens + (size_t)batchIndex * numTokens * inputChannels;
    T x0 = cacheRow[0];
    T x1 = cacheRow[1];
    T x2 = cacheRow[2];
    T x3 = cacheRow[3];
    const float *curWeight = weight + (size_t)channel * 4;
    float biasValue = bias == nullptr ? 0.0f : bias[channel];
    for (int token = 0; token < numTokens; token++) {
        x0 = x1;
        x1 = x2;
        x2 = x3;
        x3 = tokenMajor ? tokenBatch[(size_t)token * inputChannels + inputOffset + channel] :
                          tokenBatch[(size_t)channel * numTokens + token];
        float value = biasValue;
        value += float(x0) * curWeight[0];
        value += float(x1) * curWeight[1];
        value += float(x2) * curWeight[2];
        value += float(x3) * curWeight[3];
        T conv = T(value);
        T &result = output[tokenMajor ? ((size_t)batchIndex * numTokens + token) * channels + channel :
                                       ((size_t)batchIndex * channels + channel) * numTokens + token];
#ifndef CUDA_NO_TENSOR_CORE
        if constexpr (std::is_same_v<T, half>) {
            result = __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
        } else
#endif
        {
            const float y = float(conv);
            result = T(y / (1.0f + expf(-y)));
        }
        if (token < numSnaps) {
            T *snapshot =
                pointers[batch + batchIndex * numSnaps + token];
            if (snapshot != nullptr) {
                T *snapshotRow = snapshot + (size_t)channel * 4;
                snapshotRow[0] = x0;
                snapshotRow[1] = x1;
                snapshotRow[2] = x2;
                snapshotRow[3] = x3;
            }
        }
    }
    cacheRow[0] = x0;
    cacheRow[1] = x1;
    cacheRow[2] = x2;
    cacheRow[3] = x3;
}

__global__ void Q4ShiftAppendConv1DPerChannelSiluPrefillHalfPointerKernel(
    half **pointers, const half *newTokens, const float *weight,
    const float *bias, half *output, int channels, int numTokens,
    size_t totalElements) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= totalElements) {
        return;
    }

    int token = index % numTokens;
    size_t row = index / numTokens;
    int batchIndex = row / channels;
    int channel = row - (size_t)batchIndex * channels;
    const half *cacheRow =
        pointers[batchIndex] + (size_t)channel * 4;
    const half *tokenRow = newTokens + row * numTokens;
    const float *curWeight = weight + (size_t)channel * 4;

    float value = bias == nullptr ? 0.0f : bias[channel];
#pragma unroll
    for (int kernelIndex = 0; kernelIndex < 4; kernelIndex++) {
        int sourceToken = token + kernelIndex - 3;
        half source = sourceToken < 0
            ? cacheRow[sourceToken + 4]
            : tokenRow[sourceToken];
        value += __half2float(source) * curWeight[kernelIndex];
    }

    half conv = __float2half_rn(value);
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(conv);
    output[index] = __float2half(x / (1.0f + expf(-x)));
#else
    output[index] =
        __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
}

__global__ void Q4ShiftAppendConv1DPerChannelPrefillCacheHalfPointerKernel(
    half **pointers, const half *newTokens, int channels, int numTokens,
    size_t totalRows) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= totalRows) {
        return;
    }

    int batchIndex = row / channels;
    int channel = row - (size_t)batchIndex * channels;
    half *cacheRow = pointers[batchIndex] + (size_t)channel * 4;
    const half *tokenRow = newTokens + row * numTokens;
    half oldCache[4] = {
        cacheRow[0], cacheRow[1], cacheRow[2], cacheRow[3]
    };
#pragma unroll
    for (int cacheIndex = 0; cacheIndex < 4; cacheIndex++) {
        int sourceToken = numTokens - 4 + cacheIndex;
        cacheRow[cacheIndex] = sourceToken < 0
            ? oldCache[sourceToken + 4]
            : tokenRow[sourceToken];
    }
}

__global__ void Q4ShiftAppendConv1DPerChannelSiluPrefillTokenMajorHalfPointerKernel(
    half **pointers, const half *newTokens, const float *weight,
    const float *bias, half *output, int channels, int numTokens,
    int inputStride, int inputOffset, size_t totalElements) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= totalElements) {
        return;
    }

    int channel = index % channels;
    size_t tokenRow = index / channels;
    int token = tokenRow % numTokens;
    int batchIndex = tokenRow / numTokens;
    const half *cacheRow =
        pointers[batchIndex] + (size_t)channel * 4;
    const float *curWeight = weight + (size_t)channel * 4;

    float value = bias == nullptr ? 0.0f : bias[channel];
#pragma unroll
    for (int kernelIndex = 0; kernelIndex < 4; kernelIndex++) {
        int sourceToken = token + kernelIndex - 3;
        half source = sourceToken < 0
            ? cacheRow[sourceToken + 4]
            : newTokens[
                ((size_t)batchIndex * numTokens + sourceToken) *
                    inputStride + inputOffset + channel];
        value += __half2float(source) * curWeight[kernelIndex];
    }

    half conv = __float2half_rn(value);
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(conv);
    output[index] = __float2half(x / (1.0f + expf(-x)));
#else
    output[index] =
        __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
}

template <int TOKENS_PER_GROUP>
__global__ void Q4ShiftAppendConv1DPerChannelSiluPrefillTokenMajorHalfPointerGroupedKernel(
    half **pointers, const half *__restrict__ newTokens,
    const float *__restrict__ weight, const float *__restrict__ bias,
    half *__restrict__ output, int channels, int numTokens,
    int inputStride, int inputOffset, size_t totalGroups) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= totalGroups) {
        return;
    }

    int channel = index % channels;
    size_t groupRow = index / channels;
    int tokenGroup = groupRow % (numTokens / TOKENS_PER_GROUP);
    int batchIndex = groupRow / (numTokens / TOKENS_PER_GROUP);
    int tokenBase = tokenGroup * TOKENS_PER_GROUP;
    half *cacheRow =
        pointers[batchIndex] + (size_t)channel * 4;
    const float *curWeight = weight + (size_t)channel * 4;

    half source[TOKENS_PER_GROUP + 3];
#pragma unroll
    for (int sourceIndex = 0;
         sourceIndex < TOKENS_PER_GROUP + 3; sourceIndex++) {
        int sourceToken = tokenBase + sourceIndex - 3;
        source[sourceIndex] = sourceToken < 0
            ? cacheRow[sourceToken + 4]
            : newTokens[
                ((size_t)batchIndex * numTokens + sourceToken) *
                    inputStride + inputOffset + channel];
    }

    float biasValue = bias == nullptr ? 0.0f : bias[channel];
#pragma unroll
    for (int tokenOffset = 0;
         tokenOffset < TOKENS_PER_GROUP; tokenOffset++) {
        float value = biasValue;
#pragma unroll
        for (int kernelIndex = 0; kernelIndex < 4; kernelIndex++) {
            value += __half2float(source[tokenOffset + kernelIndex]) *
                     curWeight[kernelIndex];
        }
        half conv = __float2half_rn(value);
        size_t outputIndex =
            ((size_t)batchIndex * numTokens + tokenBase + tokenOffset) *
                channels + channel;
#ifdef CUDA_NO_TENSOR_CORE
        float x = __half2float(conv);
        output[outputIndex] = __float2half(x / (1.0f + expf(-x)));
#else
        output[outputIndex] =
            __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
    }
    // With one group per channel this thread owns both the history read and
    // the final cache write. Multiple groups still need a separate launch.
    if (numTokens == TOKENS_PER_GROUP) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) cacheRow[j] = source[TOKENS_PER_GROUP - 1 + j];
    }

}

__global__ void Q4ShiftAppendConv1DPerChannelPrefillCacheTokenMajorHalfPointerKernel(
    half **pointers, const half *newTokens, int channels,
    int numTokens, int inputStride, int inputOffset,
    size_t totalRows) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= totalRows) {
        return;
    }

    int batchIndex = row / channels;
    int channel = row - (size_t)batchIndex * channels;
    half *cacheRow = pointers[batchIndex] + (size_t)channel * 4;
    half oldCache[4] = {
        cacheRow[0], cacheRow[1], cacheRow[2], cacheRow[3]
    };
#pragma unroll
    for (int cacheIndex = 0; cacheIndex < 4; cacheIndex++) {
        int sourceToken = numTokens - 4 + cacheIndex;
        cacheRow[cacheIndex] = sourceToken < 0
            ? oldCache[sourceToken + 4]
            : newTokens[
                ((size_t)batchIndex * numTokens + sourceToken) *
                    inputStride + inputOffset + channel];
    }
}

__global__ void Q4ShiftAppendConv1DPerChannelSiluRaggedPrefillHalfPointerKernel(
    half **pointers, const int *tokenOffsets, const half *newTokens,
    const float *weight, const float *bias, half *output,
    int channels) {
    int batchIndex = blockIdx.y;
    int begin = tokenOffsets[batchIndex];
    int numTokens = tokenOffsets[batchIndex + 1] - begin;
    size_t localIndex = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t localElements = (size_t)numTokens * channels;
    if (localIndex >= localElements) {
        return;
    }

    int channel = localIndex % channels;
    int token = localIndex / channels;
    const half *cacheRow = pointers[batchIndex] + (size_t)channel * 4;
    const float *curWeight = weight + (size_t)channel * 4;

    float value = bias == nullptr ? 0.0f : bias[channel];
#pragma unroll
    for (int kernelIndex = 0; kernelIndex < 4; kernelIndex++) {
        int sourceToken = token + kernelIndex - 3;
        half source = sourceToken < 0
            ? cacheRow[sourceToken + 4]
            : newTokens[((size_t)begin + sourceToken) * channels + channel];
        value += __half2float(source) * curWeight[kernelIndex];
    }

    half conv = __float2half_rn(value);
    size_t outputIndex = ((size_t)begin + token) * channels + channel;
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(conv);
    output[outputIndex] = __float2half(x / (1.0f + expf(-x)));
#else
    output[outputIndex] =
        __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
}

__global__ void Q4ShiftAppendConv1DPerChannelRaggedPrefillCacheHalfPointerKernel(
    half **pointers, const int *tokenOffsets, const half *newTokens,
    int channels) {
    int batchIndex = blockIdx.y;
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) {
        return;
    }

    int begin = tokenOffsets[batchIndex];
    int numTokens = tokenOffsets[batchIndex + 1] - begin;
    half *cacheRow = pointers[batchIndex] + (size_t)channel * 4;
    half oldCache[4] = {
        cacheRow[0], cacheRow[1], cacheRow[2], cacheRow[3]
    };
#pragma unroll
    for (int cacheIndex = 0; cacheIndex < 4; cacheIndex++) {
        int sourceToken = numTokens - 4 + cacheIndex;
        cacheRow[cacheIndex] = sourceToken < 0
            ? oldCache[sourceToken + 4]
            : newTokens[((size_t)begin + sourceToken) * channels + channel];
    }
}

__global__ void Q4PackRaggedGdnHalfKernel(
    const half *input, const int *tokenOffsets, half *output,
    int heads, int dim, int paddedSeqLen, float scale) {
    int batchIndex = blockIdx.y;
    int begin = tokenOffsets[batchIndex];
    int numTokens = tokenOffsets[batchIndex + 1] - begin;
    size_t localIndex = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t paddedElements = (size_t)heads * paddedSeqLen * dim;
    if (localIndex >= paddedElements) {
        return;
    }

    int d = localIndex % dim;
    size_t row = localIndex / dim;
    int token = row % paddedSeqLen;
    int head = row / paddedSeqLen;
    half value = __float2half(0.0f);
    if (token < numTokens) {
        size_t inputIndex =
            (((size_t)begin + token) * heads + head) * dim + d;
        value = input[inputIndex];
        if (scale != 1.0f) {
            value = __float2half_rn(__half2float(value) * scale);
        }
    }
    output[((size_t)batchIndex * paddedElements) + localIndex] = value;
}

__global__ void Q4UnpackRaggedGdnHalfKernel(
    const half *input, const int *tokenOffsets, half *output,
    int heads, int dim, int paddedSeqLen) {
    int batchIndex = blockIdx.y;
    int begin = tokenOffsets[batchIndex];
    int numTokens = tokenOffsets[batchIndex + 1] - begin;
    size_t localIndex = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t requestElements = (size_t)numTokens * heads * dim;
    if (localIndex >= requestElements) {
        return;
    }

    int d = localIndex % dim;
    size_t row = localIndex / dim;
    int head = row % heads;
    int token = row / heads;
    size_t inputIndex =
        (((size_t)batchIndex * heads + head) * paddedSeqLen + token) * dim + d;
    size_t outputIndex =
        (((size_t)begin + token) * heads + head) * dim + d;
    output[outputIndex] = input[inputIndex];
}

__global__ void Q4PackRaggedGdnChunksHalfKernel(
    const half *input, const int *tokenOffsets, const int *chunkOffsets,
    half *output, int totalChunks, int heads, int dim, int chunkSize,
    float scale) {
    int batchIndex = blockIdx.y;
    int tokenBegin = tokenOffsets[batchIndex];
    int numTokens = tokenOffsets[batchIndex + 1] - tokenBegin;
    int chunkBegin = chunkOffsets[batchIndex];
    int paddedTokens =
        (chunkOffsets[batchIndex + 1] - chunkBegin) * chunkSize;
    size_t localIndex = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t requestElements = (size_t)heads * paddedTokens * dim;
    if (localIndex >= requestElements) {
        return;
    }

    int d = localIndex % dim;
    size_t row = localIndex / dim;
    int token = row % paddedTokens;
    int head = row / paddedTokens;
    half value = __float2half(0.0f);
    if (token < numTokens) {
        size_t inputIndex =
            (((size_t)tokenBegin + token) * heads + head) * dim + d;
        value = input[inputIndex];
        if (scale != 1.0f) {
            value = __float2half_rn(__half2float(value) * scale);
        }
    }
    size_t packedToken = (size_t)chunkBegin * chunkSize + token;
    size_t outputIndex =
        ((size_t)head * totalChunks * chunkSize + packedToken) * dim + d;
    output[outputIndex] = value;
}

__global__ void Q4UnpackRaggedGdnChunksHalfKernel(
    const half *input, const int *tokenOffsets, const int *chunkOffsets,
    half *output, int totalChunks, int heads, int dim, int chunkSize) {
    int batchIndex = blockIdx.y;
    int tokenBegin = tokenOffsets[batchIndex];
    int numTokens = tokenOffsets[batchIndex + 1] - tokenBegin;
    int chunkBegin = chunkOffsets[batchIndex];
    size_t localIndex = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t requestElements = (size_t)numTokens * heads * dim;
    if (localIndex >= requestElements) {
        return;
    }

    int d = localIndex % dim;
    size_t row = localIndex / dim;
    int head = row % heads;
    int token = row / heads;
    size_t packedToken = (size_t)chunkBegin * chunkSize + token;
    size_t inputIndex =
        ((size_t)head * totalChunks * chunkSize + packedToken) * dim + d;
    size_t outputIndex =
        (((size_t)tokenBegin + token) * heads + head) * dim + d;
    output[outputIndex] = input[inputIndex];
}

__global__ void Q4ShiftAppendConv1DPerChannelSiluSingleTokenHalfPointerKernel(
    half **caches, const half *newToken, const float *weight, const float *bias,
    half *output, int batch, int channels) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (row >= total) {
        return;
    }

    int b = row / channels;
    int c = row - b * channels;
    half *cacheRow = caches[b] + c * 4;
    const float *curWeight = weight + c * 4;
    half x0 = cacheRow[1];
    half x1 = cacheRow[2];
    half x2 = cacheRow[3];
    half x3 = newToken[row];
    cacheRow[0] = x0;
    cacheRow[1] = x1;
    cacheRow[2] = x2;
    cacheRow[3] = x3;

    float value = bias ? bias[c] : 0.0f;
    value += __half2float(x0) * curWeight[0];
    value += __half2float(x1) * curWeight[1];
    value += __half2float(x2) * curWeight[2];
    value += __half2float(x3) * curWeight[3];

    half conv = __float2half_rn(value);
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(conv);
    output[row] = __float2half(x / (1.0f + expf(-x)));
#else
    output[row] = __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
}

__global__ void Q4ShiftAppendConv1DPerChannelSiluSingleTokenHalfSlotKernel(
    half *cachePool, const int *slotIds, const half *newToken, const float *weight, const float *bias,
    half *output, int batch, int channels) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (row >= total) {
        return;
    }

    int b = row / channels;
    int c = row - b * channels;
    int slot = slotIds[b];
    half *cacheRow = cachePool + ((size_t)slot * channels + c) * 4;
    const float *curWeight = weight + c * 4;
    half x0 = cacheRow[1];
    half x1 = cacheRow[2];
    half x2 = cacheRow[3];
    half x3 = newToken[row];
    cacheRow[0] = x0;
    cacheRow[1] = x1;
    cacheRow[2] = x2;
    cacheRow[3] = x3;

    float value = bias ? bias[c] : 0.0f;
    value += __half2float(x0) * curWeight[0];
    value += __half2float(x1) * curWeight[1];
    value += __half2float(x2) * curWeight[2];
    value += __half2float(x3) * curWeight[3];

    half conv = __float2half_rn(value);
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(conv);
    output[row] = __float2half(x / (1.0f + expf(-x)));
#else
    output[row] = __hdiv(conv, __hadd(__float2half(1.0f), hexp(-conv)));
#endif
}

bool Q4CudaConv1DPerChannelSiluSingleTokenFloat16(const q4core::Data &input, q4core::Data &weight,
                                                       q4core::Data &bias, q4core::Data &output) {
    if (input.dataDevice != q4core::DataDevice::CUDA || weight.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (input.dataType != q4core::DataType::FLOAT16 || weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 && (bias.dataDevice != q4core::DataDevice::CUDA || bias.dataType != q4core::DataType::FLOAT32))) {
        return false;
    }
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == input.dims[1] && weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == input.dims[1] && weight.dims[1] == 1 && weight.dims[2] == 4);
    if (input.dims.size() != 3 || input.dims[0] != 1 || input.dims[2] != 4 ||
        input.strides.empty() || input.strides.back() != 1 ||
        !validWeightShape ||
        (bias.dims.size() > 0 && (bias.dims.size() != 1 || bias.dims[0] != input.dims[1]))) {
        return false;
    }

    output.dataType = input.dataType;
    output.Resize({1, input.dims[1], 1});
    output.ToDevice(input.dataDevice, input.dataDeviceIds);
    output.Allocate();

    int channels = input.dims[1];
    int threadsPerBlock = 256;
    int blocksPerGrid = (channels + threadsPerBlock - 1) / threadsPerBlock;
    const half *cudaInput = (const half *) input.cudaData;
    const float *cudaWeight = (const float *) weight.cudaData;
    const float *cudaBias = bias.dims.size() > 0 ? (const float *) bias.cudaData : nullptr;
    half *cudaOutput = (half *) output.cudaData;
    Q4Conv1DPerChannelSiluSingleTokenHalfKernel<<<blocksPerGrid, threadsPerBlock>>>(
        cudaInput, cudaWeight, cudaBias, cudaOutput, channels
    );
    checkCudaErrors("Error: CUDA error in Q4CudaConv1DPerChannelSiluSingleTokenFloat16.", cudaGetLastError());
    return true;
}

bool Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16(q4core::Data &cache, const q4core::Data &newToken,
                                                                  q4core::Data &weight, q4core::Data &bias, q4core::Data &output) {
    if (cache.dataDevice != q4core::DataDevice::CUDA || newToken.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (cache.dataType != q4core::DataType::FLOAT16 || newToken.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 && (bias.dataDevice != q4core::DataDevice::CUDA || bias.dataType != q4core::DataType::FLOAT32))) {
        return false;
    }
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == cache.dims[1] && weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == cache.dims[1] && weight.dims[1] == 1 && weight.dims[2] == 4);
    if (cache.dims.size() != 3 || cache.dims[0] <= 0 || cache.dims[2] != 4 ||
        newToken.dims.size() != 3 || newToken.dims[0] != cache.dims[0] || newToken.dims[1] != cache.dims[1] || newToken.dims[2] != 1 ||
        cache.strides.empty() || newToken.strides.empty() ||
        cache.strides.back() != 1 || newToken.strides.back() != 1 ||
        !validWeightShape ||
        (bias.dims.size() > 0 && (bias.dims.size() != 1 || bias.dims[0] != cache.dims[1]))) {
        return false;
    }

    output.dataType = cache.dataType;
    output.Resize({cache.dims[0], cache.dims[1], 1});
    output.ToDevice(cache.dataDevice, cache.dataDeviceIds);
    output.Allocate();

    int batch = cache.dims[0];
    int channels = cache.dims[1];
    int total = batch * channels;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total + threadsPerBlock - 1) / threadsPerBlock;
    half *cudaCache = (half *) cache.cudaData;
    const half *cudaNewToken = (const half *) newToken.cudaData;
    const float *cudaWeight = (const float *) weight.cudaData;
    const float *cudaBias = bias.dims.size() > 0 ? (const float *) bias.cudaData : nullptr;
    half *cudaOutput = (half *) output.cudaData;
    Q4ShiftAppendConv1DPerChannelSiluSingleTokenHalfKernel<<<blocksPerGrid, threadsPerBlock>>>(
        cudaCache, cudaNewToken, cudaWeight, cudaBias, cudaOutput, batch, channels
    );
    checkCudaErrors("Error: CUDA error in Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16.", cudaGetLastError());
    return true;
}

bool Q4CudaShiftAppendConv1DPerChannelSiluTwoTokenFloat16(q4core::Data &cache, const q4core::Data &newTokens,
                                                               q4core::Data &weight, q4core::Data &bias,
                                                               q4core::Data &output, q4core::Data *firstTokenCache) {
    if (cache.dataDevice != q4core::DataDevice::CUDA || newTokens.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (cache.dataType != q4core::DataType::FLOAT16 || newTokens.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 && (bias.dataDevice != q4core::DataDevice::CUDA || bias.dataType != q4core::DataType::FLOAT32))) {
        return false;
    }
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == cache.dims[1] && weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == cache.dims[1] && weight.dims[1] == 1 && weight.dims[2] == 4);
    if (cache.dims.size() != 3 || cache.dims[0] <= 0 || cache.dims[2] != 4 ||
        newTokens.dims.size() != 3 || newTokens.dims[0] != cache.dims[0] ||
        newTokens.dims[1] != cache.dims[1] || newTokens.dims[2] != 2 ||
        cache.strides.empty() || newTokens.strides.empty() ||
        cache.strides.back() != 1 || newTokens.strides.back() != 1 ||
        !validWeightShape ||
        (bias.dims.size() > 0 && (bias.dims.size() != 1 || bias.dims[0] != cache.dims[1]))) {
        return false;
    }

    output.dataType = cache.dataType;
    output.Resize({cache.dims[0], cache.dims[1], 2});
    output.ToDevice(cache.dataDevice, cache.dataDeviceIds);
    output.Allocate();

    if (firstTokenCache) {
        firstTokenCache->dataType = cache.dataType;
        firstTokenCache->Resize(cache.dims);
        firstTokenCache->ToDevice(cache.dataDevice, cache.dataDeviceIds);
        firstTokenCache->Allocate();
    }

    int batch = cache.dims[0];
    int channels = cache.dims[1];
    int total = batch * channels;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total + threadsPerBlock - 1) / threadsPerBlock;
    half *cudaCache = (half *) cache.cudaData;
    const half *cudaNewTokens = (const half *) newTokens.cudaData;
    const float *cudaWeight = (const float *) weight.cudaData;
    const float *cudaBias = bias.dims.size() > 0 ? (const float *) bias.cudaData : nullptr;
    half *cudaOutput = (half *) output.cudaData;
    half *cudaFirstTokenCache = firstTokenCache ? (half *) firstTokenCache->cudaData : nullptr;
    Q4ShiftAppendConv1DPerChannelSiluTwoTokenHalfKernel<<<blocksPerGrid, threadsPerBlock>>>(
        cudaCache, cudaNewTokens, cudaWeight, cudaBias, cudaOutput, cudaFirstTokenCache, batch, channels
    );
    checkCudaErrors("Error: CUDA error in Q4CudaShiftAppendConv1DPerChannelSiluTwoTokenFloat16.", cudaGetLastError());
    return true;
}

bool Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16(
    q4core::Data &cache, const q4core::Data &newTokens,
    q4core::Data &weight, q4core::Data &bias, q4core::Data &output,
    q4core::Data **tokenCaches, int numTokenCaches) {
    if (!Q4CudaDataCanShareDevice(cache, newTokens) ||
        !Q4CudaDataCanShareDevice(cache, weight) ||
        (bias.dims.size() > 0 && !Q4CudaDataCanShareDevice(cache, bias)) ||
        output.isFake || output.cudaDataBorrowed || output.isPagedKVCache || output.multiDeviceData ||
        &output == &cache || &output == &weight || &output == &bias ||
        static_cast<const q4core::Data*>(&output) == &newTokens) {
        return false;
    }
    int cacheDevice = -1;
    if (!Q4CudaResolveDataDeviceId(cache, cacheDevice) ||
        Q4CudaGetDevice() != cacheDevice) {
        return false;
    }
    if (cache.dataType != q4core::DataType::FLOAT16 || newTokens.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 && (bias.dataDevice != q4core::DataDevice::CUDA || bias.dataType != q4core::DataType::FLOAT32))) {
        return false;
    }
    if (cache.dims.size() != 3 || cache.dims[0] <= 0 || cache.dims[1] <= 0 || cache.dims[2] != 4 ||
        newTokens.dims.size() != 3 || newTokens.dims[0] != cache.dims[0] ||
        newTokens.dims[1] != cache.dims[1] ||
        newTokens.dims[2] < 1 ||
        newTokens.dims[2] > FASTQ4_CUDA_MTP_FAST_SEQ_MAX ||
        !Q4CudaDataHasDenseStrides(cache) ||
        !Q4CudaDataHasDenseStrides(newTokens) ||
        (bias.dims.size() > 0 && (bias.dims.size() != 1 || bias.dims[0] != cache.dims[1]))) {
        return false;
    }
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == cache.dims[1] && weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == cache.dims[1] && weight.dims[1] == 1 && weight.dims[2] == 4);
    if (!validWeightShape || !Q4CudaDataHasDenseStrides(weight) ||
        (bias.dims.size() > 0 && !Q4CudaDataHasDenseStrides(bias)) ||
        cache.cudaData == nullptr || newTokens.cudaData == nullptr || weight.cudaData == nullptr ||
        (bias.dims.size() > 0 && bias.cudaData == nullptr) ||
        numTokenCaches < 0 ||
        numTokenCaches > FASTQ4_CUDA_MTP_PREFIX_SNAPSHOT_MAX ||
        numTokenCaches > newTokens.dims[2] ||
        (numTokenCaches > 0 && tokenCaches == nullptr)) {
        return false;
    }

    for (int t = 0; t < numTokenCaches; t++) {
        q4core::Data *snap = tokenCaches[t];
        if (snap == nullptr) {
            continue;
        }
        if (snap->isFake || snap->cudaDataBorrowed || snap->isPagedKVCache ||
            snap->multiDeviceData || snap == &cache || snap == &weight ||
            snap == &bias || snap == &output ||
            static_cast<const q4core::Data*>(snap) == &newTokens) {
            return false;
        }
        for (int other = 0; other < t; other++) {
            if (tokenCaches[other] == snap) {
                return false;
            }
        }
    }

    int numTokens = newTokens.dims[2];
    uint64_t totalRows = (uint64_t)cache.dims[0] * cache.dims[1];
    if (totalRows > 0x7fffffffULL) {
        return false;
    }
    output.dataType = cache.dataType;
    output.Resize({cache.dims[0], cache.dims[1], numTokens});
    output.ToDevice(cache.dataDevice, std::vector<int>{cacheDevice});
    output.Allocate();
    output.isKVCache = false;
    output.isLinearAttention = false;
    output.isLinearAttentionTransposed = false;
    if (output.cudaData == nullptr || !Q4CudaDataHasDenseStrides(output) ||
        !Q4CudaDataCanShareDevice(cache, output)) {
        return false;
    }

    half *snaps[FASTQ4_CUDA_MTP_PREFIX_SNAPSHOT_MAX] = {};
    for (int t = 0; t < numTokenCaches; t++) {
        q4core::Data *snap = tokenCaches[t];
        if (snap == nullptr) {
            continue;
        }
        snap->dataType = cache.dataType;
        snap->Resize(cache.dims);
        snap->ToDevice(cache.dataDevice, std::vector<int>{cacheDevice});
        // The kernel fully overwrites the snapshot before it is read.
        snap->Allocate(false);
        snap->isLinearAttentionTransposed = false;
        if (snap->cudaData == nullptr || !Q4CudaDataHasDenseStrides(*snap) ||
            !Q4CudaDataCanShareDevice(cache, *snap)) {
            return false;
        }
        snaps[t] = (half *) snap->cudaData;
    }

    int batch = cache.dims[0];
    int channels = cache.dims[1];
    int threadsPerBlock = 256;
    int blocksPerGrid = (int)((totalRows + threadsPerBlock - 1) / threadsPerBlock);
    cudaError_t pendingState = cudaGetLastError();
    if (pendingState != cudaSuccess) {
        checkCudaErrors("Error: stale CUDA error before Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16.", pendingState);
        return false;
    }
    Q4ShiftAppendConv1DPerChannelSiluMultiTokenHalfKernel<<<blocksPerGrid, threadsPerBlock>>>(
        (half *) cache.cudaData, (const half *) newTokens.cudaData,
        (const float *) weight.cudaData,
        bias.dims.size() > 0 ? (const float *) bias.cudaData : nullptr,
        (half *) output.cudaData,
        snaps[0], snaps[1], snaps[2], snaps[3], snaps[4], snaps[5], snaps[6],
        numTokenCaches, batch, channels, numTokens
    );
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors("Error: CUDA error in Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16.", launchState);
        return false;
    }
    return true;
}

bool Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointers(
    const std::vector<q4core::Data*> &caches,
    const q4core::Data &newTokens,
    q4core::Data &weight, q4core::Data &bias, q4core::Data &output,
    const std::vector<q4core::Data*> &tokenCaches, int numTokenCaches,
    int tokenMajorInputOffset) {
    return Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointersWithTable(
        caches, newTokens, weight, bias, output, tokenCaches, numTokenCaches, tokenMajorInputOffset, nullptr);
}

bool Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointersWithTable(
    const std::vector<q4core::Data*> &caches,
    const q4core::Data &newTokens,
    q4core::Data &weight, q4core::Data &bias, q4core::Data &output,
    const std::vector<q4core::Data*> &tokenCaches, int numTokenCaches,
    int tokenMajorInputOffset, void **liveTable) {
    if (caches.empty() || caches[0] == nullptr ||
        tokenMajorInputOffset < 0 || numTokenCaches < 0 ||
        numTokenCaches > FASTQ4_CUDA_MTP_PREFIX_SNAPSHOT_MAX ||
        tokenCaches.size() != caches.size() * (size_t)numTokenCaches ||
        output.isFake || output.cudaDataBorrowed || output.isPagedKVCache ||
        output.multiDeviceData) {
        return false;
    }
    std::set<const q4core::Data*> tensors = {
        &newTokens, &weight, &bias, &output
    };
    if (tensors.size() != 4) {
        return false;
    }
    q4core::Data &first = *caches[0];
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(first, device) ||
        Q4CudaGetDevice() != device ||
        (first.dataType != q4core::FLOAT16 && first.dataType != q4core::BFLOAT16) ||
        first.dims.size() != 3 || first.dims[0] != 1 ||
        first.dims[1] <= 0 || first.dims[2] != 4 ||
        !Q4CudaDataHasDenseStrides(first) ||
        newTokens.dataType != first.dataType ||
        newTokens.dims.size() != 3 ||
        newTokens.dims[0] != (int)caches.size() ||
        !Q4CudaDataHasDenseStrides(newTokens) ||
        !Q4CudaDataCanShareDevice(first, newTokens) ||
        !Q4CudaDataCanShareDevice(first, weight) ||
        (bias.dims.size() > 0 &&
         !Q4CudaDataCanShareDevice(first, bias)) ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 && bias.dataType != q4core::DataType::FLOAT32)) {
        return false;
    }
    int batch = (int)caches.size();
    int channels = first.dims[1];
    bool tokenMajorInput =
        tokenMajorInputOffset + channels <= newTokens.dims[2] &&
        newTokens.dims[1] > 1 &&
        (numTokenCaches == 0 ||
         newTokens.dims[1] <= FASTQ4_CUDA_MTP_FAST_SEQ_MAX);
    bool channelMajor =
        tokenMajorInputOffset == 0 &&
        newTokens.dims[1] == channels &&
        newTokens.dims[2] > 1 &&
        (numTokenCaches == 0 ||
         newTokens.dims[2] <= FASTQ4_CUDA_MTP_FAST_SEQ_MAX);
    if (!tokenMajorInput && !channelMajor) {
        return false;
    }
    int numTokens =
        tokenMajorInput ? newTokens.dims[1] : newTokens.dims[2];
    if (numTokenCaches > numTokens ||
        (first.dataType == q4core::BFLOAT16 && numTokens > FASTQ4_CUDA_MTP_FAST_SEQ_MAX)) {
        return false;
    }
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == channels &&
         weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == channels &&
         weight.dims[1] == 1 && weight.dims[2] == 4);
    if (!validWeightShape || !Q4CudaDataHasDenseStrides(weight) ||
        (bias.dims.size() > 0 &&
         (bias.dims.size() != 1 || bias.dims[0] != channels ||
          !Q4CudaDataHasDenseStrides(bias)))) {
        return false;
    }
    std::vector<void*> pointers;
    pointers.reserve(batch * (1 + numTokenCaches));
    for (q4core::Data *cache : caches) {
        if (cache == nullptr || cache->dataType != first.dataType ||
            cache->dims != first.dims ||
            !Q4CudaDataHasDenseStrides(*cache) ||
            !Q4CudaDataCanShareDevice(first, *cache) ||
            !tensors.insert(cache).second) {
            return false;
        }
        pointers.push_back(cache->cudaData);
    }
    for (int b = 0; b < batch; b++) {
        for (int token = 0; token < numTokenCaches; token++) {
            q4core::Data *snapshot =
                tokenCaches[b * numTokenCaches + token];
            if (snapshot == nullptr || snapshot->isFake ||
                snapshot->cudaDataBorrowed || snapshot->isPagedKVCache ||
                snapshot->multiDeviceData ||
                !tensors.insert(snapshot).second) {
                return false;
            }
            snapshot->dataType = first.dataType;
            snapshot->Resize(first.dims);
            snapshot->ToDevice(q4core::DataDevice::CUDA,
                               std::vector<int>{device});
            // The kernel fully overwrites the snapshot before it is read.
            snapshot->Allocate(false);
            snapshot->isLinearAttentionTransposed = false;
            if (snapshot->cudaData == nullptr ||
                !Q4CudaDataHasDenseStrides(*snapshot) ||
                !Q4CudaDataCanShareDevice(first, *snapshot)) {
                return false;
            }
            pointers.push_back(snapshot->cudaData);
        }
    }
    output.dataType = first.dataType;
    output.Resize(tokenMajorInput ?
        std::vector<int>{batch, numTokens, channels} :
        std::vector<int>{batch, channels, numTokens});
    output.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{device});
    output.Allocate(false);
    output.isKVCache = false;
    output.isLinearAttention = false;
    output.isLinearAttentionTransposed = false;
    if (output.cudaData == nullptr || !Q4CudaDataHasDenseStrides(output) ||
        !Q4CudaDataCanShareDevice(first, output)) {
        return false;
    }
    if (first.dataType == q4core::BFLOAT16) {
        using T = __nv_bfloat16;
        auto table = reinterpret_cast<T **>(liveTable ? liveTable : Q4CudaStagePointers(pointers));
        auto launch = [&](auto layout) {
            Q4ShiftAppendConv1DPerChannelSiluMultiTokenPointerKernel<T **, T, layout.value>
                <<<(batch * channels + 255) / 256, 256>>>(table, (const T*)newTokens.cudaData,
                    (const float*)weight.cudaData, bias.dims.empty() ? nullptr : (const float*)bias.cudaData,
                    (T*)output.cudaData, batch, channels, numTokens,
                    tokenMajorInput ? newTokens.dims[2] : channels, tokenMajorInputOffset, numTokenCaches);
        };
        if (tokenMajorInput) launch(std::true_type{}); else launch(std::false_type{});
        checkCudaErrors("Error in batched BF16 GDN convolution.", cudaGetLastError());
        return true;
    }
    // A short eager sequence can pass its one cache pointer as a launch
    // argument and update the cache in the convolution kernel. Graph pointer
    // scopes keep their refreshable device tables for the snapshot-free path.
    const bool inlineSingleCache = numTokenCaches > 0 ||
        (q4CudaGraphPointerTableScopes.empty() && !Q4CudaGraphIsCapturingFast());
    if (batch == 1 && tokenMajorInput && inlineSingleCache &&
        numTokens <= FASTQ4_CUDA_MTP_FAST_SEQ_MAX && pointers.size() <= 8) {
        Q4InlineConvCachePointers inlinePointers = {};
        for (size_t i = 0; i < pointers.size(); ++i) {
            inlinePointers.values[i] = static_cast<half*>(pointers[i]);
        }
#ifndef CUDA_NO_TENSOR_CORE
        if (numTokenCaches && Q4CudaRuntimeArch() == 120 && uintptr_t(weight.cudaData) % 16 == 0 &&
            std::all_of(pointers.begin(), pointers.end(), [](void *p) { return uintptr_t(p) % 8 == 0; })) {
            Q4GdnVerifyConvRowsKernel<<<(channels + 31) / 32, 128>>>(inlinePointers,
                (const half*)newTokens.cudaData, (const float*)weight.cudaData,
                bias.dims.empty() ? nullptr : (const float*)bias.cudaData, (half*)output.cudaData,
                channels, numTokens, newTokens.dims[2], tokenMajorInputOffset, numTokenCaches);
        } else
#endif
        {
            Q4ShiftAppendConv1DPerChannelSiluMultiTokenPointerKernel
                <<<(channels + 255) / 256, 256>>>(
                    inlinePointers, (const half*)newTokens.cudaData,
                    (const float*)weight.cudaData,
                    bias.dims.empty() ? nullptr : (const float*)bias.cudaData,
                    (half*)output.cudaData, batch, channels, numTokens,
                    newTokens.dims[2], tokenMajorInputOffset, numTokenCaches);
        }
        cudaError_t state = cudaGetLastError();
        if (state != cudaSuccess) {
            checkCudaErrors("Error: CUDA error in single-request token-major conv.", state);
            return false;
        }
        return true;
    }
    void **devicePointers = (liveTable ? liveTable : Q4CudaStagePointers(pointers));
    int total = batch * channels;
    int threads = 256;
    if (numTokenCaches == 0) {
        size_t totalElements = (size_t)total * numTokens;
        int elementBlocks =
            (int)((totalElements + threads - 1) / threads);
        int cacheBlocks = (total + threads - 1) / threads;
        if (tokenMajorInput) {
            const char *token16Env = ::q4core::Environment(
                "FASTQ4_CUDA_QWEN35_GDN_CONV_TOKEN16");
            bool useToken16 =
                (token16Env == nullptr || token16Env[0] == '\0' ||
                 Q4CudaEnvFlagEnabled(
                     "FASTQ4_CUDA_QWEN35_GDN_CONV_TOKEN16")) &&
                numTokens >= 16 && numTokens % 16 == 0;
            const char *token8Env = ::q4core::Environment(
                "FASTQ4_CUDA_QWEN35_GDN_CONV_TOKEN8");
            bool useToken8 =
                (token8Env == nullptr || token8Env[0] == '\0' ||
                 Q4CudaEnvFlagEnabled(
                     "FASTQ4_CUDA_QWEN35_GDN_CONV_TOKEN8")) &&
                numTokens >= 8 && numTokens % 8 == 0;
            const char *token4Env = ::q4core::Environment(
                "FASTQ4_CUDA_QWEN35_GDN_CONV_TOKEN4");
            bool useToken4 =
                (token4Env == nullptr || token4Env[0] == '\0' ||
                 Q4CudaEnvFlagEnabled(
                     "FASTQ4_CUDA_QWEN35_GDN_CONV_TOKEN4")) &&
                numTokens >= 4 && numTokens % 4 == 0;
            if (useToken16) {
                size_t totalGroups = totalElements / 16;
                int groupBlocks =
                    (int)((totalGroups + threads - 1) / threads);
                Q4ShiftAppendConv1DPerChannelSiluPrefillTokenMajorHalfPointerGroupedKernel<16>
                    <<<groupBlocks, threads>>>(
                        (half**)devicePointers,
                        (const half*)newTokens.cudaData,
                        (const float*)weight.cudaData,
                        bias.dims.empty() ?
                            nullptr : (const float*)bias.cudaData,
                        (half*)output.cudaData, channels, numTokens,
                        newTokens.dims[2], tokenMajorInputOffset,
                        totalGroups);
            } else if (useToken8) {
                size_t totalGroups = totalElements / 8;
                int groupBlocks =
                    (int)((totalGroups + threads - 1) / threads);
                Q4ShiftAppendConv1DPerChannelSiluPrefillTokenMajorHalfPointerGroupedKernel<8>
                    <<<groupBlocks, threads>>>(
                        (half**)devicePointers,
                        (const half*)newTokens.cudaData,
                        (const float*)weight.cudaData,
                        bias.dims.empty() ?
                            nullptr : (const float*)bias.cudaData,
                        (half*)output.cudaData, channels, numTokens,
                        newTokens.dims[2], tokenMajorInputOffset,
                        totalGroups);
            } else if (useToken4) {
                size_t totalGroups = totalElements / 4;
                int groupBlocks =
                    (int)((totalGroups + threads - 1) / threads);
                Q4ShiftAppendConv1DPerChannelSiluPrefillTokenMajorHalfPointerGroupedKernel<4>
                    <<<groupBlocks, threads>>>(
                        (half**)devicePointers,
                        (const half*)newTokens.cudaData,
                        (const float*)weight.cudaData,
                        bias.dims.empty() ?
                            nullptr : (const float*)bias.cudaData,
                        (half*)output.cudaData, channels, numTokens,
                        newTokens.dims[2], tokenMajorInputOffset,
                        totalGroups);
            } else {
                Q4ShiftAppendConv1DPerChannelSiluPrefillTokenMajorHalfPointerKernel
                    <<<elementBlocks, threads>>>(
                        (half**)devicePointers,
                        (const half*)newTokens.cudaData,
                        (const float*)weight.cudaData,
                        bias.dims.empty() ?
                            nullptr : (const float*)bias.cudaData,
                        (half*)output.cudaData, channels, numTokens,
                        newTokens.dims[2], tokenMajorInputOffset,
                        totalElements);
            }
            const int groupSize = useToken16 ? 16 : useToken8 ? 8 : useToken4 ? 4 : 0;
            if (numTokens != groupSize) {
                Q4ShiftAppendConv1DPerChannelPrefillCacheTokenMajorHalfPointerKernel
                    <<<cacheBlocks, threads>>>(
                        (half**)devicePointers, (const half*)newTokens.cudaData,
                        channels, numTokens, newTokens.dims[2],
                        tokenMajorInputOffset, (size_t)total);
            }
        } else {
            Q4ShiftAppendConv1DPerChannelSiluPrefillHalfPointerKernel
                <<<elementBlocks, threads>>>(
                    (half**)devicePointers, (const half*)newTokens.cudaData,
                    (const float*)weight.cudaData,
                    bias.dims.empty() ? nullptr : (const float*)bias.cudaData,
                    (half*)output.cudaData, channels, numTokens,
                    totalElements);
            Q4ShiftAppendConv1DPerChannelPrefillCacheHalfPointerKernel
                <<<cacheBlocks, threads>>>(
                    (half**)devicePointers, (const half*)newTokens.cudaData,
                    channels, numTokens, (size_t)total);
        }
    } else {
        int blocks = (total + threads - 1) / threads;
        if (tokenMajorInput) {
            Q4ShiftAppendConv1DPerChannelSiluMultiTokenPointerKernel
                <<<blocks, threads>>>(
                    (half**)devicePointers,
                    (const half*)newTokens.cudaData,
                    (const float*)weight.cudaData,
                    bias.dims.empty() ?
                        nullptr : (const float*)bias.cudaData,
                    (half*)output.cudaData, batch, channels, numTokens,
                    newTokens.dims[2], tokenMajorInputOffset,
                    numTokenCaches);
        } else {
            Q4ShiftAppendConv1DPerChannelSiluMultiTokenHalfPointerKernel
                <<<blocks, threads>>>(
                    (half**)devicePointers,
                    (const half*)newTokens.cudaData,
                    (const float*)weight.cudaData,
                    bias.dims.empty() ?
                        nullptr : (const float*)bias.cudaData,
                    (half*)output.cudaData, batch, channels, numTokens,
                    numTokenCaches);
        }
    }
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error in batched multi-token MTP conv.",
            launchState);
        return false;
    }
    return true;
}

bool Q4CudaShiftAppendConv1DPerChannelSiluRaggedPrefillFloat16BatchPointers(
    const std::vector<q4core::Data*> &caches,
    const q4core::Data &newTokens, const std::vector<int> &seqLens,
    q4core::Data &weight, q4core::Data &bias, q4core::Data &output) {
    if (caches.empty() || caches.size() != seqLens.size() ||
        caches[0] == nullptr || output.isFake || output.cudaDataBorrowed ||
        output.isPagedKVCache || output.multiDeviceData) {
        return false;
    }
    std::set<const q4core::Data*> tensors = {
        &newTokens, &weight, &bias, &output
    };
    if (tensors.size() != 4) {
        return false;
    }

    q4core::Data &first = *caches[0];
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(first, device) ||
        Q4CudaGetDevice() != device ||
        first.dataType != q4core::DataType::FLOAT16 ||
        first.dims.size() != 3 || first.dims[0] != 1 ||
        first.dims[1] <= 0 || first.dims[2] != 4 ||
        !Q4CudaDataHasDenseStrides(first) ||
        newTokens.dataType != q4core::DataType::FLOAT16 ||
        newTokens.dims.size() != 3 || newTokens.dims[0] != 1 ||
        !Q4CudaDataHasDenseStrides(newTokens) ||
        !Q4CudaDataCanShareDevice(first, newTokens) ||
        !Q4CudaDataCanShareDevice(first, weight) ||
        (bias.dims.size() > 0 &&
         !Q4CudaDataCanShareDevice(first, bias)) ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 &&
         bias.dataType != q4core::DataType::FLOAT32)) {
        return false;
    }

    int batch = (int)caches.size();
    int channels = first.dims[1];
    if (newTokens.dims[2] != channels) {
        return false;
    }
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == channels &&
         weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == channels &&
         weight.dims[1] == 1 && weight.dims[2] == 4);
    if (!validWeightShape || !Q4CudaDataHasDenseStrides(weight) ||
        (bias.dims.size() > 0 &&
         (bias.dims.size() != 1 || bias.dims[0] != channels ||
          !Q4CudaDataHasDenseStrides(bias)))) {
        return false;
    }

    std::vector<int> tokenOffsets(batch + 1, 0);
    int maxSeqLen = 0;
    for (int b = 0; b < batch; b++) {
        if (seqLens[b] <= 0 ||
            seqLens[b] > FASTQ4_CUDA_BATCH_PREFILL_SEQ_MAX) {
            return false;
        }
        tokenOffsets[b + 1] = tokenOffsets[b] + seqLens[b];
        maxSeqLen = std::max(maxSeqLen, seqLens[b]);
    }
    if (tokenOffsets.back() != newTokens.dims[1]) {
        return false;
    }

    std::vector<void*> pointers;
    pointers.reserve(batch);
    for (q4core::Data *cache : caches) {
        if (cache == nullptr || cache->dataType != first.dataType ||
            cache->dims != first.dims ||
            !Q4CudaDataHasDenseStrides(*cache) ||
            !Q4CudaDataCanShareDevice(first, *cache) ||
            !tensors.insert(cache).second) {
            return false;
        }
        pointers.push_back(cache->cudaData);
    }

    output.dataType = first.dataType;
    output.Resize(newTokens.dims);
    output.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{device});
    output.Allocate();
    output.isKVCache = false;
    output.isLinearAttention = false;
    output.isLinearAttentionTransposed = false;
    if (output.cudaData == nullptr || !Q4CudaDataHasDenseStrides(output) ||
        !Q4CudaDataCanShareDevice(first, output)) {
        return false;
    }

    void **devicePointers = Q4CudaStagePointers(pointers);
    Q4CudaRaggedGdnMetadataView metadata;
    if (!Q4CudaGetRaggedGdnMetadata(seqLens, 64, metadata) ||
        metadata.totalTokens != tokenOffsets.back()) {
        return false;
    }
    const int *deviceOffsets = metadata.tokenOffsets;
    int threads = 256;
    int elementBlocks = (int)(((size_t)maxSeqLen * channels + threads - 1) /
                              threads);
    int cacheBlocks = (channels + threads - 1) / threads;
    Q4ShiftAppendConv1DPerChannelSiluRaggedPrefillHalfPointerKernel
        <<<dim3(elementBlocks, batch), threads>>>(
            (half**)devicePointers, deviceOffsets,
            (const half*)newTokens.cudaData, (const float*)weight.cudaData,
            bias.dims.empty() ? nullptr : (const float*)bias.cudaData,
            (half*)output.cudaData, channels);
    Q4ShiftAppendConv1DPerChannelRaggedPrefillCacheHalfPointerKernel
        <<<dim3(cacheBlocks, batch), threads>>>(
            (half**)devicePointers, deviceOffsets,
            (const half*)newTokens.cudaData, channels);
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error in ragged batched prefill conv.",
            launchState);
        return false;
    }
    return true;
}

bool Q4CudaPackRaggedGdnPrefillFloat16(
    const q4core::Data &q, const q4core::Data &k,
    const q4core::Data &v, const q4core::Data &b,
    const q4core::Data &g, const std::vector<int> &seqLens,
    int paddedSeqLen, float qScale,
    q4core::Data &qPadded, q4core::Data &kPadded,
    q4core::Data &vPadded, q4core::Data &bPadded,
    q4core::Data &gPadded) {
    std::set<const q4core::Data*> inputs = {&q, &k, &v, &b, &g};
    if (seqLens.empty() || paddedSeqLen <= 0 ||
        inputs.size() != 5 ||
        q.dataDevice != q4core::DataDevice::CUDA ||
        q.dataType != q4core::DataType::FLOAT16 ||
        k.dataType != q4core::DataType::FLOAT16 ||
        v.dataType != q4core::DataType::FLOAT16 ||
        b.dataType != q4core::DataType::FLOAT16 ||
        g.dataType != q4core::DataType::FLOAT16 ||
        q.dims.size() != 4 || q.dims[0] != 1 ||
        k.dims != q.dims || v.dims.size() != 4 || v.dims[0] != 1 ||
        b.dims.size() != 3 || b.dims[0] != 1 || g.dims != b.dims ||
        v.dims[1] != q.dims[1] || b.dims[1] != q.dims[1] ||
        v.dims[2] != q.dims[2] || b.dims[2] != q.dims[2] ||
        q.cudaData == nullptr || k.cudaData == nullptr ||
        v.cudaData == nullptr || b.cudaData == nullptr || g.cudaData == nullptr ||
        !Q4CudaDataHasDenseStrides(q) ||
        !Q4CudaDataHasDenseStrides(k) ||
        !Q4CudaDataHasDenseStrides(v) ||
        !Q4CudaDataHasDenseStrides(b) ||
        !Q4CudaDataHasDenseStrides(g) ||
        !Q4CudaDataCanShareDevice(q, k) ||
        !Q4CudaDataCanShareDevice(q, v) ||
        !Q4CudaDataCanShareDevice(q, b) ||
        !Q4CudaDataCanShareDevice(q, g)) {
        return false;
    }
    std::set<q4core::Data*> outputs = {
        &qPadded, &kPadded, &vPadded, &bPadded, &gPadded
    };
    if (outputs.size() != 5) {
        return false;
    }
    for (q4core::Data *output : outputs) {
        if (inputs.count(output) != 0 || output->isFake ||
            output->cudaDataBorrowed ||
            output->isPagedKVCache || output->multiDeviceData) {
            return false;
        }
    }

    int batch = (int)seqLens.size();
    int totalTokens = 0;
    std::vector<int> tokenOffsets(batch + 1, 0);
    for (int request = 0; request < batch; request++) {
        if (seqLens[request] <= 0 || seqLens[request] > paddedSeqLen) {
            return false;
        }
        tokenOffsets[request + 1] = tokenOffsets[request] + seqLens[request];
    }
    totalTokens = tokenOffsets.back();
    if (totalTokens != q.dims[1]) {
        return false;
    }

    int device = -1;
    if (!Q4CudaResolveDataDeviceId(q, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }
    int heads = q.dims[2];
    auto prepareOutput = [&](q4core::Data &output,
                             const std::vector<int> &dims) -> bool {
        output.dataType = q4core::DataType::FLOAT16;
        output.Resize(dims);
        output.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{device});
        output.Allocate(false);
        output.isKVCache = false;
        output.isLinearAttention = false;
        output.isLinearAttentionTransposed = false;
        return output.cudaData != nullptr &&
               Q4CudaDataHasDenseStrides(output) &&
               Q4CudaDataCanShareDevice(q, output);
    };
    if (!prepareOutput(qPadded, {batch, heads, paddedSeqLen, q.dims[3]}) ||
        !prepareOutput(kPadded, {batch, heads, paddedSeqLen, k.dims[3]}) ||
        !prepareOutput(vPadded, {batch, heads, paddedSeqLen, v.dims[3]}) ||
        !prepareOutput(bPadded, {batch, heads, paddedSeqLen}) ||
        !prepareOutput(gPadded, {batch, heads, paddedSeqLen})) {
        return false;
    }

    Q4CudaRaggedGdnMetadataView metadata;
    if (!Q4CudaGetRaggedGdnMetadata(seqLens, 64, metadata) ||
        metadata.totalTokens != tokenOffsets.back()) {
        return false;
    }
    const int *deviceOffsets = metadata.tokenOffsets;
    int threads = 256;
    auto launchPack = [&](const q4core::Data &input,
                          q4core::Data &output, int dim, float scale) {
        size_t requestElements = (size_t)heads * paddedSeqLen * dim;
        int blocks = (int)((requestElements + threads - 1) / threads);
        Q4PackRaggedGdnHalfKernel<<<dim3(blocks, batch), threads>>>(
            (const half*)input.cudaData, deviceOffsets,
            (half*)output.cudaData, heads, dim, paddedSeqLen, scale);
    };
    launchPack(q, qPadded, q.dims[3], qScale);
    launchPack(k, kPadded, k.dims[3], 1.0f);
    launchPack(v, vPadded, v.dims[3], 1.0f);
    launchPack(b, bPadded, 1, 1.0f);
    launchPack(g, gPadded, 1, 1.0f);
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error when packing ragged GDN prefill.",
            launchState);
        return false;
    }
    return true;
}

bool Q4CudaUnpackRaggedGdnPrefillFloat16(
    const q4core::Data &padded, const std::vector<int> &seqLens,
    q4core::Data &ragged) {
    if (seqLens.empty() || padded.dataDevice != q4core::DataDevice::CUDA ||
        padded.dataType != q4core::DataType::FLOAT16 ||
        padded.dims.size() != 4 || padded.dims[0] != (int)seqLens.size() ||
        padded.cudaData == nullptr || !Q4CudaDataHasDenseStrides(padded) ||
        ragged.isFake || ragged.cudaDataBorrowed || ragged.isPagedKVCache ||
        ragged.multiDeviceData || &ragged == &padded) {
        return false;
    }
    int batch = (int)seqLens.size();
    int heads = padded.dims[1];
    int paddedSeqLen = padded.dims[2];
    int dim = padded.dims[3];
    int maxSeqLen = 0;
    std::vector<int> tokenOffsets(batch + 1, 0);
    for (int request = 0; request < batch; request++) {
        if (seqLens[request] <= 0 || seqLens[request] > paddedSeqLen) {
            return false;
        }
        tokenOffsets[request + 1] = tokenOffsets[request] + seqLens[request];
        maxSeqLen = std::max(maxSeqLen, seqLens[request]);
    }

    int device = -1;
    if (!Q4CudaResolveDataDeviceId(padded, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }
    ragged.dataType = q4core::DataType::FLOAT16;
    ragged.Resize({1, tokenOffsets.back(), heads, dim});
    ragged.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{device});
    ragged.Allocate(false);
    ragged.isKVCache = false;
    ragged.isLinearAttention = false;
    ragged.isLinearAttentionTransposed = false;
    if (ragged.cudaData == nullptr || !Q4CudaDataHasDenseStrides(ragged) ||
        !Q4CudaDataCanShareDevice(padded, ragged)) {
        return false;
    }

    Q4CudaRaggedGdnMetadataView metadata;
    if (!Q4CudaGetRaggedGdnMetadata(seqLens, 64, metadata) ||
        metadata.totalTokens != tokenOffsets.back()) {
        return false;
    }
    const int *deviceOffsets = metadata.tokenOffsets;
    int threads = 256;
    int blocks = (int)(((size_t)maxSeqLen * heads * dim + threads - 1) /
                       threads);
    Q4UnpackRaggedGdnHalfKernel<<<dim3(blocks, batch), threads>>>(
        (const half*)padded.cudaData, deviceOffsets, (half*)ragged.cudaData,
        heads, dim, paddedSeqLen);
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error when unpacking ragged GDN prefill.",
            launchState);
        return false;
    }
    return true;
}

bool Q4CudaPackRaggedGdnPrefillChunksFloat16(
    const q4core::Data &q, const q4core::Data &k,
    const q4core::Data &v, const q4core::Data &b,
    const q4core::Data &g, const std::vector<int> &seqLens,
    int chunkSize, float qScale,
    q4core::Data &qPacked, q4core::Data &kPacked,
    q4core::Data &vPacked, q4core::Data &bPacked,
    q4core::Data &gPacked) {
    std::set<const q4core::Data*> inputs = {&q, &k, &v, &b, &g};
    if (seqLens.empty() || chunkSize <= 0 || inputs.size() != 5 ||
        q.dataDevice != q4core::DataDevice::CUDA ||
        q.dataType != q4core::DataType::FLOAT16 ||
        k.dataType != q4core::DataType::FLOAT16 ||
        v.dataType != q4core::DataType::FLOAT16 ||
        b.dataType != q4core::DataType::FLOAT16 ||
        g.dataType != q4core::DataType::FLOAT16 ||
        q.dims.size() != 4 || q.dims[0] != 1 || k.dims != q.dims ||
        v.dims.size() != 4 || v.dims[0] != 1 ||
        b.dims.size() != 3 || b.dims[0] != 1 || g.dims != b.dims ||
        v.dims[1] != q.dims[1] || b.dims[1] != q.dims[1] ||
        v.dims[2] != q.dims[2] || b.dims[2] != q.dims[2] ||
        q.cudaData == nullptr || k.cudaData == nullptr ||
        v.cudaData == nullptr || b.cudaData == nullptr || g.cudaData == nullptr ||
        !Q4CudaDataHasDenseStrides(q) ||
        !Q4CudaDataHasDenseStrides(k) ||
        !Q4CudaDataHasDenseStrides(v) ||
        !Q4CudaDataHasDenseStrides(b) ||
        !Q4CudaDataHasDenseStrides(g) ||
        !Q4CudaDataCanShareDevice(q, k) ||
        !Q4CudaDataCanShareDevice(q, v) ||
        !Q4CudaDataCanShareDevice(q, b) ||
        !Q4CudaDataCanShareDevice(q, g)) {
        return false;
    }
    std::set<q4core::Data*> outputs = {
        &qPacked, &kPacked, &vPacked, &bPacked, &gPacked
    };
    if (outputs.size() != 5) {
        return false;
    }
    for (q4core::Data *output : outputs) {
        if (inputs.count(output) != 0 || output->isFake ||
            output->cudaDataBorrowed || output->isPagedKVCache ||
            output->multiDeviceData) {
            return false;
        }
    }

    int batch = (int)seqLens.size();
    int maxPaddedTokens = 0;
    std::vector<int> tokenOffsets(batch + 1, 0);
    std::vector<int> chunkOffsets(batch + 1, 0);
    for (int request = 0; request < batch; request++) {
        int len = seqLens[request];
        if (len <= 0) {
            return false;
        }
        int chunks = (len + chunkSize - 1) / chunkSize;
        tokenOffsets[request + 1] = tokenOffsets[request] + len;
        chunkOffsets[request + 1] = chunkOffsets[request] + chunks;
        maxPaddedTokens = std::max(maxPaddedTokens, chunks * chunkSize);
    }
    int totalTokens = tokenOffsets.back();
    int totalChunks = chunkOffsets.back();
    if (totalTokens != q.dims[1] || totalChunks <= 0) {
        return false;
    }

    int device = -1;
    if (!Q4CudaResolveDataDeviceId(q, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }
    int heads = q.dims[2];
    int packedTokens = totalChunks * chunkSize;
    auto prepareOutput = [&](q4core::Data &output,
                             const std::vector<int> &dims) -> bool {
        output.dataType = q4core::DataType::FLOAT16;
        output.Resize(dims);
        output.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{device});
        output.Allocate(false);
        output.isKVCache = false;
        output.isLinearAttention = false;
        output.isLinearAttentionTransposed = false;
        return output.cudaData != nullptr &&
               Q4CudaDataHasDenseStrides(output) &&
               Q4CudaDataCanShareDevice(q, output);
    };
    if (!prepareOutput(qPacked, {1, heads, packedTokens, q.dims[3]}) ||
        !prepareOutput(kPacked, {1, heads, packedTokens, k.dims[3]}) ||
        !prepareOutput(vPacked, {1, heads, packedTokens, v.dims[3]}) ||
        !prepareOutput(bPacked, {1, heads, packedTokens}) ||
        !prepareOutput(gPacked, {1, heads, packedTokens})) {
        return false;
    }

    Q4CudaRaggedGdnMetadataView metadata;
    if (!Q4CudaGetRaggedGdnMetadata(
            seqLens, chunkSize, metadata) ||
        metadata.totalTokens != totalTokens ||
        metadata.totalChunks != totalChunks) {
        return false;
    }
    const int *deviceTokenOffsets = metadata.tokenOffsets;
    const int *deviceChunkOffsets = metadata.chunkOffsets;
    int threads = 256;
    auto launchPack = [&](const q4core::Data &input,
                          q4core::Data &output, int dim, float scale) {
        size_t requestElements = (size_t)heads * maxPaddedTokens * dim;
        int blocks = (int)((requestElements + threads - 1) / threads);
        Q4PackRaggedGdnChunksHalfKernel
            <<<dim3(blocks, batch), threads>>>(
                (const half*)input.cudaData, deviceTokenOffsets,
                deviceChunkOffsets, (half*)output.cudaData,
                totalChunks, heads, dim, chunkSize, scale);
    };
    launchPack(q, qPacked, q.dims[3], qScale);
    launchPack(k, kPacked, k.dims[3], 1.0f);
    launchPack(v, vPacked, v.dims[3], 1.0f);
    launchPack(b, bPacked, 1, 1.0f);
    launchPack(g, gPacked, 1, 1.0f);
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error when packing chunk-major ragged GDN prefill.",
            launchState);
        return false;
    }
    return true;
}

bool Q4CudaUnpackRaggedGdnPrefillChunksFloat16(
    const q4core::Data &packed, const std::vector<int> &seqLens,
    int chunkSize, q4core::Data &ragged) {
    if (seqLens.empty() || chunkSize <= 0 ||
        packed.dataDevice != q4core::DataDevice::CUDA ||
        packed.dataType != q4core::DataType::FLOAT16 ||
        packed.dims.size() != 4 || packed.dims[0] != 1 ||
        packed.cudaData == nullptr ||
        !Q4CudaDataHasDenseStrides(packed) ||
        ragged.isFake || ragged.cudaDataBorrowed ||
        ragged.isPagedKVCache || ragged.multiDeviceData ||
        &ragged == &packed) {
        return false;
    }
    int batch = (int)seqLens.size();
    int maxSeqLen = 0;
    std::vector<int> tokenOffsets(batch + 1, 0);
    std::vector<int> chunkOffsets(batch + 1, 0);
    for (int request = 0; request < batch; request++) {
        int len = seqLens[request];
        if (len <= 0) {
            return false;
        }
        tokenOffsets[request + 1] = tokenOffsets[request] + len;
        chunkOffsets[request + 1] =
            chunkOffsets[request] + (len + chunkSize - 1) / chunkSize;
        maxSeqLen = std::max(maxSeqLen, len);
    }
    int totalChunks = chunkOffsets.back();
    if (packed.dims[2] != totalChunks * chunkSize) {
        return false;
    }
    int heads = packed.dims[1];
    int dim = packed.dims[3];
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(packed, device) ||
        Q4CudaGetDevice() != device) {
        return false;
    }

    ragged.dataType = q4core::DataType::FLOAT16;
    ragged.Resize({1, tokenOffsets.back(), heads, dim});
    ragged.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{device});
    ragged.Allocate(false);
    ragged.isKVCache = false;
    ragged.isLinearAttention = false;
    ragged.isLinearAttentionTransposed = false;
    if (ragged.cudaData == nullptr ||
        !Q4CudaDataHasDenseStrides(ragged) ||
        !Q4CudaDataCanShareDevice(packed, ragged)) {
        return false;
    }

    Q4CudaRaggedGdnMetadataView metadata;
    if (!Q4CudaGetRaggedGdnMetadata(
            seqLens, chunkSize, metadata) ||
        metadata.totalTokens != tokenOffsets.back() ||
        metadata.totalChunks != totalChunks) {
        return false;
    }
    const int *deviceTokenOffsets = metadata.tokenOffsets;
    const int *deviceChunkOffsets = metadata.chunkOffsets;
    int threads = 256;
    int blocks = (int)(((size_t)maxSeqLen * heads * dim + threads - 1) /
                       threads);
    Q4UnpackRaggedGdnChunksHalfKernel
        <<<dim3(blocks, batch), threads>>>(
            (const half*)packed.cudaData, deviceTokenOffsets,
            deviceChunkOffsets, (half*)ragged.cudaData,
            totalChunks, heads, dim, chunkSize);
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error when unpacking chunk-major ragged GDN prefill.",
            launchState);
        return false;
    }
    return true;
}

bool Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchPointers(
    const std::vector<q4core::Data*> &caches, const q4core::Data &newToken,
    q4core::Data &weight, q4core::Data &bias, q4core::Data &output) {
    if (caches.empty() || caches[0] == nullptr) {
        return false;
    }
    q4core::Data *first = caches[0];
    if (first->dataDevice != q4core::DataDevice::CUDA ||
        newToken.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (first->dataType != q4core::DataType::FLOAT16 ||
        newToken.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 && (bias.dataDevice != q4core::DataDevice::CUDA || bias.dataType != q4core::DataType::FLOAT32))) {
        return false;
    }
    if (first->dims.size() != 3 || first->dims[0] != 1 || first->dims[2] != 4 ||
        first->strides.empty() || first->strides.back() != 1) {
        return false;
    }

    int batch = (int)caches.size();
    int channels = first->dims[1];
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == channels && weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == channels && weight.dims[1] == 1 && weight.dims[2] == 4);
    if (newToken.dims.size() != 3 || newToken.dims[0] != batch || newToken.dims[1] != channels || newToken.dims[2] != 1 ||
        newToken.strides.empty() || newToken.strides.back() != 1 ||
        !validWeightShape ||
        (bias.dims.size() > 0 && (bias.dims.size() != 1 || bias.dims[0] != channels))) {
        return false;
    }
    for (int i = 0; i < batch; i++) {
        q4core::Data *cur = caches[i];
        if (cur == nullptr ||
            cur->dataDevice != first->dataDevice ||
            cur->dataType != first->dataType ||
            cur->dims != first->dims ||
            cur->strides.empty() ||
            cur->strides.back() != 1 ||
            cur->cudaData == nullptr) {
            return false;
        }
    }

    std::vector<void*> pointers(batch);
    for (int i = 0; i < batch; i++) {
        pointers[i] = caches[i]->cudaData;
    }
    void **cudaPointers = Q4CudaStagePointers(pointers);

    return Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchDevicePointers(
        cudaPointers, batch, *first, newToken, weight, bias, output);
}

bool Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchDevicePointers(
    void *cudaCachePointers, int batch, const q4core::Data &firstCache, const q4core::Data &newToken,
    q4core::Data &weight, q4core::Data &bias, q4core::Data &output) {
    if (cudaCachePointers == nullptr || batch <= 0) {
        return false;
    }
    if (firstCache.dataDevice != q4core::DataDevice::CUDA ||
        newToken.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (firstCache.dataType != q4core::DataType::FLOAT16 ||
        newToken.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 && (bias.dataDevice != q4core::DataDevice::CUDA || bias.dataType != q4core::DataType::FLOAT32))) {
        return false;
    }
    if (firstCache.dims.size() != 3 || firstCache.dims[0] != 1 || firstCache.dims[2] != 4 ||
        firstCache.strides.empty() || firstCache.strides.back() != 1 ||
        firstCache.cudaData == nullptr) {
        return false;
    }

    int channels = firstCache.dims[1];
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == channels && weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == channels && weight.dims[1] == 1 && weight.dims[2] == 4);
    if (newToken.dims.size() != 3 || newToken.dims[0] != batch || newToken.dims[1] != channels || newToken.dims[2] != 1 ||
        newToken.strides.empty() || newToken.strides.back() != 1 ||
        !validWeightShape ||
        (bias.dims.size() > 0 && (bias.dims.size() != 1 || bias.dims[0] != channels))) {
        return false;
    }

    output.dataType = firstCache.dataType;
    output.Resize({batch, channels, 1});
    output.ToDevice(firstCache.dataDevice, firstCache.dataDeviceIds);
    output.Allocate();

    int total = batch * channels;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total + threadsPerBlock - 1) / threadsPerBlock;
    const half *cudaNewToken = (const half *) newToken.cudaData;
    const float *cudaWeight = (const float *) weight.cudaData;
    const float *cudaBias = bias.dims.size() > 0 ? (const float *) bias.cudaData : nullptr;
    half *cudaOutput = (half *) output.cudaData;
    Q4ShiftAppendConv1DPerChannelSiluSingleTokenHalfPointerKernel<<<blocksPerGrid, threadsPerBlock>>>(
        (half**)cudaCachePointers, cudaNewToken, cudaWeight, cudaBias, cudaOutput, batch, channels
    );
    checkCudaErrors("Error: CUDA error in Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchDevicePointers.", cudaGetLastError());
    return true;
}

bool Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchSlots(
    void *cudaCachePool, void *cudaSlotIds, int batch, const q4core::Data &firstCache,
    const q4core::Data &newToken, q4core::Data &weight, q4core::Data &bias,
    q4core::Data &output) {
    if (cudaCachePool == nullptr || cudaSlotIds == nullptr || batch <= 0) {
        return false;
    }
    if (firstCache.dataDevice != q4core::DataDevice::CUDA ||
        newToken.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (firstCache.dataType != q4core::DataType::FLOAT16 ||
        newToken.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        (bias.dims.size() > 0 && (bias.dataDevice != q4core::DataDevice::CUDA || bias.dataType != q4core::DataType::FLOAT32))) {
        return false;
    }
    if (firstCache.dims.size() != 3 || firstCache.dims[0] != 1 || firstCache.dims[2] != 4 ||
        firstCache.strides.empty() || firstCache.strides.back() != 1 ||
        firstCache.cudaData == nullptr) {
        return false;
    }

    int channels = firstCache.dims[1];
    bool validWeightShape =
        (weight.dims.size() == 2 && weight.dims[0] == channels && weight.dims[1] == 4) ||
        (weight.dims.size() == 3 && weight.dims[0] == channels && weight.dims[1] == 1 && weight.dims[2] == 4);
    if (newToken.dims.size() != 3 || newToken.dims[0] != batch || newToken.dims[1] != channels || newToken.dims[2] != 1 ||
        newToken.strides.empty() || newToken.strides.back() != 1 ||
        !validWeightShape ||
        (bias.dims.size() > 0 && (bias.dims.size() != 1 || bias.dims[0] != channels))) {
        return false;
    }

    output.dataType = firstCache.dataType;
    output.Resize({batch, channels, 1});
    output.ToDevice(firstCache.dataDevice, firstCache.dataDeviceIds);
    output.Allocate();

    int total = batch * channels;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total + threadsPerBlock - 1) / threadsPerBlock;
    const half *cudaNewToken = (const half *) newToken.cudaData;
    const float *cudaWeight = (const float *) weight.cudaData;
    const float *cudaBias = bias.dims.size() > 0 ? (const float *) bias.cudaData : nullptr;
    half *cudaOutput = (half *) output.cudaData;
    Q4ShiftAppendConv1DPerChannelSiluSingleTokenHalfSlotKernel<<<blocksPerGrid, threadsPerBlock>>>(
        (half*)cudaCachePool, (const int*)cudaSlotIds, cudaNewToken, cudaWeight, cudaBias,
        cudaOutput, batch, channels
    );
    checkCudaErrors("Error: CUDA error in Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchSlots.", cudaGetLastError());
    return true;
}

bool Q4CudaConv2DFloat32(const q4core::Data &input, q4core::Data &weight, q4core::Data &bias, int inputChannels, int outputChannels, int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, q4core::Data &output) {
    if (weight.cudaData == nullptr || weight.extraCudaData.size() == 0) {
        cudaError_t state = cudaSuccess;
        float *cudaBiasData = (float *)Q4CudaMalloc(outputChannels * sizeof(float));
        if (bias.dims.size() > 0) {
            state = cudaMemcpy(cudaBiasData, (uint8_t*)bias.cudaData, outputChannels * sizeof(float), cudaMemcpyDeviceToDevice);
        } else {
            state = cudaMemset(cudaBiasData, 0, outputChannels * sizeof(float));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaData.push_back((void*)cudaBiasData);
    }

    float *cudaBiasData = (float*)weight.extraCudaData[0];
    float *cudaInput = (float*)Q4CudaPrepareInput(input);
    float *cudaOutput = (float*)Q4CudaPrepareOutput(output);

    std::vector <int> dims = input.dims;
    int inputHeight = dims[2], inputWidth = dims[3];
    int outputHeight = (inputHeight + padH + padH - kernelH) / strideH + 1;
    int outputWidth = (inputWidth + padW + padW - kernelW) / strideW + 1;

    if (weight.dataType == q4core::DataType::FLOAT16) {
        Q4CudaNaiveConv2DHalfKernel <<< outputChannels, 256 >>> (
            cudaInput, (half*)weight.cudaData, cudaBiasData, 
            inputChannels, outputChannels, kernelH, kernelW, strideH, strideW, padH, padW, 
            inputHeight, inputWidth, outputHeight, outputWidth, 
            cudaOutput
        );
    } else {
        Q4CudaNaiveConv2DKernel <<< outputChannels, 256 >>> (
            cudaInput, (float*)weight.cudaData, cudaBiasData, 
            inputChannels, outputChannels, kernelH, kernelW, strideH, strideW, padH, padW, 
            inputHeight, inputWidth, outputHeight, outputWidth, 
            cudaOutput
        );
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

void Q4Reduce(uint8_t *output, uint8_t* partOutput, int len, int threadNum, q4core::DataType dataType) {
    int threadPerBlock = std::min(256, len);
    if (dataType == q4core::DataType::FLOAT32) {
        Q4ReduceKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>> ((float*)output, (float*)partOutput, len, threadNum);
    } else if (dataType == q4core::DataType::FLOAT16) {
        Q4ReduceKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>> ((half*)output, (half*)partOutput, len, threadNum);
    } else if (dataType == q4core::DataType::BFLOAT16) {
        Q4ReduceKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>> ((__nv_bfloat16*)output, (__nv_bfloat16*)partOutput, len, threadNum);
    }
}

void Q4CudaSetDevice(int gpu_id) {
    cudaSetDevice(gpu_id);
}

int Q4CudaGetDevice() {
    int id = -1;
    cudaGetDevice(&id);
    return id;
}

int GetPointerDeviceId(void *ptr) {
    cudaPointerAttributes attributes;
    cudaError_t err = cudaPointerGetAttributes(&attributes, ptr);

    if (err == cudaSuccess) {
#if (CUDART_VERSION < 10000) && !(defined(USE_ROCM))
        if (attributes.memoryType == cudaMemoryTypeDevice) {
#else
        if (attributes.type == cudaMemoryTypeDevice) {
#endif
            int device = attributes.device;
            // printf("Pointer belongs to device %d\n", device);
            return device;
        } else {
            printf("Pointer is not device memory\n");
            return -1;
        }
    } else {
        printf("Error: %s\n", cudaGetErrorString(err));
        cudaGetLastError();
        return -1;
    }
}

int Q4CudaGetHostNumaNode(int device) {
#if defined(__linux__) && !defined(USE_ROCM)
    char busId[32];
    if (cudaDeviceGetPCIBusId(busId, sizeof(busId), device) != cudaSuccess) {
        return -1;
    }
    unsigned domain, bus, slot, function;
    if (std::sscanf(busId, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4) {
        return -1;
    }
    char path[128];
    std::snprintf(path, sizeof(path),
        "/sys/bus/pci/devices/%04x:%02x:%02x.%x/numa_node",
        domain, bus, slot, function);
    int node = -1;
    std::ifstream file(path);
    if ((file >> node) && node >= 0) return node;
    // Firmware can omit PCI NUMA affinity even on a single-node machine.
    // Only a single online node gives an unambiguous fallback.
    std::ifstream nodes("/sys/devices/system/node/online");
    std::string online;
    if ((nodes >> online) && !online.empty() &&
        online.find_first_not_of("0123456789") == std::string::npos) {
        try { return std::stoi(online); } catch (const std::exception &) {}
    }
#endif
    return -1;
}

int Q4CudaGetDeviceCount() {
    int deviceCount = 0;
    cudaError_t error = cudaGetDeviceCount(&deviceCount);
    return deviceCount;
}

__global__ void Q4CudaResetLogitsOfEOS(int batch, int stride, float *logits, int *res_lens, int *eos_nums, int *eos_ids) {
    int base = 0;
    for (int b = 0; b < batch; b++) {
        if (res_lens[b] > 0) {
            for (int i = 0; i < eos_nums[b]; i++) {
                logits[stride * b + eos_ids[base + i]] = -1.0e30f;
            }
        }
        base += eos_nums[b];
    }
    return;
}
void Q4ResetLogitsOfEOS(int batch, q4core::Data *logits, const std::vector<int> res_lens,
    const std::vector<int> eos_nums, const std::vector<int> eos_ids) {
    int originalDevice = Q4CudaGetDevice();
    // Sampling logits may be a view whose dataDeviceIds is empty or stale.  The
    // allocation itself is the authoritative source for the launch device.
    int logitsDevice = GetPointerDeviceId(logits->cudaData);
    if (logitsDevice < 0) {
        logitsDevice = logits->dataDeviceIds.empty() ? originalDevice : logits->dataDeviceIds[0];
    }
    Q4CudaSetDevice(logitsDevice);
    cudaError_t state = cudaSuccess;
    int *cuda_res_lens = (int*)Q4CudaMalloc(sizeof(int) * res_lens.size());
    state = cudaMemcpyAsync(cuda_res_lens, res_lens.data(), sizeof(int) * res_lens.size(), cudaMemcpyHostToDevice, 0);
    int *cuda_eos_nums = (int*)Q4CudaMalloc(sizeof(int) * eos_nums.size());
    state = cudaMemcpyAsync(cuda_eos_nums, eos_nums.data(), sizeof(int) * eos_nums.size(), cudaMemcpyHostToDevice, 0);
    int *cuda_eos_ids = (int*)Q4CudaMalloc(sizeof(int) * eos_ids.size());
    state = cudaMemcpyAsync(cuda_eos_ids, eos_ids.data(), sizeof(int) * eos_ids.size(), cudaMemcpyHostToDevice, 0);
    Q4CudaResetLogitsOfEOS <<<1,1>>> (batch, logits->Count(0) / batch, (float*)logits->cudaData, cuda_res_lens, cuda_eos_nums, cuda_eos_ids);
    checkCudaErrors("Error: CUDA error when reset logtis of EOS!", state);
    Q4CudaFree(cuda_res_lens);
    Q4CudaFree(cuda_eos_nums);
    Q4CudaFree(cuda_eos_ids);
    Q4CudaSetDevice(originalDevice);
    return;
}

__global__ void Q4CudaResetLogitsOfEOSAll(int total, int eos_num, int stride, float *logits, int *eos_ids) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int b = idx / eos_num;
    int e = idx - b * eos_num;
    logits[stride * b + eos_ids[e]] = -1.0e30f;
}

void Q4ResetLogitsOfEOSAll(int batch, q4core::Data *logits, const std::vector<int> &eos_ids) {
    if (batch <= 0 || eos_ids.empty()) {
        return;
    }
    int originalDevice = Q4CudaGetDevice();
    // Sampling logits may be a view whose dataDeviceIds is empty or stale.  The
    // allocation itself is the authoritative source for the launch device.
    int logitsDevice = GetPointerDeviceId(logits->cudaData);
    if (logitsDevice < 0) {
        logitsDevice = logits->dataDeviceIds.empty() ? originalDevice : logits->dataDeviceIds[0];
    }
    cudaError_t switchState = cudaSetDevice(logitsDevice);
    checkCudaErrors("Error: CUDA error when switching to logits device!", switchState);
    if (switchState != cudaSuccess) {
        return;
    }
    struct ResetEosAllCache {
        int *cuda_eos_ids = nullptr;
        int capacity = 0;
        std::vector<int> last_eos_ids;
    };
    static thread_local std::map<int, ResetEosAllCache> caches;

    int device = Q4CudaGetDevice();
    ResetEosAllCache &cache = caches[device];
    if (cache.cuda_eos_ids == nullptr || cache.capacity < (int)eos_ids.size()) {
        if (cache.cuda_eos_ids != nullptr) {
            Q4CudaFree(cache.cuda_eos_ids);
        }
        cache.cuda_eos_ids = (int*)Q4CudaMalloc(sizeof(int) * eos_ids.size());
        cache.capacity = (int)eos_ids.size();
        cache.last_eos_ids.clear();
    }
    if (cache.last_eos_ids != eos_ids) {
        Q4CudaCopyFromHostToDevice(cache.cuda_eos_ids, (void*)eos_ids.data(), sizeof(int) * eos_ids.size());
        cache.last_eos_ids = eos_ids;
    }
    int total = batch * (int)eos_ids.size();
    Q4CudaResetLogitsOfEOSAll <<< (total + 255) / 256, 256 >>> (
        total, (int)eos_ids.size(), logits->Count(0) / batch, (float*)logits->cudaData, cache.cuda_eos_ids);
    cudaError_t launchState = cudaGetLastError();
    checkCudaErrors("Error: CUDA error when reset logits of EOS all!", launchState);
    cudaError_t restoreState = cudaSetDevice(originalDevice);
    checkCudaErrors("Error: CUDA error when restoring device after reset logits of EOS all!", restoreState);
}

template <typename T>
__global__ void Q4RecurrentGatedDeltaRuleKernel(
    T* last_recurrent_state,  // [n0, n1, n2, n3]
    const T* g_t,              // [n0, n1]
    const T* k_t,              // [n0, n1, n2]
    const T* v_t,              // [n0, n1, n3]
    const T* b_t,              // [n0, n1]
    const T* q_t,              // [n0, n1, n2]
    T* core_attn_out,          // [n0, n1, n3]
    int n0, int n1, int n2, int n3, int group, float qScale)
{
    // Each block handles one (n0, n1) position
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    
    if (batch_idx >= n0 || head_idx >= n1) return;
    
    int base_idx = batch_idx * n1 + head_idx;
    int tid = threadIdx.x;
    
    // Shared memory for temporary storage
    extern __shared__ float shared_mem[];
    float* kv_mem = shared_mem;  // size: n3
    float* delta = &shared_mem[n3];  // size: n3
    
    // Step 1: Scale last_recurrent_state by g_t
    float g_val = expf((float)g_t[base_idx]);
    
    // Each thread handles multiple elements if n2*n3 > blockDim.x
    for (int idx = tid; idx < n2 * n3; idx += blockDim.x) {
        int state_idx = base_idx * n2 * n3 + idx;
        last_recurrent_state[state_idx] = (T)((float)last_recurrent_state[state_idx] * g_val);
    }
    __syncthreads();
    
    // Step 2: Compute kv_mem = sum(last_recurrent_state * k_t.unsqueeze(-1), dim=-2)
    if (tid < n3) {
        float sum = 0.0f;
        for (int j = 0; j < n2; j++) {
            float k_val = (float)k_t[base_idx / group * n2 + j];
            int state_idx = base_idx * n2 * n3 + j * n3 + tid;
            sum += (float)last_recurrent_state[state_idx] * k_val;
        }
        kv_mem[tid] = sum;
    }
    __syncthreads();
    
    // Step 3: Compute delta = (v_t - kv_mem) * b_t
    float b_val = (float)b_t[base_idx];
    if (tid < n3) {
        float v_val = (float)v_t[base_idx * n3 + tid];
        delta[tid] = (v_val - kv_mem[tid]) * b_val;
    }
    __syncthreads();
    
    // Step 4: Update last_recurrent_state += k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    for (int idx = tid; idx < n2 * n3; idx += blockDim.x) {
        int j = idx / n3;
        int k = idx % n3;
        float k_val = (float)k_t[base_idx / group * n2 + j];
        int state_idx = base_idx * n2 * n3 + idx;

        last_recurrent_state[state_idx] = (T)((float)last_recurrent_state[state_idx] + k_val * delta[k]);
    }
    __syncthreads();
    
    // Step 5: Compute core_attn_out = sum(last_recurrent_state * q_t.unsqueeze(-1), dim=-2)
    if (tid < n3) {
        float sum = 0.0f;
        for (int j = 0; j < n2; j++) {
            float q_val = Q4CudaValueToFloat(q_t[base_idx / group * n2 + j]);
            if (qScale != 1.0f) {
                if constexpr (std::is_same_v<T, float>) {
                    q_val *= qScale;
                } else if constexpr (std::is_same_v<T, half>) {
                    half qScaleHalf = __float2half_rn(qScale);
#ifdef CUDA_NO_TENSOR_CORE
                    q_val = __half2float(__float2half(__half2float(q_t[base_idx / group * n2 + j]) * __half2float(qScaleHalf)));
#else
                    q_val = __half2float(__hmul(q_t[base_idx / group * n2 + j], qScaleHalf));
#endif
                } else {
                    q_val = Q4CudaValueToFloat(Q4CudaFloatToValue<T>(q_val * qScale));
                }
            }
            int state_idx = base_idx * n2 * n3 + j * n3 + tid;
            sum += (float)last_recurrent_state[state_idx] * q_val;
        }
        core_attn_out[base_idx * n3 + tid] = (T)sum;
    }
}

template <typename T>
__global__ void Q4RecurrentGatedDeltaRuleBatchPointerKernel(
    T** last_recurrent_states, // batch pointers, each [1, n1, n2, n3]
    const T* g_t,              // [batch, n1]
    const T* k_t,              // [batch, n1 / group, n2]
    const T* v_t,              // [batch, n1, n3]
    const T* b_t,              // [batch, n1]
    const T* q_t,              // [batch, n1 / group, n2]
    T* core_attn_out,          // [batch, n1, n3]
    int batch, int n1, int n2, int n3, int group, float qScale)
{
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;

    if (batch_idx >= batch || head_idx >= n1) return;

    T* last_recurrent_state = last_recurrent_states[batch_idx];
    int base_idx = batch_idx * n1 + head_idx;
    int state_head_base = head_idx * n2 * n3;
    int tid = threadIdx.x;

    extern __shared__ float shared_mem[];
    float* kv_mem = shared_mem;
    float* delta = &shared_mem[n3];

    float g_val = expf((float)g_t[base_idx]);

    for (int idx = tid; idx < n2 * n3; idx += blockDim.x) {
        int state_idx = state_head_base + idx;
        last_recurrent_state[state_idx] = (T)((float)last_recurrent_state[state_idx] * g_val);
    }
    __syncthreads();

    if (tid < n3) {
        float sum = 0.0f;
        for (int j = 0; j < n2; j++) {
            float k_val = (float)k_t[base_idx / group * n2 + j];
            int state_idx = state_head_base + j * n3 + tid;
            sum += (float)last_recurrent_state[state_idx] * k_val;
        }
        kv_mem[tid] = sum;
    }
    __syncthreads();

    float b_val = (float)b_t[base_idx];
    if (tid < n3) {
        float v_val = (float)v_t[base_idx * n3 + tid];
        delta[tid] = (v_val - kv_mem[tid]) * b_val;
    }
    __syncthreads();

    for (int idx = tid; idx < n2 * n3; idx += blockDim.x) {
        int j = idx / n3;
        int k = idx % n3;
        float k_val = (float)k_t[base_idx / group * n2 + j];
        int state_idx = state_head_base + idx;
        last_recurrent_state[state_idx] = (T)((float)last_recurrent_state[state_idx] + k_val * delta[k]);
    }
    __syncthreads();

    if (tid < n3) {
        float sum = 0.0f;
        for (int j = 0; j < n2; j++) {
            float q_val = Q4CudaValueToFloat(q_t[base_idx / group * n2 + j]);
            if (qScale != 1.0f) {
                if constexpr (std::is_same_v<T, float>) {
                    q_val *= qScale;
                } else if constexpr (std::is_same_v<T, half>) {
                    half qScaleHalf = __float2half_rn(qScale);
#ifdef CUDA_NO_TENSOR_CORE
                    q_val = __half2float(__float2half(__half2float(q_t[base_idx / group * n2 + j]) * __half2float(qScaleHalf)));
#else
                    q_val = __half2float(__hmul(q_t[base_idx / group * n2 + j], qScaleHalf));
#endif
                } else {
                    q_val = Q4CudaValueToFloat(Q4CudaFloatToValue<T>(q_val * qScale));
                }
            }
            int state_idx = state_head_base + j * n3 + tid;
            sum += (float)last_recurrent_state[state_idx] * q_val;
        }
        core_attn_out[base_idx * n3 + tid] = (T)sum;
    }
}

template <int TILE_V>
__global__ void Q4RecurrentGatedDeltaRuleHalfTileKernel(
    half* last_recurrent_state,  // [n0, n1, n2, n3]
    const half* g_t,             // [n0, n1]
    const half* k_t,             // [n0, n1 / group, n2]
    const half* v_t,             // [n0, n1, n3]
    const half* b_t,             // [n0, n1]
    const half* q_t,             // [n0, n1 / group, n2]
    half* core_attn_out,         // [n0, n1, n3]
    int n0, int n1, int n2, int n3, int group, float qScale)
{
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int v_base = blockIdx.z * TILE_V;
    if (batch_idx >= n0 || head_idx >= n1 || v_base >= n3) return;

    int tile_v = n3 - v_base;
    if (tile_v > TILE_V) {
        tile_v = TILE_V;
    }

    int tid = threadIdx.x;
    int base_idx = batch_idx * n1 + head_idx;
    int kv_heads = n1 / group;
    int qk_base = (batch_idx * kv_heads + head_idx / group) * n2;
    int state_base = base_idx * n2 * n3;
    int out_base = base_idx * n3 + v_base;

    extern __shared__ float shared_mem[];
    float *state_tile = shared_mem;                 // [n2, tile_v]
    float *delta = state_tile + n2 * tile_v;        // [tile_v]

    float g_val = expf(__half2float(g_t[base_idx]));

    for (int idx = tid; idx < n2 * tile_v; idx += blockDim.x) {
        int j = idx / tile_v;
        int tv = idx - j * tile_v;
        int state_idx = state_base + j * n3 + v_base + tv;
        float scaled = __half2float(__float2half_rn(__half2float(last_recurrent_state[state_idx]) * g_val));
        state_tile[idx] = scaled;
    }
    __syncthreads();

    float b_val = __half2float(b_t[base_idx]);
    if (tid < tile_v) {
        float sum = 0.0f;
        for (int j = 0; j < n2; j++) {
            float k_val = __half2float(k_t[qk_base + j]);
            sum += state_tile[j * tile_v + tid] * k_val;
        }
        float v_val = __half2float(v_t[out_base + tid]);
        delta[tid] = (v_val - sum) * b_val;
    }
    __syncthreads();

    for (int idx = tid; idx < n2 * tile_v; idx += blockDim.x) {
        int j = idx / tile_v;
        int tv = idx - j * tile_v;
        float k_val = __half2float(k_t[qk_base + j]);
        float updated = __half2float(__float2half_rn(state_tile[idx] + k_val * delta[tv]));
        state_tile[idx] = updated;
        int state_idx = state_base + j * n3 + v_base + tv;
        last_recurrent_state[state_idx] = __float2half_rn(updated);
    }
    __syncthreads();

    if (tid < tile_v) {
        float sum = 0.0f;
        half qScaleHalf = __float2half_rn(qScale);
        for (int j = 0; j < n2; j++) {
            float q_val;
            if (qScale != 1.0f) {
#ifdef CUDA_NO_TENSOR_CORE
                q_val = __half2float(__float2half(__half2float(q_t[qk_base + j]) * __half2float(qScaleHalf)));
#else
                q_val = __half2float(__hmul(q_t[qk_base + j], qScaleHalf));
#endif
            } else {
                q_val = __half2float(q_t[qk_base + j]);
            }
            sum += state_tile[j * tile_v + tid] * q_val;
        }
        core_attn_out[out_base + tid] = __float2half_rn(sum);
    }
}

__global__ void Q4LinearAttentionStateTransposeHalfKernel(
    const half *input, half *output, size_t totalHeads, int kdim, int vdim, bool kvToVk) {
    size_t stride = (size_t)kdim * vdim;
    size_t total = totalHeads * stride;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        size_t head = idx / stride;
        size_t rem = idx - head * stride;
        if (kvToVk) {
            int k = rem / vdim;
            int v = rem - (size_t)k * vdim;
            output[head * stride + (size_t)v * kdim + k] = input[idx];
        } else {
            int v = rem / kdim;
            int k = rem - (size_t)v * kdim;
            output[head * stride + (size_t)k * vdim + v] = input[idx];
        }
    }
}

__global__ void Q4LinearAttentionStateTransposeTiledHalfKernel(
    const half *input, half *output, int rows, int cols, size_t stride) {
    size_t head = blockIdx.z;
    int inputRow = blockIdx.y * 32 + threadIdx.y;
    int inputCol = blockIdx.x * 32 + threadIdx.x;
    __shared__ half tile[32][33];

#pragma unroll
    for (int offset = 0; offset < 32; offset += 8) {
        int row = inputRow + offset;
        if (row < rows && inputCol < cols) {
            tile[threadIdx.y + offset][threadIdx.x] =
                input[head * stride + (size_t)row * cols + inputCol];
        }
    }
    __syncthreads();

    int outputRow = blockIdx.x * 32 + threadIdx.y;
    int outputCol = blockIdx.y * 32 + threadIdx.x;
#pragma unroll
    for (int offset = 0; offset < 32; offset += 8) {
        int row = outputRow + offset;
        if (row < cols && outputCol < rows) {
            output[head * stride + (size_t)row * rows + outputCol] =
                tile[threadIdx.x][threadIdx.y + offset];
        }
    }
}

template <int TILE_V>
__global__ void Q4RecurrentGatedDeltaRuleNormBaTransposedHalfWarpKernel(
    half* last_recurrent_state,  // physical [n0, n1, n3, n2], logical [n0, n1, n2, n3]
    const half* a_t,             // [n0, n1]
    const half* b_t,             // [n0, n1]
    const half* k_t,             // [n0, n1 / group, n2], unnormalized
    const half* v_t,             // [n0, n1, n3]
    const half* q_t,             // [n0, n1 / group, n2], unnormalized
    const float* norm_weight,    // [n2]
    const float* a_log,          // [n1]
    const float* dt_bias,        // [n1]
    half* core_attn_out,         // [n0, n1, n3]
    int n0, int n1, int n2, int n3, int group, float eps, float qScale)
{
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int v_base = blockIdx.z * TILE_V;
    if (batch_idx >= n0 || head_idx >= n1 || v_base >= n3) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int base_idx = batch_idx * n1 + head_idx;
    int kv_heads = n1 / group;
    int qk_base = (batch_idx * kv_heads + head_idx / group) * n2;
    int state_base = base_idx * n2 * n3;
    int out_base = base_idx * n3;

    extern __shared__ char shared_buf[];
    float *q_norm = reinterpret_cast<float*>(shared_buf);
    float *k_norm = q_norm + n2;
    float *warp_q = k_norm + n2;
    float *warp_k = warp_q + 2;
    float *scales = warp_k + 2;
    float *ba_values = scales + 2;

    if (tid < 64) {
        int norm_warp = tid >> 5;
        const half2 *q_h2 = reinterpret_cast<const half2*>(q_t + qk_base);
        const half2 *k_h2 = reinterpret_cast<const half2*>(k_t + qk_base);
        half2 qh = q_h2[tid];
        half2 kh = k_h2[tid];
        float2 qf = __half22float2(qh);
        float2 kf = __half22float2(kh);
        float q_sum2 = qf.x * qf.x + qf.y * qf.y;
        float k_sum2 = kf.x * kf.x + kf.y * kf.y;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum2 += __shfl_down_sync(0xffffffff, q_sum2, offset);
            k_sum2 += __shfl_down_sync(0xffffffff, k_sum2, offset);
        }
        if (lane_id == 0) {
            warp_q[norm_warp] = q_sum2;
            warp_k[norm_warp] = k_sum2;
        }
    }
    __syncthreads();

    if (tid < 32) {
        float q_val = tid < 2 ? warp_q[tid] : 0.0f;
        float k_val = tid < 2 ? warp_k[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_val += __shfl_down_sync(0xffffffff, q_val, offset);
            k_val += __shfl_down_sync(0xffffffff, k_val, offset);
        }
        if (tid == 0) {
            scales[0] = rsqrtf(q_val / n2 + eps);
            scales[1] = rsqrtf(k_val / n2 + eps);
        }
    }
    __syncthreads();

    if (tid < 64) {
        const half2 *q_h2 = reinterpret_cast<const half2*>(q_t + qk_base);
        const half2 *k_h2 = reinterpret_cast<const half2*>(k_t + qk_base);
        half2 qh = q_h2[tid];
        half2 kh = k_h2[tid];
        float2 qf = __half22float2(qh);
        float2 kf = __half22float2(kh);
        float w0 = __ldg(&norm_weight[tid * 2]);
        float w1 = __ldg(&norm_weight[tid * 2 + 1]);
        q_norm[tid * 2] = qf.x * scales[0] * w0;
        q_norm[tid * 2 + 1] = qf.y * scales[0] * w1;
        k_norm[tid * 2] = kf.x * scales[1] * w0;
        k_norm[tid * 2 + 1] = kf.y * scales[1] * w1;
    }

    if (tid == 0) {
        float b_raw = __half2float(b_t[base_idx]);
        float g_raw = -__expf(a_log[head_idx]) *
                      softplus_fast(__half2float(a_t[base_idx]) + dt_bias[head_idx]);
        ba_values[0] = 1.0f / (1.0f + __expf(-b_raw));
        ba_values[1] = __expf(g_raw);
    }
    __syncthreads();

    int v_col = v_base + warp_id;
    if (warp_id >= TILE_V || v_col >= n3) {
        return;
    }

    half *state_row = last_recurrent_state + state_base + (size_t)v_col * n2;
    float g_val = ba_values[1];
    float sum_k = 0.0f;
    for (int j = lane_id; j < n2; j += 32) {
        sum_k += (__half2float(state_row[j]) * g_val) * k_norm[j];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_k += __shfl_down_sync(0xffffffff, sum_k, offset);
    }
    float delta = (Q4CudaValueToFloat(v_t[out_base + v_col]) - __shfl_sync(0xffffffff, sum_k, 0)) * ba_values[0];

    float sum_q = 0.0f;
    for (int j = lane_id; j < n2; j += 32) {
        float updated = __half2float(state_row[j]) * g_val + k_norm[j] * delta;
        state_row[j] = __float2half_rn(updated);
        sum_q += updated * (q_norm[j] * qScale);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_q += __shfl_down_sync(0xffffffff, sum_q, offset);
    }
    if (lane_id == 0) {
        core_attn_out[out_base + v_col] = __float2half_rn(sum_q);
    }
}

template <int TILE_V>
__global__ void Q4RecurrentGatedDeltaRuleNormTransposedHalfWarpKernel(
    half* last_recurrent_state,  // physical [n0, n1, n3, n2], logical [n0, n1, n2, n3]
    const half* g_t,             // [n0, n1]
    const half* k_t,             // [n0, n1 / group, n2], unnormalized
    const half* v_t,             // [n0, n1, n3]
    const half* b_t,             // [n0, n1]
    const half* q_t,             // [n0, n1 / group, n2], unnormalized
    const float* norm_weight,    // [n2]
    half* core_attn_out,         // [n0, n1, n3]
    int n0, int n1, int n2, int n3, int group, float eps, float qScale)
{
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int v_base = blockIdx.z * TILE_V;
    if (batch_idx >= n0 || head_idx >= n1 || v_base >= n3) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int base_idx = batch_idx * n1 + head_idx;
    int kv_heads = n1 / group;
    int qk_base = (batch_idx * kv_heads + head_idx / group) * n2;
    int state_base = base_idx * n2 * n3;
    int out_base = base_idx * n3;

    extern __shared__ char shared_buf[];
    float *q_norm = reinterpret_cast<float*>(shared_buf);
    float *k_norm = q_norm + n2;
    float *warp_q = k_norm + n2;
    float *warp_k = warp_q + 2;
    float *scales = warp_k + 2;

    if (tid < 64) {
        int norm_warp = tid >> 5;
        const half2 *q_h2 = reinterpret_cast<const half2*>(q_t + qk_base);
        const half2 *k_h2 = reinterpret_cast<const half2*>(k_t + qk_base);
        half2 qh = q_h2[tid];
        half2 kh = k_h2[tid];
        float2 qf = __half22float2(qh);
        float2 kf = __half22float2(kh);
        float q_sum2 = qf.x * qf.x + qf.y * qf.y;
        float k_sum2 = kf.x * kf.x + kf.y * kf.y;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sum2 += __shfl_down_sync(0xffffffff, q_sum2, offset);
            k_sum2 += __shfl_down_sync(0xffffffff, k_sum2, offset);
        }
        if (lane_id == 0) {
            warp_q[norm_warp] = q_sum2;
            warp_k[norm_warp] = k_sum2;
        }
    }
    __syncthreads();

    if (tid < 32) {
        float q_val = tid < 2 ? warp_q[tid] : 0.0f;
        float k_val = tid < 2 ? warp_k[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_val += __shfl_down_sync(0xffffffff, q_val, offset);
            k_val += __shfl_down_sync(0xffffffff, k_val, offset);
        }
        if (tid == 0) {
            scales[0] = rsqrtf(q_val / n2 + eps);
            scales[1] = rsqrtf(k_val / n2 + eps);
        }
    }
    __syncthreads();

    if (tid < 64) {
        const half2 *q_h2 = reinterpret_cast<const half2*>(q_t + qk_base);
        const half2 *k_h2 = reinterpret_cast<const half2*>(k_t + qk_base);
        half2 qh = q_h2[tid];
        half2 kh = k_h2[tid];
        float2 qf = __half22float2(qh);
        float2 kf = __half22float2(kh);
        float w0 = __ldg(&norm_weight[tid * 2]);
        float w1 = __ldg(&norm_weight[tid * 2 + 1]);
        q_norm[tid * 2] = qf.x * scales[0] * w0;
        q_norm[tid * 2 + 1] = qf.y * scales[0] * w1;
        k_norm[tid * 2] = kf.x * scales[1] * w0;
        k_norm[tid * 2 + 1] = kf.y * scales[1] * w1;
    }
    __syncthreads();

    int v_col = v_base + warp_id;
    if (warp_id >= TILE_V || v_col >= n3) {
        return;
    }

    half *state_row = last_recurrent_state + state_base + (size_t)v_col * n2;
    float g_val = expf(__half2float(g_t[base_idx]));
    float sum_k = 0.0f;
    for (int j = lane_id; j < n2; j += 32) {
        sum_k += (__half2float(state_row[j]) * g_val) * k_norm[j];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_k += __shfl_down_sync(0xffffffff, sum_k, offset);
    }
    float delta = (Q4CudaValueToFloat(v_t[out_base + v_col]) - __shfl_sync(0xffffffff, sum_k, 0)) *
                  __half2float(b_t[base_idx]);

    float sum_q = 0.0f;
    for (int j = lane_id; j < n2; j += 32) {
        float updated = __half2float(state_row[j]) * g_val + k_norm[j] * delta;
        state_row[j] = __float2half_rn(updated);
        sum_q += updated * (q_norm[j] * qScale);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_q += __shfl_down_sync(0xffffffff, sum_q, offset);
    }
    if (lane_id == 0) {
        core_attn_out[out_base + v_col] = __float2half_rn(sum_q);
    }
}

template <int TILE_V>
__global__ void Q4RecurrentGatedDeltaRuleBatchPointerHalfTileKernel(
    half** last_recurrent_states, // batch pointers, each [1, n1, n2, n3]
    const half* g_t,              // [batch, n1]
    const half* k_t,              // [batch, n1 / group, n2]
    const half* v_t,              // [batch, n1, n3]
    const half* b_t,              // [batch, n1]
    const half* q_t,              // [batch, n1 / group, n2]
    half* core_attn_out,          // [batch, n1, n3]
    int batch, int n1, int n2, int n3, int group, float qScale)
{
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int v_base = blockIdx.z * TILE_V;
    if (batch_idx >= batch || head_idx >= n1 || v_base >= n3) return;

    int tile_v = n3 - v_base;
    if (tile_v > TILE_V) {
        tile_v = TILE_V;
    }

    int tid = threadIdx.x;
    int base_idx = batch_idx * n1 + head_idx;
    int kv_heads = n1 / group;
    int qk_base = (batch_idx * kv_heads + head_idx / group) * n2;
    int state_head_base = head_idx * n2 * n3;
    int out_base = base_idx * n3 + v_base;
    half *last_recurrent_state = last_recurrent_states[batch_idx];

    extern __shared__ float shared_mem[];
    float *state_tile = shared_mem;
    float *delta = state_tile + n2 * tile_v;

    float g_val = expf(__half2float(g_t[base_idx]));

    for (int idx = tid; idx < n2 * tile_v; idx += blockDim.x) {
        int j = idx / tile_v;
        int tv = idx - j * tile_v;
        int state_idx = state_head_base + j * n3 + v_base + tv;
        float scaled = __half2float(__float2half_rn(__half2float(last_recurrent_state[state_idx]) * g_val));
        state_tile[idx] = scaled;
    }
    __syncthreads();

    float b_val = __half2float(b_t[base_idx]);
    if (tid < tile_v) {
        float sum = 0.0f;
        for (int j = 0; j < n2; j++) {
            float k_val = __half2float(k_t[qk_base + j]);
            sum += state_tile[j * tile_v + tid] * k_val;
        }
        float v_val = __half2float(v_t[out_base + tid]);
        delta[tid] = (v_val - sum) * b_val;
    }
    __syncthreads();

    for (int idx = tid; idx < n2 * tile_v; idx += blockDim.x) {
        int j = idx / tile_v;
        int tv = idx - j * tile_v;
        float k_val = __half2float(k_t[qk_base + j]);
        float updated = __half2float(__float2half_rn(state_tile[idx] + k_val * delta[tv]));
        state_tile[idx] = updated;
        int state_idx = state_head_base + j * n3 + v_base + tv;
        last_recurrent_state[state_idx] = __float2half_rn(updated);
    }
    __syncthreads();

    if (tid < tile_v) {
        float sum = 0.0f;
        half qScaleHalf = __float2half_rn(qScale);
        for (int j = 0; j < n2; j++) {
            float q_val;
            if (qScale != 1.0f) {
#ifdef CUDA_NO_TENSOR_CORE
                q_val = __half2float(__float2half(__half2float(q_t[qk_base + j]) * __half2float(qScaleHalf)));
#else
                q_val = __half2float(__hmul(q_t[qk_base + j], qScaleHalf));
#endif
            } else {
                q_val = __half2float(q_t[qk_base + j]);
            }
            sum += state_tile[j * tile_v + tid] * q_val;
        }
        core_attn_out[out_base + tid] = __float2half_rn(sum);
    }
}

void Q4RecurrentGatedDeltaRule(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &g, q4core::Data &b, q4core::Data &last_recurrent_state, q4core::Data &core_attn_out, float qScale) {
    // Get dimensions
    int n0 = last_recurrent_state.dims[0];
    int n1 = last_recurrent_state.dims[1];
    int n2 = last_recurrent_state.dims[2];
    int n3 = last_recurrent_state.dims[3];
    
    // Move data to GPU if not already there
    float *d_last_state = (float*)last_recurrent_state.cudaData;
    float *d_g = (float*)g.cudaData;
    float *d_k = (float*)k.cudaData;
    float *d_v = (float*)v.cudaData;
    float *d_b = (float*)b.cudaData;
    float *d_q = (float*)q.cudaData;
    float *d_out = (float*)core_attn_out.cudaData;

    int group = v.dims[1] / q.dims[1];
    
    // Configure kernel launch parameters
    dim3 gridDim(n0, n1);  // One block per (batch, head) pair
    int threadsPerBlock = min(256, CUDA_MAX(n2 * n3, n3));
    
    // Calculate shared memory size
    size_t sharedMemSize = 2 * n3 * sizeof(float);  // for kv_mem and delta
    
    // Launch kernel
    if (q.dataType == q4core::DataType::FLOAT32) {
        Q4RecurrentGatedDeltaRuleKernel <float> <<<gridDim, threadsPerBlock, sharedMemSize>>>(
            d_last_state, d_g, d_k, d_v, d_b, d_q, d_out,
            n0, n1, n2, n3, group, qScale
        ); 
    } else if (q.dataType == q4core::DataType::FLOAT16) {
        constexpr int tileV = 8;
        size_t tileSharedMemSize = ((size_t)n2 * tileV + tileV) * sizeof(float);
        if (n2 > 0 && n3 > 0 && tileSharedMemSize <= 48 * 1024) {
            dim3 tileGrid(n0, n1, (n3 + tileV - 1) / tileV);
            int tileThreads = 256;
            Q4RecurrentGatedDeltaRuleHalfTileKernel<tileV><<<tileGrid, tileThreads, tileSharedMemSize>>>(
                (half*)d_last_state, (half*)d_g, (half*)d_k, (half*)d_v, (half*)d_b, (half*)d_q, (half*)d_out,
                n0, n1, n2, n3, group, qScale
            );
        } else {
            Q4RecurrentGatedDeltaRuleKernel <half> <<<gridDim, threadsPerBlock, sharedMemSize>>>(
                (half*)d_last_state, (half*)d_g, (half*)d_k, (half*)d_v, (half*)d_b, (half*)d_q, (half*)d_out,
                n0, n1, n2, n3, group, qScale
            );
        }
    } else if (q.dataType == q4core::DataType::BFLOAT16) {
        Q4RecurrentGatedDeltaRuleKernel<__nv_bfloat16><<<gridDim, threadsPerBlock, sharedMemSize>>>(
            (__nv_bfloat16*)d_last_state, (__nv_bfloat16*)d_g, (__nv_bfloat16*)d_k,
            (__nv_bfloat16*)d_v, (__nv_bfloat16*)d_b, (__nv_bfloat16*)d_q, (__nv_bfloat16*)d_out,
            n0, n1, n2, n3, group, qScale);
    }

    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRule.", cudaGetLastError());
}

static bool Q4LinearAttentionStateTransposeFloat16(q4core::Data &last_recurrent_state, bool kvToVk) {
    if (last_recurrent_state.isFake ||
        last_recurrent_state.dataDevice != q4core::DataDevice::CUDA ||
        (last_recurrent_state.dataType != q4core::FLOAT16 && last_recurrent_state.dataType != q4core::BFLOAT16) ||
        last_recurrent_state.cudaData == nullptr ||
        last_recurrent_state.dims.size() != 4 ||
        last_recurrent_state.dims[0] <= 0 ||
        last_recurrent_state.dims[1] <= 0 ||
        last_recurrent_state.dims[2] <= 0 ||
        last_recurrent_state.dims[3] <= 0) {
        return false;
    }

    int n0 = last_recurrent_state.dims[0];
    int n1 = last_recurrent_state.dims[1];
    int n2 = last_recurrent_state.dims[2];
    int n3 = last_recurrent_state.dims[3];
    size_t totalHeads = (size_t)n0 * n1;
    size_t total = totalHeads * n2 * n3;
    size_t bytes = last_recurrent_state.GetBytes();
    void *oldData = last_recurrent_state.cudaData;
    bool oldBorrowed = last_recurrent_state.cudaDataBorrowed;
    void *newData = last_recurrent_state.directMemory ? Q4CudaDirectMalloc(bytes) : Q4CudaMalloc(bytes);
    if (newData == nullptr) {
        return false;
    }

    if (totalHeads <= 65535) {
        int rows = kvToVk ? n2 : n3;
        int cols = kvToVk ? n3 : n2;
        dim3 blocks((cols + 31) / 32, (rows + 31) / 32,
                    (unsigned int)totalHeads);
        dim3 threads(32, 8);
        Q4LinearAttentionStateTransposeTiledHalfKernel
            <<<blocks, threads>>>(
                (const half*)oldData, (half*)newData, rows, cols,
                (size_t)n2 * n3);
    } else {
        int threads = 256;
        int blocks =
            (int)std::min<size_t>((total + threads - 1) / threads, 65535);
        Q4LinearAttentionStateTransposeHalfKernel<<<blocks, threads>>>(
            (const half*)oldData, (half*)newData, totalHeads, n2, n3,
            kvToVk);
    }
    checkCudaErrors("Error: CUDA error in Q4LinearAttentionStateTransposeFloat16.", cudaGetLastError());

    if (!oldBorrowed) {
        if (last_recurrent_state.directMemory) {
            Q4CudaDirectFree(oldData);
        } else {
            Q4CudaFree(oldData);
        }
    } else if (last_recurrent_state.isPagedKVCache &&
               last_recurrent_state.pagedKVCacheData != nullptr &&
               !last_recurrent_state.pageIndex.empty()) {
        last_recurrent_state.pagedKVCacheData->ReleasePageIndices(last_recurrent_state.pageIndex);
        last_recurrent_state.pageIndex.clear();
        last_recurrent_state.pagedKVCacheData = nullptr;
        last_recurrent_state.isPagedKVCache = false;
    }
    last_recurrent_state.cudaData = newData;
    last_recurrent_state.cudaDataBorrowed = false;
    return true;
}

bool Q4LinearAttentionStateTransposeKVToVKFloat16(q4core::Data &last_recurrent_state) {
    return Q4LinearAttentionStateTransposeFloat16(last_recurrent_state, true);
}

bool Q4LinearAttentionStateTransposeVKToKVFloat16(q4core::Data &last_recurrent_state) {
    return Q4LinearAttentionStateTransposeFloat16(last_recurrent_state, false);
}

bool Q4RecurrentGatedDeltaRuleNormTransposedFloat16(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &g, q4core::Data &b, q4core::Data &normWeight, q4core::Data &last_recurrent_state, q4core::Data &core_attn_out, float eps, float qScale) {
    if (q.dataDevice != q4core::DataDevice::CUDA ||
        k.dataDevice != q4core::DataDevice::CUDA ||
        v.dataDevice != q4core::DataDevice::CUDA ||
        g.dataDevice != q4core::DataDevice::CUDA ||
        b.dataDevice != q4core::DataDevice::CUDA ||
        normWeight.dataDevice != q4core::DataDevice::CUDA ||
        last_recurrent_state.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (q.dataType != q4core::DataType::FLOAT16 ||
        k.dataType != q4core::DataType::FLOAT16 ||
        v.dataType != q4core::DataType::FLOAT16 ||
        g.dataType != q4core::DataType::FLOAT16 ||
        b.dataType != q4core::DataType::FLOAT16 ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        last_recurrent_state.dataType != q4core::DataType::FLOAT16) {
        return false;
    }
    if (last_recurrent_state.dims.size() != 4 ||
        q.dims.size() != 4 || k.dims.size() != 4 || v.dims.size() != 4 ||
        g.dims.size() != 3 || b.dims.size() != 3 ||
        normWeight.dims.size() != 1) {
        return false;
    }

    int n0 = last_recurrent_state.dims[0];
    int n1 = last_recurrent_state.dims[1];
    int n2 = last_recurrent_state.dims[2];
    int n3 = last_recurrent_state.dims[3];
    if (n0 <= 0 || n1 <= 0 || n2 != 128 || n3 <= 0 ||
        normWeight.dims[0] != n2 ||
        q.dims[0] != n0 || k.dims[0] != n0 || v.dims[0] != n0 ||
        q.dims[2] != 1 || k.dims[2] != 1 || v.dims[2] != 1 ||
        q.dims[3] != n2 || k.dims[3] != n2 || v.dims[3] != n3 ||
        v.dims[1] != n1 ||
        g.dims[0] != n0 || b.dims[0] != n0 ||
        g.dims[1] != n1 || b.dims[1] != n1 ||
        g.dims[2] != 1 || b.dims[2] != 1 ||
        q.dims[1] <= 0 || q.dims[1] != k.dims[1] ||
        n1 % q.dims[1] != 0) {
        return false;
    }

    int group = n1 / q.dims[1];
    constexpr int tileV = 8;
    size_t sharedMemSize = (2 * (size_t)n2 + 8) * sizeof(float);
    if (sharedMemSize > 48 * 1024) {
        return false;
    }

    core_attn_out.dataType = last_recurrent_state.dataType;
    core_attn_out.dataDevice = q4core::DataDevice::CUDA;
    core_attn_out.dataDeviceIds = last_recurrent_state.dataDeviceIds;
    core_attn_out.Resize({n0, n1, 1, n3});
    core_attn_out.Allocate(false);

    dim3 grid(n0, n1, (n3 + tileV - 1) / tileV);
    Q4RecurrentGatedDeltaRuleNormTransposedHalfWarpKernel<tileV><<<grid, tileV * 32, sharedMemSize>>>(
        (half*)last_recurrent_state.cudaData,
        (half*)g.cudaData,
        (half*)k.cudaData,
        (half*)v.cudaData,
        (half*)b.cudaData,
        (half*)q.cudaData,
        (float*)normWeight.cudaData,
        (half*)core_attn_out.cudaData,
        n0, n1, n2, n3, group, eps, qScale
    );
    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleNormTransposedFloat16.", cudaGetLastError());
    return true;
}

bool Q4RecurrentGatedDeltaRuleNormBaTransposedFloat16(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &a, q4core::Data &b, q4core::Data &normWeight, q4core::Data &aLog, q4core::Data &dtBias, q4core::Data &last_recurrent_state, q4core::Data &core_attn_out, float eps, float qScale) {
    if (q.dataDevice != q4core::DataDevice::CUDA ||
        k.dataDevice != q4core::DataDevice::CUDA ||
        v.dataDevice != q4core::DataDevice::CUDA ||
        a.dataDevice != q4core::DataDevice::CUDA ||
        b.dataDevice != q4core::DataDevice::CUDA ||
        normWeight.dataDevice != q4core::DataDevice::CUDA ||
        aLog.dataDevice != q4core::DataDevice::CUDA ||
        dtBias.dataDevice != q4core::DataDevice::CUDA ||
        last_recurrent_state.dataDevice != q4core::DataDevice::CUDA) {
        return false;
    }
    if (q.dataType != q4core::DataType::FLOAT16 ||
        k.dataType != q4core::DataType::FLOAT16 ||
        v.dataType != q4core::DataType::FLOAT16 ||
        a.dataType != q4core::DataType::FLOAT16 ||
        b.dataType != q4core::DataType::FLOAT16 ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        aLog.dataType != q4core::DataType::FLOAT32 ||
        dtBias.dataType != q4core::DataType::FLOAT32 ||
        last_recurrent_state.dataType != q4core::DataType::FLOAT16) {
        return false;
    }
    if (last_recurrent_state.dims.size() != 4 ||
        q.dims.size() != 4 || k.dims.size() != 4 || v.dims.size() != 4 ||
        a.dims.size() != 3 || b.dims.size() != 3 ||
        normWeight.dims.size() != 1 ||
        aLog.dims.size() != 1 ||
        dtBias.dims.size() != 1) {
        return false;
    }

    int n0 = last_recurrent_state.dims[0];
    int n1 = last_recurrent_state.dims[1];
    int n2 = last_recurrent_state.dims[2];
    int n3 = last_recurrent_state.dims[3];
    if (n0 <= 0 || n1 <= 0 || n2 != 128 || n3 <= 0 ||
        normWeight.dims[0] != n2 ||
        aLog.dims[0] != n1 ||
        dtBias.dims[0] != n1 ||
        q.dims[0] != n0 || k.dims[0] != n0 || v.dims[0] != n0 ||
        q.dims[2] != 1 || k.dims[2] != 1 || v.dims[2] != 1 ||
        q.dims[3] != n2 || k.dims[3] != n2 || v.dims[3] != n3 ||
        v.dims[1] != n1 ||
        a.dims[0] != n0 || b.dims[0] != n0 ||
        a.dims[1] != n1 || b.dims[1] != n1 ||
        a.dims[2] != 1 || b.dims[2] != 1 ||
        q.dims[1] <= 0 || q.dims[1] != k.dims[1] ||
        n1 % q.dims[1] != 0) {
        return false;
    }

    int group = n1 / q.dims[1];
    constexpr int tileV = 8;
    size_t sharedMemSize = (2 * (size_t)n2 + 10) * sizeof(float);
    if (sharedMemSize > 48 * 1024) {
        return false;
    }

    core_attn_out.dataType = last_recurrent_state.dataType;
    core_attn_out.dataDevice = q4core::DataDevice::CUDA;
    core_attn_out.dataDeviceIds = last_recurrent_state.dataDeviceIds;
    core_attn_out.Resize({n0, n1, 1, n3});
    core_attn_out.Allocate(false);

    dim3 grid(n0, n1, (n3 + tileV - 1) / tileV);
    Q4RecurrentGatedDeltaRuleNormBaTransposedHalfWarpKernel<tileV><<<grid, tileV * 32, sharedMemSize>>>(
        (half*)last_recurrent_state.cudaData,
        (half*)a.cudaData,
        (half*)b.cudaData,
        (half*)k.cudaData,
        (half*)v.cudaData,
        (half*)q.cudaData,
        (float*)normWeight.cudaData,
        (float*)aLog.cudaData,
        (float*)dtBias.cudaData,
        (half*)core_attn_out.cudaData,
        n0, n1, n2, n3, group, eps, qScale
    );
    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleNormBaTransposedFloat16.", cudaGetLastError());
    return true;
}

bool Q4RecurrentGatedDeltaRuleBatchDevicePointers(
    q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &g, q4core::Data &b,
    q4core::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    q4core::Data &core_attn_out, float qScale) {
    if (cudaStatePointers == nullptr || batch <= 0 ||
        first_recurrent_state.dims.size() != 4 ||
        first_recurrent_state.dataDevice != q4core::DataDevice::CUDA ||
        first_recurrent_state.cudaData == nullptr) {
        return false;
    }
    int n1 = first_recurrent_state.dims[1];
    int n2 = first_recurrent_state.dims[2];
    int n3 = first_recurrent_state.dims[3];
    if (q.dims.size() != 4 || k.dims.size() != 4 || v.dims.size() != 4 ||
        g.dims.size() != 3 || b.dims.size() != 3 ||
        q.dims[0] != batch || k.dims[0] != batch || v.dims[0] != batch ||
        g.dims[0] != batch || b.dims[0] != batch ||
        q.dims[2] != 1 || k.dims[2] != 1 || v.dims[2] != 1 ||
        g.dims[2] != 1 || b.dims[2] != 1 ||
        v.dims[1] != n1 || g.dims[1] != n1 || b.dims[1] != n1 ||
        q.dims[3] != n2 || k.dims[3] != n2 || v.dims[3] != n3 ||
        q.dims[1] <= 0 || q.dims[1] != k.dims[1] || n1 % q.dims[1] != 0) {
        return false;
    }
    int group = v.dims[1] / q.dims[1];

    core_attn_out.dataType = first_recurrent_state.dataType;
    core_attn_out.dataDevice = q4core::DataDevice::CUDA;
    core_attn_out.dataDeviceIds = first_recurrent_state.dataDeviceIds;
    core_attn_out.Resize({batch, n1, 1, n3});
    core_attn_out.Allocate(false);

    dim3 gridDim(batch, n1);
    int threadsPerBlock = min(256, CUDA_MAX(n2 * n3, n3));
    size_t sharedMemSize = 2 * n3 * sizeof(float);

    if (q.dataType == q4core::DataType::FLOAT32) {
        Q4RecurrentGatedDeltaRuleBatchPointerKernel<float><<<gridDim, threadsPerBlock, sharedMemSize>>>(
            (float**)cudaStatePointers, (float*)g.cudaData, (float*)k.cudaData, (float*)v.cudaData,
            (float*)b.cudaData, (float*)q.cudaData, (float*)core_attn_out.cudaData,
            batch, n1, n2, n3, group, qScale
        );
    } else if (q.dataType == q4core::DataType::FLOAT16) {
        constexpr int tileV = 8;
        size_t tileSharedMemSize = ((size_t)n2 * tileV + tileV) * sizeof(float);
        if (n2 > 0 && n3 > 0 && tileSharedMemSize <= 48 * 1024) {
            dim3 tileGrid(batch, n1, (n3 + tileV - 1) / tileV);
            int tileThreads = 256;
            Q4RecurrentGatedDeltaRuleBatchPointerHalfTileKernel<tileV><<<tileGrid, tileThreads, tileSharedMemSize>>>(
                (half**)cudaStatePointers, (half*)g.cudaData, (half*)k.cudaData, (half*)v.cudaData,
                (half*)b.cudaData, (half*)q.cudaData, (half*)core_attn_out.cudaData,
                batch, n1, n2, n3, group, qScale
            );
        } else {
            Q4RecurrentGatedDeltaRuleBatchPointerKernel<half><<<gridDim, threadsPerBlock, sharedMemSize>>>(
                (half**)cudaStatePointers, (half*)g.cudaData, (half*)k.cudaData, (half*)v.cudaData,
                (half*)b.cudaData, (half*)q.cudaData, (half*)core_attn_out.cudaData,
                batch, n1, n2, n3, group, qScale
            );
        }
    } else if (q.dataType == q4core::DataType::BFLOAT16) {
        Q4RecurrentGatedDeltaRuleBatchPointerKernel<__nv_bfloat16><<<gridDim, threadsPerBlock, sharedMemSize>>>(
            (__nv_bfloat16**)cudaStatePointers, (__nv_bfloat16*)g.cudaData, (__nv_bfloat16*)k.cudaData,
            (__nv_bfloat16*)v.cudaData, (__nv_bfloat16*)b.cudaData, (__nv_bfloat16*)q.cudaData,
            (__nv_bfloat16*)core_attn_out.cudaData, batch, n1, n2, n3, group, qScale);
    } else {
        return false;
    }

    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleBatchDevicePointers.", cudaGetLastError());
    return true;
}

void Q4RecurrentGatedDeltaRuleBatch(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &g, q4core::Data &b, std::vector<q4core::Data*> &last_recurrent_states, q4core::Data &core_attn_out, float qScale) {
    int batch = (int)last_recurrent_states.size();
    std::vector<void*> pointers(batch);
    for (int i = 0; i < batch; i++) {
        pointers[i] = last_recurrent_states[i]->cudaData;
    }
    void **cudaPointers = Q4CudaStagePointers(pointers);

    Q4RecurrentGatedDeltaRuleBatchDevicePointers(
        q, k, v, g, b, *last_recurrent_states[0], cudaPointers, batch, core_attn_out, qScale);
}

__global__ void Q4RecurrentGatedDeltaRuleBatchFromConvBaHalfKernel(
    half **last_recurrent_states,
    const half *convOutput,
    const half *ba,
    const float *normWeight,
    const float *aLog,
    const float *dtBias,
    half *core_attn_out,
    int batch, int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    half *statePool, const int *slotIds, int stateStride) {
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    if (batch_idx >= batch || head_idx >= numVHeads) return;

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int numWarps = (blockDim.x + 31) / 32;
    int group = numVHeads / numKHeads;
    int qHead = head_idx / group;
    int qkvDim = 2 * numKHeads * headKDim + numVHeads * headVDim;
    int convBase = batch_idx * qkvDim;
    int qOffset = convBase + qHead * headKDim;
    int kOffset = convBase + numKHeads * headKDim + qHead * headKDim;
    int vOffset = convBase + 2 * numKHeads * headKDim + head_idx * headVDim;

    extern __shared__ float shared_mem[];
    float *kv_mem = shared_mem;
    float *delta = kv_mem + headVDim;
    float *warpQ = delta + headVDim;
    float *warpK = warpQ + numWarps;
    float *scales = warpK + numWarps;

    float qSum2 = 0.0f;
    float kSum2 = 0.0f;
    for (int j = tid; j < headKDim; j += blockDim.x) {
        float qx = __half2float(convOutput[qOffset + j]);
        float kx = __half2float(convOutput[kOffset + j]);
        qSum2 += qx * qx;
        kSum2 += kx * kx;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        qSum2 += __shfl_down_sync(0xffffffff, qSum2, offset);
        kSum2 += __shfl_down_sync(0xffffffff, kSum2, offset);
    }
    if (lane_id == 0) {
        warpQ[warp_id] = qSum2;
        warpK[warp_id] = kSum2;
    }
    __syncthreads();
    if (warp_id == 0) {
        float qVal = lane_id < numWarps ? warpQ[lane_id] : 0.0f;
        float kVal = lane_id < numWarps ? warpK[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            qVal += __shfl_down_sync(0xffffffff, qVal, offset);
            kVal += __shfl_down_sync(0xffffffff, kVal, offset);
        }
        if (lane_id == 0) {
            scales[0] = rsqrtf(qVal / headKDim + eps);
            scales[1] = rsqrtf(kVal / headKDim + eps);
        }
    }
    __syncthreads();
    float qNormScale = scales[0];
    float kNormScale = scales[1];

    const half *baRow = ba + batch_idx * 2 * numVHeads;
    float bRaw = __half2float(baRow[head_idx]);
#ifdef CUDA_NO_TENSOR_CORE
    float bVal = 1.0f / (1.0f + expf(-bRaw));
#else
    half bHalfRaw = baRow[head_idx];
    float bVal = __half2float(__hdiv(__float2half(1.0f), __hadd(__float2half(1.0f), hexp(-bHalfRaw))));
#endif
    float aRaw = __half2float(baRow[numVHeads + head_idx]);
    float gStored = __half2float(__float2half_rn(-exp((double)aLog[head_idx]) * Q4Softplus(aRaw + dtBias[head_idx])));
    float gVal = expf(gStored);

    half *last_recurrent_state = statePool != nullptr ?
        (slotIds == nullptr ? statePool : statePool + (size_t)slotIds[batch_idx] * stateStride) :
        last_recurrent_states[batch_idx];
    int stateHeadBase = head_idx * headKDim * headVDim;

    for (int idx = tid; idx < headKDim * headVDim; idx += blockDim.x) {
        int state_idx = stateHeadBase + idx;
        last_recurrent_state[state_idx] = __float2half_rn(__half2float(last_recurrent_state[state_idx]) * gVal);
    }
    __syncthreads();

    if (tid < headVDim) {
        float sum = 0.0f;
        for (int j = 0; j < headKDim; j++) {
            float kRaw = __half2float(convOutput[kOffset + j]);
            float kNorm = __half2float(__float2half_rn(kRaw * kNormScale * normWeight[j]));
            int state_idx = stateHeadBase + j * headVDim + tid;
            sum += __half2float(last_recurrent_state[state_idx]) * kNorm;
        }
        kv_mem[tid] = sum;
    }
    __syncthreads();

    if (tid < headVDim) {
        float vVal = __half2float(convOutput[vOffset + tid]);
        delta[tid] = (vVal - kv_mem[tid]) * bVal;
    }
    __syncthreads();

    for (int idx = tid; idx < headKDim * headVDim; idx += blockDim.x) {
        int j = idx / headVDim;
        int k = idx % headVDim;
        float kRaw = __half2float(convOutput[kOffset + j]);
        float kNorm = __half2float(__float2half_rn(kRaw * kNormScale * normWeight[j]));
        int state_idx = stateHeadBase + idx;
        float updated = __half2float(last_recurrent_state[state_idx]) + kNorm * delta[k];
        last_recurrent_state[state_idx] = __float2half_rn(updated);
    }
    __syncthreads();

    if (tid < headVDim) {
        float sum = 0.0f;
        half qScaleHalf = __float2half_rn(qScale);
        for (int j = 0; j < headKDim; j++) {
            float qRaw = __half2float(convOutput[qOffset + j]);
            half qNormHalf = __float2half_rn(qRaw * qNormScale * normWeight[j]);
            float qVal;
            if (qScale != 1.0f) {
#ifdef CUDA_NO_TENSOR_CORE
                qVal = __half2float(__float2half(__half2float(qNormHalf) * __half2float(qScaleHalf)));
#else
                qVal = __half2float(__hmul(qNormHalf, qScaleHalf));
#endif
            } else {
                qVal = __half2float(qNormHalf);
            }
            int state_idx = stateHeadBase + j * headVDim + tid;
            sum += __half2float(last_recurrent_state[state_idx]) * qVal;
        }
        core_attn_out[(batch_idx * numVHeads + head_idx) * headVDim + tid] = __float2half_rn(sum);
    }
}

template <int TILE_V, bool EXACT_NORM_128>
__global__ void Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedHalfWarpKernel(
    half **last_recurrent_states,
    const half *convOutput,
    const half *ba,
    const float *normWeight,
    const float *aLog,
    const float *dtBias,
    half *core_attn_out,
    int batch, int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    half *statePool, const int *slotIds, int stateStride) {
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int v_base = blockIdx.z * TILE_V;
    if (batch_idx >= batch || head_idx >= numVHeads || v_base >= headVDim) {
        return;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int group = numVHeads / numKHeads;
    int qHead = head_idx / group;
    int qkvDim = 2 * numKHeads * headKDim + numVHeads * headVDim;
    int convBase = batch_idx * qkvDim;
    int qOffset = convBase + qHead * headKDim;
    int kOffset = convBase + numKHeads * headKDim + qHead * headKDim;
    int vOffset = convBase + 2 * numKHeads * headKDim + head_idx * headVDim;
    int outBase = (batch_idx * numVHeads + head_idx) * headVDim;

    extern __shared__ char shared_buf[];
    float *q_norm = reinterpret_cast<float*>(shared_buf);
    float *k_norm = q_norm + headKDim;
    float *warp_q = k_norm + headKDim;
    float *warp_k = warp_q + 2;
    float *scales = warp_k + 2;
    float *ba_values = scales + 2;

    if constexpr (EXACT_NORM_128) {
        // The legacy path reduces half2[0..31] and half2[32..63] in two
        // independent warps, then adds the two warp sums.  One warp can keep
        // those two reduction trees separate, preserve the exact final add,
        // reuse the q/k loads, and eliminate two block-wide barriers.
        if (warp_id == 0) {
            const half2 *q_h2 = reinterpret_cast<const half2*>(convOutput + qOffset);
            const half2 *k_h2 = reinterpret_cast<const half2*>(convOutput + kOffset);
            float2 q0 = __half22float2(q_h2[lane_id]);
            float2 q1 = __half22float2(q_h2[lane_id + 32]);
            float2 k0 = __half22float2(k_h2[lane_id]);
            float2 k1 = __half22float2(k_h2[lane_id + 32]);
            float qSum0 = q0.x * q0.x + q0.y * q0.y;
            float qSum1 = q1.x * q1.x + q1.y * q1.y;
            float kSum0 = k0.x * k0.x + k0.y * k0.y;
            float kSum1 = k1.x * k1.x + k1.y * k1.y;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                qSum0 += __shfl_down_sync(0xffffffffu, qSum0, offset);
                qSum1 += __shfl_down_sync(0xffffffffu, qSum1, offset);
                kSum0 += __shfl_down_sync(0xffffffffu, kSum0, offset);
                kSum1 += __shfl_down_sync(0xffffffffu, kSum1, offset);
            }
            float qNormScale = 0.0f;
            float kNormScale = 0.0f;
            if (lane_id == 0) {
                qNormScale = rsqrtf((qSum0 + qSum1) / 128.0f + eps);
                kNormScale = rsqrtf((kSum0 + kSum1) / 128.0f + eps);
            }
            qNormScale = __shfl_sync(0xffffffffu, qNormScale, 0);
            kNormScale = __shfl_sync(0xffffffffu, kNormScale, 0);

            int index0 = lane_id * 2;
            int index1 = (lane_id + 32) * 2;
            float w00 = __ldg(normWeight + index0);
            float w01 = __ldg(normWeight + index0 + 1);
            float w10 = __ldg(normWeight + index1);
            float w11 = __ldg(normWeight + index1 + 1);
            q_norm[index0] = q0.x * qNormScale * w00;
            q_norm[index0 + 1] = q0.y * qNormScale * w01;
            q_norm[index1] = q1.x * qNormScale * w10;
            q_norm[index1 + 1] = q1.y * qNormScale * w11;
            k_norm[index0] = k0.x * kNormScale * w00;
            k_norm[index0 + 1] = k0.y * kNormScale * w01;
            k_norm[index1] = k1.x * kNormScale * w10;
            k_norm[index1 + 1] = k1.y * kNormScale * w11;
        }
        if (tid == 32) {
            const half *baRow = ba + (size_t)batch_idx * (numVHeads * 2);
            float bRaw = __half2float(baRow[head_idx]);
            float aRaw = __half2float(baRow[numVHeads + head_idx]);
            float gRaw = -__expf(aLog[head_idx]) * softplus_fast(aRaw + dtBias[head_idx]);
            ba_values[0] = 1.0f / (1.0f + __expf(-bRaw));
            ba_values[1] = __expf(gRaw);
        }
        __syncthreads();
    } else {
        if (tid < 64) {
            int norm_warp = tid >> 5;
            const half2 *q_h2 = reinterpret_cast<const half2*>(convOutput + qOffset);
            const half2 *k_h2 = reinterpret_cast<const half2*>(convOutput + kOffset);
            half2 qh = q_h2[tid];
            half2 kh = k_h2[tid];
            float2 qf = __half22float2(qh);
            float2 kf = __half22float2(kh);
            float q_sum2 = qf.x * qf.x + qf.y * qf.y;
            float k_sum2 = kf.x * kf.x + kf.y * kf.y;
            for (int offset = 16; offset > 0; offset >>= 1) {
                q_sum2 += __shfl_down_sync(0xffffffff, q_sum2, offset);
                k_sum2 += __shfl_down_sync(0xffffffff, k_sum2, offset);
            }
            if (lane_id == 0) {
                warp_q[norm_warp] = q_sum2;
                warp_k[norm_warp] = k_sum2;
            }
        }
        __syncthreads();

        if (tid < 32) {
            float q_val = tid < 2 ? warp_q[tid] : 0.0f;
            float k_val = tid < 2 ? warp_k[tid] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                q_val += __shfl_down_sync(0xffffffff, q_val, offset);
                k_val += __shfl_down_sync(0xffffffff, k_val, offset);
            }
            if (tid == 0) {
                scales[0] = rsqrtf(q_val / headKDim + eps);
                scales[1] = rsqrtf(k_val / headKDim + eps);
            }
        }
        __syncthreads();

        if (tid < 64) {
            const half2 *q_h2 = reinterpret_cast<const half2*>(convOutput + qOffset);
            const half2 *k_h2 = reinterpret_cast<const half2*>(convOutput + kOffset);
            half2 qh = q_h2[tid];
            half2 kh = k_h2[tid];
            float2 qf = __half22float2(qh);
            float2 kf = __half22float2(kh);
            float w0 = __ldg(&normWeight[tid * 2]);
            float w1 = __ldg(&normWeight[tid * 2 + 1]);
            q_norm[tid * 2] = qf.x * scales[0] * w0;
            q_norm[tid * 2 + 1] = qf.y * scales[0] * w1;
            k_norm[tid * 2] = kf.x * scales[1] * w0;
            k_norm[tid * 2 + 1] = kf.y * scales[1] * w1;
        }

        if (tid == 0) {
            const half *baRow = ba + (size_t)batch_idx * (numVHeads * 2);
            float bRaw = __half2float(baRow[head_idx]);
            float aRaw = __half2float(baRow[numVHeads + head_idx]);
            float gRaw = -__expf(aLog[head_idx]) * softplus_fast(aRaw + dtBias[head_idx]);
            ba_values[0] = 1.0f / (1.0f + __expf(-bRaw));
            ba_values[1] = __expf(gRaw);
        }
        __syncthreads();
    }

    constexpr int warpsPerBlock = 8;
    static_assert(TILE_V % warpsPerBlock == 0,
                  "recurrent V tile must divide evenly across eight warps");
    constexpr int rowsPerWarp = TILE_V / warpsPerBlock;
    int first_v_col = v_base + warp_id * rowsPerWarp;
    if (warp_id >= warpsPerBlock || first_v_col >= headVDim) {
        return;
    }

    half *last_recurrent_state = statePool != nullptr ?
        (slotIds == nullptr ? statePool : statePool + (size_t)slotIds[batch_idx] * stateStride) :
        last_recurrent_states[batch_idx];
    int stateHeadBase = head_idx * headKDim * headVDim;
    float gVal = ba_values[1];

    // headKDim is fixed to 128 for this specialization. For large batches a
    // warp processes four adjacent V rows. This matches vLLM's 32-row packed
    // decode tile and amortizes Q/K normalization and block scheduling four
    // ways, while completing one row at a time keeps register pressure close
    // to the original 8-row kernel.
#pragma unroll
    for (int row = 0; row < rowsPerWarp; row++) {
        int v_col = first_v_col + row;
        if (v_col >= headVDim) {
            continue;
        }
        half *state_row = last_recurrent_state + stateHeadBase +
                          (size_t)v_col * headKDim;
        float decayedState[4];
        float sumK = 0.0f;
#pragma unroll
        for (int item = 0; item < 4; item++) {
            int j = lane_id + item * 32;
            decayedState[item] = __half2float(state_row[j]) * gVal;
            sumK += decayedState[item] * k_norm[j];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sumK += __shfl_down_sync(0xffffffff, sumK, offset);
        }
        float delta = (__half2float(convOutput[vOffset + v_col]) -
                       __shfl_sync(0xffffffff, sumK, 0)) * ba_values[0];

        float sumQ = 0.0f;
#pragma unroll
        for (int item = 0; item < 4; item++) {
            int j = lane_id + item * 32;
            float updated = decayedState[item] + k_norm[j] * delta;
            state_row[j] = __float2half_rn(updated);
            sumQ += updated * (q_norm[j] * qScale);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sumQ += __shfl_down_sync(0xffffffff, sumQ, offset);
        }
        if (lane_id == 0) {
            core_attn_out[outBase + v_col] = __float2half_rn(sumQ);
        }
    }
}

static bool LaunchQ4RecurrentGatedDeltaRuleBatchFromConvBaTransposedHalfWarp(
    half **lastRecurrentStates, const half *convOutput, const half *ba,
    const float *normWeight, const float *aLog, const float *dtBias,
    half *coreAttnOut,
    int batch, int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    half *statePool, const int *slotIds, int stateStride,
    int tileV, bool exactNorm128) {
    if (headKDim != 128 || tileV != 8) {
        return false;
    }
    constexpr int threads = 8 * 32;
    bool useTile32 = batch >= 8 &&
        !Q4CudaEnvFlagEnabled(
            "FASTQ4_QWEN35_DISABLE_RECURRENT_TILE32");
    size_t sharedBytes = (2 * (size_t)headKDim + 8) * sizeof(float);

#define FASTQ4_LAUNCH_RECURRENT_FROM_CONV_BA(TILE, EXACT) \
    Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedHalfWarpKernel<TILE, EXACT> \
        <<<grid, threads, sharedBytes>>>( \
            lastRecurrentStates, convOutput, ba, normWeight, aLog, dtBias, \
            coreAttnOut, batch, numKHeads, numVHeads, headKDim, headVDim, \
            eps, qScale, statePool, slotIds, stateStride)

    if (useTile32) {
        dim3 grid(batch, numVHeads, (headVDim + 31) / 32);
        FASTQ4_LAUNCH_RECURRENT_FROM_CONV_BA(32, false);
    } else if (exactNorm128) {
        dim3 grid(batch, numVHeads, (headVDim + 7) / 8);
        FASTQ4_LAUNCH_RECURRENT_FROM_CONV_BA(8, true);
    } else {
        dim3 grid(batch, numVHeads, (headVDim + 7) / 8);
        FASTQ4_LAUNCH_RECURRENT_FROM_CONV_BA(8, false);
    }
#undef FASTQ4_LAUNCH_RECURRENT_FROM_CONV_BA
    return true;
}

// Keep the same two-warp reduction order as the fused sequence kernel.
// Prepared values stay FP32; state rounding still occurs after every token.
static __device__ __forceinline__ void Q4GdnPrepareRow128(
    const half *conv, const half *ba, const float *norm,
    const float *aLog, const float *dtBias, float *qk, float *coeff,
    int seqLen, int numKHeads, int numVHeads, int headVDim, float eps, bool packVerifyQk,
    int head, int token, int batch) {
    const int tid = threadIdx.x, lane = tid & 31;
    constexpr int headKDim = 128;
    const int channels = 2 * numKHeads * headKDim + numVHeads * headVDim;
    const half *row = conv + ((size_t)batch * seqLen + token) * channels;
    const float2 q = __half22float2(
        reinterpret_cast<const half2*>(row + head * headKDim)[tid]);
    const float2 k = __half22float2(
        reinterpret_cast<const half2*>(row + (numKHeads + head) * headKDim)[tid]);
    float qSum = q.x * q.x + q.y * q.y;
    float kSum = k.x * k.x + k.y * k.y;
    for (int offset = 16; offset > 0; offset >>= 1) {
        qSum += __shfl_down_sync(0xffffffff, qSum, offset);
        kSum += __shfl_down_sync(0xffffffff, kSum, offset);
    }
    __shared__ float sums[4];
    if (lane == 0) {
        sums[tid >> 5] = qSum;
        sums[2 + (tid >> 5)] = kSum;
    }
    __syncthreads();
    const float qScale = rsqrtf((sums[0] + sums[1]) / headKDim + eps);
    const float kScale = rsqrtf((sums[2] + sums[3]) / headKDim + eps);
    const float w0 = __ldg(norm + tid * 2), w1 = __ldg(norm + tid * 2 + 1);
    float *dst = qk +
        (((size_t)batch * seqLen + token) * numKHeads + head) * 2 * headKDim;
    const int i = packVerifyQk ? q4core::cuda_gdn::VerifyQkIndex(2 * tid) : 2 * tid;
    const int j = packVerifyQk ? q4core::cuda_gdn::VerifyQkIndex(2 * tid + 1) : 2 * tid + 1;
    dst[i] = q.x * qScale * w0;
    dst[j] = q.y * qScale * w1;
    dst[headKDim + i] = k.x * kScale * w0;
    dst[headKDim + j] = k.y * kScale * w1;
    const int group = numVHeads / numKHeads;
    for (int index = tid; index < group; index += 64) {
        const int valueHead = head * group + index;
        const half *input = ba + ((size_t)batch * seqLen + token) * numVHeads * 2;
        const float bRaw = __half2float(input[valueHead]);
        const float aRaw = __half2float(input[numVHeads + valueHead]);
        const float gRaw = -__expf(aLog[valueHead]) *
            softplus_fast(aRaw + dtBias[valueHead]);
        float *output = coeff +
            (((size_t)batch * seqLen + token) * numVHeads + valueHead) * 2;
        output[0] = 1.0f / (1.0f + __expf(-bRaw));
        output[1] = __expf(gRaw);
    }
}

__global__ void Q4GdnSequencePrepare128Kernel(
    const half *conv, const half *ba, const float *norm,
    const float *aLog, const float *dtBias, float *qk, float *coeff,
    int seqLen, int numKHeads, int numVHeads, int headVDim, float eps, bool packVerifyQk) {
    Q4GdnPrepareRow128(conv, ba, norm, aLog, dtBias, qk, coeff, seqLen, numKHeads, numVHeads,
                            headVDim, eps, packVerifyQk, blockIdx.x, blockIdx.y, blockIdx.z);
}

static float *Q4GdnSequencePrepareScratch(int device, size_t count) {
    struct Scratch {
        void *data = nullptr;
        size_t bytes = 0;
        int device = -1;
        ~Scratch() {
            if (data == nullptr) return;
            int previous = 0;
            cudaGetDevice(&previous);
            cudaSetDevice(device);
            Q4CudaFree(data);
            cudaSetDevice(previous);
        }
    };
    // Each worker launches on its own per-thread default stream. Reusing this
    // workspace between layers is safe there; graph scopes retain the old path.
    static thread_local std::map<int, Scratch> scratches;
    Scratch &scratch = scratches[device];
    const size_t bytes = count * sizeof(float);
    if (scratch.bytes < bytes) {
        if (scratch.data != nullptr) {
            Q4CudaSyncCurrentThreadStream();
            Q4CudaFree(scratch.data);
        }
        scratch.data = Q4CudaMalloc(bytes);
        scratch.bytes = scratch.data == nullptr ? 0 : bytes;
        scratch.device = device;
    }
    return (float*)scratch.data;
}

static __device__ __forceinline__ float2 GdnLoadPair(const half *p) {
    return __half22float2(*reinterpret_cast<const half2 *>(p));
}
static __device__ __forceinline__ float2 GdnLoadPair(const __nv_bfloat16 *p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(p));
}

template <int TILE_V, bool RESTORE = false, bool PREPARED = false, typename T = half>
__device__ __forceinline__ void Q4GdnWarpSequence(
    const T *convOutput,
    const T *ba,
    const float *normWeight,
    const float *aLog,
    const float *dtBias,
    T *last_recurrent_state, T **statePointers,
    T *core_attn_out,
    int baStride, int seqLen, int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    T *snap0, T *snap1, T *snap2, T *snap3, T *snap4,
    T *snap5, T *snap6,
    T **snapshotPointers, int numSnaps,
    int batchIndex, int valueTile, int restoreLen, const T *initialState,
    const float *preparedQk = nullptr, const float *preparedBa = nullptr,
    T **outputStates = nullptr, T *singleOutputState = nullptr) {
    int head_idx = blockIdx.x;
    int v_base = valueTile * TILE_V;
    if (head_idx >= numVHeads || v_base >= headVDim) {
        return;
    }

    if (RESTORE && restoreLen == seqLen) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int group = numVHeads / numKHeads;
    int qHead = head_idx / group;
    int qkvDim = 2 * numKHeads * headKDim + numVHeads * headVDim;
    int v_col = v_base + warp_id;
    bool activeV = warp_id < TILE_V && v_col < headVDim;

    extern __shared__ char shared_buf[];
    float *q_norm = reinterpret_cast<float*>(shared_buf);
    float *k_norm = q_norm + seqLen * headKDim;
    float *warp_q = k_norm + seqLen * headKDim;
    float *warp_k = warp_q + seqLen * 2;
    float *scales = warp_k + seqLen * 2;
    float *ba_values = scales + seqLen * 2;

    if (statePointers != nullptr) {
        last_recurrent_state = statePointers[batchIndex];
    }
    int stateHeadBase = head_idx * headKDim * headVDim;
    T *state_row = activeV ?
        last_recurrent_state + stateHeadBase + (size_t)v_col * headKDim :
        last_recurrent_state;

    const T *initialRow = RESTORE ?
        initialState + stateHeadBase + (size_t)v_col * headKDim : state_row;

    // The batched eager path prepares each Q/K head once instead of repeating
    // its normalization and gate activations in every V-state tile. The
    // existing path remains available for single requests, restore and graphs.
    const float *qValues = q_norm;
    const float *kValues = k_norm;
    const float *gateValues = ba_values;
    const int qTokenStride = PREPARED ? numKHeads * 2 * headKDim : headKDim;
    const int gateTokenStride = PREPARED ? numVHeads * 2 : 2;
    if constexpr (PREPARED) {
        qValues = preparedQk +
            ((size_t)batchIndex * seqLen * numKHeads + qHead) * 2 * headKDim;
        kValues = qValues + headKDim;
        gateValues = preparedBa +
            ((size_t)batchIndex * seqLen * numVHeads + head_idx) * 2;
    } else {
        // Normalize the short sequence together. Once these shared values are
        // ready, each warp owns its state row and needs no block-wide barriers
        // between recurrent steps.
        for (int token = tid / 64; token < restoreLen; token += blockDim.x / 64) {
            int convBase = (batchIndex * seqLen + token) * qkvDim;
            int qOffset = convBase + qHead * headKDim;
            int kOffset = convBase + numKHeads * headKDim + qHead * headKDim;
            int normTid = tid % 64;
            float2 qf = GdnLoadPair(convOutput + qOffset + 2 * normTid);
            float2 kf = GdnLoadPair(convOutput + kOffset + 2 * normTid);
            float q_sum2 = qf.x * qf.x + qf.y * qf.y;
            float k_sum2 = kf.x * kf.x + kf.y * kf.y;
            for (int offset = 16; offset > 0; offset >>= 1) {
                q_sum2 += __shfl_down_sync(0xffffffff, q_sum2, offset);
                k_sum2 += __shfl_down_sync(0xffffffff, k_sum2, offset);
            }
            if (lane_id == 0) {
                int norm_warp = normTid >> 5;
                warp_q[token * 2 + norm_warp] = q_sum2;
                warp_k[token * 2 + norm_warp] = k_sum2;
            }
        }
        __syncthreads();

        for (int token = warp_id; token < restoreLen; token += TILE_V) {
            float q_val = lane_id < 2 ? warp_q[token * 2 + lane_id] : 0.0f;
            float k_val = lane_id < 2 ? warp_k[token * 2 + lane_id] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                q_val += __shfl_down_sync(0xffffffff, q_val, offset);
                k_val += __shfl_down_sync(0xffffffff, k_val, offset);
            }
            if (lane_id == 0) {
                scales[token * 2] = rsqrtf(q_val / headKDim + eps);
                scales[token * 2 + 1] = rsqrtf(k_val / headKDim + eps);
                const T *baRow = ba +
                    (size_t)(batchIndex * seqLen + token) * baStride;
                float bRaw = float(baRow[head_idx]);
                float aRaw = float(baRow[numVHeads + head_idx]);
                float gRaw = -__expf(aLog[head_idx]) * softplus_fast(aRaw + dtBias[head_idx]);
                ba_values[token * 2] = 1.0f / (1.0f + __expf(-bRaw));
                ba_values[token * 2 + 1] = __expf(gRaw);
            }
        }
        __syncthreads();

        for (int index = tid; index < restoreLen * 64; index += blockDim.x) {
            int token = index / 64;
            int normTid = index % 64;
            int convBase = (batchIndex * seqLen + token) * qkvDim;
            int qOffset = convBase + qHead * headKDim;
            int kOffset = convBase + numKHeads * headKDim + qHead * headKDim;
            float2 qf = GdnLoadPair(convOutput + qOffset + 2 * normTid);
            float2 kf = GdnLoadPair(convOutput + kOffset + 2 * normTid);
            float w0 = __ldg(&normWeight[normTid * 2]);
            float w1 = __ldg(&normWeight[normTid * 2 + 1]);
            int normIndex = token * headKDim + normTid * 2;
            q_norm[normIndex] = qf.x * scales[token * 2] * w0;
            q_norm[normIndex + 1] = qf.y * scales[token * 2] * w1;
            k_norm[normIndex] = kf.x * scales[token * 2 + 1] * w0;
            k_norm[normIndex + 1] = kf.y * scales[token * 2 + 1] * w1;
        }
        __syncthreads();
    }

    if (activeV) {
        // The entry points require headKDim == 128. Preserve the reference
        // T rounding after every token, including when no snapshot is kept.
        T stateValues[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            stateValues[j] = initialRow[lane_id + j * 32];
        }
        for (int token = 0; token < restoreLen; token++) {
            int convBase = (batchIndex * seqLen + token) * qkvDim;
            int vOffset = convBase + 2 * numKHeads * headKDim + head_idx * headVDim;
            int outBase = ((batchIndex * seqLen + token) * numVHeads + head_idx) * headVDim;
            const float *qToken = qValues + token * qTokenStride;
            const float *kToken = kValues + token * qTokenStride;
            float gVal = gateValues[token * gateTokenStride + 1];
            float q[4], k[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                q[j] = qToken[lane_id + j * 32]; k[j] = kToken[lane_id + j * 32];
            }
            float sumQ = q4core::cuda_gdn::Step128<T, true>(stateValues, q, k,
                float(convOutput[vOffset + v_col]), gateValues[token * gateTokenStride], gVal, qScale);
            T *snapBase = nullptr;
            if (token < numSnaps && snapshotPointers != nullptr) {
                snapBase = snapshotPointers[batchIndex * numSnaps + token];
            } else if (token < numSnaps) {
                switch (token) {
                    case 0: snapBase = snap0; break;
                    case 1: snapBase = snap1; break;
                    case 2: snapBase = snap2; break;
                    case 3: snapBase = snap3; break;
                    case 4: snapBase = snap4; break;
                    case 5: snapBase = snap5; break;
                    case 6: snapBase = snap6; break;
                    default: break;
                }
            }
            T *snap_row = snapBase != nullptr ?
                snapBase + stateHeadBase + (size_t)v_col * headKDim : nullptr;
            if (snap_row != nullptr) {
#pragma unroll
                for (int j = 0; j < 4; ++j) snap_row[lane_id + j * 32] = stateValues[j];
            }
            if (!RESTORE && lane_id == 0) {
                core_attn_out[outBase + v_col] = T(sumQ);
            }
        }
        // Verification can keep its original state intact and write the final
        // state to a second owned buffer. No preliminary matrix copy is needed.
        T *finalState = outputStates != nullptr ? outputStates[batchIndex] : singleOutputState;
        T *finalRow = finalState != nullptr ?
            finalState + stateHeadBase + (size_t)v_col * headKDim : state_row;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            finalRow[lane_id + j * 32] = stateValues[j];
        }
    }
}

template <int TILE_V, bool RESTORE = false, bool PREPARED = false>
__global__ void Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedHalfWarpKernel(
    const half *convOutput,
    const half *ba,
    const float *normWeight,
    const float *aLog,
    const float *dtBias,
    half *last_recurrent_state, half **statePointers,
    half *core_attn_out,
    int baStride, int seqLen, int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    half *snap0, half *snap1, half *snap2, half *snap3, half *snap4,
    half *snap5, half *snap6,
    half **snapshotPointers, int numSnaps,
    void **prefixLengths = nullptr, half **initialStates = nullptr,
    const float *preparedQk = nullptr, const float *preparedBa = nullptr,
    half **outputStates = nullptr, half *singleOutputState = nullptr) {
    int b = blockIdx.z;
    Q4GdnWarpSequence<TILE_V, RESTORE, PREPARED, half>(convOutput, ba, normWeight, aLog, dtBias,
        last_recurrent_state, statePointers, core_attn_out, baStride, seqLen, numKHeads, numVHeads,
        headKDim, headVDim, eps, qScale, snap0, snap1, snap2, snap3, snap4, snap5, snap6,
        snapshotPointers, numSnaps, b, blockIdx.y, RESTORE ? (int)(size_t)prefixLengths[b] : seqLen,
        RESTORE ? initialStates[b] : nullptr, preparedQk, preparedBa, outputStates, singleOutputState);
}

// BF16 verify and rejection recovery use the same recurrence and per-token rounding.
template<bool restore>
static __global__ void GdnBf16Sequence(const __nv_bfloat16 *conv, const __nv_bfloat16 *ba,
        const float *norm, const float *aLog, const float *bias, __nv_bfloat16 *singleState,
        void **states, __nv_bfloat16 *output, int steps, int keyHeads, int valueHeads, int valueDim,
        float eps, float qScale, void **snapshots, int numSnapshots, void **lengths,
        void **initial, void **destinations, __nv_bfloat16 *singleDestination) {
    using T = __nv_bfloat16;
    const int b = blockIdx.z;
    Q4GdnWarpSequence<16, restore, false, T>(conv, ba, norm, aLog, bias,
        singleState, (T**)states, output, 2 * valueHeads, steps, keyHeads, valueHeads, 128, valueDim,
        eps, qScale, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        (T**)snapshots, numSnapshots, b, blockIdx.y, restore ? int(uintptr_t(lengths[b])) : steps,
        restore ? (const T*)initial[b] : nullptr, nullptr, nullptr, (T**)destinations, singleDestination);
}

static __device__ __forceinline__ void RestoreConvElement(half *dest, const half *initial,
        const half *input, int inputStride, int accepted, int index) {
    int channel = index / 4, token = accepted + index % 4 - 4;
    dest[index] = token < 0 ? initial[channel * 4 + token + 4] : input[size_t(token) * inputStride + channel];
}

__global__ void Q4DFlashRestoreConvPrefixesKernel(
    void **pointers, const half *input, int batch, int seqLen,
    int channels, int inputStride) {
    int b = blockIdx.y, accepted = (int)(size_t)pointers[4 * batch + b];
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (accepted != seqLen && index < channels * 4)
        RestoreConvElement((half*)pointers[2 * batch + b], (const half*)pointers[3 * batch + b],
                           input + size_t(b) * seqLen * inputStride, inputStride, accepted, index);
}

static __global__ void RestoreGdnGroup(Q4DFlashRestoreGroup group) {
    const auto &r = group.rows[blockIdx.z];
    // The first grid row restores the independent four-token convolution history.
    if (blockIdx.y == 0) {
        int elements = 4 * (2 * r.keyHeads * 128 + r.valueHeads * r.headVDim);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x)
            RestoreConvElement((half*)r.key, (const half*)r.initialKey, (const half*)r.input, r.inputStride, r.accepted, i);
        return;
    }
    Q4GdnWarpSequence<16, true, false, half>((const half*)r.conv, (const half*)r.ba, r.norm, r.aLog, r.dtBias,
        (half*)r.value, nullptr, nullptr, 2 * r.valueHeads, r.seqLen, r.keyHeads, r.valueHeads, 128,
        r.headVDim, r.eps, 0.f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        0, blockIdx.y - 1, r.accepted, (const half*)r.initialValue);
}

// Each descriptor points at one rejected request in one layer. A single
// prepare launch also restores the independent four-token convolution state.
static __global__ void PrepareRestoreGdnGroup(Q4DFlashRestoreGroup group, float *scratch,
                                              size_t stride, size_t qkSize) {
    const auto &r = group.rows[blockIdx.y];
    const int prepareTiles = r.seqLen * r.keyHeads;
    if (blockIdx.x < prepareTiles) {
        const int token = blockIdx.x / r.keyHeads;
        if (token >= r.accepted) return;
        float *row = scratch + blockIdx.y * stride;
        Q4GdnPrepareRow128((const half*)r.conv, (const half*)r.ba, r.norm, r.aLog, r.dtBias,
                               row, row + qkSize, r.seqLen, r.keyHeads, r.valueHeads, 128, r.eps,
                               true, blockIdx.x % r.keyHeads, token, 0);
        return;
    }
    // One lane owns a channel's four history entries. Adjacent lanes read
    // adjacent channels of each accepted input token, then store one vector.
    const int ch = (blockIdx.x - prepareTiles) * blockDim.x + threadIdx.x;
    if (ch >= (2 * r.keyHeads + r.valueHeads) * 128) return;
    const auto *input = static_cast<const half *>(r.input);
    const auto *initial = static_cast<const half *>(r.initialKey) + 4 * ch;
    auto *dest = static_cast<half *>(r.key) + 4 * ch;
    if (uintptr_t(dest) & (alignof(ushort4) - 1)) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            RestoreConvElement(static_cast<half *>(r.key), static_cast<const half *>(r.initialKey),
                               input, r.inputStride, r.accepted, 4 * ch + j);
        return;
    }
    ushort4 history;
    auto *bits = reinterpret_cast<unsigned short *>(&history);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = r.accepted + j - 4;
        bits[j] = __half_as_ushort(t < 0 ? initial[t + 4] : input[size_t(t) * r.inputStride + ch]);
    }
    *reinterpret_cast<ushort4 *>(dest) = history;
}

static __global__ void RestorePreparedGdnGroup(Q4DFlashRestoreGroup group, const float *scratch,
                                              size_t stride, size_t qkSize) {
    const auto &r = group.rows[blockIdx.z];
    const float *row = scratch + blockIdx.z * stride;
    q4core::cuda_gdn::VerifyRecurrentTile128<true>((const half*)r.conv, row, (const float2*)(row + qkSize),
        (const half*)r.initialValue, (half*)r.value, nullptr, 0, r.accepted, r.seqLen,
        r.keyHeads, r.valueHeads, 0.f);
}

void Q4CudaFlushDFlashRestore(Q4DFlashRestoreGroup &group) {
    if (!group.count) return;
    static_assert(sizeof(group) < 4096, "restore descriptors must fit the CUDA kernel parameter space");
    int heads = 0, tiles = 0, steps = 0;
    const auto &first = group.rows[0];
    bool uniform = first.headVDim == 128;
    for (int i = 0; i < group.count; ++i) {
        const auto &r = group.rows[i];
        uniform = uniform && r.headVDim == 128 && r.keyHeads == first.keyHeads &&
                  r.valueHeads == first.valueHeads && r.seqLen == first.seqLen;
        heads = std::max(heads, r.valueHeads);
        tiles = std::max(tiles, (r.headVDim + 15) / 16);
        steps = std::max(steps, r.seqLen);
    }
    if (uniform) {
        using namespace q4core::cuda_gdn;
        const size_t qkSize = size_t(steps) * first.keyHeads * 2 * VerifyKeyWidth;
        const size_t stride = qkSize + size_t(steps) * heads * 2;
        if (auto *scratch = Q4GdnSequencePrepareScratch(Q4CudaGetDevice(), group.capacity * stride)) {
            const int channels = (2 * first.keyHeads + heads) * 128;
            const int tiles = first.keyHeads * steps + (channels + 63) / 64;
            PrepareRestoreGdnGroup<<<dim3(tiles, group.count), 64>>>(group, scratch, stride, qkSize);
            RestorePreparedGdnGroup<<<dim3(128 / VerifyTileRows, heads, group.count), VerifyThreads>>>(
                group, scratch, stride, qkSize);
            checkCudaErrors("Error restoring grouped DFlash state tiles.", cudaGetLastError());
            group.count = 0;
            return;
        }
    }
    RestoreGdnGroup<<<dim3(heads, tiles + 1, group.count), 512, steps * (2 * 128 + 8) * sizeof(float)>>>(
        group);
    checkCudaErrors("Error restoring grouped DFlash states.", cudaGetLastError());
    group.count = 0;
}

bool Q4CudaDFlashRestoreLinearPrefixes(
    q4core::Data &input, q4core::Data &conv, q4core::Data &ba,
    q4core::Data &norm, q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &keys,
    const std::vector<q4core::Data*> &values,
    const std::vector<q4core::Data*> &initialKeys,
    const std::vector<q4core::Data*> &initialValues,
    const std::vector<int> &prefixLengths,
    int keyHeads, int valueHeads, int headKDim, int headVDim, float eps) {
    return Q4CudaQueueDFlashRestore(input, conv, ba, norm, aLog, dtBias, keys, values, initialKeys,
        initialValues, prefixLengths, keyHeads, valueHeads, headKDim, headVDim, eps, nullptr, nullptr);
}

bool Q4CudaQueueDFlashRestore(
    q4core::Data &input, q4core::Data &conv, q4core::Data &ba,
    q4core::Data &norm, q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &keys,
    const std::vector<q4core::Data*> &values,
    const std::vector<q4core::Data*> &initialKeys,
    const std::vector<q4core::Data*> &initialValues,
    const std::vector<int> &prefixLengths,
    int keyHeads, int valueHeads, int headKDim, int headVDim, float eps,
    Q4DFlashRestoreBindings *bindings, Q4DFlashRestoreGroup *group) {
    const int batch = (int)keys.size();
    if (batch <= 0 || values.size() != keys.size() ||
        initialKeys.size() != keys.size() || initialValues.size() != keys.size() ||
        prefixLengths.size() != keys.size() || keyHeads <= 0 ||
        valueHeads <= 0 || valueHeads % keyHeads != 0 || headKDim != 128 ||
        headVDim <= 0 || !std::isfinite(eps) || eps < 0 ||
        conv.dims.size() != 3 || conv.dims[0] != batch ||
        input.dims.size() != 3 || ba.dims.size() != 3) return false;
    int seqLen = conv.dims[1];
    int channels = keyHeads * headKDim * 2 + valueHeads * headVDim;
    if (seqLen < 2 || seqLen > FASTQ4_CUDA_MTP_FAST_SEQ_MAX ||
        conv.dims[2] != channels || input.dims[0] != batch ||
        input.dims[1] != seqLen || input.dims[2] < channels ||
        ba.dims != std::vector<int>({batch, seqLen, valueHeads * 2}) ||
        norm.dims != std::vector<int>({headKDim}) ||
        aLog.dims != std::vector<int>({valueHeads}) || dtBias.dims != aLog.dims)
        return false;
    const bool capturing = Q4CudaGraphIsCapturingFast();
    int device = -1;
    if (!Q4CudaResolveDataDeviceId(conv, device, capturing) ||
        Q4CudaGetDevice() != device) return false;
    auto valid = [&](const q4core::Data *data, q4core::DataType type) {
        int owner = -1;
        return data != nullptr && !conv.multiDeviceData && !data->multiDeviceData && data->dataType == type &&
            data->cudaData != nullptr && Q4CudaDataHasDenseStrides(*data) &&
            Q4CudaResolveDataDeviceId(*data, owner, capturing) && owner == device;
    };
    if (conv.dataType != q4core::FLOAT16 && conv.dataType != q4core::BFLOAT16) return false;
    for (auto *data : {&input, &conv, &ba})
        if (!valid(data, conv.dataType)) return false;
    for (auto *data : {&norm, &aLog, &dtBias})
        if (!valid(data, q4core::DataType::FLOAT32)) return false;
    const bool prepareTiles = batch >= 4 && headVDim == 128 && !capturing;
    // When several layers fit in a descriptor packet, batch the rejected
    // requests across layers. Dense large batches use the per-layer grid.
    const bool grouped = conv.dataType == q4core::FLOAT16 && group && !capturing && (!prepareTiles ||
        std::count_if(prefixLengths.begin(), prefixLengths.end(), [seqLen](int n) { return n < seqLen; })
        <= group->capacity / 2);
    std::vector<void*> pointers(grouped ? 0 : batch * 5);
    thread_local std::vector<Q4DFlashRestoreBindings::State> observed;
    bool reusable = bindings && !capturing;
    if (reusable) observed.resize(4 * size_t(batch));
    const std::vector<int> keyShape{1, channels, 4}, valueShape{1, valueHeads, headKDim, headVDim};
    for (int b = 0; b < batch; b++) {
        if (prefixLengths[b] < 0 || prefixLengths[b] > seqLen) return false;
        q4core::Data *row[] = {values[b], initialValues[b], keys[b], initialKeys[b]};
        for (int slot = 0; slot < 4; ++slot) {
            const auto *state = row[slot];
            if (!state || state->multiDeviceData || state->dataType != conv.dataType ||
                !state->cudaData || state->dims != (slot < 2 ? valueShape : keyShape) ||
                (slot < 2 && !state->isLinearAttentionTransposed) ||
                !Q4CudaDataHasDenseStrides(*state)) return false;
            const size_t index = size_t(slot) * batch + b;
            if (!grouped) pointers[index] = state->cudaData;
            if (reusable) {
                reusable = state->cacheUid != 0 && state->cacheUid != LLONG_MIN &&
                    state->isKVCache && !state->isFake && !state->cudaDataBorrowed &&
                    !state->directMemory && !state->cudaWorkspace &&
                    state->dataDevice == q4core::DataDevice::CUDA &&
                    state->dataDeviceIds.size() == 1 && state->dataDeviceIds[0] == device;
                observed[index] = {state, state->cudaData, state->cacheUid};
            }
        }
        if (!grouped) pointers[4 * batch + b] = (void*)(size_t)prefixLengths[b];
    }
    if (!reusable || bindings->device != device ||
        (bindings->layouts[0] != observed && bindings->layouts[1] != observed)) {
        std::unordered_set<void*> distinct;
        distinct.reserve(4 * size_t(batch));
        for (auto *group : {&keys, &values, &initialKeys, &initialValues}) {
            for (const auto *state : *group) {
                int owner = -1;
                if (!Q4CudaResolveDataDeviceId(*state, owner, capturing) || owner != device ||
                    !distinct.insert(state->cudaData).second) return false;
            }
        }
        if (reusable) {
            if (bindings->device != device) {
                bindings->layouts[0].clear();
                bindings->layouts[1].clear();
                bindings->device = device;
            }
            bindings->layouts[bindings->next++ % 2].swap(observed);
        }
    }
    if (grouped) {
        for (int b = 0; b < batch; ++b) {
            if (prefixLengths[b] == seqLen) continue;
            if (group->count == group->capacity) Q4CudaFlushDFlashRestore(*group);
            size_t start = size_t(b) * seqLen;
            group->rows[group->count++] = {
                (const half*)input.cudaData + start * input.dims[2], (const half*)conv.cudaData + start * channels,
                (const half*)ba.cudaData + start * valueHeads * 2, (const float*)norm.cudaData,
                (const float*)aLog.cudaData, (const float*)dtBias.cudaData, keys[b]->cudaData, values[b]->cudaData,
                initialKeys[b]->cudaData, initialValues[b]->cudaData, prefixLengths[b], seqLen, input.dims[2],
                keyHeads, valueHeads, headVDim, eps};
        }
        return true;
    }
    if (group) Q4CudaFlushDFlashRestore(*group);
    void **devicePointers = Q4CudaStagePointers(pointers);
    dim3 convGrid((channels * 4 + 255) / 256, batch);
    Q4DFlashRestoreConvPrefixesKernel<<<convGrid, 256>>>(
        devicePointers, (const half*)input.cudaData, batch, seqLen,
        channels, input.dims[2]);
    if (conv.dataType == q4core::BFLOAT16) {
        GdnBf16Sequence<true><<<dim3(valueHeads, (headVDim + 15) / 16, batch), 512,
            seqLen * (2 * 128 + 8) * sizeof(float)>>>((const __nv_bfloat16*)conv.cudaData,
            (const __nv_bfloat16*)ba.cudaData, (const float*)norm.cudaData, (const float*)aLog.cudaData,
            (const float*)dtBias.cudaData, nullptr, devicePointers, nullptr, seqLen, keyHeads, valueHeads,
            headVDim, eps, 0.0f, nullptr, 0, devicePointers + 4 * batch, devicePointers + batch, nullptr, nullptr);
        checkCudaErrors("Error restoring BF16 GDN prefixes.", cudaGetLastError());
        return true;
    }
    // All tiles of a head consume the same keys and decay. Prepare them once
    // on the worker stream and reuse the verification recurrence's FP16 steps.
    if (prepareTiles) {
        using namespace q4core::cuda_gdn;
        const size_t tokens = size_t(batch) * seqLen;
        const size_t qkCount = tokens * keyHeads * 2 * headKDim;
        float *prepared = Q4GdnSequencePrepareScratch(device, qkCount + tokens * valueHeads * 2);
        if (prepared) {
            float *coeff = prepared + qkCount;
            Q4GdnSequencePrepare128Kernel<<<dim3(keyHeads, seqLen, batch), 64>>>(
                (const half*)conv.cudaData, (const half*)ba.cudaData, (const float*)norm.cudaData,
                (const float*)aLog.cudaData, (const float*)dtBias.cudaData, prepared, coeff,
                seqLen, keyHeads, valueHeads, headVDim, eps, true);
            BatchedVerifyRecurrent128<true><<<dim3(headVDim / VerifyTileRows, valueHeads, batch), VerifyThreads>>>(
                (const half*)conv.cudaData, prepared, reinterpret_cast<const float2 *>(coeff),
                (half**)(devicePointers + batch), (half**)devicePointers, nullptr, seqLen,
                keyHeads, valueHeads, 0.0f, devicePointers + 4 * batch);
            checkCudaErrors("Error restoring prepared DFlash linear prefixes.", cudaGetLastError());
            return true;
        }
    }
    constexpr int tileV = 16;
    size_t sharedBytes = seqLen * (2 * (size_t)headKDim + 8) * sizeof(float);
    dim3 grid(valueHeads, (headVDim + tileV - 1) / tileV, batch);
    Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedHalfWarpKernel<tileV, true>
        <<<grid, tileV * 32, sharedBytes>>>(
            (const half*)conv.cudaData, (const half*)ba.cudaData,
            (const float*)norm.cudaData, (const float*)aLog.cudaData,
            (const float*)dtBias.cudaData, nullptr, (half**)devicePointers, nullptr,
            2 * valueHeads, seqLen, keyHeads, valueHeads, headKDim, headVDim, eps,
            1.0f / std::sqrt((float)headKDim),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, devicePointers + 4 * batch, (half**)(devicePointers + batch));
    checkCudaErrors("Error restoring DFlash linear prefixes.", cudaGetLastError());
    return true;
}

bool Q4RecurrentGatedDeltaRuleBatchFromConvBaDevicePointers(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    if (cudaStatePointers == nullptr || batch <= 0 ||
        convOutput.dataDevice != q4core::DataDevice::CUDA ||
        ba.dataDevice != q4core::DataDevice::CUDA ||
        normWeight.dataDevice != q4core::DataDevice::CUDA ||
        aLog.dataDevice != q4core::DataDevice::CUDA ||
        dtBias.dataDevice != q4core::DataDevice::CUDA ||
        first_recurrent_state.dataDevice != q4core::DataDevice::CUDA ||
        convOutput.dataType != q4core::DataType::FLOAT16 ||
        ba.dataType != q4core::DataType::FLOAT16 ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        aLog.dataType != q4core::DataType::FLOAT32 ||
        dtBias.dataType != q4core::DataType::FLOAT32 ||
        first_recurrent_state.dataType != q4core::DataType::FLOAT16 ||
        convOutput.cudaData == nullptr ||
        ba.cudaData == nullptr ||
        first_recurrent_state.cudaData == nullptr) {
        return false;
    }
    int qkvDim = 2 * numKHeads * headKDim + numVHeads * headVDim;
    if (numKHeads <= 0 || numVHeads <= 0 || headKDim <= 0 || headVDim <= 0 ||
        numVHeads % numKHeads != 0 ||
        convOutput.dims.empty() || convOutput.dims.back() != qkvDim ||
        ba.dims.empty() || ba.dims.back() != numVHeads * 2 ||
        normWeight.dims.size() != 1 || normWeight.dims[0] != headKDim ||
        aLog.dims.size() != 1 || aLog.dims[0] != numVHeads ||
        dtBias.dims.size() != 1 || dtBias.dims[0] != numVHeads ||
        first_recurrent_state.dims.size() != 4 ||
        first_recurrent_state.dims[0] != 1 ||
        first_recurrent_state.dims[1] != numVHeads ||
        first_recurrent_state.dims[2] != headKDim ||
        first_recurrent_state.dims[3] != headVDim) {
        return false;
    }

    core_attn_out.dataType = first_recurrent_state.dataType;
    core_attn_out.dataDevice = q4core::DataDevice::CUDA;
    core_attn_out.dataDeviceIds = first_recurrent_state.dataDeviceIds;
    core_attn_out.Resize({batch, numVHeads, 1, headVDim});
    core_attn_out.Allocate(false);

    int threadsPerBlock = 256;
    int numWarps = (threadsPerBlock + 31) / 32;
    size_t sharedMemSize = (2 * headVDim + 2 * numWarps + 2) * sizeof(float);
    dim3 gridDim(batch, numVHeads);

    Q4RecurrentGatedDeltaRuleBatchFromConvBaHalfKernel<<<gridDim, threadsPerBlock, sharedMemSize>>>(
        (half**)cudaStatePointers,
        (const half*)convOutput.cudaData,
        (const half*)ba.cudaData,
        (const float*)normWeight.cudaData,
        (const float*)aLog.cudaData,
        (const float*)dtBias.cudaData,
        (half*)core_attn_out.cudaData,
        batch, numKHeads, numVHeads, headKDim, headVDim, eps, qScale,
        nullptr, nullptr, 0
    );

    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleBatchFromConvBaDevicePointers.", cudaGetLastError());
    return true;
}

bool Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedDevicePointers(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    if (cudaStatePointers == nullptr || batch <= 0 ||
        convOutput.dataDevice != q4core::DataDevice::CUDA ||
        ba.dataDevice != q4core::DataDevice::CUDA ||
        normWeight.dataDevice != q4core::DataDevice::CUDA ||
        aLog.dataDevice != q4core::DataDevice::CUDA ||
        dtBias.dataDevice != q4core::DataDevice::CUDA ||
        first_recurrent_state.dataDevice != q4core::DataDevice::CUDA ||
        convOutput.dataType != q4core::DataType::FLOAT16 ||
        ba.dataType != q4core::DataType::FLOAT16 ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        aLog.dataType != q4core::DataType::FLOAT32 ||
        dtBias.dataType != q4core::DataType::FLOAT32 ||
        first_recurrent_state.dataType != q4core::DataType::FLOAT16 ||
        !first_recurrent_state.isLinearAttentionTransposed ||
        convOutput.cudaData == nullptr ||
        ba.cudaData == nullptr ||
        first_recurrent_state.cudaData == nullptr) {
        return false;
    }
    int qkvDim = 2 * numKHeads * headKDim + numVHeads * headVDim;
    if (numKHeads <= 0 || numVHeads <= 0 || headKDim != 128 || headVDim <= 0 ||
        numVHeads % numKHeads != 0 ||
        convOutput.dims.empty() || convOutput.dims.back() != qkvDim ||
        ba.dims.empty() || ba.dims.back() != numVHeads * 2 ||
        normWeight.dims.size() != 1 || normWeight.dims[0] != headKDim ||
        aLog.dims.size() != 1 || aLog.dims[0] != numVHeads ||
        dtBias.dims.size() != 1 || dtBias.dims[0] != numVHeads ||
        first_recurrent_state.dims.size() != 4 ||
        first_recurrent_state.dims[0] != 1 ||
        first_recurrent_state.dims[1] != numVHeads ||
        first_recurrent_state.dims[2] != headKDim ||
        first_recurrent_state.dims[3] != headVDim) {
        return false;
    }

    core_attn_out.dataType = first_recurrent_state.dataType;
    core_attn_out.dataDevice = q4core::DataDevice::CUDA;
    core_attn_out.dataDeviceIds = first_recurrent_state.dataDeviceIds;
    core_attn_out.Resize({batch, numVHeads, 1, headVDim});
    core_attn_out.Allocate(false);

    LaunchQ4RecurrentGatedDeltaRuleBatchFromConvBaTransposedHalfWarp(
        (half**)cudaStatePointers,
        (const half*)convOutput.cudaData,
        (const half*)ba.cudaData,
        (const float*)normWeight.cudaData,
        (const float*)aLog.cudaData,
        (const float*)dtBias.cudaData,
        (half*)core_attn_out.cudaData,
        batch, numKHeads, numVHeads, headKDim, headVDim, eps, qScale,
        nullptr, nullptr, 0, 8,
        batch == 1 && numKHeads == 8 && numVHeads == 16 &&
            headKDim == 128 && headVDim == 128
    );

    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedDevicePointers.", cudaGetLastError());
    return true;
}

static bool Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16Impl(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale, int tileV, bool exactNorm128) {
    if (convOutput.dataDevice != q4core::DataDevice::CUDA ||
        ba.dataDevice != q4core::DataDevice::CUDA ||
        normWeight.dataDevice != q4core::DataDevice::CUDA ||
        aLog.dataDevice != q4core::DataDevice::CUDA ||
        dtBias.dataDevice != q4core::DataDevice::CUDA ||
        last_recurrent_state.dataDevice != q4core::DataDevice::CUDA ||
        convOutput.dataType != q4core::DataType::FLOAT16 ||
        ba.dataType != q4core::DataType::FLOAT16 ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        aLog.dataType != q4core::DataType::FLOAT32 ||
        dtBias.dataType != q4core::DataType::FLOAT32 ||
        last_recurrent_state.dataType != q4core::DataType::FLOAT16 ||
        !last_recurrent_state.isLinearAttentionTransposed ||
        convOutput.cudaData == nullptr ||
        ba.cudaData == nullptr ||
        last_recurrent_state.cudaData == nullptr) {
        return false;
    }
    int qkvDim = 2 * numKHeads * headKDim + numVHeads * headVDim;
    if (numKHeads <= 0 || numVHeads <= 0 || headKDim != 128 || headVDim <= 0 ||
        numVHeads % numKHeads != 0 ||
        convOutput.dims.empty() || convOutput.dims.back() != qkvDim ||
        ba.dims.empty() || ba.dims.back() != numVHeads * 2 ||
        normWeight.dims.size() != 1 || normWeight.dims[0] != headKDim ||
        aLog.dims.size() != 1 || aLog.dims[0] != numVHeads ||
        dtBias.dims.size() != 1 || dtBias.dims[0] != numVHeads ||
        last_recurrent_state.dims.size() != 4 ||
        last_recurrent_state.dims[0] != 1 ||
        last_recurrent_state.dims[1] != numVHeads ||
        last_recurrent_state.dims[2] != headKDim ||
        last_recurrent_state.dims[3] != headVDim) {
        return false;
    }

    core_attn_out.dataType = last_recurrent_state.dataType;
    core_attn_out.dataDevice = q4core::DataDevice::CUDA;
    core_attn_out.dataDeviceIds = last_recurrent_state.dataDeviceIds;
    core_attn_out.Resize({1, numVHeads, 1, headVDim});
    core_attn_out.Allocate(false);

    if (!LaunchQ4RecurrentGatedDeltaRuleBatchFromConvBaTransposedHalfWarp(
        nullptr,
        (const half*)convOutput.cudaData,
        (const half*)ba.cudaData,
        (const float*)normWeight.cudaData,
        (const float*)aLog.cudaData,
        (const float*)dtBias.cudaData,
        (half*)core_attn_out.cudaData,
        1, numKHeads, numVHeads, headKDim, headVDim, eps, qScale,
        (half*)last_recurrent_state.cudaData, nullptr, 0, tileV, exactNorm128)) {
        return false;
    }

    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16.", cudaGetLastError());
    return true;
}

bool Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16WithConfig(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale, int tileV, bool exactNorm128) {
    return Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16Impl(
        convOutput, ba, normWeight, aLog, dtBias,
        last_recurrent_state, core_attn_out,
        numKHeads, numVHeads, headKDim, headVDim,
        eps, qScale, tileV, exactNorm128);
}

bool Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    return Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16Impl(
        convOutput, ba, normWeight, aLog, dtBias,
        last_recurrent_state, core_attn_out,
        numKHeads, numVHeads, headKDim, headVDim,
        eps, qScale, 8,
        numKHeads == 8 && numVHeads == 16 &&
            headKDim == 128 && headVDim == 128);
}

bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    return Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16Snapshots(
        convOutput, ba, normWeight, aLog, dtBias,
        last_recurrent_state, core_attn_out,
        nullptr, 0,
        numKHeads, numVHeads, headKDim, headVDim, eps, qScale);
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12000
#include "linear/gdn-sequence-gate.cuh"

template<class State = half *>
static bool Q4GdnVerifyClusterSupported(int device) {
    static thread_local std::map<int, bool> supported;
    auto it = supported.find(device);
    if (it != supported.end()) return it->second;
    bool ready = false;
    if (Q4CudaRuntimeArch() == 120) {
        const auto kernel = q4core::gdn::SequenceGate128<FASTQ4_CUDA_MTP_FAST_SEQ_MAX, false, State>;
        cudaFuncAttributes image{};
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(2);
        config.blockDim = dim3(256);
        int clusterSize = 0;
        cudaError_t status = cudaFuncGetAttributes(&image, kernel);
        if (status == cudaSuccess && image.binaryVersion >= 90 && image.ptxVersion >= 90) {
            status = cudaOccupancyMaxPotentialClusterSize(&clusterSize, kernel, &config);
            ready = status == cudaSuccess && clusterSize >= 2;
        }
        if (status != cudaSuccess) cudaGetLastError();
    }
    supported.emplace(device, ready);
    return ready;
}
static bool Q4CanGateGdnSequence(const Q4GdnSequenceOutputGate &gate, const q4core::Data &state,
                                     int tokens, int heads) {
    const auto &z = gate.input, &w = gate.weight;
    return z.cudaData && w.cudaData && z.dataType == q4core::FLOAT16 &&
        w.dataType == q4core::FLOAT32 && w.dims == std::vector<int>{128} &&
        z.dims.size() == 3 && int64_t(z.dims[0]) * z.dims[1] == tokens && gate.offset >= 0 &&
        int64_t(gate.offset) + int64_t(heads) * 128 <= z.dims[2] &&
        Q4CudaDataHasDenseStrides(z) && Q4CudaDataHasDenseStrides(w) &&
        Q4CudaDataCanShareDevice(state, z) && Q4CudaDataCanShareDevice(state, w);
}

template<class Kernel, class State>
static cudaError_t Q4LaunchGdnSequenceGate(Kernel kernel, State state,
        q4core::gdn::SequenceSnapshots<FASTQ4_CUDA_MTP_FAST_SEQ_MAX> snapshots,
        const Q4GdnSequenceOutputGate &gate, const q4core::Data &conv, const q4core::Data &ba,
        const q4core::Data &norm, const q4core::Data &aLog, const q4core::Data &dt, q4core::Data &out,
        int batch, int steps, int keyHeads, int valueHeads, int baOffset, float eps, float qScale) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(2 * valueHeads, batch);
    config.blockDim = dim3(256);
    config.stream = cudaStreamPerThread;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, (const half*)conv.cudaData, (const half*)ba.cudaData + baOffset,
        (const float*)norm.cudaData, (const float*)aLog.cudaData, (const float*)dt.cudaData,
        (const half*)gate.input.cudaData + gate.offset, (const float*)gate.weight.cudaData, state, snapshots,
        (half*)out.cudaData, steps, keyHeads, valueHeads, gate.input.dims[2], ba.dims[2], eps, qScale);
}

#endif

bool Q4CudaCommitGdnPrefixes(const std::vector<Q4GdnPrefixCommit> &layers) {
    if (layers.empty()) return true;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12000
    using namespace q4core::gdn;
    const size_t steps = layers.front().updates.size();
    static_assert(PrefixLayer::maxUpdates == FASTQ4_CUDA_MTP_PREFIX_SNAPSHOT_MAX - 1);
    if (!steps || steps > PrefixLayer::maxUpdates) return false;
    std::vector<PrefixLayer> checked;
    checked.reserve(layers.size());
    const int device = Q4CudaGetDevice();
    // These are owned request/scratch allocations already checked by the verifier.
    // Reject borrowed views so device placement needs no per-tensor driver query at commit.
    auto ownedHere = [device](const q4core::Data &data) {
        return data.cudaData && !data.isFake && !data.cudaDataBorrowed && !data.multiDeviceData &&
            !data.isPagedKVCache && data.dataDevice == q4core::DataDevice::CUDA &&
            data.dataDeviceIds.size() == 1 && data.dataDeviceIds.front() == device &&
            Q4CudaDataHasDenseStrides(data);
    };
    for (const auto &layer : layers) {
        if (!layer.firstState || !layer.destination || layer.updates.size() != steps) return false;
        const auto &first = *layer.firstState, &dst = *layer.destination;
        if (first.dims.size() != 4 || first.dims[0] != 1 || first.dims[1] <= 0 ||
            first.dims[2] != 128 || first.dims[3] != 128 || !first.isLinearAttentionTransposed ||
            first.dataType != q4core::FLOAT16 || dst.dataType != first.dataType || dst.dims != first.dims ||
            first.dims[1] > INT_MAX / 8 || !ownedHere(first) || !ownedHere(dst) ||
            uintptr_t(first.cudaData) % 16 || uintptr_t(dst.cudaData) % 16) return false;
        PrefixLayer p{};
        p.first = (const half*)first.cudaData;
        p.dst = (half*)dst.cudaData;
        p.heads = first.dims[1];
        for (size_t t = 0; t < steps; ++t) {
            const auto *u = layer.updates[t];
            if (!u || u->dataType != q4core::FLOAT32 || u->dims.size() != 2 ||
                u->dims[0] != p.heads || u->dims[1] != PrefixLayer::updateWidth || !ownedHere(*u)) return false;
            p.updates[t] = (const float*)u->cudaData;
        }
        checked.push_back(p);
    }
    for (size_t start = 0; start < checked.size(); start += PrefixBatch::capacity) {
        PrefixBatch batch{};
        const int count = int(std::min<size_t>(PrefixBatch::capacity, checked.size() - start));
        std::copy_n(checked.data() + start, count, batch.layers);
        int heads = 0;
        for (int i = 0; i < count; ++i) heads = std::max(heads, batch.layers[i].heads);
        CommitPrefixes<<<dim3(size_t(heads) * 8, count), 256, 0, cudaStreamPerThread>>>(batch, int(steps));
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) {
            checkCudaErrors("GDN commit accepted prefix", status);
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16Snapshots(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    q4core::Data **tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    return Q4CudaGdnVerifySequenceWithGate(
        convOutput, ba, normWeight, aLog, dtBias, last_recurrent_state, core_attn_out,
        tokenStates, numTokenStates, numKHeads, numVHeads, headKDim, headVDim, eps, qScale, nullptr);
}

bool Q4CudaGdnVerifySequenceWithGate(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    q4core::Data **tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale, Q4GdnSequenceOutputGate *gate,
    int baOffset) {
    if (gate) {
        gate->applied = false;
        if (&gate->input == &core_attn_out || &gate->weight == &core_attn_out ||
            &gate->input == &last_recurrent_state || &gate->weight == &last_recurrent_state) return false;
    }
    if (!Q4CudaDataCanShareDevice(last_recurrent_state, convOutput) ||
        !Q4CudaDataCanShareDevice(last_recurrent_state, ba) ||
        !Q4CudaDataCanShareDevice(last_recurrent_state, normWeight) ||
        !Q4CudaDataCanShareDevice(last_recurrent_state, aLog) ||
        !Q4CudaDataCanShareDevice(last_recurrent_state, dtBias) ||
        core_attn_out.isFake || core_attn_out.cudaDataBorrowed ||
        core_attn_out.isPagedKVCache || core_attn_out.multiDeviceData ||
        &core_attn_out == &convOutput || &core_attn_out == &ba ||
        &core_attn_out == &normWeight || &core_attn_out == &aLog ||
        &core_attn_out == &dtBias || &core_attn_out == &last_recurrent_state ||
        convOutput.dataType != q4core::DataType::FLOAT16 ||
        ba.dataType != q4core::DataType::FLOAT16 ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        aLog.dataType != q4core::DataType::FLOAT32 ||
        dtBias.dataType != q4core::DataType::FLOAT32 ||
        last_recurrent_state.dataType != q4core::DataType::FLOAT16 ||
        !last_recurrent_state.isLinearAttentionTransposed ||
        convOutput.cudaData == nullptr ||
        ba.cudaData == nullptr ||
        normWeight.cudaData == nullptr ||
        aLog.cudaData == nullptr ||
        dtBias.cudaData == nullptr ||
        last_recurrent_state.cudaData == nullptr) {
        return false;
    }
    int stateDevice = -1;
    if (!Q4CudaResolveDataDeviceId(last_recurrent_state, stateDevice) ||
        Q4CudaGetDevice() != stateDevice) {
        return false;
    }
    if (numKHeads <= 0 || numVHeads <= 0 || headKDim != 128 || headVDim <= 0 ||
        headVDim > 8 * 65535 || numVHeads % numKHeads != 0 ||
        !std::isfinite(eps) || eps < 0.0f || !std::isfinite(qScale)) {
        return false;
    }
    if (convOutput.dims.size() != 3 || ba.dims.size() != 3) {
        return false;
    }
    int seqLen = convOutput.dims[1];
    if (seqLen <= 1 || seqLen > FASTQ4_CUDA_MTP_FAST_SEQ_MAX) {
        return false;
    }
    long long qkvDim64 = 2LL * numKHeads * headKDim + 1LL * numVHeads * headVDim;
    long long baDim64 = 2LL * numVHeads;
    long long stateElements = 1LL * numVHeads * headKDim * headVDim;
    long long outputElements = 1LL * seqLen * numVHeads * headVDim;
    if (qkvDim64 <= 0 || qkvDim64 > 0x7fffffffLL || (qkvDim64 & 1) != 0 ||
        baDim64 <= 0 || baDim64 > 0x7fffffffLL ||
        stateElements <= 0 || stateElements > 0x7fffffffLL ||
        1LL * seqLen * qkvDim64 > 0x7fffffffLL ||
        1LL * seqLen * baDim64 > 0x7fffffffLL ||
        outputElements > 0x7fffffffLL ||
        ((uintptr_t)convOutput.cudaData & (alignof(half2) - 1)) != 0) {
        return false;
    }
    int qkvDim = (int)qkvDim64;
    if (convOutput.dims[0] != 1 ||
        !Q4CudaDataHasDenseStrides(convOutput) ||
        convOutput.dims.back() != qkvDim ||
        ba.dims[0] != 1 ||
        baOffset < 0 || int64_t(ba.dims.back()) - baOffset != baDim64 ||
        !Q4CudaDataHasDenseStrides(ba) ||
        convOutput.dims[1] != ba.dims[1] ||
        normWeight.dims.size() != 1 || normWeight.dims[0] != headKDim ||
        !Q4CudaDataHasDenseStrides(normWeight) ||
        aLog.dims.size() != 1 || aLog.dims[0] != numVHeads ||
        !Q4CudaDataHasDenseStrides(aLog) ||
        dtBias.dims.size() != 1 || dtBias.dims[0] != numVHeads ||
        !Q4CudaDataHasDenseStrides(dtBias) ||
        last_recurrent_state.dims.size() != 4 ||
        last_recurrent_state.dims[0] != 1 ||
        last_recurrent_state.dims[1] != numVHeads ||
        last_recurrent_state.dims[2] != headKDim ||
        last_recurrent_state.dims[3] != headVDim ||
        !Q4CudaDataHasDenseStrides(last_recurrent_state)) {
        return false;
    }

    if (numTokenStates < 0 ||
        numTokenStates > FASTQ4_CUDA_MTP_PREFIX_SNAPSHOT_MAX ||
        numTokenStates > seqLen ||
        (numTokenStates > 0 && tokenStates == nullptr)) {
        return false;
    }
    for (int t = 0; t < numTokenStates; t++) {
        q4core::Data *snap = tokenStates[t];
        if (snap == nullptr) {
            continue;
        }
        if ((gate && (snap == &gate->input || snap == &gate->weight)) ||
            snap->isFake || snap->cudaDataBorrowed || snap->isPagedKVCache ||
            snap->multiDeviceData || snap == &convOutput || snap == &ba ||
            snap == &normWeight || snap == &aLog || snap == &dtBias ||
            snap == &last_recurrent_state || snap == &core_attn_out) {
            return false;
        }
        for (int other = 0; other < t; other++) {
            if (tokenStates[other] == snap) {
                return false;
            }
        }
    }
    core_attn_out.dataType = last_recurrent_state.dataType;
    core_attn_out.Resize({1, seqLen, numVHeads, headVDim});
    core_attn_out.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{stateDevice});
    core_attn_out.Allocate(false);
    core_attn_out.isKVCache = false;
    core_attn_out.isLinearAttention = false;
    core_attn_out.isLinearAttentionTransposed = false;
    if (core_attn_out.cudaData == nullptr ||
        !Q4CudaDataHasDenseStrides(core_attn_out) ||
        !Q4CudaDataCanShareDevice(last_recurrent_state, core_attn_out)) {
        return false;
    }

    bool clusterGate = false;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12000
    if (gate && headVDim == 128 && Q4GdnVerifyClusterSupported(stateDevice)) {
        clusterGate = uintptr_t(last_recurrent_state.cudaData) % 16 == 0 &&
            Q4CanGateGdnSequence(*gate, last_recurrent_state, seqLen, numVHeads);
    }
#endif
    const bool recordUpdates = clusterGate && gate->recordPrefixUpdates && numTokenStates >= 2 &&
        std::all_of(tokenStates, tokenStates + numTokenStates, [](const auto *state) { return state != nullptr; });
    half *snaps[FASTQ4_CUDA_MTP_PREFIX_SNAPSHOT_MAX] = {};
    for (int t = 0; t < numTokenStates; t++) {
        q4core::Data *snap = tokenStates[t];
        if (snap == nullptr) {
            continue;
        }
        const bool update = recordUpdates && t > 0;
        const q4core::DataType type = update ? q4core::FLOAT32 : last_recurrent_state.dataType;
        if (snap->dataType != type) {
            snap->FreeSpace();
            snap->dataType = type;
        }
        snap->Resize(update ? std::vector<int>{numVHeads, 2 * headKDim + 1} : last_recurrent_state.dims);
        snap->ToDevice(q4core::DataDevice::CUDA, std::vector<int>{stateDevice});
        // The kernel fully overwrites the snapshot before it is read.
        snap->Allocate(false);
        snap->isLinearAttentionTransposed = !update;
        if (snap->cudaData == nullptr || !Q4CudaDataHasDenseStrides(*snap) ||
            !Q4CudaDataCanShareDevice(last_recurrent_state, *snap)) {
            return false;
        }
        snaps[t] = (half*)snap->cudaData;
    }

    size_t sharedMemSize = seqLen * (2 * (size_t)headKDim + 8) * sizeof(float);

    cudaError_t pendingState = cudaGetLastError();
    if (pendingState != cudaSuccess) {
        checkCudaErrors("Error: stale CUDA error before Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16.", pendingState);
        return false;
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12000
    if (clusterGate) {
        bool aligned = true;
        for (int t = 0; t < numTokenStates; ++t) aligned &= uintptr_t(snaps[t]) % 16 == 0;
        if (aligned) {
            q4core::gdn::SequenceSnapshots<FASTQ4_CUDA_MTP_FAST_SEQ_MAX> snapshots{};
            std::copy_n(snaps, numTokenStates, snapshots.state);
            const auto kernel = recordUpdates ? q4core::gdn::SequenceGate128<FASTQ4_CUDA_MTP_FAST_SEQ_MAX, true> :
                                                q4core::gdn::SequenceGate128<FASTQ4_CUDA_MTP_FAST_SEQ_MAX>;
            auto status = Q4LaunchGdnSequenceGate(kernel, (half*)last_recurrent_state.cudaData, snapshots,
                *gate, convOutput, ba, normWeight, aLog, dtBias, core_attn_out, 1, seqLen, numKHeads,
                numVHeads, baOffset, eps, qScale);
            checkCudaErrors("GDN verify recurrence and gate", status);
            gate->applied = status == cudaSuccess;
            return gate->applied;
        }
        if (recordUpdates) return false;
    }
#endif
    auto launch = [&](auto tile) {
        constexpr int tileV = decltype(tile)::value;
        Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedHalfWarpKernel<tileV>
            <<<dim3(numVHeads, (headVDim + tileV - 1) / tileV), tileV * 32, sharedMemSize>>>(
                (const half*)convOutput.cudaData,
                (const half*)ba.cudaData + baOffset,
                (const float*)normWeight.cudaData,
                (const float*)aLog.cudaData,
                (const float*)dtBias.cudaData,
                (half*)last_recurrent_state.cudaData, nullptr,
                (half*)core_attn_out.cudaData,
                ba.dims[2], seqLen, numKHeads, numVHeads, headKDim, headVDim, eps, qScale,
                snaps[0], snaps[1], snaps[2], snaps[3], snaps[4], snaps[5], snaps[6],
                nullptr, numTokenStates);
    };
    // Use eight warps for 128-wide states, including per-rank TP shards.
    // Keep the existing tile for other value dimensions.
    if (headVDim == 128) {
        launch(std::integral_constant<int, 8>{});
    } else {
        launch(std::integral_constant<int, 16>{});
    }

    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16.", launchState);
        return false;
    }
    return true;
}

bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutput(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &lastRecurrentStates,
    q4core::Data &coreAttnOut,
    const std::vector<q4core::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<q4core::Data*> &outputStates) {
    return Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutputWithTable(
        convOutput, ba, normWeight, aLog, dtBias, lastRecurrentStates, coreAttnOut, tokenStates, numTokenStates, numKHeads, numVHeads, headKDim, headVDim, eps, qScale, outputStates, nullptr);
}

bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutputWithTable(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &lastRecurrentStates,
    q4core::Data &coreAttnOut,
    const std::vector<q4core::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<q4core::Data*> &outputStates, void **liveTable, void **liveOutputs) {
    return Q4CudaGdnVerifyBatchWithGate(convOutput, ba, normWeight, aLog, dtBias, lastRecurrentStates,
        coreAttnOut, tokenStates, numTokenStates, numKHeads, numVHeads, headKDim, headVDim, eps, qScale,
        outputStates, liveTable, liveOutputs, nullptr);
}

bool Q4CudaGdnVerifyBatchWithGate(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &lastRecurrentStates,
    q4core::Data &coreAttnOut,
    const std::vector<q4core::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<q4core::Data*> &outputStates, void **liveTable, void **liveOutputs,
    Q4GdnSequenceOutputGate *gate) {
    if (gate) {
        gate->applied = false;
        if (&gate->input == &coreAttnOut || &gate->weight == &coreAttnOut) return false;
    }
    if (lastRecurrentStates.empty() || lastRecurrentStates[0] == nullptr ||
        numTokenStates < 0 ||
        numTokenStates > FASTQ4_CUDA_MTP_PREFIX_SNAPSHOT_MAX ||
        tokenStates.size() !=
            lastRecurrentStates.size() * (size_t)numTokenStates ||
        coreAttnOut.isFake || coreAttnOut.cudaDataBorrowed ||
        coreAttnOut.isPagedKVCache || coreAttnOut.multiDeviceData) {
        return false;
    }
    std::set<const q4core::Data*> tensors = {
        &convOutput, &ba, &normWeight, &aLog, &dtBias, &coreAttnOut
    };
    if (tensors.size() != 6) {
        return false;
    }
    q4core::Data &first = *lastRecurrentStates[0];
    int device = -1;
    int batch = (int)lastRecurrentStates.size();
    if (!Q4CudaResolveDataDeviceId(first, device) ||
        Q4CudaGetDevice() != device ||
        convOutput.dataType != first.dataType ||
        ba.dataType != first.dataType ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        aLog.dataType != q4core::DataType::FLOAT32 ||
        dtBias.dataType != q4core::DataType::FLOAT32 ||
        (first.dataType != q4core::FLOAT16 && first.dataType != q4core::BFLOAT16) ||
        !first.isLinearAttentionTransposed ||
        convOutput.dims.size() != 3 || convOutput.dims[0] != batch ||
        ba.dims.size() != 3 || ba.dims[0] != batch ||
        convOutput.dims[1] <= 1 ||
        convOutput.dims[1] > FASTQ4_CUDA_MTP_FAST_SEQ_MAX ||
        ba.dims[1] != convOutput.dims[1] ||
        numTokenStates > convOutput.dims[1] ||
        !Q4CudaDataHasDenseStrides(convOutput) ||
        !Q4CudaDataHasDenseStrides(ba) ||
        !Q4CudaDataCanShareDevice(first, convOutput) ||
        !Q4CudaDataCanShareDevice(first, ba) ||
        !Q4CudaDataCanShareDevice(first, normWeight) ||
        !Q4CudaDataCanShareDevice(first, aLog) ||
        !Q4CudaDataCanShareDevice(first, dtBias) ||
        numKHeads <= 0 || numVHeads <= 0 || headKDim != 128 ||
        headVDim <= 0 || numVHeads % numKHeads != 0 ||
        !std::isfinite(eps) || eps < 0.0f || !std::isfinite(qScale)) {
        return false;
    }
    int seqLen = convOutput.dims[1];
    int qkvDim = 2 * numKHeads * headKDim + numVHeads * headVDim;
    if (convOutput.dims[2] != qkvDim || ba.dims[2] != numVHeads * 2 ||
        normWeight.dims != std::vector<int>({headKDim}) ||
        aLog.dims != std::vector<int>({numVHeads}) ||
        dtBias.dims != std::vector<int>({numVHeads}) ||
        first.dims != std::vector<int>({1, numVHeads, headKDim, headVDim})) {
        return false;
    }

    if (!outputStates.empty() && outputStates.size() != lastRecurrentStates.size()) {
        return false;
    }
    std::vector<void*> pointers;
    pointers.reserve(batch * (1 + numTokenStates) + outputStates.size());
    for (q4core::Data *state : lastRecurrentStates) {
        if (state == nullptr || state->dims != first.dims ||
            state->dataType != first.dataType ||
            !state->isLinearAttentionTransposed ||
            !Q4CudaDataHasDenseStrides(*state) ||
            !Q4CudaDataCanShareDevice(first, *state) ||
            !tensors.insert(state).second) {
            return false;
        }
        pointers.push_back(state->cudaData);
    }
    for (int b = 0; b < batch; b++) {
        for (int token = 0; token < numTokenStates; token++) {
            q4core::Data *snapshot =
                tokenStates[b * numTokenStates + token];
            if (snapshot == nullptr || snapshot->isFake ||
                snapshot->cudaDataBorrowed || snapshot->isPagedKVCache ||
                snapshot->multiDeviceData ||
                !tensors.insert(snapshot).second) {
                return false;
            }
            snapshot->dataType = first.dataType;
            snapshot->Resize(first.dims);
            snapshot->ToDevice(q4core::DataDevice::CUDA,
                               std::vector<int>{device});
            // The kernel fully overwrites the snapshot before it is read.
            snapshot->Allocate(false);
            snapshot->isLinearAttentionTransposed = true;
            if (snapshot->cudaData == nullptr ||
                !Q4CudaDataHasDenseStrides(*snapshot) ||
                !Q4CudaDataCanShareDevice(first, *snapshot)) {
                return false;
            }
            pointers.push_back(snapshot->cudaData);
        }
    }
    // Separate destinations must already be allocated and must not alias any
    // input, snapshot or other destination. Validate before launching work.
    for (q4core::Data *state : outputStates) {
        int outputDevice = -1;
        if (state == nullptr || state->cudaData == nullptr ||
            state->isFake || state->cudaDataBorrowed ||
            state->isPagedKVCache || state->multiDeviceData ||
            state->dims != first.dims || state->dataType != first.dataType ||
            !state->isLinearAttentionTransposed ||
            !Q4CudaDataHasDenseStrides(*state) ||
            !Q4CudaResolveDataDeviceId(*state, outputDevice) || outputDevice != device ||
            !tensors.insert(state).second ||
            std::find(pointers.begin(), pointers.end(), state->cudaData) != pointers.end()) {
            return false;
        }
        pointers.push_back(state->cudaData);
    }
    // Single-request compact verification needs only an input and optional
    // output state pointer. Pass them directly instead of uploading a table
    // every layer; graph scopes retain their dynamically refreshed tables.
    const bool inlineSingleState = batch == 1 && numTokenStates == 0 &&
        q4CudaGraphPointerTableScopes.empty() && !Q4CudaGraphIsCapturingFast();
    void **devicePointers = inlineSingleState ? nullptr : (liveTable ? liveTable : Q4CudaStagePointers(pointers));
    // Indirect verify tables contain an output for every request, including
    // in-place writes for borrowed states. Their layout is stable across replays.
    half **outputPointers = liveOutputs ? reinterpret_cast<half **>(liveOutputs) :
        inlineSingleState || outputStates.empty() ? nullptr :
        reinterpret_cast<half **>(devicePointers + batch * (1 + numTokenStates));
    half **snapshotPointers = devicePointers == nullptr ? nullptr : (half**)(devicePointers + batch);
    half *singleInputState = inlineSingleState ? (half*)first.cudaData : nullptr;
    half *singleOutputState = inlineSingleState && !outputStates.empty() ?
        (half*)outputStates[0]->cudaData : nullptr;

    coreAttnOut.dataType = first.dataType;
    coreAttnOut.Resize({batch, seqLen, numVHeads, headVDim});
    coreAttnOut.ToDevice(q4core::DataDevice::CUDA,
                         std::vector<int>{device});
    coreAttnOut.Allocate(false);
    coreAttnOut.isKVCache = false;
    coreAttnOut.isLinearAttention = false;
    coreAttnOut.isLinearAttentionTransposed = false;
    if (coreAttnOut.cudaData == nullptr ||
        !Q4CudaDataHasDenseStrides(coreAttnOut) ||
        !Q4CudaDataCanShareDevice(first, coreAttnOut)) {
        return false;
    }
    if (first.dataType == q4core::BFLOAT16) {
        GdnBf16Sequence<false><<<dim3(numVHeads, (headVDim + 15) / 16, batch), 512,
            seqLen * (2 * 128 + 8) * sizeof(float)>>>((const __nv_bfloat16*)convOutput.cudaData,
            (const __nv_bfloat16*)ba.cudaData, (const float*)normWeight.cudaData, (const float*)aLog.cudaData,
            (const float*)dtBias.cudaData, (__nv_bfloat16*)singleInputState, devicePointers,
            (__nv_bfloat16*)coreAttnOut.cudaData, seqLen, numKHeads, numVHeads, headVDim, eps, qScale,
            (void**)snapshotPointers, numTokenStates, nullptr, nullptr, (void**)outputPointers,
            (__nv_bfloat16*)singleOutputState);
        checkCudaErrors("Error in batched BF16 GDN verification.", cudaGetLastError());
        return true;
    }
    static const bool prepareEnabled = []() {
        const char *value = ::q4core::Environment("FASTQ4_CUDA_GDN_SEQUENCE_PREPARE");
        return value == nullptr || value[0] == '\0' ||
            Q4CudaEnvFlagEnabled("FASTQ4_CUDA_GDN_SEQUENCE_PREPARE");
    }();
    // Small Volta and Turing verify batches can share normalized Q/K across
    // value tiles as long as recurrence has an indirect state table.
    const bool smallVerify = batch > 1 && batch < 4 && !numTokenStates && devicePointers;
    const int verifyArch = smallVerify ? Q4CudaRuntimeArch() : 0;
    const bool prepare = prepareEnabled && headVDim == 128 &&
        (batch >= 4 || verifyArch == 70 || verifyArch == 75) &&
        (liveTable || (q4CudaGraphPointerTableScopes.empty() && !Q4CudaGraphIsCapturingFast()));
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12000
    if (!prepare && gate && devicePointers && numTokenStates == 0 && headVDim == 128 &&
        batch <= 65535 && Q4GdnVerifyClusterSupported<q4core::gdn::SequenceStateTable>(device) &&
        Q4CanGateGdnSequence(*gate, first, batch * seqLen, numVHeads)) {
        // Live input and output tables are refreshed for each graph replay.
        // Only owned, aligned cache states may participate in vector state I/O.
        auto alignedOwned = [](const q4core::Data *s) {
            return s->cudaData && uintptr_t(s->cudaData) % 16 == 0 && !s->cudaDataBorrowed && !s->isFake;
        };
        if (std::all_of(lastRecurrentStates.begin(), lastRecurrentStates.end(), alignedOwned) &&
            std::all_of(outputStates.begin(), outputStates.end(), alignedOwned)) {
            using namespace q4core::gdn;
            const auto kernel = SequenceGate128<FASTQ4_CUDA_MTP_FAST_SEQ_MAX, false, SequenceStateTable>;
            auto status = Q4LaunchGdnSequenceGate(kernel, SequenceStateTable{(half**)devicePointers, outputPointers},
                {}, *gate, convOutput, ba, normWeight, aLog, dtBias, coreAttnOut, batch, seqLen,
                numKHeads, numVHeads, 0, eps, qScale);
            checkCudaErrors("Batched GDN verify recurrence and gate", status);
            gate->applied = status == cudaSuccess;
            return gate->applied;
        }
    }
#endif
    if (prepare) {
        const size_t qkCount = (size_t)batch * seqLen * numKHeads * headKDim * 2;
        const size_t gateCount = (size_t)batch * seqLen * numVHeads * 2;
        float *prepared = liveTable ? static_cast<float *>(Q4CudaMalloc((qkCount + gateCount) * sizeof(float))) :
            Q4GdnSequencePrepareScratch(device, qkCount + gateCount);
        if (prepared != nullptr) {
            Q4GdnSequencePrepare128Kernel<<<dim3(numKHeads, seqLen, batch), 64>>>(
                (const half*)convOutput.cudaData, (const half*)ba.cudaData,
                (const float*)normWeight.cudaData, (const float*)aLog.cudaData,
                (const float*)dtBias.cudaData, prepared, prepared + qkCount,
                seqLen, numKHeads, numVHeads, headVDim, eps, numTokenStates == 0);
            if (numTokenStates == 0) {
                using namespace q4core::cuda_gdn;
                BatchedVerifyRecurrent128<><<<dim3(headVDim / VerifyTileRows, numVHeads, batch), VerifyThreads>>>(
                    (const half*)convOutput.cudaData, prepared,
                    reinterpret_cast<const float2 *>(prepared + qkCount),
                    (half**)devicePointers, outputPointers, (half*)coreAttnOut.cudaData,
                    seqLen, numKHeads, numVHeads, qScale);
                checkCudaErrors("Error: CUDA error in batched GDN verification.", cudaGetLastError());
                if (liveTable) Q4CudaFree(prepared);
                return true;
            }
            constexpr int tileV = 8;
            dim3 grid(numVHeads, (headVDim + tileV - 1) / tileV, batch);
            Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedHalfWarpKernel<tileV, false, true>
                <<<grid, tileV * 32>>>(
                    (const half*)convOutput.cudaData, (const half*)ba.cudaData,
                    (const float*)normWeight.cudaData, (const float*)aLog.cudaData,
                    (const float*)dtBias.cudaData, nullptr, (half**)devicePointers,
                    (half*)coreAttnOut.cudaData,
                    2 * numVHeads, seqLen, numKHeads, numVHeads, headKDim, headVDim, eps, qScale,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    (half**)(devicePointers + batch), numTokenStates,
                    nullptr, nullptr, prepared, prepared + qkCount, outputPointers);
            checkCudaErrors("Error: CUDA error in prepared batched GDN sequence.", cudaGetLastError());
            if (liveTable) Q4CudaFree(prepared);
            return true;
        }
    }
    constexpr int tileV = 16;
    int threads = tileV * 32;
    size_t sharedBytes = seqLen * (2 * (size_t)headKDim + 8) * sizeof(float);
    dim3 grid(numVHeads, (headVDim + tileV - 1) / tileV, batch);
    Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedHalfWarpKernel<tileV>
        <<<grid, threads, sharedBytes>>>(
            (const half*)convOutput.cudaData,
            (const half*)ba.cudaData,
            (const float*)normWeight.cudaData,
            (const float*)aLog.cudaData,
            (const float*)dtBias.cudaData,
            singleInputState, (half**)devicePointers,
            (half*)coreAttnOut.cudaData,
            2 * numVHeads, seqLen, numKHeads, numVHeads, headKDim, headVDim, eps, qScale,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            snapshotPointers, numTokenStates,
            nullptr, nullptr, nullptr, nullptr, outputPointers, singleOutputState);
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error in batched sequence MTP recurrent kernel.",
            launchState);
        return false;
    }
    return true;
}

// Preserve the original CUDA entry point and its argument ABI.
bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshots(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &lastRecurrentStates,
    q4core::Data &coreAttnOut,
    const std::vector<q4core::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    return Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutput(convOutput, ba, normWeight, aLog, dtBias,
        lastRecurrentStates, coreAttnOut, tokenStates, numTokenStates,
        numKHeads, numVHeads, headKDim, headVDim, eps, qScale, {});
}

bool Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedSlots(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    void *cudaStatePool, void *cudaSlotIds, int batch,
    q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    if (cudaStatePool == nullptr || cudaSlotIds == nullptr || batch <= 0 ||
        convOutput.dataDevice != q4core::DataDevice::CUDA ||
        ba.dataDevice != q4core::DataDevice::CUDA ||
        normWeight.dataDevice != q4core::DataDevice::CUDA ||
        aLog.dataDevice != q4core::DataDevice::CUDA ||
        dtBias.dataDevice != q4core::DataDevice::CUDA ||
        convOutput.dataType != q4core::DataType::FLOAT16 ||
        ba.dataType != q4core::DataType::FLOAT16 ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        aLog.dataType != q4core::DataType::FLOAT32 ||
        dtBias.dataType != q4core::DataType::FLOAT32 ||
        convOutput.cudaData == nullptr ||
        ba.cudaData == nullptr) {
        return false;
    }
    int qkvDim = 2 * numKHeads * headKDim + numVHeads * headVDim;
    if (numKHeads <= 0 || numVHeads <= 0 || headKDim != 128 || headVDim <= 0 ||
        numVHeads % numKHeads != 0 ||
        convOutput.dims.empty() || convOutput.dims.back() != qkvDim ||
        ba.dims.empty() || ba.dims.back() != numVHeads * 2 ||
        normWeight.dims.size() != 1 || normWeight.dims[0] != headKDim ||
        aLog.dims.size() != 1 || aLog.dims[0] != numVHeads ||
        dtBias.dims.size() != 1 || dtBias.dims[0] != numVHeads) {
        return false;
    }

    core_attn_out.dataType = q4core::DataType::FLOAT16;
    core_attn_out.dataDevice = q4core::DataDevice::CUDA;
    core_attn_out.dataDeviceIds = convOutput.dataDeviceIds;
    core_attn_out.Resize({batch, numVHeads, 1, headVDim});
    core_attn_out.Allocate(false);

    int stateStride = numVHeads * headVDim * headKDim;

    LaunchQ4RecurrentGatedDeltaRuleBatchFromConvBaTransposedHalfWarp(
        nullptr,
        (const half*)convOutput.cudaData,
        (const half*)ba.cudaData,
        (const float*)normWeight.cudaData,
        (const float*)aLog.cudaData,
        (const float*)dtBias.cudaData,
        (half*)core_attn_out.cudaData,
        batch, numKHeads, numVHeads, headKDim, headVDim, eps, qScale,
        (half*)cudaStatePool, (const int*)cudaSlotIds, stateStride, 8,
        batch == 1 && numKHeads == 8 && numVHeads == 16 &&
            headKDim == 128 && headVDim == 128
    );

    checkCudaErrors("Error: CUDA error in Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedSlots.", cudaGetLastError());
    return true;
}

void Q4RecurrentGatedDeltaRuleBatchFromConvBa(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    std::vector<q4core::Data*> &last_recurrent_states, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    int batch = (int)last_recurrent_states.size();
    std::vector<void*> pointers(batch);
    for (int i = 0; i < batch; i++) {
        pointers[i] = last_recurrent_states[i]->cudaData;
    }
    void **cudaPointers = Q4CudaStagePointers(pointers);

    Q4RecurrentGatedDeltaRuleBatchFromConvBaDevicePointers(
        convOutput, ba, normWeight, aLog, dtBias, *last_recurrent_states[0], cudaPointers, batch,
        core_attn_out, numKHeads, numVHeads, headKDim, headVDim, eps, qScale);
}

void Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposed(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    std::vector<q4core::Data*> &last_recurrent_states, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale) {
    int batch = (int)last_recurrent_states.size();
    std::vector<void*> pointers(batch);
    for (int i = 0; i < batch; i++) {
        pointers[i] = last_recurrent_states[i]->cudaData;
    }
    void **cudaPointers = Q4CudaStagePointers(pointers);

    Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedDevicePointers(
        convOutput, ba, normWeight, aLog, dtBias, *last_recurrent_states[0], cudaPointers, batch,
        core_attn_out, numKHeads, numVHeads, headKDim, headVDim, eps, qScale);
}

template <typename T>
__global__ void Q4ChunkGatedDeltaRuleBuildQScaledChunkKernel(
    const T *q, const T *g, T *qScaled,
    int chunks, int ci, int chunk_size, int kdim, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t inner = (size_t)chunk_size * kdim;
        size_t bh = idx / inner;
        size_t rem = idx % inner;
        size_t t = rem / kdim;
        size_t kd = rem % kdim;
        size_t gIdx = ((bh * chunks + (size_t)ci) * chunk_size + t);
        size_t qIdx = gIdx * kdim + kd;
        qScaled[idx] = Q4CudaFloatToValue<T>(
            Q4CudaValueToFloat(q[qIdx]) * expf(Q4CudaValueToFloat(g[gIdx])));
    }
}

// Qwen4's float32 prefill needs both scaled Q and transposed/scaled K before
// the recurrent GEMMs.  They read the same cumulative-decay row, so produce
// them together without changing any GEMM or state-update arithmetic.
template <typename T>
__global__ void Q4ChunkGatedDeltaRuleBuildQKScaledChunkKernel(
    const T *q, const T *k, const T *g,
    T *qScaled, T *kScaledTrans, float *gLastExp,
    int chunks, int ci, int chunkSize, int kdim, size_t total) {
    const size_t index =
        (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }
    const size_t inner = (size_t)chunkSize * kdim;
    const size_t bh = index / inner;
    const size_t remainder = index % inner;
    const int token = (int)(remainder / kdim);
    const int kd = (int)(remainder % kdim);
    const size_t gBase = (bh * chunks + ci) * chunkSize;
    const float decay = Q4CudaValueToFloat(g[gBase + token]);
    const float last =
        Q4CudaValueToFloat(g[gBase + chunkSize - 1]);
    const size_t source = gBase * kdim + (size_t)token * kdim + kd;
    qScaled[index] = Q4CudaFloatToValue<T>(
        Q4CudaValueToFloat(q[source]) * expf(decay));
    kScaledTrans[bh * inner + (size_t)kd * chunkSize + token] =
        Q4CudaFloatToValue<T>(
            Q4CudaValueToFloat(k[source]) * expf(last - decay));
    if (remainder == 0) {
        gLastExp[bh] = expf(last);
    }
}

template <typename T>
__global__ void Q4ChunkGatedDeltaRuleBuildChunkScaleKernel(
    const T *g, float *gScale, float *gLastExp,
    int bhCount, int chunks, int chunk_size, int ci) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = bhCount * chunk_size;
    if (idx < total) {
        int bh = idx / chunk_size;
        int t = idx % chunk_size;
        int base = (bh * chunks + ci) * chunk_size;
        float last = Q4CudaValueToFloat(g[base + chunk_size - 1]);
        gScale[idx] = expf(last - Q4CudaValueToFloat(g[base + t]));
        if (t == 0) {
            gLastExp[bh] = expf(last);
        }
    }
}

template <typename T>
__global__ void Q4ChunkGatedDeltaRuleScaleStateKernel(
    T *state, const float *gLastExp,
    int stateSize, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int bh = idx / stateSize;
        state[idx] = Q4CudaFloatToValue<T>(
            Q4CudaValueToFloat(state[idx]) * gLastExp[bh]);
    }
}

__global__ void Q4ChunkGatedDeltaRuleScaleStateHalf2Kernel(
    half2 *state, const float *gLastExp,
    int stateSizeHalf2, size_t totalHalf2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < totalHalf2) {
        int bh = idx / stateSizeHalf2;
        float2 value = __half22float2(state[idx]);
        float scale = gLastExp[bh];
        state[idx] = __floats2half2_rn(value.x * scale, value.y * scale);
    }
}

static void Q4ChunkGatedDeltaRuleScaleStateHalf(
    half *state, const float *gLastExp,
    int stateSize, size_t total, int threads) {
    if ((stateSize & 1) == 0 &&
        (reinterpret_cast<uintptr_t>(state) & (alignof(half2) - 1)) == 0) {
        int stateSizeHalf2 = stateSize / 2;
        size_t totalHalf2 = total / 2;
        int blocks = (int)((totalHalf2 + threads - 1) / threads);
        Q4ChunkGatedDeltaRuleScaleStateHalf2Kernel
            <<<blocks, threads>>>(
                reinterpret_cast<half2 *>(state), gLastExp,
                stateSizeHalf2, totalHalf2);
    } else {
        int blocks = (int)((total + threads - 1) / threads);
        Q4ChunkGatedDeltaRuleScaleStateKernel<half>
            <<<blocks, threads>>>(
                state, gLastExp, stateSize, total);
    }
}

template <typename T>
__global__ void Q4ChunkGatedDeltaRuleBuildKScaledTransKernel(
    const T *k, const float *gScale, T *kScaledTrans,
    int chunks, int ci, int chunk_size, int kdim, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t inner = (size_t)kdim * chunk_size;
        int bh = idx / inner;
        int rem = idx % inner;
        int kd = rem / chunk_size;
        int t = rem % chunk_size;
        size_t src = ((((size_t)bh * chunks + ci) * chunk_size + t) * kdim + kd);
        kScaledTrans[idx] = Q4CudaFloatToValue<T>(
            Q4CudaValueToFloat(k[src]) * gScale[(size_t)bh * chunk_size + t]);
    }
}

// Precompute several independent chunks at once while keeping the recurrent
// GEMMs and their half-precision state commits in the original chunk order.
// The destination uses a fixed window stride so each chunk remains a regular
// strided-batched GEMM operand, including the shorter final window.
template <typename T>
__global__ void Q4ChunkGatedDeltaRuleBuildQScaledWindowKernel(
    const T *q, const T *g, T *qScaled,
    int chunks, int chunkStart, int windowChunks, int windowCapacity,
    int chunkSize, int kdim, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t chunkStride = (size_t)chunkSize * kdim;
    const size_t bhWindowStride = (size_t)windowChunks * chunkStride;
    size_t bh = idx / bhWindowStride;
    size_t rem = idx % bhWindowStride;
    int localChunk = (int)(rem / chunkStride);
    rem %= chunkStride;
    int token = (int)(rem / kdim);
    int kd = (int)(rem % kdim);
    size_t gIdx = ((bh * chunks + chunkStart + localChunk) * chunkSize +
                   token);
    size_t dst = ((bh * windowCapacity + localChunk) * chunkSize + token) *
                 kdim + kd;
    qScaled[dst] = Q4CudaFloatToValue<T>(
        Q4CudaValueToFloat(q[gIdx * kdim + kd]) *
        expf(Q4CudaValueToFloat(g[gIdx])));
}

__global__ void Q4ChunkGatedDeltaRuleBuildQScaledWindowHalf2Kernel(
    const half2 *q, const half *g, half2 *qScaled,
    int chunks, int chunkStart, int windowChunks, int windowCapacity,
    int chunkSize, int kdim, size_t totalHalf2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalHalf2) {
        return;
    }
    int kdimHalf2 = kdim / 2;
    size_t chunkStride = (size_t)chunkSize * kdimHalf2;
    size_t bhWindowStride = (size_t)windowChunks * chunkStride;
    size_t bh = idx / bhWindowStride;
    size_t rem = idx % bhWindowStride;
    int localChunk = (int)(rem / chunkStride);
    rem %= chunkStride;
    int token = (int)(rem / kdimHalf2);
    int kdHalf2 = (int)(rem % kdimHalf2);
    size_t gIdx = ((bh * chunks + chunkStart + localChunk) * chunkSize +
                   token);
    size_t src = gIdx * kdimHalf2 + kdHalf2;
    size_t dst =
        ((bh * windowCapacity + localChunk) * chunkSize + token) *
            kdimHalf2 +
        kdHalf2;
    float2 value = __half22float2(q[src]);
    float scale = expf(__half2float(g[gIdx]));
    qScaled[dst] =
        __floats2half2_rn(value.x * scale, value.y * scale);
}

template <typename T>
__global__ void Q4ChunkGatedDeltaRuleBuildScaleWindowKernel(
    const T *g, float *gScale, float *gLastExp,
    int bhCount, int chunks, int chunkStart, int windowChunks,
    int windowCapacity, int chunkSize) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bhCount * windowChunks * chunkSize;
    if (idx >= total) {
        return;
    }
    size_t bhWindowStride = (size_t)windowChunks * chunkSize;
    int bh = (int)(idx / bhWindowStride);
    size_t rem = idx % bhWindowStride;
    int localChunk = (int)(rem / chunkSize);
    int token = (int)(rem % chunkSize);
    size_t gBase = ((size_t)bh * chunks + chunkStart + localChunk) *
                   chunkSize;
    float last = Q4CudaValueToFloat(g[gBase + chunkSize - 1]);
    gScale[((size_t)bh * windowCapacity + localChunk) * chunkSize + token] =
        expf(last - Q4CudaValueToFloat(g[gBase + token]));
    if (token == 0) {
        gLastExp[(size_t)localChunk * bhCount + bh] = expf(last);
    }
}

template <typename T>
__global__ void Q4ChunkGatedDeltaRuleBuildKScaledTransWindowKernel(
    const T *k, const float *gScale, T *kScaledTrans,
    int chunks, int chunkStart, int windowChunks, int windowCapacity,
    int chunkSize, int kdim, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t chunkStride = (size_t)kdim * chunkSize;
    const size_t bhWindowStride = (size_t)windowChunks * chunkStride;
    size_t bh = idx / bhWindowStride;
    size_t rem = idx % bhWindowStride;
    int localChunk = (int)(rem / chunkStride);
    rem %= chunkStride;
    int kd = (int)(rem / chunkSize);
    int token = (int)(rem % chunkSize);
    size_t src = (((bh * chunks + chunkStart + localChunk) * chunkSize +
                   token) * kdim + kd);
    size_t dst = ((bh * windowCapacity + localChunk) * kdim + kd) *
                 chunkSize + token;
    size_t scaleIdx = ((bh * windowCapacity + localChunk) * chunkSize +
                       token);
    kScaledTrans[dst] = Q4CudaFloatToValue<T>(
        Q4CudaValueToFloat(k[src]) * gScale[scaleIdx]);
}

__global__ void Q4ChunkGatedDeltaRuleBuildKScaledTransWindowHalf2Kernel(
    const half *k, const float *gScale, half2 *kScaledTrans,
    int chunks, int chunkStart, int windowChunks, int windowCapacity,
    int chunkSize, int kdim, size_t totalHalf2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalHalf2) {
        return;
    }
    int chunkSizeHalf2 = chunkSize / 2;
    size_t chunkStride = (size_t)kdim * chunkSizeHalf2;
    size_t bhWindowStride = (size_t)windowChunks * chunkStride;
    size_t bh = idx / bhWindowStride;
    size_t rem = idx % bhWindowStride;
    int localChunk = (int)(rem / chunkStride);
    rem %= chunkStride;
    int kd = (int)(rem / chunkSizeHalf2);
    int tokenHalf2 = (int)(rem % chunkSizeHalf2);
    int token = tokenHalf2 * 2;
    size_t src =
        ((bh * chunks + chunkStart + localChunk) * chunkSize + token) *
            kdim +
        kd;
    size_t scaleIdx =
        (bh * windowCapacity + localChunk) * chunkSize + token;
    float value0 = __half2float(k[src]) * gScale[scaleIdx];
    float value1 =
        __half2float(k[src + kdim]) * gScale[scaleIdx + 1];
    size_t dst =
        ((bh * windowCapacity + localChunk) * kdim + kd) *
            chunkSizeHalf2 +
        tokenHalf2;
    kScaledTrans[dst] = __floats2half2_rn(value0, value1);
}

static void Q4ChunkGatedDeltaRuleBatchedMatMul(
    const void *input0, const void *input1, void *output,
    q4core::DataType dataType,
    int batch, int n, int m, int k,
    long long stride0, long long stride1, long long strideOut,
    float alpha, float beta) {
    auto q4CublasHandle = getQ4CublasHandle();
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

    if (dataType == q4core::DataType::FLOAT32) {
        status = cublasSgemmStridedBatched(q4CublasHandle,
                                           CUBLAS_OP_N, CUBLAS_OP_N,
                                           k, n, m, &alpha,
                                           (const float*)input1, k, stride1,
                                           (const float*)input0, m, stride0,
                                           &beta,
                                           (float*)output, k, strideOut, batch);
    } else if (dataType == q4core::DataType::FLOAT16) {
        half hAlpha = __float2half(alpha);
        half hBeta = __float2half(beta);
        status = cublasHgemmStridedBatched(q4CublasHandle,
                                           CUBLAS_OP_N, CUBLAS_OP_N,
                                           k, n, m, &hAlpha,
                                           (const half*)input1, k, stride1,
                                           (const half*)input0, m, stride0,
                                           &hBeta,
                                           (half*)output, k, strideOut, batch);
    } else {
        printf("Error: unsupported data type in Q4ChunkGatedDeltaRuleBatchedMatMul.\n");
        throw("unsupported data type");
    }

    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("status = %d\n", (int)status);
        printf("batch = %d, n = %d, m = %d, k = %d\n", batch, n, m, k);
        printf("Error: cublas error in ChunkGatedDeltaRule batched matmul.\n");
        throw("cublas error");
    }
}

template <typename T, typename StateT, typename ScratchT, int BV, int BK>
__global__ void Q4ChunkGatedDeltaRulePrefillHKernel(
    const T *k, const T *v, const T *g, const T *k_cumdecay,
    ScratchT *h_states, ScratchT *v_new_store,
    StateT *last_recurrent_state,
    int batch, int heads, int chunks, int chunk_size, int kdim, int vdim) {
    int vTile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / heads, h = bh % heads;
    int vStart = vTile * BV;
    if (b >= batch || h >= heads || vStart >= vdim) {
        return;
    }

    int tid = threadIdx.x;
    extern __shared__ float shared_mem[];
    float *stateTile = shared_mem;                         // [kdim, BV]
    float *vNewTile = stateTile + kdim * BV;              // [chunk_size, BV]
    float *tempTile = vNewTile + chunk_size * BV;         // [chunk_size, BK]
    float *gScale = tempTile + chunk_size * BK;           // [chunk_size]

    const size_t chunkStrideK = (size_t)chunk_size * kdim;
    const size_t chunkStrideV = (size_t)chunk_size * vdim;
    const size_t chunkStrideG = (size_t)chunk_size;
    const size_t headBaseK = ((size_t)b * heads + h) * chunks * chunkStrideK;
    const size_t headBaseV = ((size_t)b * heads + h) * chunks * chunkStrideV;
    const size_t headBaseG = ((size_t)b * heads + h) * chunks * chunkStrideG;
    const size_t stateBase = ((size_t)b * heads + h) * kdim * vdim;

    for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
        int kd = idx / BV;
        int vo = idx % BV;
        int vcol = vStart + vo;
        stateTile[idx] = (vcol < vdim) ? Q4CudaValueToFloat(last_recurrent_state[stateBase + (size_t)kd * vdim + vcol]) : 0.0f;
    }
    __syncthreads();

    for (int ci = 0; ci < chunks; ci++) {
        const T *kChunk = k + (size_t)ci * chunkStrideK + headBaseK;
        const T *vChunk = v + (size_t)ci * chunkStrideV + headBaseV;
        const T *gChunk = g + (size_t)ci * chunkStrideG + headBaseG;
        const T *kCumChunk = k_cumdecay + (size_t)ci * chunkStrideK + headBaseK;
        ScratchT *hChunk = h_states + ((((size_t)b * heads + h) * chunks + ci) * kdim * vdim + vStart);
        ScratchT *vNewChunk = v_new_store + ((((size_t)b * heads + h) * chunks + ci) * chunkStrideV + vStart);

        for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
            int kd = idx / BV;
            int vo = idx % BV;
            int vcol = vStart + vo;
            if (vcol < vdim) {
                hChunk[(size_t)kd * vdim + vo] =
                    Q4CudaFloatToValue<ScratchT>(stateTile[idx]);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
            int t = idx / BV;
            int vo = idx % BV;
            int vcol = vStart + vo;
            vNewTile[idx] = (vcol < vdim) ? Q4CudaValueToFloat(vChunk[t * vdim + vcol]) : 0.0f;
        }
        __syncthreads();

        for (int ks = 0; ks < kdim; ks += BK) {
            int curBK = min(BK, kdim - ks);
            for (int idx = tid; idx < chunk_size * curBK; idx += blockDim.x) {
                int t = idx / curBK;
                int kk = idx % curBK;
                tempTile[t * BK + kk] = Q4CudaValueToFloat(kCumChunk[t * kdim + ks + kk]);
            }
            __syncthreads();

            for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
                int t = idx / BV;
                int vo = idx % BV;
                float sum = 0.0f;
                #pragma unroll
                for (int kk = 0; kk < BK; kk++) {
                    if (kk < curBK) {
                        sum += tempTile[t * BK + kk] * stateTile[(ks + kk) * BV + vo];
                    }
                }
                vNewTile[idx] -= sum;
            }
            __syncthreads();
        }

        float gLast = Q4CudaValueToFloat(gChunk[chunk_size - 1]);
        float gLastExp = expf(gLast);
        for (int idx = tid; idx < chunk_size; idx += blockDim.x) {
            gScale[idx] = expf(gLast - Q4CudaValueToFloat(gChunk[idx]));
        }
        __syncthreads();

        for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
            int t = idx / BV;
            int vo = idx % BV;
            int vcol = vStart + vo;
            if (vcol < vdim) {
                vNewChunk[t * vdim + vo] =
                    Q4CudaFloatToValue<ScratchT>(vNewTile[idx]);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
            stateTile[idx] *= gLastExp;
        }
        __syncthreads();

        for (int ks = 0; ks < kdim; ks += BK) {
            int curBK = min(BK, kdim - ks);
            for (int idx = tid; idx < chunk_size * curBK; idx += blockDim.x) {
                int t = idx / curBK;
                int kk = idx % curBK;
                tempTile[t * BK + kk] = Q4CudaValueToFloat(kChunk[t * kdim + ks + kk]) * gScale[t];
            }
            __syncthreads();

            for (int idx = tid; idx < curBK * BV; idx += blockDim.x) {
                int kk = idx / BV;
                int vo = idx % BV;
                float update = 0.0f;
                #pragma unroll
                for (int t = 0; t < chunk_size; t++) {
                    update += tempTile[t * BK + kk] * vNewTile[t * BV + vo];
                }
                stateTile[(ks + kk) * BV + vo] += update;
            }
            __syncthreads();
        }
    }

    for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
        int kd = idx / BV;
        int vo = idx % BV;
        int vcol = vStart + vo;
        if (vcol < vdim) {
            last_recurrent_state[stateBase + (size_t)kd * vdim + vcol] =
                Q4CudaFloatToValue<StateT>(stateTile[idx]);
        }
    }
}

template <typename T, typename ScratchT, int BV>
__global__ void Q4ChunkGatedDeltaRulePrefillOKernel(
    const T *q, const T *g, const T *attn,
    const ScratchT *h_states, const ScratchT *v_new_store,
    T *core_attn_out,
    int batch, int heads, int chunks, int chunk_size, int kdim, int vdim) {
    int vTile = blockIdx.x;
    int ci = blockIdx.y;
    int bh = blockIdx.z;
    int b = bh / heads, h = bh % heads;
    int vStart = vTile * BV;
    if (b >= batch || h >= heads || ci >= chunks || vStart >= vdim) {
        return;
    }

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warpCount = (blockDim.x + 31) >> 5;
    const unsigned int warpMask = 0xffffffffu;
    extern __shared__ float shared_mem[];
    float *hTile = shared_mem;                            // [kdim, BV]
    float *vNewTile = hTile + kdim * BV;                 // [chunk_size, BV]

    const size_t chunkStrideQ = (size_t)chunk_size * kdim;
    const size_t chunkStrideV = (size_t)chunk_size * vdim;
    const size_t chunkStrideG = (size_t)chunk_size;
    const size_t chunkStrideAttn = (size_t)chunk_size * chunk_size;
    const size_t headBaseQ = ((size_t)b * heads + h) * chunks * chunkStrideQ;
    const size_t headBaseG = ((size_t)b * heads + h) * chunks * chunkStrideG;
    const size_t headBaseAttn = ((size_t)b * heads + h) * chunks * chunkStrideAttn;
    const T *qChunk = q + (size_t)ci * chunkStrideQ + headBaseQ;
    const T *gChunk = g + (size_t)ci * chunkStrideG + headBaseG;
    const T *attnChunk = attn + (size_t)ci * chunkStrideAttn + headBaseAttn;
    const ScratchT *hChunk = h_states + ((((size_t)b * heads + h) * chunks + ci) * kdim * vdim + vStart);
    const ScratchT *vNewChunk = v_new_store + ((((size_t)b * heads + h) * chunks + ci) * chunkStrideV + vStart);
    T *outChunk = core_attn_out + ((((size_t)b * heads + h) * chunks + ci) * chunk_size * vdim + vStart);

    for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
        int kd = idx / BV;
        int vo = idx % BV;
        int vcol = vStart + vo;
        hTile[idx] = (vcol < vdim) ? Q4CudaValueToFloat(hChunk[(size_t)kd * vdim + vo]) : 0.0f;
    }

    for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
        int t = idx / BV;
        int vo = idx % BV;
        int vcol = vStart + vo;
        vNewTile[idx] = (vcol < vdim) ? Q4CudaValueToFloat(vNewChunk[t * vdim + vo]) : 0.0f;
    }
    __syncthreads();

    for (int t = warp; t < chunk_size; t += warpCount) {
        int vcol = vStart + lane;
        if (vcol < vdim) {
            float gExp = 0.0f;
            if (lane == 0) {
                gExp = expf(Q4CudaValueToFloat(gChunk[t]));
            }
            gExp = __shfl_sync(warpMask, gExp, 0);

            float sum = 0.0f;
            for (int kd = 0; kd < kdim; kd++) {
                float qValue = 0.0f;
                if (lane == 0) {
                    qValue = Q4CudaValueToFloat(qChunk[t * kdim + kd]);
                }
                qValue = __shfl_sync(warpMask, qValue, 0);
                sum += qValue * hTile[(size_t)kd * BV + lane];
            }
            sum *= gExp;

            const T *attnRow = attnChunk + (size_t)t * chunk_size;
            for (int j = 0; j < chunk_size; j++) {
                float attnValue = 0.0f;
                if (lane == 0) {
                    attnValue = Q4CudaValueToFloat(attnRow[j]);
                }
                attnValue = __shfl_sync(warpMask, attnValue, 0);
                sum += attnValue * vNewTile[j * BV + lane];
            }
            outChunk[t * vdim + lane] = Q4CudaFloatToValue<T>(sum);
        }
    }
}

template <typename T, int BV, int BK>
__global__ void Q4ChunkGatedDeltaRuleVarlenPrefillHKernel(
    const T *k, const T *v, const T *g, const T *k_cumdecay,
    const T *last_recurrent_state, T *next_recurrent_state,
    const int *chunk_offsets, T *h_states, T *v_new_store,
    int key_heads, int heads, int total_chunks,
    int chunk_size, int kdim, int vdim) {
    int vTile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / heads, h = bh % heads;
    int keyHead = h * key_heads / heads;
    int vStart = vTile * BV;
    if (h >= heads || vStart >= vdim) {
        return;
    }

    int tid = threadIdx.x;
    extern __shared__ float shared_mem[];
    float *stateTile = shared_mem;                         // [kdim, BV]
    float *vNewTile = stateTile + kdim * BV;              // [chunk_size, BV]
    float *tempTile = vNewTile + chunk_size * BV;         // [chunk_size, BK]
    float *gScale = tempTile + chunk_size * BK;           // [chunk_size]

    const size_t chunkStrideK = (size_t)chunk_size * kdim;
    const size_t chunkStrideV = (size_t)chunk_size * vdim;
    const size_t chunkStrideG = (size_t)chunk_size;
    const size_t headBaseK =
        (size_t)keyHead * total_chunks * chunkStrideK;
    const size_t headBaseKCum =
        (size_t)h * total_chunks * chunkStrideK;
    const size_t headBaseV = (size_t)h * total_chunks * chunkStrideV;
    const size_t headBaseG = (size_t)h * total_chunks * chunkStrideG;
    const size_t stateBase = (size_t)bh * kdim * vdim;

    for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
        int kd = idx / BV;
        int vo = idx % BV;
        int vcol = vStart + vo;
        stateTile[idx] = vcol < vdim
            ? Q4CudaValueToFloat(
                  last_recurrent_state[stateBase + (size_t)kd * vdim + vcol])
            : 0.0f;
    }
    __syncthreads();

    int chunkBegin = chunk_offsets[b];
    int chunkEnd = chunk_offsets[b + 1];
    for (int ci = chunkBegin; ci < chunkEnd; ci++) {
        const T *kChunk = k + (size_t)ci * chunkStrideK + headBaseK;
        const T *vChunk = v + (size_t)ci * chunkStrideV + headBaseV;
        const T *gChunk = g + (size_t)ci * chunkStrideG + headBaseG;
        const T *kCumChunk =
            k_cumdecay + (size_t)ci * chunkStrideK + headBaseKCum;
        T *hChunk = h_states +
            ((size_t)h * total_chunks + ci) * kdim * vdim + vStart;
        T *vNewChunk = v_new_store +
            ((size_t)h * total_chunks + ci) * chunkStrideV + vStart;

        for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
            int kd = idx / BV;
            int vo = idx % BV;
            int vcol = vStart + vo;
            if (vcol < vdim) {
                hChunk[(size_t)kd * vdim + vo] =
                    Q4CudaFloatToValue<T>(stateTile[idx]);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
            int t = idx / BV;
            int vo = idx % BV;
            int vcol = vStart + vo;
            vNewTile[idx] = vcol < vdim
                ? Q4CudaValueToFloat(vChunk[t * vdim + vcol])
                : 0.0f;
        }
        __syncthreads();

        for (int ks = 0; ks < kdim; ks += BK) {
            int curBK = min(BK, kdim - ks);
            for (int idx = tid; idx < chunk_size * curBK;
                 idx += blockDim.x) {
                int t = idx / curBK;
                int kk = idx % curBK;
                tempTile[t * BK + kk] = Q4CudaValueToFloat(
                    kCumChunk[t * kdim + ks + kk]);
            }
            __syncthreads();
            for (int idx = tid; idx < chunk_size * BV;
                 idx += blockDim.x) {
                int t = idx / BV;
                int vo = idx % BV;
                float sum = 0.0f;
#pragma unroll
                for (int kk = 0; kk < BK; kk++) {
                    if (kk < curBK) {
                        sum += tempTile[t * BK + kk] *
                               stateTile[(ks + kk) * BV + vo];
                    }
                }
                vNewTile[idx] -= sum;
            }
            __syncthreads();
        }

        float gLast =
            Q4CudaValueToFloat(gChunk[chunk_size - 1]);
        float gLastExp = expf(gLast);
        for (int idx = tid; idx < chunk_size; idx += blockDim.x) {
            gScale[idx] =
                expf(gLast - Q4CudaValueToFloat(gChunk[idx]));
        }
        __syncthreads();

        for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
            int t = idx / BV;
            int vo = idx % BV;
            int vcol = vStart + vo;
            if (vcol < vdim) {
                vNewChunk[t * vdim + vo] =
                    Q4CudaFloatToValue<T>(vNewTile[idx]);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
            stateTile[idx] *= gLastExp;
        }
        __syncthreads();

        for (int ks = 0; ks < kdim; ks += BK) {
            int curBK = min(BK, kdim - ks);
            for (int idx = tid; idx < chunk_size * curBK;
                 idx += blockDim.x) {
                int t = idx / curBK;
                int kk = idx % curBK;
                tempTile[t * BK + kk] =
                    Q4CudaValueToFloat(
                        kChunk[t * kdim + ks + kk]) * gScale[t];
            }
            __syncthreads();
            for (int idx = tid; idx < curBK * BV; idx += blockDim.x) {
                int kk = idx / BV;
                int vo = idx % BV;
                float update = 0.0f;
#pragma unroll
                for (int t = 0; t < chunk_size; t++) {
                    update += tempTile[t * BK + kk] *
                              vNewTile[t * BV + vo];
                }
                stateTile[(ks + kk) * BV + vo] += update;
            }
            __syncthreads();
        }
    }

    for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
        int kd = idx / BV;
        int vo = idx % BV;
        int vcol = vStart + vo;
        if (vcol < vdim) {
            next_recurrent_state[stateBase + (size_t)kd * vdim + vcol] =
                Q4CudaFloatToValue<T>(stateTile[idx]);
        }
    }
}

template <typename T, int BV>
__global__ void Q4ChunkGatedDeltaRuleVarlenPrefillOKernel(
    const T *q, const T *g, const T *attn, const T *decay_mask,
    const T *h_states, const T *v_new_store, T *core_attn_out,
    const int *chunk_token_bases, const int *chunk_valid_tokens,
    int total_tokens, int key_heads, int heads, int total_chunks,
    int chunk_size, int kdim, int vdim, bool apply_decay_mask) {
    int vTile = blockIdx.x;
    int ci = blockIdx.y;
    int h = blockIdx.z;
    int keyHead = h * key_heads / heads;
    int vStart = vTile * BV;
    if (h >= heads || ci >= total_chunks || vStart >= vdim) {
        return;
    }

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warpCount = (blockDim.x + 31) >> 5;
    const unsigned int warpMask = 0xffffffffu;
    extern __shared__ float shared_mem[];
    float *hTile = shared_mem;                            // [kdim, BV]
    float *vNewTile = hTile + kdim * BV;                 // [chunk_size, BV]

    const size_t chunkStrideQ = (size_t)chunk_size * kdim;
    const size_t chunkStrideV = (size_t)chunk_size * vdim;
    const size_t chunkStrideG = (size_t)chunk_size;
    const size_t chunkStrideAttn = (size_t)chunk_size * chunk_size;
    const size_t headBaseQ =
        (size_t)keyHead * total_chunks * chunkStrideQ;
    const size_t headBaseG = (size_t)h * total_chunks * chunkStrideG;
    const size_t headBaseAttn =
        (size_t)keyHead * total_chunks * chunkStrideAttn;
    const size_t headBaseDecay =
        (size_t)h * total_chunks * chunkStrideAttn;
    const T *qChunk = q + (size_t)ci * chunkStrideQ + headBaseQ;
    const T *gChunk = g + (size_t)ci * chunkStrideG + headBaseG;
    const T *attnChunk =
        attn + (size_t)ci * chunkStrideAttn + headBaseAttn;
    const T *decayChunk = apply_decay_mask
        ? decay_mask + (size_t)ci * chunkStrideAttn + headBaseDecay
        : nullptr;
    const T *hChunk = h_states +
        ((size_t)h * total_chunks + ci) * kdim * vdim + vStart;
    const T *vNewChunk = v_new_store +
        ((size_t)h * total_chunks + ci) * chunkStrideV + vStart;
    int tokenBase = chunk_token_bases[ci];
    int validTokens = chunk_valid_tokens[ci];

    for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
        int kd = idx / BV;
        int vo = idx % BV;
        int vcol = vStart + vo;
        hTile[idx] = vcol < vdim
            ? Q4CudaValueToFloat(hChunk[(size_t)kd * vdim + vo])
            : 0.0f;
    }
    for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
        int t = idx / BV;
        int vo = idx % BV;
        int vcol = vStart + vo;
        vNewTile[idx] = vcol < vdim
            ? Q4CudaValueToFloat(vNewChunk[t * vdim + vo])
            : 0.0f;
    }
    __syncthreads();

    for (int t = warp; t < validTokens; t += warpCount) {
        int vcol = vStart + lane;
        if (vcol < vdim) {
            float gExp = 0.0f;
            if (lane == 0) {
                gExp = expf(Q4CudaValueToFloat(gChunk[t]));
            }
            gExp = __shfl_sync(warpMask, gExp, 0);
            float sum = 0.0f;
            for (int kd = 0; kd < kdim; kd++) {
                float qValue = 0.0f;
                if (lane == 0) {
                    qValue =
                        Q4CudaValueToFloat(qChunk[t * kdim + kd]);
                }
                qValue = __shfl_sync(warpMask, qValue, 0);
                sum += qValue * hTile[(size_t)kd * BV + lane];
            }
            sum *= gExp;
            const T *attnRow = attnChunk + (size_t)t * chunk_size;
            for (int j = 0; j < chunk_size; j++) {
                float attnValue = 0.0f;
                if (lane == 0) {
                    attnValue = Q4CudaValueToFloat(attnRow[j]);
                    if (apply_decay_mask) {
                        attnValue = j <= t
                            ? Q4CudaValueToFloat(
                                  Q4CudaFloatToValue<T>(
                                      attnValue * Q4CudaValueToFloat(
                                          decayChunk[(size_t)t *
                                              chunk_size + j])))
                            : 0.0f;
                    }
                }
                attnValue = __shfl_sync(warpMask, attnValue, 0);
                sum += attnValue * vNewTile[j * BV + lane];
            }
            int outputToken = tokenBase + t;
            if (outputToken < total_tokens) {
                core_attn_out[
                    ((size_t)outputToken * heads + h) * vdim +
                    vStart + lane] = Q4CudaFloatToValue<T>(sum);
            }
        }
    }
}

namespace {
struct Q4ChunkGdnVarlenScratch {
    void *h = nullptr;
    void *vNew = nullptr;
    void *nextState = nullptr;
    size_t hBytes = 0;
    size_t vNewBytes = 0;
    size_t stateBytes = 0;
};

static bool Q4EnsureChunkGdnVarlenScratch(
    size_t hBytes, size_t vNewBytes, size_t stateBytes,
    Q4ChunkGdnVarlenScratch *&scratch) {
    thread_local static std::map<int, Q4ChunkGdnVarlenScratch> scratches;
    int device = Q4CudaGetDevice();
    Q4ChunkGdnVarlenScratch &cached = scratches[device];
    if (cached.hBytes < hBytes || cached.vNewBytes < vNewBytes ||
        cached.stateBytes < stateBytes) {
        if (cached.h != nullptr || cached.vNew != nullptr ||
            cached.nextState != nullptr) {
            Q4CudaSyncCurrentThreadStream();
        }
        if (cached.h != nullptr) Q4CudaFree(cached.h);
        if (cached.vNew != nullptr) Q4CudaFree(cached.vNew);
        if (cached.nextState != nullptr) Q4CudaFree(cached.nextState);
        cached = Q4ChunkGdnVarlenScratch();
        cached.h = Q4CudaMalloc(hBytes);
        cached.vNew = Q4CudaMalloc(vNewBytes);
        cached.nextState = Q4CudaMalloc(stateBytes);
        if (cached.h == nullptr || cached.vNew == nullptr ||
            cached.nextState == nullptr) {
            if (cached.h != nullptr) Q4CudaFree(cached.h);
            if (cached.vNew != nullptr) Q4CudaFree(cached.vNew);
            if (cached.nextState != nullptr) Q4CudaFree(cached.nextState);
            cached = Q4ChunkGdnVarlenScratch();
            return false;
        }
        cached.hBytes = hBytes;
        cached.vNewBytes = vNewBytes;
        cached.stateBytes = stateBytes;
    }
    scratch = &cached;
    return true;
}
}

bool Q4ChunkGatedDeltaRuleVarlenPrefillNative(
    q4core::Data &q, q4core::Data &k, q4core::Data &v,
    q4core::Data &g, q4core::Data &attn,
    q4core::Data &k_cumdecay, q4core::Data &last_recurrent_state,
    const std::vector<int> &seqLens, q4core::Data &core_attn_out,
    const q4core::Data *decay_mask, bool apply_decay_mask) {
    if (seqLens.empty() || q.dataDevice != q4core::DataDevice::CUDA ||
        q.dataType != q4core::DataType::FLOAT16 ||
        k.dataType != q4core::DataType::FLOAT16 ||
        v.dataType != q4core::DataType::FLOAT16 ||
        g.dataType != q4core::DataType::FLOAT16 ||
        attn.dataType != q4core::DataType::FLOAT16 ||
        k_cumdecay.dataType != q4core::DataType::FLOAT16 ||
        last_recurrent_state.dataType != q4core::DataType::FLOAT16 ||
        (apply_decay_mask &&
         (decay_mask == nullptr ||
          decay_mask->dataType != q4core::DataType::FLOAT16 ||
          decay_mask->cudaData == nullptr)) ||
        q.cudaData == nullptr || k.cudaData == nullptr ||
        v.cudaData == nullptr || g.cudaData == nullptr ||
        attn.cudaData == nullptr || k_cumdecay.cudaData == nullptr ||
        last_recurrent_state.cudaData == nullptr ||
        q.dims.size() != 5 || q.dims[0] != 1 || k.dims != q.dims) {
        return false;
    }
    int batch = (int)seqLens.size();
    int keyHeads = q.dims[1];
    int heads = v.dims.size() == 5 ? v.dims[1] : 0;
    int totalChunks = q.dims[2];
    int chunkSize = q.dims[3];
    int kdim = q.dims[4];
    int vdim = v.dims.size() == 5 ? v.dims[4] : 0;
    if (keyHeads <= 0 || heads < keyHeads || heads % keyHeads != 0 ||
        totalChunks <= 0 || chunkSize != 64 ||
        kdim != 128 || vdim != 128 ||
        v.dims != std::vector<int>({1, heads, totalChunks, chunkSize, vdim}) ||
        g.dims != std::vector<int>({1, heads, totalChunks, chunkSize}) ||
        attn.dims !=
            std::vector<int>({1, keyHeads, totalChunks,
                              chunkSize, chunkSize}) ||
        (apply_decay_mask && decay_mask->dims !=
            std::vector<int>({1, heads, totalChunks,
                              chunkSize, chunkSize})) ||
        k_cumdecay.dims !=
            std::vector<int>({1, heads, totalChunks, chunkSize, kdim}) ||
        last_recurrent_state.dims !=
            std::vector<int>({batch, heads, kdim, vdim})) {
        return false;
    }
    Q4CudaRaggedGdnMetadataView metadata;
    if (!Q4CudaGetRaggedGdnMetadata(
            seqLens, chunkSize, metadata) ||
        metadata.totalChunks != totalChunks) {
        return false;
    }

    int device = -1;
    if (!Q4CudaResolveDataDeviceId(q, device) ||
        Q4CudaGetDevice() != device ||
        !Q4CudaDataCanShareDevice(q, k) ||
        !Q4CudaDataCanShareDevice(q, v) ||
        !Q4CudaDataCanShareDevice(q, g) ||
        !Q4CudaDataCanShareDevice(q, attn) ||
        !Q4CudaDataCanShareDevice(q, k_cumdecay) ||
        !Q4CudaDataCanShareDevice(q, last_recurrent_state) ||
        (apply_decay_mask &&
         !Q4CudaDataCanShareDevice(q, *decay_mask))) {
        return false;
    }

    core_attn_out.dataType = q4core::DataType::FLOAT16;
    core_attn_out.Resize({1, metadata.totalTokens, heads, vdim});
    core_attn_out.ToDevice(
        q4core::DataDevice::CUDA, std::vector<int>{device});
    core_attn_out.Allocate(false);
    if (core_attn_out.cudaData == nullptr ||
        !Q4CudaDataHasDenseStrides(core_attn_out)) {
        return false;
    }

    size_t hBytes =
        (size_t)heads * totalChunks * kdim * vdim * sizeof(half);
    size_t vNewBytes =
        (size_t)heads * totalChunks * chunkSize * vdim * sizeof(half);
    size_t stateBytes =
        (size_t)batch * heads * kdim * vdim * sizeof(half);
    Q4ChunkGdnVarlenScratch *scratch = nullptr;
    if (!Q4EnsureChunkGdnVarlenScratch(
            hBytes, vNewBytes, stateBytes, scratch)) {
        return false;
    }
    constexpr int BVH = 32;
    constexpr int BKH = 64;
    constexpr int BVO = 32;
    int threadsH = 256;
    int threadsO = 256;
    size_t sharedH =
        (size_t)(kdim * BVH + chunkSize * BVH +
                 chunkSize * BKH + chunkSize) * sizeof(float);
    size_t sharedO =
        (size_t)(kdim * BVO + chunkSize * BVO) * sizeof(float);
    dim3 gridH((vdim + BVH - 1) / BVH, batch * heads);
    dim3 gridO((vdim + BVO - 1) / BVO, totalChunks, heads);
    Q4ChunkGatedDeltaRuleVarlenPrefillHKernel<half, BVH, BKH>
        <<<gridH, threadsH, sharedH, cudaStreamPerThread>>>(
            (const half*)k.cudaData, (const half*)v.cudaData,
            (const half*)g.cudaData, (const half*)k_cumdecay.cudaData,
            (const half*)last_recurrent_state.cudaData,
            (half*)scratch->nextState, metadata.chunkOffsets,
            (half*)scratch->h, (half*)scratch->vNew,
            keyHeads, heads, totalChunks, chunkSize, kdim, vdim);
    cudaError_t hState = cudaGetLastError();
    if (hState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error in packed varlen GDN H fallback.", hState);
        return false;
    }
    Q4ChunkGatedDeltaRuleVarlenPrefillOKernel<half, BVO>
        <<<gridO, threadsO, sharedO, cudaStreamPerThread>>>(
            (const half*)q.cudaData, (const half*)g.cudaData,
            (const half*)attn.cudaData,
            apply_decay_mask ? (const half*)decay_mask->cudaData : nullptr,
            (const half*)scratch->h,
            (const half*)scratch->vNew, (half*)core_attn_out.cudaData,
            metadata.chunkTokenBases, metadata.chunkValidTokens,
            metadata.totalTokens, keyHeads, heads, totalChunks,
            chunkSize, kdim, vdim, apply_decay_mask);
    cudaError_t oState = cudaGetLastError();
    if (oState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error in packed varlen GDN O fallback.", oState);
        return false;
    }
    cudaError_t commitState = cudaMemcpyAsync(
        last_recurrent_state.cudaData, scratch->nextState, stateBytes,
        cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    if (commitState != cudaSuccess) {
        checkCudaErrors(
            "Error: CUDA error committing packed varlen GDN state.",
            commitState);
        return false;
    }
    return true;
}

void Q4ChunkGatedDeltaRulePrefill(q4core::Data &q, q4core::Data &k, q4core::Data &v,
    q4core::Data &g, q4core::Data &attn, q4core::Data &k_cumdecay,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out) {
    int batch = q.dims[0];
    int heads = q.dims[1];
    int chunks = q.dims[2];
    int chunk_size = q.dims[3];
    int kdim = q.dims[4];
    int vdim = v.dims[4];

    core_attn_out.dataType = v.dataType;
    core_attn_out.dataDevice = v.dataDevice;
    core_attn_out.dataDeviceIds = v.dataDeviceIds;
    core_attn_out.Resize({batch, heads, chunks, chunk_size, vdim});
    core_attn_out.Allocate();

    size_t unitBytes = ((size_t)v.unitSize + v.unitSizeDiv - 1) / v.unitSizeDiv;
    long long bhCount = (long long)batch * heads;
    long long stateStride = (long long)kdim * vdim;
    long long qChunkStride = (long long)chunk_size * kdim;
    long long vChunkStride = (long long)chunk_size * vdim;
    long long attnChunkStride = (long long)chunk_size * chunk_size;
    const bool matchingActivations =
        k.dataType == q.dataType && v.dataType == q.dataType &&
        g.dataType == q.dataType && attn.dataType == q.dataType &&
        k_cumdecay.dataType == q.dataType;
    const bool mixedFloatState =
        q.dataType == q4core::DataType::FLOAT16 &&
        matchingActivations &&
        last_recurrent_state.dataType == q4core::DataType::FLOAT32;
    const bool matchingState =
        matchingActivations &&
        last_recurrent_state.dataType == q.dataType;
    q4core::Q4Check(
        matchingState || mixedFloatState,
        "CUDA chunk GDN prefill expects matching activations and either a "
        "matching state or float32 state with float16 activations.\n");
    bool useBatchedGemm = !mixedFloatState &&
                          (q.dataType == q4core::DataType::FLOAT32 ||
                           q.dataType == q4core::DataType::FLOAT16);
    const bool combineQKScale =
        q.dataType == q4core::DataType::FLOAT32 &&
        k.dataType == q4core::DataType::FLOAT32 &&
        g.dataType == q4core::DataType::FLOAT32 &&
        chunk_size == 64 && kdim == 128 && vdim == 128;

    // Half GDN keeps its exact per-chunk cuBLAS arithmetic, but independent
    // Q/K/decay preparation can be amortized across a small window.  Bound the
    // temporary storage so this remains usable on GPUs with less free memory.
    int chunkWindowCapacity = 1;
    if (useBatchedGemm &&
        q.dataType == q4core::DataType::FLOAT16 && chunks > 1) {
        constexpr int preferredWindowChunks = 32;
        constexpr size_t windowScratchBudget = (size_t)64 << 20;
        size_t scratchBytesPerChunk =
            (size_t)bhCount *
                (qChunkStride + (long long)kdim * chunk_size +
                 vChunkStride) * unitBytes +
            (size_t)bhCount * (chunk_size + 1) * sizeof(float);
        size_t budgetChunks = windowScratchBudget / scratchBytesPerChunk;
        if (budgetChunks > 1) {
            chunkWindowCapacity = std::min(
                chunks, (int)std::min(budgetChunks,
                                      (size_t)preferredWindowChunks));
        }
    }
    const bool useChunkWindow = chunkWindowCapacity > 1;

    size_t hElems = (size_t)batch * heads * chunks * kdim * vdim;
    size_t vNewElems = useBatchedGemm
        ? (size_t)bhCount * chunkWindowCapacity * vChunkStride
        : (size_t)batch * heads * chunks * chunk_size * vdim;
    size_t scratchUnitBytes = unitBytes;
    void *hData = useBatchedGemm ? nullptr :
        Q4CudaMalloc(hElems * scratchUnitBytes);
    void *vNewData = useBatchedGemm ? nullptr :
        Q4CudaMalloc(vNewElems * scratchUnitBytes);

    void *qData = Q4CudaPrepareInput(q);
    void *kData = Q4CudaPrepareInput(k);
    void *vData = Q4CudaPrepareInput(v);
    void *gData = Q4CudaPrepareInput(g);
    void *attnData = Q4CudaPrepareInput(attn);
    void *kCumData = Q4CudaPrepareInput(k_cumdecay);
    void *stateData = Q4CudaPrepareInput(last_recurrent_state);
    void *outData = Q4CudaPrepareOutput(core_attn_out);
    void *qScaledData = nullptr;
    void *kScaledTransData = nullptr;
    float *gScaleData = nullptr;
    float *gLastExpData = nullptr;

    if (useBatchedGemm) {
        size_t qScaledElems = (size_t)bhCount * chunkWindowCapacity *
                              qChunkStride;
        size_t stateElems = (size_t)bhCount * stateStride;
        size_t kScaledTransElems = (size_t)bhCount * chunkWindowCapacity *
                                   kdim * chunk_size;
        auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
        size_t vBytes = aligned(vNewElems * scratchUnitBytes);
        size_t qBytes = aligned(qScaledElems * unitBytes);
        size_t kBytes = aligned(kScaledTransElems * unitBytes);
        size_t gBytes = combineQKScale ? 0 : aligned(
            (size_t)bhCount * chunkWindowCapacity * chunk_size * sizeof(float));
        size_t lastBytes = aligned((size_t)bhCount * chunkWindowCapacity * sizeof(float));
        // GDN and full attention run sequentially on the same worker stream.
        // The cuBLAS handle has a separate workspace; borrow the attention
        // float arena without changing the chunk window or GEMM arithmetic.
        uint8_t *scratch = (uint8_t *)Q4BorrowCudaTempBuffer(
            vBytes + qBytes + kBytes + gBytes + lastBytes, nullptr, nullptr);
        q4core::Q4Check(scratch != nullptr,
                               "CUDA chunk GDN workspace allocation failed.\n");
        vNewData = scratch;
        qScaledData = scratch + vBytes;
        kScaledTransData = scratch + vBytes + qBytes;
        if (gBytes) gScaleData = (float *)(scratch + vBytes + qBytes + kBytes);
        gLastExpData = (float *)(scratch + vBytes + qBytes + kBytes + gBytes);

        const int threads = 256;
        int stateScaleBlocks = (int)((stateElems + threads - 1) / threads);
        long long outStride = (long long)chunks * vChunkStride;
        long long scratchQStride =
            (long long)chunkWindowCapacity * qChunkStride;
        long long scratchVStride =
            (long long)chunkWindowCapacity * vChunkStride;
        long long scratchKStride =
            (long long)chunkWindowCapacity * kdim * chunk_size;
        for (int windowStart = 0; windowStart < chunks;
             windowStart += chunkWindowCapacity) {
            int windowChunks = std::min(chunkWindowCapacity,
                                        chunks - windowStart);
            if (useChunkWindow) {
                size_t qWindowElems =
                    (size_t)bhCount * windowChunks * qChunkStride;
                size_t scaleWindowElems =
                    (size_t)bhCount * windowChunks * chunk_size;
                size_t kWindowElems =
                    (size_t)bhCount * windowChunks * kdim * chunk_size;
                int scaleWindowBlocks =
                    (int)((scaleWindowElems + threads - 1) / threads);
                bool useHalf2Q = (kdim & 1) == 0 &&
                    (reinterpret_cast<uintptr_t>(qData) &
                     (alignof(half2) - 1)) == 0 &&
                    (reinterpret_cast<uintptr_t>(qScaledData) &
                     (alignof(half2) - 1)) == 0;
                if (useHalf2Q) {
                    size_t qWindowHalf2 = qWindowElems / 2;
                    int qWindowBlocks = (int)(
                        (qWindowHalf2 + threads - 1) / threads);
                    Q4ChunkGatedDeltaRuleBuildQScaledWindowHalf2Kernel
                        <<<qWindowBlocks, threads>>>(
                            (const half2*)qData, (const half*)gData,
                            (half2*)qScaledData, chunks, windowStart,
                            windowChunks, chunkWindowCapacity, chunk_size,
                            kdim, qWindowHalf2);
                } else {
                    int qWindowBlocks = (int)(
                        (qWindowElems + threads - 1) / threads);
                    Q4ChunkGatedDeltaRuleBuildQScaledWindowKernel<half>
                        <<<qWindowBlocks, threads>>>(
                            (const half*)qData, (const half*)gData,
                            (half*)qScaledData, chunks, windowStart,
                            windowChunks, chunkWindowCapacity, chunk_size,
                            kdim, qWindowElems);
                }
                Q4ChunkGatedDeltaRuleBuildScaleWindowKernel<half>
                    <<<scaleWindowBlocks, threads>>>(
                        (const half*)gData, gScaleData, gLastExpData,
                        (int)bhCount, chunks, windowStart, windowChunks,
                        chunkWindowCapacity, chunk_size);
                bool useHalf2K = (chunk_size & 1) == 0 &&
                    (reinterpret_cast<uintptr_t>(kData) &
                     (alignof(half2) - 1)) == 0 &&
                    (reinterpret_cast<uintptr_t>(kScaledTransData) &
                     (alignof(half2) - 1)) == 0;
                if (useHalf2K) {
                    size_t kWindowHalf2 = kWindowElems / 2;
                    int kWindowBlocks = (int)(
                        (kWindowHalf2 + threads - 1) / threads);
                    Q4ChunkGatedDeltaRuleBuildKScaledTransWindowHalf2Kernel
                        <<<kWindowBlocks, threads>>>(
                            (const half*)kData, gScaleData,
                            (half2*)kScaledTransData, chunks, windowStart,
                            windowChunks, chunkWindowCapacity, chunk_size,
                            kdim, kWindowHalf2);
                } else {
                    int kWindowBlocks = (int)(
                        (kWindowElems + threads - 1) / threads);
                    Q4ChunkGatedDeltaRuleBuildKScaledTransWindowKernel<half>
                        <<<kWindowBlocks, threads>>>(
                            (const half*)kData, gScaleData,
                            (half*)kScaledTransData, chunks, windowStart,
                            windowChunks, chunkWindowCapacity, chunk_size,
                            kdim, kWindowElems);
                }

                uint8_t *vWindow = (uint8_t*)vData +
                    (size_t)windowStart * vChunkStride * unitBytes;
                cudaError_t cudaState = cudaMemcpy2DAsync(
                    vNewData, (size_t)scratchVStride * unitBytes,
                    vWindow, (size_t)chunks * vChunkStride * unitBytes,
                    (size_t)windowChunks * vChunkStride * unitBytes,
                    bhCount, cudaMemcpyDeviceToDevice, 0);
                checkCudaErrors(
                    "Error: CUDA error when gathering GDN v window!",
                    cudaState);
            }

            for (int localChunk = 0; localChunk < windowChunks;
                 localChunk++) {
                int ci = windowStart + localChunk;
                uint8_t *kCumSlice = (uint8_t*)kCumData +
                    (size_t)ci * qChunkStride * unitBytes;
                uint8_t *vSlice = (uint8_t*)vData +
                    (size_t)ci * vChunkStride * unitBytes;
                uint8_t *attnSlice = (uint8_t*)attnData +
                    (size_t)ci * attnChunkStride * unitBytes;
                uint8_t *outSlice = (uint8_t*)outData +
                    (size_t)ci * vChunkStride * unitBytes;
                uint8_t *qScaledSlice = (uint8_t*)qScaledData +
                    (size_t)localChunk * qChunkStride * unitBytes;
                uint8_t *kScaledTransSlice =
                    (uint8_t*)kScaledTransData +
                    (size_t)localChunk * kdim * chunk_size * unitBytes;
                uint8_t *vNewSlice = (uint8_t*)vNewData +
                    (size_t)localChunk * vChunkStride * unitBytes;
                float *gLastExpSlice =
                    gLastExpData + (size_t)localChunk * bhCount;

                if (!useChunkWindow) {
                    size_t qChunkElems = (size_t)bhCount * qChunkStride;
                    int qScaleBlocks =
                        (int)((qChunkElems + threads - 1) / threads);
                    if (combineQKScale) {
                        Q4ChunkGatedDeltaRuleBuildQKScaledChunkKernel<float>
                            <<<qScaleBlocks, threads>>>(
                                (const float*)qData, (const float*)kData,
                                (const float*)gData, (float*)qScaledData,
                                (float*)kScaledTransData, gLastExpData,
                                chunks, ci, chunk_size, kdim,
                                qChunkElems);
                    } else if (q.dataType == q4core::DataType::FLOAT32) {
                        Q4ChunkGatedDeltaRuleBuildQScaledChunkKernel<float>
                            <<<qScaleBlocks, threads>>>(
                                (float*)qData, (float*)gData,
                                (float*)qScaledData, chunks, ci, chunk_size,
                                kdim, qChunkElems);
                    } else {
                        Q4ChunkGatedDeltaRuleBuildQScaledChunkKernel<half>
                            <<<qScaleBlocks, threads>>>(
                                (half*)qData, (half*)gData,
                                (half*)qScaledData, chunks, ci, chunk_size,
                                kdim, qChunkElems);
                    }

                    cudaError_t cudaState = cudaMemcpy2DAsync(
                        vNewData, (size_t)vChunkStride * unitBytes,
                        vSlice, (size_t)chunks * vChunkStride * unitBytes,
                        (size_t)vChunkStride * unitBytes, bhCount,
                        cudaMemcpyDeviceToDevice, 0);
                    checkCudaErrors(
                        "Error: CUDA error when gathering chunk v data!",
                        cudaState);
                }

                Q4ChunkGatedDeltaRuleBatchedMatMul(
                    kCumSlice, stateData, vNewSlice, q.dataType,
                    (int)bhCount, chunk_size, kdim, vdim,
                    (long long)chunks * qChunkStride, stateStride,
                    scratchVStride, -1.0f, 1.0f);

                Q4ChunkGatedDeltaRuleBatchedMatMul(
                    qScaledSlice, stateData, outSlice, q.dataType,
                    (int)bhCount, chunk_size, kdim, vdim,
                    scratchQStride, stateStride, outStride,
                    1.0f, 0.0f);

                Q4ChunkGatedDeltaRuleBatchedMatMul(
                    attnSlice, vNewSlice, outSlice, q.dataType,
                    (int)bhCount, chunk_size, chunk_size, vdim,
                    (long long)chunks * attnChunkStride, scratchVStride,
                    outStride, 1.0f, 1.0f);

                if (combineQKScale) {
                    Q4ChunkGatedDeltaRuleScaleStateKernel<float>
                        <<<stateScaleBlocks, threads>>>(
                            (float*)stateData, gLastExpSlice,
                            (int)stateStride, stateElems);
                } else if (!useChunkWindow) {
                    int chunkScaleBlocks = (int)(
                        ((size_t)bhCount * chunk_size + threads - 1) /
                        threads);
                    size_t kChunkElems =
                        (size_t)bhCount * kdim * chunk_size;
                    int kScaleBlocks =
                        (int)((kChunkElems + threads - 1) / threads);
                    if (q.dataType == q4core::DataType::FLOAT32) {
                        Q4ChunkGatedDeltaRuleBuildChunkScaleKernel<float>
                            <<<chunkScaleBlocks, threads>>>(
                                (float*)gData, gScaleData, gLastExpData,
                                (int)bhCount, chunks, chunk_size, ci);
                        Q4ChunkGatedDeltaRuleScaleStateKernel<float>
                            <<<stateScaleBlocks, threads>>>(
                                (float*)stateData, gLastExpData,
                                (int)stateStride, stateElems);
                        Q4ChunkGatedDeltaRuleBuildKScaledTransKernel<float>
                            <<<kScaleBlocks, threads>>>(
                                (float*)kData, gScaleData,
                                (float*)kScaledTransData, chunks, ci,
                                chunk_size, kdim, kChunkElems);
                    } else {
                        Q4ChunkGatedDeltaRuleBuildChunkScaleKernel<half>
                            <<<chunkScaleBlocks, threads>>>(
                                (half*)gData, gScaleData, gLastExpData,
                                (int)bhCount, chunks, chunk_size, ci);
                        Q4ChunkGatedDeltaRuleScaleStateHalf(
                            (half*)stateData, gLastExpData,
                            (int)stateStride, stateElems, threads);
                        Q4ChunkGatedDeltaRuleBuildKScaledTransKernel<half>
                            <<<kScaleBlocks, threads>>>(
                                (half*)kData, gScaleData,
                                (half*)kScaledTransData, chunks, ci,
                                chunk_size, kdim, kChunkElems);
                    }
                } else {
                    Q4ChunkGatedDeltaRuleScaleStateHalf(
                        (half*)stateData, gLastExpSlice,
                        (int)stateStride, stateElems, threads);
                }

                Q4ChunkGatedDeltaRuleBatchedMatMul(
                    kScaledTransSlice, vNewSlice, stateData, q.dataType,
                    (int)bhCount, kdim, chunk_size, vdim,
                    scratchKStride, scratchVStride, stateStride,
                    1.0f, 1.0f);
            }
        }
    } else {
        const int BVHSmall = 16;
        const int BVHLarge = 32;
        const int BVO = 32;
        const int BKHSmall = 32;
        const int BKHLarge = 64;
        const size_t maxDynamicSharedMem = 48 * 1024;
        bool useSmallBVH = vdim <= 64;
        int bvh = useSmallBVH ? BVHSmall : BVHLarge;
        size_t sharedMemSizeHSmallBK = (size_t)(kdim * bvh + chunk_size * bvh + chunk_size * BKHSmall + chunk_size) * sizeof(float);
        size_t sharedMemSizeHLargeBK = (size_t)(kdim * bvh + chunk_size * bvh + chunk_size * BKHLarge + chunk_size) * sizeof(float);
        bool useLargeBKH = chunk_size == 64 && sharedMemSizeHLargeBK <= maxDynamicSharedMem;
        dim3 gridH(useSmallBVH ? (vdim + BVHSmall - 1) / BVHSmall : (vdim + BVHLarge - 1) / BVHLarge, batch * heads);
        dim3 gridO((vdim + BVO - 1) / BVO, chunks, batch * heads);
        int threadsPerBlockH = 256;
        int threadsPerBlockO = chunk_size >= 64 ? 256 : 128;
        size_t sharedMemSizeH = useLargeBKH ? sharedMemSizeHLargeBK : sharedMemSizeHSmallBK;
        size_t sharedMemSizeO = (size_t)(kdim * BVO + chunk_size * BVO) * sizeof(float);

        if (mixedFloatState && useSmallBVH) {
            if (useLargeBKH) {
                Q4ChunkGatedDeltaRulePrefillHKernel<half, float, half, BVHSmall, BKHLarge><<<gridH, threadsPerBlockH, sharedMemSizeH>>>(
                    (half*)kData, (half*)vData, (half*)gData, (half*)kCumData,
                    (half*)hData, (half*)vNewData, (float*)stateData,
                    batch, heads, chunks, chunk_size, kdim, vdim);
            } else {
                Q4ChunkGatedDeltaRulePrefillHKernel<half, float, half, BVHSmall, BKHSmall><<<gridH, threadsPerBlockH, sharedMemSizeH>>>(
                    (half*)kData, (half*)vData, (half*)gData, (half*)kCumData,
                    (half*)hData, (half*)vNewData, (float*)stateData,
                    batch, heads, chunks, chunk_size, kdim, vdim);
            }
        } else if (mixedFloatState) {
            if (useLargeBKH) {
                Q4ChunkGatedDeltaRulePrefillHKernel<half, float, half, BVHLarge, BKHLarge><<<gridH, threadsPerBlockH, sharedMemSizeH>>>(
                    (half*)kData, (half*)vData, (half*)gData, (half*)kCumData,
                    (half*)hData, (half*)vNewData, (float*)stateData,
                    batch, heads, chunks, chunk_size, kdim, vdim);
            } else {
                Q4ChunkGatedDeltaRulePrefillHKernel<half, float, half, BVHLarge, BKHSmall><<<gridH, threadsPerBlockH, sharedMemSizeH>>>(
                    (half*)kData, (half*)vData, (half*)gData, (half*)kCumData,
                    (half*)hData, (half*)vNewData, (float*)stateData,
                    batch, heads, chunks, chunk_size, kdim, vdim);
            }
        } else if (useSmallBVH) {
            if (useLargeBKH) {
                Q4ChunkGatedDeltaRulePrefillHKernel<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, BVHSmall, BKHLarge><<<gridH, threadsPerBlockH, sharedMemSizeH>>>(
                    (__nv_bfloat16*)kData, (__nv_bfloat16*)vData, (__nv_bfloat16*)gData, (__nv_bfloat16*)kCumData,
                    (__nv_bfloat16*)hData, (__nv_bfloat16*)vNewData, (__nv_bfloat16*)stateData,
                    batch, heads, chunks, chunk_size, kdim, vdim);
            } else {
                Q4ChunkGatedDeltaRulePrefillHKernel<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, BVHSmall, BKHSmall><<<gridH, threadsPerBlockH, sharedMemSizeH>>>(
                    (__nv_bfloat16*)kData, (__nv_bfloat16*)vData, (__nv_bfloat16*)gData, (__nv_bfloat16*)kCumData,
                    (__nv_bfloat16*)hData, (__nv_bfloat16*)vNewData, (__nv_bfloat16*)stateData,
                    batch, heads, chunks, chunk_size, kdim, vdim);
            }
        } else {
            if (useLargeBKH) {
                Q4ChunkGatedDeltaRulePrefillHKernel<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, BVHLarge, BKHLarge><<<gridH, threadsPerBlockH, sharedMemSizeH>>>(
                    (__nv_bfloat16*)kData, (__nv_bfloat16*)vData, (__nv_bfloat16*)gData, (__nv_bfloat16*)kCumData,
                    (__nv_bfloat16*)hData, (__nv_bfloat16*)vNewData, (__nv_bfloat16*)stateData,
                    batch, heads, chunks, chunk_size, kdim, vdim);
            } else {
                Q4ChunkGatedDeltaRulePrefillHKernel<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, BVHLarge, BKHSmall><<<gridH, threadsPerBlockH, sharedMemSizeH>>>(
                    (__nv_bfloat16*)kData, (__nv_bfloat16*)vData, (__nv_bfloat16*)gData, (__nv_bfloat16*)kCumData,
                    (__nv_bfloat16*)hData, (__nv_bfloat16*)vNewData, (__nv_bfloat16*)stateData,
                    batch, heads, chunks, chunk_size, kdim, vdim);
            }
        }
        if (mixedFloatState) {
            Q4ChunkGatedDeltaRulePrefillOKernel<half, half, BVO><<<gridO, threadsPerBlockO, sharedMemSizeO>>>(
                (half*)qData, (half*)gData, (half*)attnData,
                (half*)hData, (half*)vNewData, (half*)outData,
                batch, heads, chunks, chunk_size, kdim, vdim);
        } else {
            Q4ChunkGatedDeltaRulePrefillOKernel<__nv_bfloat16, __nv_bfloat16, BVO><<<gridO, threadsPerBlockO, sharedMemSizeO>>>(
                (__nv_bfloat16*)qData, (__nv_bfloat16*)gData, (__nv_bfloat16*)attnData,
                (__nv_bfloat16*)hData, (__nv_bfloat16*)vNewData, (__nv_bfloat16*)outData,
                batch, heads, chunks, chunk_size, kdim, vdim);
        }
    }

    Q4CudaFinishInput(q, qData);
    Q4CudaFinishInput(k, kData);
    Q4CudaFinishInput(v, vData);
    Q4CudaFinishInput(g, gData);
    Q4CudaFinishInput(attn, attnData);
    Q4CudaFinishInput(k_cumdecay, kCumData);
    Q4CudaFinishInput(last_recurrent_state, stateData);
    Q4CudaFinishOutput(core_attn_out, outData);
    if (hData != nullptr) Q4CudaFree(hData);
    if (!useBatchedGemm && vNewData != nullptr) Q4CudaFree(vNewData);
}

void Q4PickInput(uint8_t *input, uint8_t *partInput, int rows, int cols, int *cudaIndex) {
    for (int i = 0; i < rows; i++) {
        int index = cudaIndex[i];
        for (int j = 0; j < cols; j++) {
            partInput[i * cols + j] = input[index * cols + j];
        }
    }
}

// CUDA Kernel 函数
// 每个线程负责搬运一个 uint8_t 元素
__global__ void Q4PickInputKernel(uint8_t *input, uint8_t *partInput, int rows, int cols, int *index) {
    // blockIdx.y 对应行索引 i
    int row = blockIdx.y;
    // blockIdx.x * blockDim.x + threadIdx.x 对应列索引 j
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    // 边界检查：防止越界访问
    if (row < rows && col < cols) {
        // 读取该行在源数据中对应的真实行号
        int srcRow = index[row];
        
        // 计算扁平化的内存偏移量
        // 使用 long long 防止在大模型显存较大时 int32 溢出
        long long dstOffset = (long long)row * cols + col;
        long long srcOffset = (long long)srcRow * cols + col;
        // 执行拷贝
        partInput[dstOffset] = input[srcOffset];
    }
}

__global__ void Q4PickInputKernelVec16(const uint4 *__restrict__ input,
                                            uint4 *__restrict__ partInput,
                                            int rows, int cols16, int *index) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols16) {
        int srcRow = index[row];
        partInput[(size_t)row * cols16 + col] = input[(size_t)srcRow * cols16 + col];
    }
}

// Host 调用函数
void Q4CudaPickInput(uint8_t *input, uint8_t *partInput, int rows, int cols, int *index) {
    // 设定 Block 大小：256 是通过是一个比较通用的高性能值
    dim3 block(256);
    if ((cols & 15) == 0 &&
        (((uintptr_t)input | (uintptr_t)partInput) & 15) == 0) {
        int cols16 = cols / 16;
        dim3 grid((cols16 + 255) / 256, rows);
        Q4PickInputKernelVec16<<<grid, block>>>(
            (const uint4*)input, (uint4*)partInput, rows, cols16, index);
        return;
    }
    // 设定 Grid 大小：
    // x 维度：覆盖所有列 (cols)，向上取整除以 256
    // y 维度：覆盖所有行 (rows)
    dim3 grid((cols + 255) / 256, rows);
    // 启动 Kernel
    Q4PickInputKernel<<<grid, block>>>(input, partInput, rows, cols, index);
}

// CUDA Kernel 函数
// 每个线程负责一个 float 元素的计算和累加
__global__ void Q4PickOutputKernel(float *partOutput, float *output, int rows, int cols, int *index, float *scales) {
    // blockIdx.y 对应行索引 i (partOutput 中的行)
    int i = blockIdx.y;
    // blockIdx.x * blockDim.x + threadIdx.x 对应列索引 j
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    // 边界检查
    if (i < rows && j < cols) {
        // 获取目标行号 idx 和 缩放因子 sca
        int idx = index[i];
        float sca = scales[i];
        // 计算扁平化的内存偏移量
        // 使用 long long 防止大模型显存地址溢出
        long long srcOffset = (long long)i * cols + j;
        long long dstOffset = (long long)idx * cols + j;
        // 执行 CPU 逻辑: output[idx * cols + j] += sca * partOutput[i * cols + j];
        // 注意：这里假设 index 映射的目标行通常是唯一的（在 LLM Batch 推理中通常如此）。
        // 如果多个 i 映射到同一个 idx，这里存在竞争冒险，但在 fastq4 上下文中通常是 Scatter 操作。
        output[dstOffset] += sca * partOutput[srcOffset];
    }
}
// Host 调用函数
void Q4CudaPickOutputFloat(float *partOutput, float *output, int rows, int cols, int *index, float *scales) {
    // 设定 Block 大小：使用 256 作为通用高性能值
    dim3 block(256);
    
    // 设定 Grid 大小：
    // x 维度：覆盖所有列 (cols)，向上取整
    // y 维度：覆盖所有行 (rows)
    dim3 grid((cols + 255) / 256, rows);
    // 启动 Kernel
    Q4PickOutputKernel<<<grid, block>>>(partOutput, output, rows, cols, index, scales);
}

// CUDA Kernel 函数
// 每个线程负责一个 float 元素的计算和累加
__global__ void Q4PickOutputKernel(half *partOutput, half *output, int rows, int cols, int *index, float *scales) {
    // blockIdx.y 对应行索引 i (partOutput 中的行)
    int i = blockIdx.y;
    // blockIdx.x * blockDim.x + threadIdx.x 对应列索引 j
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    // 边界检查
    if (i < rows && j < cols) {
        // 获取目标行号 idx 和 缩放因子 sca
        int idx = index[i];
        float sca = scales[i];
        // 计算扁平化的内存偏移量
        // 使用 long long 防止大模型显存地址溢出
        long long srcOffset = (long long)i * cols + j;
        long long dstOffset = (long long)idx * cols + j;
        // 执行 CPU 逻辑: output[idx * cols + j] += sca * partOutput[i * cols + j];
        // 注意：这里假设 index 映射的目标行通常是唯一的（在 LLM Batch 推理中通常如此）。
        // 如果多个 i 映射到同一个 idx，这里存在竞争冒险，但在 fastq4 上下文中通常是 Scatter 操作。
        output[dstOffset] = (half)((float)output[dstOffset] + sca * (float)partOutput[srcOffset]);
    }
}

__global__ void Q4PickOutputHalf2Kernel(const half2 *__restrict__ partOutput,
                                             half2 *__restrict__ output,
                                             int rows, int cols2, int *index, float *scales) {
    int i = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows && j < cols2) {
        int idx = index[i];
        float scale = scales[i];
        half2 src = partOutput[(size_t)i * cols2 + j];
        half2 dst = output[(size_t)idx * cols2 + j];
        float2 src2 = __half22float2(src);
        float2 dst2 = __half22float2(dst);
        output[(size_t)idx * cols2 + j] = __floats2half2_rn(dst2.x + scale * src2.x,
                                                            dst2.y + scale * src2.y);
    }
}

// CUDA Kernel 函数
// 每个线程负责一个 bfloat16 元素的计算和累加
__global__ void Q4PickOutputKernel(__nv_bfloat16 *partOutput, __nv_bfloat16 *output, int rows, int cols, int *index, float *scales) {
    // blockIdx.y 对应行索引 i (partOutput 中的行)
    int i = blockIdx.y;
    // blockIdx.x * blockDim.x + threadIdx.x 对应列索引 j
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    // 边界检查
    if (i < rows && j < cols) {
        // 获取目标行号 idx 和 缩放因子 sca
        int idx = index[i];
        float sca = scales[i];
        // 计算扁平化的内存偏移量
        // 使用 long long 防止大模型显存地址溢出
        long long srcOffset = (long long)i * cols + j;
        long long dstOffset = (long long)idx * cols + j;
        // 执行逻辑: output[idx * cols + j] += sca * partOutput[i * cols + j];
        // 注意：这里假设 index 映射的目标行通常是唯一的（在 LLM Batch 推理中通常如此）。
        // 如果多个 i 映射到同一个 idx，这里存在竞争冒险，但在 fastq4 上下文中通常是 Scatter 操作。
        output[dstOffset] = (__nv_bfloat16)((float)output[dstOffset] + sca * (float)partOutput[srcOffset]);
    }
}

// Host 调用函数
void Q4CudaPickOutput(uint8_t *partOutput, uint8_t *output, int rows, int cols, int *index, float *scales, q4core::DataType dataType) {
    // 设定 Block 大小：使用 256 作为通用高性能值
    dim3 block(256);
    
    // 设定 Grid 大小：
    // x 维度：覆盖所有列 (cols)，向上取整
    // y 维度：覆盖所有行 (rows)
    dim3 grid((cols + 255) / 256, rows);
    // 启动 Kernel
    if (dataType == q4core::DataType::FLOAT32) {
        Q4PickOutputKernel<<<grid, block>>>((float*)partOutput, (float*)output, rows, cols, index, scales);
    } else if (dataType == q4core::DataType::FLOAT16) {
        if ((cols & 1) == 0 &&
            (((uintptr_t)partOutput | (uintptr_t)output) & 3) == 0) {
            int cols2 = cols / 2;
            dim3 grid2((cols2 + 255) / 256, rows);
            Q4PickOutputHalf2Kernel<<<grid2, block>>>(
                (const half2*)partOutput, (half2*)output, rows, cols2, index, scales);
            return;
        }
        Q4PickOutputKernel<<<grid, block>>>((half*)partOutput, (half*)output, rows, cols, index, scales);
    } else if (dataType == q4core::DataType::BFLOAT16) {
        Q4PickOutputKernel<<<grid, block>>>((__nv_bfloat16*)partOutput, (__nv_bfloat16*)output, rows, cols, index, scales);
    } else {
        printf("Q4CudaPickOutput Error: datatype error.\n");
        exit(0);
    }
}


// Compose already captured segments without recapturing model execution.
// Child graph nodes preserve each segment's internal stream dependencies.
extern "C" bool Q4CudaGraphCompose(const void *const *children, int count,
                                         void **outGraph, void **outExec) {
    if (!children || count <= 0 || !outGraph || !outExec) return false;
    *outGraph = nullptr;
    *outExec = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t previous = nullptr;
    cudaError_t result = cudaGraphCreate(&graph, 0);
    auto child = [&](int i) { return reinterpret_cast<cudaGraph_t>(const_cast<void *>(children[i])); };
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
    cudaGraph_t experts = nullptr, tail = nullptr;
    if (result == cudaSuccess && count == 3 && Q4CudaRuntimeArch() == 75)
        q4_moe_soa_sm75::FuseDraftBoundary(child(1), child(2), experts, tail);
#endif
    for (int i = 0; i < count && result == cudaSuccess; ++i) {
        cudaGraphNode_t next = nullptr;
        cudaGraph_t part = child(i);
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
        if (experts && i == 1) part = experts;
        if (tail && i == 2) part = tail;
#endif
        result = cudaGraphAddChildGraphNode(&next, graph,
            previous ? &previous : nullptr, previous ? 1 : 0, part);
        previous = next;
    }
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
    if (experts) cudaGraphDestroy(experts);
    if (tail) cudaGraphDestroy(tail);
#endif
    if (result == cudaSuccess) result = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (result != cudaSuccess) {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        // Composition is optional. Consume its CUDA error before the caller
        // resumes ordinary kernels, which check the thread's last error.
        cudaGetLastError();
        return false;
    }
    *outGraph = graph;
    *outExec = exec;
    return true;
}

// Insert a prepared child at the current stream's exact dependency frontier.
// The child owns no host callbacks; its caller arms any CPU mailbox at replay.
bool Q4CudaGraphAppendChild(const void *child) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
    if (!child) return false;
    cudaStreamCaptureStatus status;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t *deps = nullptr;
    size_t count = 0;
    cudaGraphNode_t node = nullptr;
    if (Q4CudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, &graph, &deps, &count) != cudaSuccess ||
        status != cudaStreamCaptureStatusActive) return false;
    if (cudaGraphAddChildGraphNode(&node, graph, deps, count,
            reinterpret_cast<cudaGraph_t>(const_cast<void *>(child))) != cudaSuccess) return false;
    return Q4CudaStreamUpdateCaptureDependencies(cudaStreamPerThread, &node, 1,
        cudaStreamSetCaptureDependencies) == cudaSuccess;
#else
    return false;
#endif
}

__global__ void Q4ApplyTokenMaskKernel(float *logits, const uint32_t *mask, int vocab) {
    logits += (size_t)blockIdx.y * vocab;
    mask += (size_t)blockIdx.y * ((vocab + 31) / 32);
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token < vocab && !(mask[token / 32] & (uint32_t(1) << (token % 32))))
        logits[token] = -CUDART_INF_F;
}

void Q4CudaApplyTokenMask(float *logits, const uint32_t *mask, int vocab) {
    static thread_local q4core::Data storage(q4core::INT32);
    storage.ToDevice(q4core::DataDevice::CUDA, {Q4CudaGetDevice()}, false);
    storage.Resize({(vocab + 31) / 32});
    storage.Allocate(false);
    Q4CudaCopyFromHostToDevice(storage.cudaData, const_cast<uint32_t *>(mask), storage.GetBytes());
    Q4ApplyTokenMaskKernel<<<(vocab + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        logits, (const uint32_t *)storage.cudaData, vocab);
    checkCudaErrors("Error applying tool token mask", cudaGetLastError());
}

bool Q4CudaApplyTokenMasks(float *logits, const uint32_t *const *masks, int rows, int vocab) {
    if (rows <= 0 || rows > 65535 || vocab <= 0 || !logits || !masks) return false;
    struct Workspace { q4core::Data device{q4core::INT32}; std::vector<uint32_t> host; };
    static thread_local std::map<int, Workspace> workspaces;
    const int device = Q4CudaGetDevice(), words = (vocab + 31) / 32;
    auto &w = workspaces[device];
    w.host.resize((size_t)rows * words);
    for (int row = 0; row < rows; ++row) {
        auto *dst = w.host.data() + (size_t)row * words;
        if (masks[row]) std::memcpy(dst, masks[row], (size_t)words * sizeof(uint32_t));
        else std::fill(dst, dst + words, UINT32_MAX);
    }
    w.device.ToDevice(q4core::CUDA, {device}, false);
    w.device.Resize({rows, words}); w.device.Allocate(false);
    Q4CudaCopyFromHostToDevice(w.device.cudaData, w.host.data(), w.host.size() * sizeof(uint32_t));
    Q4ApplyTokenMaskKernel<<<dim3((vocab + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(
        logits, (const uint32_t *)w.device.cudaData, vocab);
    checkCudaErrors("Error applying batched tool token masks", cudaGetLastError());
    return true;
}

namespace {
struct TokenConstraintDeviceView {
    const int *next = nullptr, *maskIds = nullptr, *offsets = nullptr;
    const uint32_t *masks = nullptr;
    const uint8_t *bytes = nullptr, *stops = nullptr;
    int states = 0;
};
struct TokenConstraintDeviceProgram {
    std::shared_ptr<const q4core::TokenConstraintProgram> source;
    q4core::Data next, maskIds, masks, offsets, bytes, stops;
    TokenConstraintDeviceView view;
    TokenConstraintDeviceProgram(std::shared_ptr<const q4core::TokenConstraintProgram> p,
                                 const std::shared_ptr<q4core::CudaWorkspace> &arena)
        : source(std::move(p)) {
        auto upload = [&](q4core::Data &data, const void *src, size_t size) {
            data.dataType = q4core::INT32; data.UpdateUnitSize();
            data.Resize({(int)((size + 3) / 4 + 1)});
            data.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{Q4CudaGetDevice()}, false);
            if (arena) data.cudaData = q4core::AllocateCudaWorkspace(arena, data.GetBytes(), false);
            if (data.cudaData) {
                data.expansionSize = data.Count(0);
                data.expansionBytes = data.GetBytes();
            } else {
                data.Allocate(false);
            }
            if (size) Q4CudaCopyFromHostToDevice(data.cudaData, const_cast<void *>(src), size);
        };
        upload(next, source->transitions.data(), source->transitions.size() * sizeof(int));
        upload(maskIds, source->maskIds.data(), source->maskIds.size() * sizeof(int));
        upload(masks, source->masks.data(), source->masks.size() * sizeof(uint32_t));
        upload(offsets, source->tokenOffsets.data(), source->tokenOffsets.size() * sizeof(int));
        upload(bytes, source->tokenBytes.data(), source->tokenBytes.size());
        upload(stops, source->stopTokens.data(), source->stopTokens.size());
        view = {(int *)next.cudaData, (int *)maskIds.cudaData, (int *)offsets.cudaData,
            (uint32_t *)masks.cudaData, (uint8_t *)bytes.cudaData, (uint8_t *)stops.cudaData,
            (int)source->maskIds.size()};
    }
};
// Batches on the same device share immutable grammar tables. A private PD
// receiver can populate them while the current decode target is still running.
struct TokenConstraintProgramCache {
    using Program = std::shared_ptr<TokenConstraintDeviceProgram>;
    static constexpr size_t budget = 128 * 1024 * 1024;
    std::shared_ptr<q4core::CudaWorkspace> arena;
    std::mutex mutex;
    std::vector<Program> entries;
    size_t bytes = 0;

    std::once_flag reserveOnce;
    void Reserve(int device) {
        // Reserve while creating the first batch. A new tool schema can then
        // arrive on a transport thread without draining the running model for cudaMalloc.
        if (Q4CudaGraphIsCapturingFast()) return;
        std::call_once(reserveOnce, [&] {
            try {
                auto storage = std::make_shared<q4core::CudaWorkspace>(device, budget, 1024 * 1024);
                std::lock_guard<std::mutex> lock(mutex);
                arena = std::move(storage);
            } catch (const std::runtime_error &) {
                if (Q4CudaGetThreadError()) throw;
                // A small device can still upload individual tables through its ordinary pool.
            }
        });
    }

    Program FindLocked(const std::shared_ptr<const q4core::TokenConstraintProgram> &source) {
        auto it = std::find_if(entries.begin(), entries.end(), [&](const auto &p) { return p->source == source; });
        if (it == entries.end()) return {};
        auto result = *it;
        std::rotate(it, it + 1, entries.end());
        return result;
    }
    Program Get(const std::shared_ptr<const q4core::TokenConstraintProgram> &source) {
        std::shared_ptr<q4core::CudaWorkspace> storage;
        {
            std::lock_guard<std::mutex> guard(mutex);
            if (auto p = FindLocked(source)) return p;
            storage = arena;
        }
        // Allocation, synchronous upload, and destruction must not block a
        // different request looking up an already resident program.
        auto uploaded = std::make_shared<TokenConstraintDeviceProgram>(source, storage);
        // A pageable H2D can return after staging on this thread's stream.
        // Publish only after every table is visible to all device streams.
        checkCudaErrors("Error publishing tool grammar tables", cudaStreamSynchronize(cudaStreamPerThread));
        std::vector<Program> evicted;
        {
            std::lock_guard<std::mutex> guard(mutex);
            if (auto p = FindLocked(source)) return p;
            entries.push_back(uploaded);
            bytes += source->Bytes();
            while (entries.size() > 1 && bytes > budget) {
                bytes -= entries.front()->source->Bytes();
                evicted.push_back(std::move(entries.front()));
                entries.erase(entries.begin());
            }
        }
        return uploaded;
    }
};
std::shared_ptr<TokenConstraintProgramCache> ConstraintCacheForDevice(int device, bool create) {
    static std::mutex mutex;
    static std::map<int, std::weak_ptr<TokenConstraintProgramCache>> caches;
    std::lock_guard<std::mutex> guard(mutex);
    auto &entry = caches[device];
    auto result = entry.lock();
    if (!result && create) entry = result = std::make_shared<TokenConstraintProgramCache>();
    return result;
}
struct TokenConstraintBatch {
    int capacity, steps, count = 0, vocab = 0, device;
    q4core::Data descriptors, states, nextStates;
    std::shared_ptr<TokenConstraintProgramCache> programCache;
    cudaEvent_t previewDone[2]{};
    int previewSlot = 1, staged = 0;
    ~TokenConstraintBatch() {
        for (auto event : previewDone) if (event) { cudaEventSynchronize(event); cudaEventDestroy(event); }
    }
    std::vector<std::shared_ptr<TokenConstraintDeviceProgram>> leases;
    struct Upload {
        void *host = nullptr;
        std::vector<std::shared_ptr<TokenConstraintDeviceProgram>> previous;
        ~Upload() { if (host) Q4CudaHostFree(host); }
    } uploads[2];
    TokenConstraintBatch(int capacity, int steps) : capacity(capacity), steps(steps), device(Q4CudaGetDevice()),
            programCache(ConstraintCacheForDevice(device, true)) {
        q4core::Q4Check(capacity > 0 && steps > 0, "Invalid constraint batch capacity.");
        auto allocate = [&](q4core::Data &data, size_t bytes) {
            data.dataType = q4core::INT32; data.UpdateUnitSize(); data.Resize({(int)((bytes + 3) / 4)});
            data.ToDevice(q4core::DataDevice::CUDA, std::vector<int>{device}, false); data.Allocate(false);
        };
        allocate(descriptors, capacity * sizeof(TokenConstraintDeviceView));
        allocate(nextStates, size_t(capacity) * sizeof(int));
        allocate(states, (size_t)capacity * (steps + 1) * sizeof(int));
    }
};
__device__ uint32_t TokenConstraintWord(const TokenConstraintDeviceView &p, int state, int word, int words) {
    if (!p.next) return ~uint32_t(0);
    if (state < 0 || state >= p.states) return 0;
    return p.masks[(size_t)p.maskIds[state] * words + word];
}
__global__ void TokenConstraintMaskKernel(const TokenConstraintDeviceView *programs,
        const int *states, uint32_t *mask, int rows, int words) {
    int row = blockIdx.y, word = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && word < words) mask[(size_t)row * words + word] =
        TokenConstraintWord(programs[row], states[row], word, words);
}
__device__ int TokenConstraintStep(const TokenConstraintDeviceView &p, int state, int token, int vocab) {
    if (token < 0 || token >= vocab) return -1;
    if (!p.next) return state;
    if (!(TokenConstraintWord(p, state, token / 32, (vocab + 31) / 32) & (uint32_t(1) << (token % 32)))) return -1;
    if (!p.stops[token]) for (int i = p.offsets[token]; i < p.offsets[token + 1] && state >= 0; ++i)
        state = p.next[(size_t)state * 256 + p.bytes[i]];
    return state;
}
struct AcceptedConstraintRows { int sources[128]; };
__global__ void StageAcceptedConstraintRows(AcceptedConstraintRows source, int first, int count,
        const TokenConstraintDeviceView *programs, const int *states, int stride, int vocab,
        const int *prefix, const int *output, int width, int *next) {
    const int i = threadIdx.x;
    if (i >= count) return;
    const int row = first + i, slot = source.sources[i], k = prefix[row];
    next[row] = k < 0 || k >= width ? -1 : TokenConstraintStep(programs[slot],
        states[size_t(k) * stride + slot], output[size_t(row) * width + k], vocab);
}
__global__ void TokenConstraintAdvanceKernel(const TokenConstraintDeviceView *programs,
        const int *before, int *after, float *tokens, int rows, int vocab, bool finalStep,
        int *sampledTokens = nullptr) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    auto p = programs[row]; int state = before[row];
    float value = tokens[row];
    if (!(value >= 0 && value < vocab) || value != (int)value) state = -1;
    else state = TokenConstraintStep(p, state, (int)value, vocab);
    after[row] = state;
    // Do not feed an invalid sampled ID to a later embedding in this graph.
    // The terminal sentinel is checked by the existing bulk result readback.
    if (state < 0) {
        tokens[row] = finalStep ? -1.f : 0.f;
        if (sampledTokens) sampledTokens[row] = -1;
    }
}
__global__ void TokenConstraintApplyKernel(const TokenConstraintDeviceView *programs,
        const int *states, float *logits, int rows, int steps, int stride, int vocab) {
    int r = blockIdx.y, row = r / (steps + 1), step = r % (steps + 1);
    int word = blockIdx.x * blockDim.x + threadIdx.x, words = (vocab + 31) / 32;
    if (row >= rows) return;
    uint32_t rejected = word < words ?
        ~TokenConstraintWord(programs[row], states[(size_t)step * stride + row], word, words) : 0;
    // Skip unrestricted words. For restrictive masks each warp cooperates on
    // one word at a time, keeping stores coalesced even when almost all tokens
    // are forbidden (tool/function/parameter names).
    int lane = threadIdx.x % 32;
    uint32_t active = __ballot_sync(0xffffffffu, rejected != 0);
    while (active) {
        int owner = __ffs(active) - 1;
        uint32_t bits = __shfl_sync(0xffffffffu, rejected, owner);
        int token = (word - lane + owner) * 32 + lane;
        if (token < vocab && (bits & (uint32_t(1) << lane))) logits[(size_t)r * vocab + token] = -CUDART_INF_F;
        active &= active - 1;
    }
}
}
std::shared_ptr<void> Q4CudaCreateTokenConstraintBatch(int capacity, int steps) {
    return std::make_shared<TokenConstraintBatch>(capacity, steps);
}
void Q4CudaReserveTokenConstraintPrograms(void *handle) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    b.programCache->Reserve(b.device);
}
std::shared_ptr<void> Q4CudaPreloadTokenConstraintProgram(
        const std::shared_ptr<const q4core::TokenConstraintProgram> &program) {
    auto cache = ConstraintCacheForDevice(Q4CudaGetDevice(), false);
    return cache && program ? cache->Get(program) : nullptr;
}
void Q4CudaInitTokenConstraintUploads(void *handle) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    for (auto &upload : b.uploads) {
        if (upload.host) continue;
        upload.host = Q4CudaHostMalloc(size_t(b.capacity) * (sizeof(TokenConstraintDeviceView) + sizeof(int)));
        q4core::Q4Check(upload.host != nullptr, "Cannot reserve constraint upload staging");
    }
}

static void PrepareTokenConstraintRows(void *handle,
        const std::vector<std::shared_ptr<const q4core::TokenConstraintProgram>> &programs,
        const std::vector<int> &states, int vocab, int slot, const std::vector<char> *retain) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    q4core::Q4Check(Q4CudaGetDevice() == b.device && !programs.empty() &&
        programs.size() == states.size() && programs.size() <= (size_t)b.capacity && vocab > 0,
        "Invalid constraint batch inputs.");
    auto *upload = slot < 0 ? nullptr : &b.uploads[slot];
    if (upload) {
        q4core::Q4Check(upload->host && retain && retain->size() == programs.size(),
            "Invalid constraint upload ticket");
        // Even an evicted program can be referenced by an older queued graph.
        // This ticket completes after that graph on the same owner stream.
        upload->previous = b.leases;
    }
    b.leases.resize(programs.size());
    b.count = programs.size(); b.vocab = vocab;
    std::vector<TokenConstraintDeviceView> synchronousViews(upload ? 0 : programs.size());
    auto *views = upload ? static_cast<TokenConstraintDeviceView *>(upload->host) : synchronousViews.data();
    int *pinnedStates = upload ? reinterpret_cast<int *>(views + b.capacity) : nullptr;
    if (pinnedStates) std::copy(states.begin(), states.end(), pinnedStates);
    // Submit contiguous runs only. An unchanged row's GPU cursor may already
    // be one sample ahead of the host because of decode lookahead.
    int first = -1;
    auto flush = [&](int end) {
        if (first < 0) return;
        size_t count = end - first;
        bool ok = Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
            static_cast<TokenConstraintDeviceView *>(b.descriptors.cudaData) + first,
            views + first, count * sizeof(*views)) &&
            Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                static_cast<int *>(b.states.cudaData) + first, pinnedStates + first, count * sizeof(int));
        q4core::Q4Check(ok, "Constraint row upload failed");
        first = -1;
    };
    for (int row = 0; row < b.count; ++row) {
        const auto &source = programs[row];
        auto &lease = b.leases[row];
        if (upload && (*retain)[row] && (lease ? lease->source : nullptr) == source) {
            flush(row);
            continue;
        }
        if (first < 0) first = row;
        if (!source) {
            lease.reset();
            views[row] = {};
            continue;
        }
        q4core::Q4Check(source->vocab == vocab && states[row] >= 0 &&
            states[row] < (int)source->maskIds.size(), "Invalid compiled constraint state.");
        if (!lease || lease->source != source) lease = b.programCache->Get(source);
        views[row] = lease->view;
    }
    if (upload) flush(b.count);
    else {
        const size_t viewBytes = programs.size() * sizeof(*views);
        const size_t stateBytes = states.size() * sizeof(int);
        Q4CudaCopyMtpHostInput(b.descriptors.cudaData, views, viewBytes);
        Q4CudaCopyMtpHostInput(b.states.cudaData, states.data(), stateBytes);
    }
}
void Q4CudaPrepareTokenConstraintBatch(void *handle,
        const std::vector<std::shared_ptr<const q4core::TokenConstraintProgram>> &programs,
        const std::vector<int> &states, int vocab) {
    PrepareTokenConstraintRows(handle, programs, states, vocab, -1, nullptr);
}
void Q4CudaUpdateTokenConstraintRows(void *handle, int slot,
        const std::vector<std::shared_ptr<const q4core::TokenConstraintProgram>> &programs,
        const std::vector<int> &states, const std::vector<char> &retain, int vocab) {
    q4core::Q4Check(slot == 0 || slot == 1, "Invalid constraint upload slot");
    PrepareTokenConstraintRows(handle, programs, states, vocab, slot, &retain);
}
void Q4CudaReleaseTokenConstraintUpload(void *handle, int slot) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    b.uploads[slot].previous.clear();
}
bool Q4CudaStageAcceptedConstraintRows(void *handle, const std::vector<int> &sourceRows,
        const int *prefix, const int *output, int width) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    b.staged = 0;
    if (!prefix || !output || width <= 1 || width > b.steps + 1 || sourceRows.empty() ||
        sourceRows.size() > size_t(b.capacity) || std::any_of(sourceRows.begin(), sourceRows.end(),
            [&](int index) { return index < 0 || index >= b.count; })) return false;
    for (size_t first = 0; first < sourceRows.size();) {
        AcceptedConstraintRows src{};
        const int n = std::min<size_t>(128, sourceRows.size() - first);
        std::copy_n(sourceRows.data() + first, n, src.sources);
        StageAcceptedConstraintRows<<<1, 128, 0, cudaStreamPerThread>>>(src, int(first), n,
            static_cast<const TokenConstraintDeviceView *>(b.descriptors.cudaData),
            static_cast<const int *>(b.states.cudaData), b.capacity, b.vocab, prefix, output, width,
            static_cast<int *>(b.nextStates.cudaData));
        checkCudaErrors("Stage accepted constraint rows", cudaGetLastError());
        first += n;
    }
    b.staged = int(sourceRows.size());
    return true;
}

bool Q4CudaBindContinuedConstraints(void *handle,
        const std::vector<std::shared_ptr<const q4core::TokenConstraintProgram>> &programs,
        const std::vector<int> &initialStates, const std::vector<int> &sourceRows, int vocab) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    if (sourceRows.size() > programs.size() || (!sourceRows.empty() && int(sourceRows.size()) != b.staged))
        return false;
    for (size_t i = 0; i < sourceRows.size(); ++i) {
        int old = sourceRows[i];
        if (old < 0 || old >= int(b.leases.size()) || (b.leases[old] ? b.leases[old]->source : nullptr) != programs[i])
            return false;
    }
    Q4CudaInitTokenConstraintUploads(handle);
    const int slot = b.previewSlot ^= 1;
    auto &event = b.previewDone[slot];
    if (event) checkCudaErrors("Reuse constraint upload", cudaEventSynchronize(event));
    else checkCudaErrors("Create constraint upload fence", cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    const std::vector<char> retain(programs.size(), false);
    PrepareTokenConstraintRows(handle, programs, initialStates, vocab, slot, &retain);
    // An eager fallback may install another program before this graph finishes.
    // Keep both displaced and new device programs alive through the preview.
    auto &leases = b.uploads[slot].previous;
    leases.insert(leases.end(), b.leases.begin(), b.leases.end());
    if (!sourceRows.empty()) checkCudaErrors("Bind accepted constraint cursors",
        cudaMemcpyAsync(b.states.cudaData, b.nextStates.cudaData, sourceRows.size() * sizeof(int),
                        cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    b.staged = 0;
    checkCudaErrors("Record constraint upload", cudaEventRecord(event, cudaStreamPerThread));
    return true;
}

void Q4CudaSealContinuedConstraints(void *handle) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    checkCudaErrors("Fence constrained proposal", cudaEventRecord(b.previewDone[b.previewSlot], cudaStreamPerThread));
}
void Q4CudaTokenConstraintMask(void *handle, int step, uint32_t *mask) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    q4core::Q4Check(step >= 0 && step <= b.steps, "Constraint step out of bounds.");
    int words = (b.vocab + 31) / 32;
    TokenConstraintMaskKernel<<<dim3((words + 255) / 256, b.count), 256, 0, cudaStreamPerThread>>>(
        (TokenConstraintDeviceView *)b.descriptors.cudaData, (int *)b.states.cudaData + (size_t)step * b.capacity,
        mask, b.count, words);
    checkCudaErrors("Constraint mask", cudaGetLastError());
}
void Q4CudaTokenConstraintAdvance(void *handle, int step, float *tokens, bool finalStep) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    q4core::Q4Check(step >= 0 && step < b.steps, "Constraint advance out of bounds.");
    TokenConstraintAdvanceKernel<<<(b.count + 127) / 128, 128, 0, cudaStreamPerThread>>>(
        (TokenConstraintDeviceView *)b.descriptors.cudaData, (int *)b.states.cudaData + (size_t)step * b.capacity,
        (int *)b.states.cudaData + (size_t)(step + 1) * b.capacity, tokens, b.count, b.vocab, finalStep);
    checkCudaErrors("Constraint advance", cudaGetLastError());
}
void Q4CudaTokenConstraintApply(void *handle, float *logits, int steps) {
    Q4CudaTokenConstraintApplySpan(handle, logits, steps, 0, static_cast<TokenConstraintBatch *>(handle)->count);
}
void Q4CudaTokenConstraintApplySpan(void *handle, float *logits, int steps, int first, int rows) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    q4core::Q4Check(steps >= 0 && steps <= b.steps && first >= 0 && rows > 0 && rows <= b.count - first,
        "Constraint verification span out of bounds.");
    TokenConstraintApplyKernel<<<dim3(((b.vocab + 31) / 32 + 255) / 256, rows * (steps + 1)), 256, 0, cudaStreamPerThread>>>(
        (TokenConstraintDeviceView *)b.descriptors.cudaData + first, (int *)b.states.cudaData + first,
        logits, rows, steps, b.capacity, b.vocab);
    checkCudaErrors("Constraint verification mask", cudaGetLastError());
}

void Q4CudaTokenConstraintApplyRows(void *handle, float *logits, int rows) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    q4core::Q4Check(rows > 0 && rows <= b.capacity, "Invalid constraint decode rows.");
    TokenConstraintApplyKernel<<<dim3(((b.vocab + 31) / 32 + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(
        (TokenConstraintDeviceView *)b.descriptors.cudaData, (int *)b.states.cudaData,
        logits, rows, 0, b.capacity, b.vocab);
    checkCudaErrors("Constraint decode mask", cudaGetLastError());
}

void Q4CudaTokenConstraintAdvanceInPlace(void *handle, int *tokens,
                                           float *embeddingTokens, int rows) {
    auto &b = *static_cast<TokenConstraintBatch *>(handle);
    q4core::Q4Check(rows > 0 && rows <= b.capacity, "Invalid constraint decode rows.");
    TokenConstraintAdvanceKernel<<<(rows + 127) / 128, 128, 0, cudaStreamPerThread>>>(
        (TokenConstraintDeviceView *)b.descriptors.cudaData, (int *)b.states.cudaData,
        (int *)b.states.cudaData, embeddingTokens, rows, b.vocab, false, tokens);
    checkCudaErrors("Constraint decode advance", cudaGetLastError());
}

void *Q4CudaHostDevicePointer(void *pointer) {
    void *device = nullptr;
    if (cudaHostGetDevicePointer(&device, pointer, 0) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return device;
}
